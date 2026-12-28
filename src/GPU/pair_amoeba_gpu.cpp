// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: Trung Nguyen (Northwestern/UChicago)
------------------------------------------------------------------------- */

#include "pair_amoeba_gpu.h"

#include "amoeba_convolution_gpu.h"
#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "fix_store_atom.h"
#include "gpu_extra.h"
#include "info.h"
#include "lammps_gpu.h"
#include "math_const.h"
#include "math_special.h"
#include "my_page.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "suffix.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace LAMMPS_GPU;
using namespace MathConst;
using MathSpecial::cube;

// same as in amoeba_induce.cpp
enum{INDUCE,RSD,SETUP_AMOEBA,SETUP_HIPPO,KMPOLE,AMGROUP};   // forward comm
enum{FIELD,ZRSD,TORQUE,UFLD};                               // reverse comm
enum{VDWL,REPULSE,QFER,DISP,MPOLE,POLAR,USOLV,DISP_LONG,MPOLE_LONG,POLAR_LONG};
enum{MUTUAL,OPT,TCG,DIRECT};
enum{GEAR,ASPC,LSQR};
enum{BUILD,APPLY};
enum{GORDON1,GORDON2};

// same as in pair_amoeba.cpp
enum{MPOLE_GRID,POLAR_GRID,POLAR_GRIDC,DISP_GRID,INDUCE_GRID,INDUCE_GRIDC};

static constexpr double DEBYE = 4.80321;    // conversion factor from q-Angs (real units) to Debye


/* ---------------------------------------------------------------------- */

PairAmoebaGPU::PairAmoebaGPU(LAMMPS *lmp) : PairAmoeba(lmp), gpu_mode(GPU_FORCE)
{
  respa_enable = 0;
  reinitflag = 0;
  suffix_flag |= Suffix::GPU;
  fieldp_pinned = nullptr;
  tq_pinned = nullptr;
  precompute_done = false;
  solver_owner_current = false;
  solver_owner_valid = false;
  pme_ready = false;
  pme_vfac_version = -1;
  mpole_qfac_version = 0;
  torque_gpu = false;
  torque_frame_version = 0;
  rpole_gpu = rpole_host = false;
  mpole_self_energy = mpole_self_aewald = 0.0;
  mpole_self_version = -1;

  gpu_hal_ready = true;
  gpu_repulsion_ready = false;         // always false for AMOEBA
  gpu_dispersion_real_ready = false;   // always false for AMOEBA
  gpu_multipole_real_ready = true;     // need to be true for precompute()
  gpu_udirect2b_ready = true;
  gpu_umutual1_ready = true;
  gpu_fphi_uind_ready = true;
  gpu_umutual2b_ready = true;
  gpu_polar_real_ready = true;         // need to be true for copying data from device back to host

  GPU_EXTRA::gpu_ready(lmp->modify, lmp->error);
}

/* ----------------------------------------------------------------------
   free all arrays
------------------------------------------------------------------------- */

PairAmoebaGPU::~PairAmoebaGPU()
{
  amoeba_gpu_clear();
}

/* ---------------------------------------------------------------------- */

void PairAmoebaGPU::compute(int eflag, int vflag)
{
  if (atom->molecular != Atom::ATOMIC && neighbor->ago == 0)
    neighbor->build_topology();
  if (neighbor->ago == 0) solver_owner_current = false;
  precompute_done = false;
  torque_gpu = false;
  PairAmoeba::compute(eflag, vflag);
}

/* ----------------------------------------------------------------------
   init specific to this pair style
------------------------------------------------------------------------- */

void PairAmoebaGPU::init_style()
{
  PairAmoeba::init_style();

  // Repeat cutsq calculation because done after call to init_style

  double maxcut = -1.0;
  double cut;
  for (int i = 1; i <= atom->ntypes; i++) {
    for (int j = i; j <= atom->ntypes; j++) {
      if (setflag[i][j] != 0 || (setflag[i][i] != 0 && setflag[j][j] != 0)) {
        cut = init_one(i,j);
        cut *= cut;
        if (cut > maxcut)
          maxcut = cut;
        cutsq[i][j] = cutsq[j][i] = cut;
      } else
        cutsq[i][j] = cutsq[j][i] = 0.0;
    }
  }

  double cell_size = sqrt(maxcut) + neighbor->skin;

  int maxspecial=0;
  int maxspecial15=0;
  if (atom->molecular != Atom::ATOMIC) {
    maxspecial=atom->maxspecial;
    maxspecial15=atom->maxspecial15;
  }

  int mnf = 5e-2 * neighbor->oneatom;
  int success = amoeba_gpu_init(atom->ntypes+1, max_amtype, max_amclass,
                                pdamp, thole, dirdamp, amtype2class, special_hal,
                                special_repel, special_disp, special_mpole,
                                special_polar_wscale, special_polar_piscale,
                                special_polar_pscale, csix, adisp, n_amclass, radmin,
                                epsilon, radmin4, epsilon4, atom->nlocal,
                                atom->nlocal+atom->nghost, mnf, maxspecial,
                                maxspecial15, cell_size, gpu_mode, screen,
                                polar_dscale, polar_uscale);
  GPU_EXTRA::check_flag(success,error,world);

  if (gpu_mode == GPU_FORCE)
    error->all(FLERR,"Pair style amoeba/gpu does not support neigh no for now");

  acc_float = Info::has_accelerator_feature("GPU", "precision", "single");

  // replace with the gpu counterpart

  if (gpu_umutual1_ready) {
    if (use_ewald && ic_kspace) {
      delete ic_kspace;
      ic_kspace =
        new AmoebaConvolutionGPU(lmp,this,nefft1,nefft2,nefft3,bsporder,INDUCE_GRIDC);
    }
  }
}

/* ----------------------------------------------------------------------
   copy atom data to the GPU and build the neighbor lists there, if needed
   must be called by the first term of a time step that is computed on the GPU
------------------------------------------------------------------------- */

void PairAmoebaGPU::precompute()
{
  if (precompute_done) return;
  precompute_done = true;

  int eflag=1, vflag=1;
  int inum = atom->nlocal;
  int nall = atom->nlocal + atom->nghost;
  bool success = true;
  int *ilist, *numneigh;

  double sublo[3],subhi[3];
  if (domain->triclinic == 0) {
    for (int d = 0; d < 3; d++) {
      sublo[d] = domain->sublo[d];
      subhi[d] = domain->subhi[d];
    }
  } else {
    domain->bbox(domain->sublo_lamda,domain->subhi_lamda,sublo,subhi);
  }

  amoeba_gpu_precompute(neighbor->ago, inum, nall, atom->x,
                        atom->type, amtype, amgroup, rpole_gpu ? nullptr : rpole,
                        nullptr, nullptr, nullptr,
                        sublo, subhi, atom->tag,
                        atom->nspecial, atom->special,
                        atom->nspecial15, atom->special15,
                        eflag, vflag, eflag_atom, vflag_atom,
                        &ilist, &numneigh, success, atom->q, domain->boxlo, domain->prd);
  if (!success)
    error->one(FLERR,"Insufficient memory on accelerator");
}

/* ----------------------------------------------------------------------
   hal = buffered 14-7 Vdwl interactions
   adapted from Tinker ehal1c() routine
------------------------------------------------------------------------- */

void PairAmoebaGPU::hal()
{
  if (!gpu_hal_ready) {
    PairAmoeba::hal();
    return;
  }

  precompute();

  // set cutoffs

  choose(VDWL);

  double ev[7];
  void *fred_pinned;
  amoeba_gpu_compute_hal(atom->nlocal+atom->nghost, xred, amtype, amtype2class,
                         eflag_either, vflag_global, dhal, ghal, off2, cut2,
                         ev, &fred_pinned);

  ehal += ev[0];
  for (int m = 0; m < 6; m++) virhal[m] += ev[m+1];

  if (acc_float) hal_force<float>((float *) fred_pinned);
  else hal_force<double>((double *) fred_pinned);
}

/* ----------------------------------------------------------------------
   divide the forces on the reduced positions between
   the hydrogens and their heavy atoms
------------------------------------------------------------------------- */

template <class numtyp>
void PairAmoebaGPU::hal_force(const numtyp *fred)
{
  double **f = atom->f;
  int nlocal = atom->nlocal;

  for (int i = 0; i < nlocal; i++) {
    int iv = red2local[i];
    if (iv < 0)
      error->one(FLERR,"AMOEBA hal cannot find H bond partner - "
                 "ghost comm is too short");

    const double fx = fred[3*i];
    const double fy = fred[3*i+1];
    const double fz = fred[3*i+2];

    if (i == iv) {
      f[i][0] += fx;
      f[i][1] += fy;
      f[i][2] += fz;
    } else {
      const double redi = kred[amtype2class[amtype[i]]];
      const double rediv = 1.0 - redi;
      f[i][0] += fx*redi;
      f[i][1] += fy*redi;
      f[i][2] += fz*redi;
      f[iv][0] += fx*rediv;
      f[iv][1] += fy*rediv;
      f[iv][2] += fz*rediv;
    }
  }
}

/* ----------------------------------------------------------------------
   multipole_real = real-space portion of mulipole interactions
   adapted from Tinker emreal1d() routine
------------------------------------------------------------------------- */

void PairAmoebaGPU::multipole_real()
{
  if (!gpu_multipole_real_ready) {
    PairAmoeba::multipole_real();
    return;
  }

  int eflag=1, vflag=1;
  int nall = atom->nlocal + atom->nghost;
  int inum = atom->nlocal;

  bool success = true;
  int *ilist, *numneigh;

  double *sublo = domain->sublo;
  double *subhi = domain->subhi;

  precompute();

  // this is the first term with torques

  torque_start();

  // select the correct cutoff for the term

  if (use_ewald) choose(MPOLE_LONG);
  else choose(MPOLE);

  // set the energy unit conversion factor for multipolar real-space calculation

  double felec = electric / am_dielectric;

  amoeba_gpu_compute_multipole_real(neighbor->ago, inum, nall, atom->x,
                                    atom->type, amtype, amgroup, rpole,
                                    sublo, subhi, atom->tag,
                                    atom->nspecial, atom->special,
                                    atom->nspecial15, atom->special15,
                                    eflag, vflag, eflag_atom, vflag_atom,
                                    &ilist, &numneigh, success, aewald, felec, off2, atom->q,
                                    domain->boxlo, domain->prd, &tq_pinned);


  if (!torque_gpu) torque_to_force(tq_pinned, virmpole);
}

/* ----------------------------------------------------------------------
   induce = induced dipole moments via pre-conditioned CG solver
   adapted from Tinker induce0a() routine
   NOTE: Almost the same in the CPU version, except that there is no need
      to call reverse_comm() for crstyle = FIELD;
------------------------------------------------------------------------- */

void PairAmoebaGPU::induce()
{
  bool done;
  int i,j,m,itype;
  int iter,maxiter;
  double polmin;
  double eps,epsold;
  double epsd,epsp;
  double udsum,upsum;
  double a,ap,b,bp;
  double sum,sump,term;
  double reduce[4],allreduce[4];

  // set cutoffs, taper coeffs, and PME params
  // create qfac here, free at end of polar()

  if (use_ewald) choose(POLAR_LONG);
  else choose(POLAR);

  // owned atoms

  int nlocal = atom->nlocal;

  // zero out the induced dipoles at each site

  for (i = 0; i < nlocal; i++) {
    for (j = 0; j < 3; j++) {
      uind[i][j] = 0.0;
      uinp[i][j] = 0.0;
    }
  }

  // if the multipoles were rotated on the GPU, induce_gpu() also computes the direct field

  int start = 0;
  if (rpole_gpu) {
    start = pcgguess ? 2 : 1;
    nfft1 = i_kspace->nx;
    nfft2 = i_kspace->ny;
    nfft3 = i_kspace->nz;
    bsorder = i_kspace->order;
    compute_qfac();

  } else {

    // get the electrostatic field due to permanent multipoles

    dfield0c(field,fieldp);

    // need reverse_comm if dfield0c (i.e. udirect2b) is CPU-only

    if (!gpu_udirect2b_ready) {
      crstyle = FIELD;
      comm->reverse_comm(this);
    }

    // set induced dipoles to polarizability times direct field

    for (i = 0; i < nlocal; i++) {
      itype = amtype[i];
      for (j = 0; j < 3; j++) {
        udir[i][j] = polarity[itype] * field[i][j];
        udirp[i][j] = polarity[itype] * fieldp[i][j];
        if (pcgguess) {
          uind[i][j] = udir[i][j];
          uinp[i][j] = udirp[i][j];
        }
      }
    }
  }

  // allocate memory and make early host-device transfers
  // must be done before the first ufield0c
  // NOTE: this is for ic_kspace, and thetai[1-3]
  // not needed if multipole_grid() has done this already

  if (ic_kspace && !pme_ready)
    amoeba_gpu_precompute_kspace(atom->nlocal, bsorder, thetai1, thetai2,
                                 thetai3, igrid,
                                 ic_kspace->nzlo_out, ic_kspace->nzhi_out,
                                 ic_kspace->nylo_out, ic_kspace->nyhi_out,
                                 ic_kspace->nxlo_out, ic_kspace->nxhi_out);

  // get induced dipoles via the OPT extrapolation method
  // NOTE: any way to rewrite these loops to avoid allocating
  //       uopt,uoptp with a optorder+1 dimension, just optorder ??
  //       since no need to store optorder+1 values after these loops

  if (poltyp == OPT) {
    for (i = 0; i < nlocal; i++) {
      for (j = 0; j < 3; j++) {
        uopt[i][0][j] = udir[i][j];
        uoptp[i][0][j] = udirp[i][j];
      }
    }

    for (m = 1; m <= optorder; m++) {
      optlevel = m - 1;     // used in umutual1() for fopt,foptp

      cfstyle = INDUCE;
      comm->forward_comm(this);

      ufield0c(field,fieldp);

      if (!gpu_umutual2b_ready) {
        crstyle = FIELD;
        comm->reverse_comm(this);
      }

      for (i = 0; i < nlocal; i++) {
              itype = amtype[i];
        for (j = 0; j < 3; j++) {
          uopt[i][m][j] = polarity[itype] * field[i][j];
          uoptp[i][m][j] = polarity[itype] * fieldp[i][j];
          uind[i][j] = uopt[i][m][j];
          uinp[i][j] = uoptp[i][m][j];
        }
      }
    }

    for (i = 0; i < nlocal; i++) {
      for (j = 0; j < 3; j++) {
        uind[i][j] = 0.0;
        uinp[i][j] = 0.0;
        usum[i][j] = 0.0;
        usump[i][j] = 0.0;
        for (m = 0; m <= optorder; m++) {
          usum[i][j] += uopt[i][m][j];
          usump[i][j] += uoptp[i][m][j];
          uind[i][j] += copt[m]*usum[i][j];
          uinp[i][j] += copt[m]*usump[i][j];
        }
      }
    }
  }

  // set tolerances for computation of mutual induced dipoles

  if (poltyp == MUTUAL) {
    done = false;
    maxiter = 100;
    iter = 0;
    polmin = 0.00000001;
    eps = 100.0;

    // estimate induced dipoles using a polynomial predictor

    if (use_pred && nualt == maxualt) {
      ulspred();
      if (start) start = 1;

      double ***udalt = fixudalt->tstore;
      double ***upalt = fixupalt->tstore;

      for (i = 0; i < nlocal; i++) {
        for (j = 0; j < 3; j++) {
          udsum = 0.0;
          upsum = 0.0;
          for (m = 0; m < nualt; m++) {
            udsum += bpred[m]*udalt[i][m][j];
            upsum += bpredp[m]*upalt[i][m][j];
          }
          uind[i][j] = udsum;
          uinp[i][j] = upsum;
        }
      }
    }

    // estimate induced dipoles via inertial extended Lagrangian
    // not supported for now
    // requires uaux,upaux to persist with each atom
    // also requires a velocity vector(s) to persist
    // also requires updating uaux,upaux in the Verlet integration

    /*
    if (use_ielscf) {
      for (i = 0; i < nlocal; i++) {
        for (j = 0; j < 3; j++) {
          uind[i][j] = uaux[i][j];
          uinp[i][j] = upaux[i][j];
        }
      }
    }
    */

    // the GPU library can do the entire solver for a single MPI rank

    done = induce_gpu(start,iter,eps,epsold);
    if (!done && start) error->one(FLERR,"Cannot compute FFTs on the GPU");

    if (!done) {

      // get the electrostatic field due to induced dipoles

      cfstyle = INDUCE;
      comm->forward_comm(this);

      ufield0c(field,fieldp);

      if (!gpu_umutual2b_ready) {
        crstyle = FIELD;
        comm->reverse_comm(this);
      }

      // set initial conjugate gradient residual and conjugate vector

      for (i = 0; i < nlocal; i++) {
        itype = amtype[i];

        poli[i] = MAX(polmin,polarity[itype]);
        for (j = 0; j < 3; j++) {
          if (pcgguess) {
            rsd[i][j] = (udir[i][j]-uind[i][j])/poli[i] + field[i][j];
            rsdp[i][j] = (udirp[i][j]-uinp[i][j])/poli[i] + fieldp[i][j];
          } else {
            rsd[i][j] = udir[i][j] / poli[i];
            rsdp[i][j] = udirp[i][j] / poli[i];
          }
          zrsd[i][j] = rsd[i][j];
          zrsdp[i][j] = rsdp[i][j];
        }
      }

      if (pcgprec) {
        cfstyle = RSD;
        comm->forward_comm(this);
        uscale0b(BUILD,rsd,rsdp,zrsd,zrsdp);
        uscale0b(APPLY,rsd,rsdp,zrsd,zrsdp);
        crstyle = ZRSD;
        comm->reverse_comm(this);
     }

      for (i = 0; i < nlocal; i++) {
        for (j = 0; j < 3; j++) {
          conj[i][j] = zrsd[i][j];
          conjp[i][j] = zrsdp[i][j];
        }
      }

      // conjugate gradient iteration of the mutual induced dipoles

      while (!done) {
        iter++;

        for (i = 0; i < nlocal; i++) {
          for (j = 0; j < 3; j++) {
            vec[i][j] = uind[i][j];
            vecp[i][j] = uinp[i][j];
            uind[i][j] = conj[i][j];
            uinp[i][j] = conjp[i][j];
          }
        }

        cfstyle = INDUCE;
        comm->forward_comm(this);

        ufield0c(field,fieldp);

        if (!gpu_umutual2b_ready) {
          crstyle = FIELD;
          comm->reverse_comm(this);
        }

        for (i = 0; i < nlocal; i++) {
          for (j = 0; j < 3; j++) {
            uind[i][j] = vec[i][j];
            uinp[i][j] = vecp[i][j];
            vec[i][j] = conj[i][j]/poli[i] - field[i][j];
            vecp[i][j] = conjp[i][j]/poli[i] - fieldp[i][j];
          }
        }

        a = 0.0;
        ap = 0.0;
        sum = 0.0;
        sump = 0.0;

        for (i = 0; i < nlocal; i++) {
          for (j = 0; j < 3; j++) {
            a += conj[i][j]*vec[i][j];
            ap += conjp[i][j]*vecp[i][j];
            sum += rsd[i][j]*zrsd[i][j];
            sump += rsdp[i][j]*zrsdp[i][j];
          }
        }

        reduce[0] = a;
        reduce[1] = ap;
        reduce[2] = sum;
        reduce[3] = sump;
        MPI_Allreduce(reduce,allreduce,4,MPI_DOUBLE,MPI_SUM,world);
        a = allreduce[0];
        ap = allreduce[1];
        sum = allreduce[2];
        sump = allreduce[3];

        if (a != 0.0) a = sum / a;
        if (ap != 0.0) ap = sump / ap;

        for (i = 0; i < nlocal; i++) {
          for (j = 0; j < 3; j++) {
            uind[i][j] = uind[i][j] + a*conj[i][j];
            uinp[i][j] = uinp[i][j] + ap*conjp[i][j];
            rsd[i][j] = rsd[i][j] - a*vec[i][j];
            rsdp[i][j] = rsdp[i][j] - ap*vecp[i][j];
            zrsd[i][j] = rsd[i][j];
            zrsdp[i][j] = rsdp[i][j];
          }
        }

        if (pcgprec) {
          cfstyle = RSD;
          comm->forward_comm(this);
          uscale0b(APPLY,rsd,rsdp,zrsd,zrsdp);
          crstyle = ZRSD;
          comm->reverse_comm(this);
        }

        b = 0.0;
        bp = 0.0;

        for (i = 0; i < nlocal; i++) {
          for (j = 0; j < 3; j++) {
            b += rsd[i][j]*zrsd[i][j];
            bp += rsdp[i][j]*zrsdp[i][j];
          }
        }

        reduce[0] = b;
        reduce[1] = bp;
        MPI_Allreduce(reduce,allreduce,4,MPI_DOUBLE,MPI_SUM,world);
        b = allreduce[0];
        bp = allreduce[1];

        if (sum != 0.0) b /= sum;
        if (sump != 0.0) bp /= sump;

        epsd = 0.0;
        epsp = 0.0;

        for (i = 0; i < nlocal; i++) {
          for (j = 0; j < 3; j++) {
            conj[i][j] = zrsd[i][j] + b*conj[i][j];
            conjp[i][j] = zrsdp[i][j] + bp*conjp[i][j];
            epsd += rsd[i][j]*rsd[i][j];
            epsp += rsdp[i][j]*rsdp[i][j];
          }
        }

        reduce[0] = epsd;
        reduce[1] = epsp;
        MPI_Allreduce(reduce,allreduce,4,MPI_DOUBLE,MPI_SUM,world);
        epsd = allreduce[0];
        epsp = allreduce[1];

        // check the convergence of the mutual induced dipoles

        epsold = eps;
        eps = MAX(epsd,epsp);
        eps = DEBYE * sqrt(eps/atom->natoms);

        if (eps < poleps) done = true;
        if (eps > epsold) done = true;
        if (iter >= politer) done = true;

        //  apply a "peek" iteration to the mutual induced dipoles

        if (done) {
          for (i = 0; i < nlocal; i++) {
            term = pcgpeek * poli[i];
            for (j = 0; j < 3; j++) {
              uind[i][j] += term*rsd[i][j];
              uinp[i][j] += term*rsdp[i][j];
            }
          }
        }

      }
    }

    // terminate the calculation if dipoles failed to converge
    // NOTE: could make this an error

    if (iter >= maxiter || eps > epsold)
      if (comm->me == 0)
              error->warning(FLERR,"AMOEBA induced dipoles did not converge");
  }

  // update the lists of previous induced dipole values
  // shift previous m values up to m+1, add new values at m = 0
  // only when preconditioner is used

  if (use_pred) {
    double ***udalt = fixudalt->tstore;
    double ***upalt = fixupalt->tstore;

    nualt = MIN(nualt+1,maxualt);
    for (i = 0; i < nlocal; i++) {
      for (j = 0; j < 3; j++) {
        for (m = nualt-1; m > 0; m--) {
          udalt[i][m][j] = udalt[i][m-1][j];
          upalt[i][m][j] = upalt[i][m-1][j];
        }
        udalt[i][0][j] = uind[i][j];
        upalt[i][0][j] = uinp[i][j];
      }
    }
  }
}

/* ----------------------------------------------------------------------
   with a single MPI rank all ghost atoms are periodic images of owned atoms
   find their index, returns false if this is not possible
------------------------------------------------------------------------- */

bool PairAmoebaGPU::find_owners()
{
  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;

  if (solver_owner_current && ((int) solver_owner.size() == nall)) return solver_owner_valid;

  solver_owner_current = true;
  solver_owner_valid = false;
  if ((comm->nprocs > 1) || (atom->map_style == Atom::MAP_NONE)) return false;

  solver_owner_valid = true;
  solver_owner.resize(nall);
  for (int i = 0; i < nlocal; i++) solver_owner[i] = i;
  for (int i = nlocal; i < nall; i++) {
    solver_owner[i] = atom->map(atom->tag[i]);
    if ((solver_owner[i] < 0) || (solver_owner[i] >= nlocal)) solver_owner_valid = false;
  }
  if (!solver_owner_valid) return false;

  // the atoms that define the local frames only change with the neighbor lists

  // same for the multipoles in these frames
  // for chiral sites, the signs of multipoles and y axis are only valid together,
  // so later changes of both by chkpole() do not matter

  const int *polaxe = atom->ivector[index_polaxe];
  double **xyzaxis = atom->darray[index_xyzaxis];
  double **pole = fixpole->astore;
  torque_frame.resize(8*nlocal);
  local_mpole.resize(16*nlocal);
  for (int i = 0; i < nlocal; i++) {
    int *frame = &torque_frame[8*i];
    frame[0] = zaxis2local[i];
    frame[1] = xaxis2local[i];
    frame[2] = yaxis2local[i];
    frame[3] = polaxe[i];
    for (int j = 0; j < 3; j++) frame[4+j] = solver_owner[frame[j]];
    const auto yaxisID = (tagint) ubuf(xyzaxis[i][1]).i;
    frame[7] = (yaxisID > 0) - (yaxisID < 0);

    double *mpole = &local_mpole[16*i];
    for (int j = 0; j < 13; j++) mpole[j] = pole[i][j];
    mpole[13] = 0.0;
    mpole[14] = amtype[i];
    mpole[15] = amgroup[i];
  }
  torque_frame_version++;
  return true;
}

/* ----------------------------------------------------------------------
   conjugate gradient solver for uind and uinp in the GPU library
   udir and udirp must be set, uind and uinp are the first guess
   returns false if it is not available, then uind and uinp are unchanged
------------------------------------------------------------------------- */

bool PairAmoebaGPU::induce_gpu(int start, int &iter, double &eps, double &epsold)
{
  if ((comm->nprocs > 1) || !polar_rspace_flag || !polar_kspace_flag || (aewald < 1.0e-6) ||
      !gpu_udirect2b_ready || !gpu_umutual2b_ready)
    return false;

  if (!find_owners()) return false;

  const int nlocal = atom->nlocal;
  solver_pol.resize(nlocal);
  for (int i = 0; i < nlocal; i++) solver_pol[i] = polarity[amtype[i]];

  choose(USOLV);
  const double off2_precond = off2;
  choose(POLAR_LONG);

  const int ngrid[3] = {nfft1, nfft2, nfft3};
  double a[3][3];
  for (int j = 0; j < 3; j++) {
    a[0][j] = nfft1 * recip[0][j];
    a[1][j] = nfft2 * recip[1][j];
    a[2][j] = nfft3 * recip[2][j];
  }
  const double self = (4.0/3.0) * aewald*aewald*aewald / MY_PIS;
  const double scale = DEBYE / sqrt((double) atom->natoms);

  return amoeba_gpu_compute_induce(ngrid, qfac, qfac_version, a, self, aewald, off2,
                                   off2_precond, pcgprec != 0, pcgguess != 0, udiag, pcgpeek,
                                   politer, poleps, scale, electric / am_dielectric,
                                   solver_owner.data(), solver_pol.data(), start, udir, udirp,
                                   uind, uinp, iter, eps, epsold);
}

/* ----------------------------------------------------------------------
   udirect2b = Ewald real direct field via list
   udirect2b computes the real space contribution of the permanent
   atomic multipole moments to the field via a neighbor list
------------------------------------------------------------------------- */

void PairAmoebaGPU::udirect2b(double **field, double **fieldp)
{
  if (!gpu_udirect2b_ready) {
    PairAmoeba::udirect2b(field, fieldp);
    return;
  }

  int inum;
  double sublo[3],subhi[3];

  if (domain->triclinic == 0) {
    sublo[0] = domain->sublo[0];
    sublo[1] = domain->sublo[1];
    sublo[2] = domain->sublo[2];
    subhi[0] = domain->subhi[0];
    subhi[1] = domain->subhi[1];
    subhi[2] = domain->subhi[2];
  } else {
    domain->bbox(domain->sublo_lamda,domain->subhi_lamda,sublo,subhi);
  }
  inum = atom->nlocal;

  // select the correct cutoff (off2) for the term

  if (use_ewald) choose(POLAR_LONG);
  else choose(POLAR);

  amoeba_gpu_compute_udirect2b(amtype, amgroup, rpole, uind, uinp,
                               aewald, off2, &fieldp_pinned);

  // rebuild dipole-dipole pair list and store pairwise dipole matrices
  // done one atom at a time in real-space double loop over atoms & neighs
  // NOTE: for the moment the tdipdip values are computed just in time in umutual2b()
  //   so no need to call ubdirect2b_cpu().
  // udirect2b_cpu();

  // accumulate the field and fieldp values from the GPU lib
  //   field and fieldp may already have some nonzero values from kspace (udirect1)

  int nlocal = atom->nlocal;
  if (acc_float) {
    auto *field_ptr = (float *)fieldp_pinned;

    for (int i = 0; i < nlocal; i++) {
      int idx = 3*i;
      field[i][0] += field_ptr[idx];
      field[i][1] += field_ptr[idx+1];
      field[i][2] += field_ptr[idx+2];
    }

    field_ptr += 3*inum;
    for (int i = 0; i < nlocal; i++) {
      int idx = 3*i;
      fieldp[i][0] += field_ptr[idx];
      fieldp[i][1] += field_ptr[idx+1];
      fieldp[i][2] += field_ptr[idx+2];
    }
  } else {
    auto *field_ptr = (double *)fieldp_pinned;

    for (int i = 0; i < nlocal; i++) {
      int idx = 3*i;
      field[i][0] += field_ptr[idx];
      field[i][1] += field_ptr[idx+1];
      field[i][2] += field_ptr[idx+2];
    }

    field_ptr += 3*inum;
    for (int i = 0; i < nlocal; i++) {
      int idx = 3*i;
      fieldp[i][0] += field_ptr[idx];
      fieldp[i][1] += field_ptr[idx+1];
      fieldp[i][2] += field_ptr[idx+2];
    }
  }


}

/* ----------------------------------------------------------------------
   udirect2b = Ewald real direct field via list
   udirect2b computes the real space contribution of the permanent
     atomic multipole moments to the field via a neighbor list
------------------------------------------------------------------------- */

void PairAmoebaGPU::udirect2b_cpu()
{
  int i,j,m,n,ii,jj,jextra,ndip,itype,jtype,igroup,jgroup;
  double xr,yr,zr,r,r2;
  double rr1,rr2,rr3,rr5;
  double bfac,exp2a;
  double ralpha,aefac;
  double aesq2,aesq2n;
  double pdi,pti;
  double pgamma;
  double damp,expdamp;
  double scale3,scale5;
  double scalek;
  double bn[4],bcn[3];
  double factor_uscale;

  int inum,jnum;
  int *ilist,*jlist,*numneigh,**firstneigh;

  double **x = atom->x;

  // neigh list

  inum = list->inum;
  ilist = list->ilist;
  numneigh = list->numneigh;
  firstneigh = list->firstneigh;

  // NOTE: doesn't this have a problem if aewald is tiny ??

  aesq2 = 2.0 * aewald * aewald;
  aesq2n = 0.0;
  if (aewald > 0.0) aesq2n = 1.0 / (MY_PIS*aewald);

  // rebuild dipole-dipole pair list and store pairwise dipole matrices
  // done one atom at a time in real-space double loop over atoms & neighs

  int *neighptr;
  double *tdipdip;

  // compute the real space portion of the Ewald summation

  for (ii = 0; ii < inum; ii++) {
    i = ilist[ii];
    itype = amtype[i];
    igroup = amgroup[i];
    jlist = firstneigh[i];
    jnum = numneigh[i];

    n = ndip = 0;
    neighptr = ipage_dipole->vget();
    tdipdip = dpage_dipdip->vget();

    pdi = pdamp[itype];
    pti = thole[itype];

    // evaluate all sites within the cutoff distance

    for (jj = 0; jj < jnum; jj++) {
      jextra = jlist[jj];
      j = jextra & NEIGHMASK15;

      xr = x[j][0] - x[i][0];
      yr = x[j][1] - x[i][1];
      zr = x[j][2] - x[i][2];
      r2 = xr*xr + yr* yr + zr*zr;
      if (r2 > off2) continue;

      jtype = amtype[j];
      jgroup = amgroup[j];

      if (igroup == jgroup) factor_uscale = polar_uscale;
      else factor_uscale = 1.0;

      r = sqrt(r2);
      rr1 = 1.0 / r;
      rr2 = rr1 * rr1;
      rr3 = rr2 * rr1;
      rr5 = 3.0 * rr2 * rr3;

      // calculate the real space Ewald error function terms

      ralpha = aewald * r;
      bn[0] = erfc(ralpha) * rr1;
      exp2a = exp(-ralpha*ralpha);
      aefac = aesq2n;
      for (m = 1; m <= 3; m++) {
        bfac = m+m-1;
        aefac = aesq2 * aefac;
        bn[m] = (bfac*bn[m-1]+aefac*exp2a) * rr2;
      }

      // find terms needed later to compute mutual polarization

      if (poltyp != DIRECT) {
        scale3 = 1.0;
        scale5 = 1.0;
        damp = pdi * pdamp[jtype];
        if (damp != 0.0) {
          pgamma = MIN(pti,thole[jtype]);
          damp = pgamma * cube(r/damp);
          if (damp < 50.0) {
            expdamp = exp(-damp);
            scale3 = 1.0 - expdamp;
            scale5 = 1.0 - expdamp*(1.0+damp);
          }
        }
        scalek = factor_uscale;
        bcn[0] = bn[1] - (1.0-scalek*scale3)*rr3;
        bcn[1] = bn[2] - (1.0-scalek*scale5)*rr5;

        neighptr[n++] = j;
        tdipdip[ndip++] = -bcn[0] + bcn[1]*xr*xr;
        tdipdip[ndip++] = bcn[1]*xr*yr;
        tdipdip[ndip++] = bcn[1]*xr*zr;
        tdipdip[ndip++] = -bcn[0] + bcn[1]*yr*yr;
        tdipdip[ndip++] = bcn[1]*yr*zr;
        tdipdip[ndip++] = -bcn[0] + bcn[1]*zr*zr;
      } else {
        if (comm->me == 0) printf("i = %d: j = %d: poltyp == DIRECT\n", i, j);
      }

    } // jj

    firstneigh_dipole[i] = neighptr;
    firstneigh_dipdip[i] = tdipdip;
    numneigh_dipole[i] = n;
    ipage_dipole->vgot(n);
    dpage_dipdip->vgot(ndip);
  }
}

/* ----------------------------------------------------------------------
   ufield0c = mutual induction via Ewald sum
   ufield0c computes the mutual electrostatic field due to
   induced dipole moments via Ewald summation
------------------------------------------------------------------------- */

void PairAmoebaGPU::ufield0c(double **field, double **fieldp)
{
  double term;

  // zero field,fieldp for owned and ghost atoms

  int nlocal = atom->nlocal;
  int nall = nlocal + atom->nghost;

  memset(&field[0][0], 0, 3*nall *sizeof(double));
  memset(&fieldp[0][0], 0, 3*nall *sizeof(double));

  // get the real space portion of the mutual field first

  double time0, time1, time2;

  MPI_Barrier(world);
  time0 = platform::walltime();

  if (polar_rspace_flag) umutual2b(field,fieldp);
  time1 = platform::walltime();

  // get the reciprocal space part of the mutual field
  // with a single MPI rank, the GPU library can add it and the self-energy portion
  //   to the real space portion that is still on the GPU

  term = (4.0/3.0) * aewald*aewald*aewald / MY_PIS;

  bool kspace_on_gpu = false;
  if (polar_kspace_flag && polar_rspace_flag && gpu_umutual2b_ready && (poltyp == MUTUAL) &&
      (comm->nprocs == 1) && (aewald >= 1.0e-6)) {
    double a[3][3];
    for (int j = 0; j < 3; j++) {
      a[0][j] = nfft1 * recip[0][j];
      a[1][j] = nfft2 * recip[1][j];
      a[2][j] = nfft3 * recip[2][j];
    }
    kspace_on_gpu = amoeba_gpu_compute_umutual1(nfft1, nfft2, nfft3, qfac, qfac_version, a, term);
  }

  if (polar_kspace_flag && !kspace_on_gpu) {
    host_splines();
    umutual1(field,fieldp);
  }
  time2 = platform::walltime();

  // add the self-energy portion of the mutual field

  if (!kspace_on_gpu) {
    for (int i = 0; i < nlocal; i++) {
      field[i][0] += term*uind[i][0];
      field[i][1] += term*uind[i][1];
      field[i][2] += term*uind[i][2];
    }

    for (int i = 0; i < nlocal; i++) {
      fieldp[i][0] += term*uinp[i][0];
      fieldp[i][1] += term*uinp[i][1];
      fieldp[i][2] += term*uinp[i][2];
    }
  }

  // accumulate the field and fieldp values from the real-space portion from umutual2b() on the GPU
  //   field and fieldp may already have some nonzero values from kspace (umutual1 and self)

  amoeba_gpu_update_fieldp(&fieldp_pinned);

  int inum = atom->nlocal;
  if (acc_float) {
    auto *field_ptr = (float *)fieldp_pinned;

    for (int i = 0; i < nlocal; i++) {
      int idx = 3*i;
      field[i][0] += field_ptr[idx];
      field[i][1] += field_ptr[idx+1];
      field[i][2] += field_ptr[idx+2];
    }

    field_ptr += 3*inum;
    for (int i = 0; i < nlocal; i++) {
      int idx = 3*i;
      fieldp[i][0] += field_ptr[idx];
      fieldp[i][1] += field_ptr[idx+1];
      fieldp[i][2] += field_ptr[idx+2];
    }
  } else {
    auto *field_ptr = (double *)fieldp_pinned;

    for (int i = 0; i < nlocal; i++) {
      int idx = 3*i;
      field[i][0] += field_ptr[idx];
      field[i][1] += field_ptr[idx+1];
      field[i][2] += field_ptr[idx+2];
    }

    field_ptr += 3*inum;
    for (int i = 0; i < nlocal; i++) {
      int idx = 3*i;
      fieldp[i][0] += field_ptr[idx];
      fieldp[i][1] += field_ptr[idx+1];
      fieldp[i][2] += field_ptr[idx+2];
    }
  }


  // accumulate timing information

  time_mutual_rspace += time1 - time0;
  time_mutual_kspace += time2 - time1;
}

/* ----------------------------------------------------------------------
   umutual1 = Ewald recip mutual induced field
   umutual1 computes the reciprocal space contribution of the
   induced atomic dipole moments to the field
------------------------------------------------------------------------- */

void PairAmoebaGPU::umutual1(double **field, double **fieldp)
{
  int m,n;
  int nxlo,nxhi,nylo,nyhi,nzlo,nzhi;
  double term;
  double a[3][3];  // indices not flipped vs Fortran

  // return if the Ewald coefficient is zero

  if (aewald < 1.0e-6) return;

  // convert Cartesian dipoles to fractional coordinates

  for (int j = 0; j < 3; j++) {
    a[0][j] = nfft1 * recip[0][j];
    a[1][j] = nfft2 * recip[1][j];
    a[2][j] = nfft3 * recip[2][j];
  }

  int nlocal = atom->nlocal;
  for (int i = 0; i < nlocal; i++) {
    fuind[i][0] = a[0][0]*uind[i][0] + a[0][1]*uind[i][1] + a[0][2]*uind[i][2];
    fuind[i][1] = a[1][0]*uind[i][0] + a[1][1]*uind[i][1] + a[1][2]*uind[i][2];
    fuind[i][2] = a[2][0]*uind[i][0] + a[2][1]*uind[i][1] + a[2][2]*uind[i][2];
  }

  for (int i = 0; i < nlocal; i++) {
    fuinp[i][0] = a[0][0]*uinp[i][0] + a[0][1]*uinp[i][1] + a[0][2]*uinp[i][2];
    fuinp[i][1] = a[1][0]*uinp[i][0] + a[1][1]*uinp[i][1] + a[1][2]*uinp[i][2];
    fuinp[i][2] = a[2][0]*uinp[i][0] + a[2][1]*uinp[i][1] + a[2][2]*uinp[i][2];
  }

  // gridpre = my portion of 4d grid in brick decomp w/ ghost values

  auto ****gridpre = (FFT_SCALAR ****) ic_kspace->zero();

  // map 2 values to grid

  double time0, time1;
  MPI_Barrier(world);
  time0 = platform::walltime();

  grid_uind(fuind,fuinp,gridpre);

  time1 = platform::walltime();
  time_grid_uind += (time1 - time0);

  // pre-convolution operations including forward FFT
  // gridfft = my portion of complex 3d grid in FFT decomposition

  FFT_SCALAR *gridfft = ic_kspace->pre_convolution();

  // ---------------------
  // convolution operation
  // ---------------------

  nxlo = ic_kspace->nxlo_fft;
  nxhi = ic_kspace->nxhi_fft;
  nylo = ic_kspace->nylo_fft;
  nyhi = ic_kspace->nyhi_fft;
  nzlo = ic_kspace->nzlo_fft;
  nzhi = ic_kspace->nzhi_fft;

  // use qfac values stored in udirect1()

  m = n = 0;
  for (int k = nzlo; k <= nzhi; k++) {
    for (int j = nylo; j <= nyhi; j++) {
      for (int i = nxlo; i <= nxhi; i++) {
        term = qfac[m++];
        gridfft[n] *= term;
        gridfft[n+1] *= term;
        n += 2;
      }
    }
  }

  // post-convolution operations including backward FFT
  // gridppost = my portion of 4d grid in brick decomp w/ ghost values

  auto ****gridpost = (FFT_SCALAR ****) ic_kspace->post_convolution();

  // get potential

  MPI_Barrier(world);
  time0 = platform::walltime();

  fphi_uind(gridpost,fdip_phi1,fdip_phi2,fdip_sum_phi);

  time1 = platform::walltime();
  time_fphi_uind += (time1 - time0);

  // store fractional reciprocal potentials for OPT method

  if (poltyp == OPT) {
    for (int i = 0; i < nlocal; i++) {
      for (int j = 0; j < 10; j++) {
        fopt[i][optlevel][j] = fdip_phi1[i][j];
        foptp[i][optlevel][j] = fdip_phi2[i][j];
      }
    }
  }

  for (int i = 0; i < nlocal; i++) {
    double dfx = a[0][0]*fdip_phi1[i][1] +
      a[0][1]*fdip_phi1[i][2] + a[0][2]*fdip_phi1[i][3];
    double dfy = a[1][0]*fdip_phi1[i][1] +
      a[1][1]*fdip_phi1[i][2] + a[1][2]*fdip_phi1[i][3];
    double dfz = a[2][0]*fdip_phi1[i][1] +
      a[2][1]*fdip_phi1[i][2] + a[2][2]*fdip_phi1[i][3];
    field[i][0] -= dfx;
    field[i][1] -= dfy;
    field[i][2] -= dfz;
  }

  for (int i = 0; i < nlocal; i++) {
    double dfx = a[0][0]*fdip_phi2[i][1] +
      a[0][1]*fdip_phi2[i][2] + a[0][2]*fdip_phi2[i][3];
    double dfy = a[1][0]*fdip_phi2[i][1] +
      a[1][1]*fdip_phi2[i][2] + a[1][2]*fdip_phi2[i][3];
    double dfz = a[2][0]*fdip_phi2[i][1] +
      a[2][1]*fdip_phi2[i][2] + a[2][2]*fdip_phi2[i][3];
    fieldp[i][0] -= dfx;
    fieldp[i][1] -= dfy;
    fieldp[i][2] -= dfz;
  }

}

/* ----------------------------------------------------------------------
   fphi_uind = induced potential from grid
   fphi_uind extracts the induced dipole potential from the particle mesh Ewald grid
------------------------------------------------------------------------- */

void PairAmoebaGPU::fphi_uind(FFT_SCALAR ****grid, double **fdip_phi1,
                              double **fdip_phi2, double **fdip_sum_phi)
{
  if (!gpu_fphi_uind_ready) {
    PairAmoeba::fphi_uind(grid, fdip_phi1, fdip_phi2, fdip_sum_phi);
    return;
  }

  void* fdip_phi1_pinned = nullptr;
  void* fdip_phi2_pinned = nullptr;
  void* fdip_sum_phi_pinned = nullptr;
  amoeba_gpu_fphi_uind(grid, &fdip_phi1_pinned, &fdip_phi2_pinned,
                       &fdip_sum_phi_pinned);

  int nlocal = atom->nlocal;
  if (acc_float) {
    auto *_fdip_phi1_ptr = (float *)fdip_phi1_pinned;
    for (int i = 0; i < nlocal; i++) {
      int n = i;
      for (int m = 0; m < 10; m++) {
        fdip_phi1[i][m] = _fdip_phi1_ptr[n];
        n += nlocal;
      }
    }

    auto *_fdip_phi2_ptr = (float *)fdip_phi2_pinned;
    for (int i = 0; i < nlocal; i++) {
      int n = i;
      for (int m = 0; m < 10; m++) {
        fdip_phi2[i][m] = _fdip_phi2_ptr[n];
        n += nlocal;
      }
    }

    auto *_fdip_sum_phi_ptr = (float *)fdip_sum_phi_pinned;
    for (int i = 0; i < nlocal; i++) {
      int n = i;
      for (int m = 0; m < 20; m++) {
        fdip_sum_phi[i][m] = _fdip_sum_phi_ptr[n];
        n += nlocal;
      }
    }

  } else {
    auto *_fdip_phi1_ptr = (double *)fdip_phi1_pinned;
    for (int i = 0; i < nlocal; i++) {
      int n = i;
      for (int m = 0; m < 10; m++) {
        fdip_phi1[i][m] = _fdip_phi1_ptr[n];
        n += nlocal;
      }
    }

    auto *_fdip_phi2_ptr = (double *)fdip_phi2_pinned;
    for (int i = 0; i < nlocal; i++) {
      int n = i;
      for (int m = 0; m < 10; m++) {
        fdip_phi2[i][m] = _fdip_phi2_ptr[n];
        n += nlocal;
      }
    }

    auto *_fdip_sum_phi_ptr = (double *)fdip_sum_phi_pinned;
    for (int i = 0; i < nlocal; i++) {
      int n = i;
      for (int m = 0; m < 20; m++) {
        fdip_sum_phi[i][m] = _fdip_sum_phi_ptr[n];
        n += nlocal;
      }
    }
  }

}

/* ----------------------------------------------------------------------
   umutual2b = Ewald real mutual field via list
   umutual2b computes the real space contribution of the induced
   atomic dipole moments to the field via a neighbor list
------------------------------------------------------------------------- */

void PairAmoebaGPU::umutual2b(double **field, double **fieldp)
{
  if (!gpu_umutual2b_ready) {
    PairAmoeba::umutual2b(field, fieldp);
    return;
  }

  double sublo[3],subhi[3];
  if (domain->triclinic == 0) {
    sublo[0] = domain->sublo[0];
    sublo[1] = domain->sublo[1];
    sublo[2] = domain->sublo[2];
    subhi[0] = domain->subhi[0];
    subhi[1] = domain->subhi[1];
    subhi[2] = domain->subhi[2];
  } else {
    domain->bbox(domain->sublo_lamda,domain->subhi_lamda,sublo,subhi);
  }

  // select the correct cutoff (off2) for the term

  if (use_ewald) choose(POLAR_LONG);
  else choose(POLAR);

  amoeba_gpu_compute_umutual2b(amtype, amgroup, rpole, uind, uinp,
                               aewald, off2, &fieldp_pinned);
}

/* ----------------------------------------------------------------------
   polar_real = real-space portion of induced dipole polarization
   adapted from Tinker epreal1d() routine
------------------------------------------------------------------------- */

void PairAmoebaGPU::polar_real()
{
  if (!gpu_polar_real_ready) {
    PairAmoeba::polar_real();
    return;
  }

  int eflag=1, vflag=1;

  double sublo[3],subhi[3];
  if (domain->triclinic == 0) {
    sublo[0] = domain->sublo[0];
    sublo[1] = domain->sublo[1];
    sublo[2] = domain->sublo[2];
    subhi[0] = domain->subhi[0];
    subhi[1] = domain->subhi[1];
    subhi[2] = domain->subhi[2];
  } else {
    domain->bbox(domain->sublo_lamda,domain->subhi_lamda,sublo,subhi);
  }

  // select the correct cutoff and aewald for the term

  if (use_ewald) choose(POLAR_LONG);
  else choose(POLAR);

  // set the energy unit conversion factor for polar real-space calculation

  double felec = 0.5 * electric / am_dielectric;

  amoeba_gpu_compute_polar_real(amtype, amgroup, rpole, uind, uinp,
                                eflag, vflag, eflag_atom, vflag_atom,
                                aewald, felec, off2, &tq_pinned);

  if (!torque_gpu) torque_to_force(tq_pinned, virpolar);
}

/* ----------------------------------------------------------------------
   position of the owned atoms in the grid of the current solver, see bspline_fill()
------------------------------------------------------------------------- */

void PairAmoebaGPU::pme_atoms()
{
  const double eps = 1.0e-8;
  const int nlocal = atom->nlocal;
  double **x = atom->x;
  const int nfft[3] = {nfft1, nfft2, nfft3};
  double lamda[3];

  if ((int) pme_frac.size() < 4*nlocal) {
    pme_frac.resize(4*nlocal);
    pme_igrid.resize(4*nlocal);
  }

  for (int i = 0; i < nlocal; i++) {
    domain->x2lamda(x[i],lamda);
    for (int m = 0; m < 3; m++) {
      const double fr = nfft[m] * lamda[m];
      const int ifr = static_cast<int> (fr-eps);
      pme_frac[4*i+m] = fr - ifr;
      pme_igrid[4*i+m] = ifr;
    }
    pme_frac[4*i+3] = 0.0;
    pme_igrid[4*i+3] = 0;
  }
}

/* ----------------------------------------------------------------------
   pre-factors for the virial of the electrostatic grids, they belong to qfac
------------------------------------------------------------------------- */

void PairAmoebaGPU::pme_virial_factors()
{
  if (pme_vfac_version == qfac_version) return;
  pme_vfac.resize((size_t) nfft1*nfft2*nfft3);

  const double pterm = (MY_PI/aewald) * (MY_PI/aewald);
  int m = 0;
  for (int k = 0; k < nfft3; k++) {
    const double r3 = (k >= (nfft3+1)/2) ? k-nfft3 : k;
    for (int j = 0; j < nfft2; j++) {
      const double r2 = (j >= (nfft2+1)/2) ? j-nfft2 : j;
      for (int i = 0; i < nfft1; i++) {
        const double r1 = (i >= (nfft1+1)/2) ? i-nfft1 : i;
        const double h1 = recip[0][0]*r1 + recip[0][1]*r2 + recip[0][2]*r3;
        const double h2 = recip[1][0]*r1 + recip[1][1]*r2 + recip[1][2]*r3;
        const double h3 = recip[2][0]*r1 + recip[2][1]*r2 + recip[2][2]*r3;
        const double hsq = h1*h1 + h2*h2 + h3*h3;
        pme_vfac[m] = (qfac[m] == 0.0) ? 0.0 : qfac[m] * (2.0/hsq) * (1.0 + pterm*hsq);
        m++;
      }
    }
  }
  pme_vfac_version = qfac_version;
}

/* ----------------------------------------------------------------------
   convolution and virial pre-factors for the multipoles with their own Ewald coefficient
   same as in compute_qfac() and pme_virial_factors(), they only change with the box
------------------------------------------------------------------------- */

void PairAmoebaGPU::mpole_factors()
{
  const size_t numel = (size_t) nfft1*nfft2*nfft3;
  if ((mpole_qfac.size() == numel) && (memcmp(mpole_recip,recip,sizeof(recip)) == 0)) return;
  mpole_qfac.resize(numel);
  mpole_vfac.resize(numel);

  const double pterm = (MY_PI/aeewald) * (MY_PI/aeewald);
  const double volterm = MY_PI * domain->prd[0] * domain->prd[1] * domain->prd[2];
  int m = 0;
  for (int k = 0; k < nfft3; k++) {
    const double r3 = (k >= (nfft3+1)/2) ? k-nfft3 : k;
    for (int j = 0; j < nfft2; j++) {
      const double r2 = (j >= (nfft2+1)/2) ? j-nfft2 : j;
      for (int i = 0; i < nfft1; i++) {
        const double r1 = (i >= (nfft1+1)/2) ? i-nfft1 : i;
        const double h1 = recip[0][0]*r1 + recip[0][1]*r2 + recip[0][2]*r3;
        const double h2 = recip[1][0]*r1 + recip[1][1]*r2 + recip[1][2]*r3;
        const double h3 = recip[2][0]*r1 + recip[2][1]*r2 + recip[2][2]*r3;
        const double hsq = h1*h1 + h2*h2 + h3*h3;
        const double term = pterm * hsq;
        mpole_qfac[m] = mpole_vfac[m] = 0.0;
        if ((term < 50.0) && (hsq != 0.0)) {
          mpole_qfac[m] = exp(-term) / (volterm*hsq*bsmod1[i]*bsmod2[j]*bsmod3[k]);
          mpole_vfac[m] = mpole_qfac[m] * (2.0/hsq) * (1.0 + term);
        }
        m++;
      }
    }
  }
  memcpy(mpole_recip,recip,sizeof(recip));
  mpole_qfac_version++;
}

/* ----------------------------------------------------------------------
   convert the sums over the grid to the virial, see multipole_grid()
------------------------------------------------------------------------- */

void PairAmoebaGPU::pme_virial(const double *ev, double *vir) const
{
  const double scale = 0.5 * electric / am_dielectric;
  for (int m = 0; m < 6; m++) vir[m] = scale * ev[m+1];
  for (int m = 0; m < 3; m++) vir[m] -= scale * ev[0];
}

/* ----------------------------------------------------------------------
   compute the B-splines on the host, if it was only done on the GPU
   needed when the GPU library cannot continue with the reciprocal space solvers
------------------------------------------------------------------------- */

void PairAmoebaGPU::host_splines()
{
  if (!pme_ready) return;
  pme_ready = false;
  bspline_fill();
  amoeba_gpu_precompute_kspace(atom->nlocal, bsorder, thetai1, thetai2,
                              thetai3, igrid,
                              ic_kspace->nzlo_out, ic_kspace->nzhi_out,
                              ic_kspace->nylo_out, ic_kspace->nyhi_out,
                              ic_kspace->nxlo_out, ic_kspace->nxhi_out);
}

/* ----------------------------------------------------------------------
   multipole_kspace = KSpace portion of multipole interactions
   if the torques are collected on the GPU, everything is done there
   the virial and the energy are added in polar_kspace(). The virial of the
   multipoles on the grid is skipped, since polar_kspace() would subtract it again,
   unless the Ewald coefficients are different
------------------------------------------------------------------------- */

void PairAmoebaGPU::multipole_kspace()
{
  if (torque_gpu) {
    pme_ready = false;
    nfft1 = m_kspace->nx;
    nfft2 = m_kspace->ny;
    nfft3 = m_kspace->nz;
    bsorder = m_kspace->order;

    moduli();
    pme_atoms();

    // qfac is for the polar term, the multipoles may have a different Ewald coefficient

    const bool two = (aeewald != apewald);
    if (two) mpole_factors();
    choose(POLAR_LONG);
    compute_qfac();
    if (two && vflag_global) pme_virial_factors();
    choose(MPOLE_LONG);

    // conversion matrices for the GPU library

    cart_to_frac();
    frac_to_cart();
    const int ngrid[3] = {nfft1, nfft2, nfft3};
    double mat[218];
    for (int i = 0; i < 10; i++) {
      for (int j = 0; j < 10; j++) {
        mat[10*i+j] = ctf[i][j];
        mat[100+10*i+j] = ftc[i][j];
      }
    }
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        mat[200+3*i+j] = ngrid[i] * recip[i][j];
        mat[209+3*i+j] = ngrid[j] * recip[i][j];
      }
    }

    double evgrid[14];
    pme_ready = amoeba_gpu_mpole_kspace(ngrid, bsorder, qfac, pme_vfac.data(), qfac_version, recip,
                                        pme_frac.data(), pme_igrid.data(), mat,
                                        electric / am_dielectric,
                                        two ? mpole_qfac.data() : nullptr, mpole_vfac.data(),
                                        mpole_qfac_version,
                                        (two && vflag_global) ? evgrid : nullptr);
    if (pme_ready) {
      if (two && vflag_global) {
        double vgrid[6];
        pme_virial(&evgrid[0],vgrid);
        for (int m = 0; m < 6; m++) virmpole[m] -= vgrid[m];
        pme_virial(&evgrid[7],vgrid);
        for (int m = 0; m < 6; m++) virpolar[m] += vgrid[m];
      }
      return;
    }
    torque_stop();
  }

  PairAmoeba::multipole_kspace();
}

/* ----------------------------------------------------------------------
   polar_kspace = KSpace portion of induced dipole polarization
   if the torques are collected on the GPU, this also adds the self term,
   the forces from all torques, and what is left from multipole_kspace()
------------------------------------------------------------------------- */

void PairAmoebaGPU::polar_kspace()
{
  if (!torque_gpu) {
    PairAmoeba::polar_kspace();
    return;
  }

  nfft1 = p_kspace->nx;
  nfft2 = p_kspace->ny;
  nfft3 = p_kspace->nz;
  bsorder = p_kspace->order;
  if (vflag_global) pme_virial_factors();

  const int ngrid[3] = {nfft1, nfft2, nfft3};
  const double felec = electric / am_dielectric;
  const double self = (4.0/3.0) * felec * cube(aewald) / MY_PIS;
  double evgrid[7],ev[7];

  if (!amoeba_gpu_polar_kspace(ngrid, bsorder, qfac, pme_vfac.data(), qfac_version, recip,
                              felec, self, vflag_global ? evgrid : nullptr, ev))
    error->one(FLERR,"Cannot compute FFTs on the GPU");

  empole += ev[0];
  if (vflag_global) {
    double vgrid[6];
    pme_virial(evgrid,vgrid);
    for (int m = 0; m < 6; m++) virpolar[m] -= ev[m+1] + vgrid[m];
  }
}

/* ----------------------------------------------------------------------
   polar_self = Ewald self-energy torque and virial terms, see polar_kspace()
------------------------------------------------------------------------- */

void PairAmoebaGPU::polar_self()
{
  if (!torque_gpu) PairAmoeba::polar_self();
}

/* ----------------------------------------------------------------------
   grid part of multipole_kspace()
   the GPU library can do it for a single MPI rank, if all electrostatic
   grids have the same Ewald coefficient and spline order (the default)
------------------------------------------------------------------------- */

void PairAmoebaGPU::multipole_grid(double *vir)
{
  pme_ready = false;

  if ((comm->nprocs == 1) && (poltyp == MUTUAL) && polar_rspace_flag && polar_kspace_flag &&
      gpu_umutual2b_ready && gpu_polar_real_ready && (aeewald == apewald) &&
      (m_kspace->order == p_kspace->order)) {

    moduli();
    compute_qfac();
    if (vflag_global) pme_virial_factors();
    pme_atoms();

    const int ngrid[3] = {nfft1, nfft2, nfft3};
    double ev[7];
    pme_ready = amoeba_gpu_pme_mpole(ngrid, bsorder, qfac, pme_vfac.data(), qfac_version, recip,
                                    pme_frac.data(), pme_igrid.data(), fmp,
                                    vflag_global ? ev : nullptr, fphi, nullptr);
    if (pme_ready) {
      for (int m = 0; m < 6; m++) vir[m] = 0.0;
      if (vflag_global) pme_virial(ev,vir);
      return;
    }
  }

  PairAmoeba::multipole_grid(vir);
}

/* ----------------------------------------------------------------------
   grid part of polar_kspace()
   polar_real() was called before, so that uind and uinp are on the GPU
------------------------------------------------------------------------- */

void PairAmoebaGPU::polar_grid()
{
  if (pme_ready) {
    const int ngrid[3] = {nfft1, nfft2, nfft3};
    double a[3][3];
    for (int j = 0; j < 3; j++) {
      a[0][j] = nfft1 * recip[0][j];
      a[1][j] = nfft2 * recip[1][j];
      a[2][j] = nfft3 * recip[2][j];
    }
    if (amoeba_gpu_pme_uind(ngrid, bsorder, qfac, qfac_version, recip, a, fphid, fphip, fphidp))
      return;
    host_splines();
  }

  PairAmoeba::polar_grid();
}

/* ----------------------------------------------------------------------
   virial of the multipoles on the grid, for polar_kspace()
   between the multipoles with uinp, which are in cmp and fmp, and those with uind
   cphidp is not used any more in this step
------------------------------------------------------------------------- */

void PairAmoebaGPU::polar_grid_virial(double *vir)
{
  if (pme_ready) {
    const int nlocal = atom->nlocal;
    double **fmp2 = cphidp;
    for (int i = 0; i < nlocal; i++)
      for (int j = 0; j < 3; j++) cmp[i][j+1] += uind[i][j] - uinp[i][j];
    cmp_to_fmp(cmp,fmp2);

    pme_virial_factors();
    const int ngrid[3] = {nfft1, nfft2, nfft3};
    double ev[7];
    if (amoeba_gpu_pme_mpole(ngrid, bsorder, qfac, pme_vfac.data(), qfac_version, recip,
                             nullptr, nullptr, fmp, ev, nullptr, fmp2)) {
      pme_virial(ev,vir);
      return;
    }

    for (int i = 0; i < nlocal; i++)
      for (int j = 0; j < 3; j++) cmp[i][j+1] -= uind[i][j] - uinp[i][j];
    host_splines();
  }

  PairAmoeba::polar_grid_virial(vir);
}

/* ----------------------------------------------------------------------
   collect the torques of all terms on the GPU, if possible
   the forces depend linearly on the torques, so it is sufficient to convert
   the sum of all torques at the end of polar_kspace()
   needs a single MPI rank and the same grid for multipoles and induced dipoles
------------------------------------------------------------------------- */

bool PairAmoebaGPU::torque_possible()
{
  if ((comm->nprocs == 1) && use_ewald && (poltyp == MUTUAL) &&
      mpole_rspace_flag && mpole_kspace_flag && polar_rspace_flag && polar_kspace_flag &&
      gpu_multipole_real_ready && gpu_udirect2b_ready && gpu_umutual2b_ready &&
      gpu_polar_real_ready && (aeewald >= 1.0e-6) && (apewald >= 1.0e-6) &&
      (m_kspace->order == p_kspace->order) && (m_kspace->nx == p_kspace->nx) &&
      (m_kspace->ny == p_kspace->ny) && (m_kspace->nz == p_kspace->nz))
    return find_owners();
  return false;
}

/* ----------------------------------------------------------------------
   called before the first term with torques
------------------------------------------------------------------------- */

void PairAmoebaGPU::torque_start()
{
  torque_gpu = amoeba_gpu_collect_torques(rpole_gpu);
  if (torque_gpu)
    amoeba_gpu_rotate_multipoles(torque_frame_version, torque_frame.data(), local_mpole.data(),
                                 solver_owner.data());
  else host_multipoles_to_gpu();
}

/* ----------------------------------------------------------------------
   the GPU library cannot continue: convert the torques collected so far on the host
------------------------------------------------------------------------- */

void PairAmoebaGPU::torque_stop()
{
  amoeba_gpu_collected_torques(&tq_pinned);
  torque_to_force(tq_pinned, virmpole);
  torque_gpu = false;
  host_multipoles_to_gpu();
}

/* ----------------------------------------------------------------------
   rotate the multipoles in multipole_real() on the GPU, if the torques are collected there
   rpole is then only needed for the output of settings in the first step
------------------------------------------------------------------------- */

void PairAmoebaGPU::rotate_multipoles()
{
  rpole_host = false;
  rpole_gpu = torque_possible();
  if (!rpole_gpu || first_flag_compute) {
    host_multipoles();
    return;
  }

  // the host also sends the reduced positions to the ghost atoms together with rpole

  double **x = atom->x;
  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;
  for (int i = nlocal; i < nall; i++) {
    const int j = solver_owner[i];
    for (int m = 0; m < 3; m++) xred[i][m] = xred[j][m] + (x[i][m] - x[j][m]);
  }
}

/* ----------------------------------------------------------------------
   set rpole for owned and ghost atoms, if not done yet in this step
------------------------------------------------------------------------- */

void PairAmoebaGPU::host_multipoles()
{
  if (!rpole_host) PairAmoeba::rotate_multipoles();
  rpole_host = true;
}

/* ----------------------------------------------------------------------
   the GPU library cannot rotate the multipoles or cannot continue with them
------------------------------------------------------------------------- */

void PairAmoebaGPU::host_multipoles_to_gpu()
{
  if (!rpole_gpu) return;
  host_multipoles();
  amoeba_gpu_update_extra(amtype, amgroup, rpole);
  rpole_gpu = false;
}

/* ----------------------------------------------------------------------
   induce_gpu() has left the dipoles of ghost atoms on the GPU
------------------------------------------------------------------------- */

void PairAmoebaGPU::comm_induced()
{
  if (!rpole_gpu) PairAmoeba::comm_induced();
}

/* ----------------------------------------------------------------------
   Ewald self-energy of the multipoles
   does not depend on their orientation, so use the multipoles in the local frame
------------------------------------------------------------------------- */

void PairAmoebaGPU::multipole_self()
{
  if (!rpole_gpu) {
    PairAmoeba::multipole_self();
    return;
  }

  if ((mpole_self_version != torque_frame_version) || (mpole_self_aewald != aewald)) {
    const double term = 2.0 * aewald * aewald;
    const double fterm = -electric / am_dielectric * aewald / MY_PIS;
    const int nlocal = atom->nlocal;
    mpole_self_energy = 0.0;
    for (int i = 0; i < nlocal; i++) {
      const double *p = &local_mpole[16*i];
      const double dii = p[1]*p[1] + p[2]*p[2] + p[3]*p[3];
      double qii = 0.0;
      for (int j = 4; j < 13; j++) qii += p[j]*p[j];
      mpole_self_energy += fterm * (p[0]*p[0] + term*(dii/3.0 + 2.0*term*qii/5.0));
    }
    mpole_self_version = torque_frame_version;
    mpole_self_aewald = aewald;
  }
  empole += mpole_self_energy;
}

/* ----------------------------------------------------------------------
   compute atom forces from the torques in an array of the GPU library
------------------------------------------------------------------------- */

void PairAmoebaGPU::torque_to_force(void *tq_ptr, double *virial_comp)
{
  if (acc_float) compute_force_from_torque<float>((float *) tq_ptr, atom->f, virial_comp);
  else compute_force_from_torque<double>((double *) tq_ptr, atom->f, virial_comp);
}

/* ----------------------------------------------------------------------
   compute atom forces from torques
------------------------------------------------------------------------- */

template <class numtyp>
void PairAmoebaGPU::compute_force_from_torque(const numtyp* tq_ptr,
                                              double** force_comp,
                                              double* virial_comp)
{
  int i,ix,iy,iz;
  double xix,yix,zix;
  double xiy,yiy,ziy;
  double xiz,yiz,ziz;
  double vxx,vyy,vzz;
  double vxy,vxz,vyz;
  double fix[3],fiy[3],fiz[3],_tq[4];

  double** x = atom->x;
  int nlocal = atom->nlocal;

  for (i = 0; i < nlocal; i++) {
    _tq[0] = tq_ptr[3*i];
    _tq[1] = tq_ptr[3*i+1];
    _tq[2] = tq_ptr[3*i+2];
    torque2force(i,_tq,fix,fiy,fiz,force_comp);

    iz = zaxis2local[i];
    ix = xaxis2local[i];
    iy = yaxis2local[i];

    xiz = x[iz][0] - x[i][0];
    yiz = x[iz][1] - x[i][1];
    ziz = x[iz][2] - x[i][2];
    xix = x[ix][0] - x[i][0];
    yix = x[ix][1] - x[i][1];
    zix = x[ix][2] - x[i][2];
    xiy = x[iy][0] - x[i][0];
    yiy = x[iy][1] - x[i][1];
    ziy = x[iy][2] - x[i][2];

    vxx = xix*fix[0] + xiy*fiy[0] + xiz*fiz[0];
    vyy = yix*fix[1] + yiy*fiy[1] + yiz*fiz[1];
    vzz = zix*fix[2] + ziy*fiy[2] + ziz*fiz[2];
    vxy = 0.5 * (yix*fix[0] + yiy*fiy[0] + yiz*fiz[0] +
                 xix*fix[1] + xiy*fiy[1] + xiz*fiz[1]);
    vxz = 0.5 * (zix*fix[0] + ziy*fiy[0] + ziz*fiz[0] +
                 xix*fix[2] + xiy*fiy[2] + xiz*fiz[2]);
    vyz = 0.5 * (zix*fix[1] + ziy*fiy[1] + ziz*fiz[1] +
                 yix*fix[2] + yiy*fiy[2] + yiz*fiz[2]);

    virial_comp[0] -= vxx;
    virial_comp[1] -= vyy;
    virial_comp[2] -= vzz;
    virial_comp[3] -= vxy;
    virial_comp[4] -= vxz;
    virial_comp[5] -= vyz;
  }
}

/* ---------------------------------------------------------------------- */

double PairAmoebaGPU::memory_usage()
{
  double bytes = Pair::memory_usage();
  return bytes + amoeba_gpu_bytes();
}
