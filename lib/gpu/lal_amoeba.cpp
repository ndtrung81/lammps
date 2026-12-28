/***************************************************************************
                                 amoeba.cpp
                             -------------------
                          Trung Dac Nguyen (Northwestern)

  Class for acceleration of the amoeba pair style.

 __________________________________________________________________________
    This file is part of the LAMMPS Accelerator Library (LAMMPS_AL)
 __________________________________________________________________________

    begin                :
    email                : trung.nguyen@northwestern.edu
 ***************************************************************************/

#if defined(USE_OPENCL)
#include "amoeba_cl.h"
#elif defined(USE_CUDART)
const char *amoeba=0;
#else
#include "amoeba_cubin.h"
#endif

#include "lal_amoeba.h"
#include <cassert>
namespace LAMMPS_AL {
#define AmoebaT Amoeba<numtyp, acctyp>

extern Device<PRECISION,ACC_PRECISION> device;

template <class numtyp, class acctyp>
AmoebaT::Amoeba() : BaseAmoeba<numtyp,acctyp>(),
  _allocated(false) {
}

template <class numtyp, class acctyp>
AmoebaT::~Amoeba() {
  clear();
  k_hal.clear();
}

template <class numtyp, class acctyp>
int AmoebaT::bytes_per_atom(const int max_nbors) const {
  return this->bytes_per_atom_atomic(max_nbors);
}

template <class numtyp, class acctyp>
int AmoebaT::init(const int ntypes, const int max_amtype, const int max_amclass,
                  const double *host_pdamp, const double *host_thole,
                  const double *host_dirdamp, const int *host_amtype2class,
                  const double *host_special_hal,
                  const double * /*host_special_repel*/,
                  const double * /*host_special_disp*/,
                  const double *host_special_mpole,
                  const double * /*host_special_polar_wscale*/,
                  const double *host_special_polar_piscale,
                  const double *host_special_polar_pscale,
                  const double *host_csix, const double *host_adisp,
                  const int n_amclass, double **host_radmin, double **host_epsilon,
                  double **host_radmin4, double **host_epsilon4,
                  const int nlocal, const int nall, const int max_nbors,
                  const int maxspecial, const int maxspecial15,
                  const double cell_size, FILE *_screen,
                  const double polar_dscale, const double polar_uscale) {
  int success;
  success=this->init_atomic(nlocal,nall,max_nbors,maxspecial,maxspecial15,
                            cell_size,
                            _screen,amoeba,
                            "k_amoeba_multipole", "k_amoeba_udirect2b",
                            "k_amoeba_umutual2b", "k_amoeba_polar",
                            "k_amoeba_fphi_uind", "k_amoeba_fphi_mpole",
                            "k_amoeba_short_nbor", "k_amoeba_special15");
  if (success!=0)
    return success;

  // specific to AMOEBA
  k_hal.set_function(*(this->pair_program),"k_amoeba_hal");
  #ifdef LAL_AMOEBA_SOLVER
  this->k_precond.set_function(*(this->pair_program),"k_amoeba_precond");
  this->k_pair_factors.set_function(*(this->pair_program),"k_amoeba_pair_factors");
  this->k_dipole_field.set_function(*(this->pair_program),"k_amoeba_dipole_field");
  #endif

  // If atom type constants fit in shared memory use fast kernel
  int lj_types=ntypes;
  shared_types=false;
  int max_shared_types=this->device->max_shared_types();
  if (lj_types<=max_shared_types && this->_block_size>=max_shared_types) {
    lj_types=max_shared_types;
    shared_types=true;
  }
  _lj_types=lj_types;

  // Allocate a host write buffer for data initialization

  UCL_H_Vec<numtyp4> host_write(max_amtype, *(this->ucl_device), UCL_WRITE_ONLY);
  for (int i = 0; i < max_amtype; i++) {
    host_write[i].x = host_pdamp[i];
    host_write[i].y = host_thole[i];
    host_write[i].z = host_dirdamp[i];
    host_write[i].w = host_amtype2class[i];
  }

  coeff_amtype.alloc(max_amtype,*(this->ucl_device), UCL_READ_ONLY);
  ucl_copy(coeff_amtype,host_write,false);

  UCL_H_Vec<numtyp4> host_write2(max_amclass, *(this->ucl_device), UCL_WRITE_ONLY);
  for (int i = 0; i < max_amclass; i++) {
    host_write2[i].x = host_csix[i];
    host_write2[i].y = host_adisp[i];
    host_write2[i].z = (numtyp)0;
    host_write2[i].w = (numtyp)0;
  }

  coeff_amclass.alloc(max_amclass,*(this->ucl_device), UCL_READ_ONLY);
  ucl_copy(coeff_amclass,host_write2,false);

  UCL_H_Vec<numtyp4> dview(5, *(this->ucl_device), UCL_WRITE_ONLY);
  sp_amoeba.alloc(5,*(this->ucl_device),UCL_READ_ONLY);
  for (int i=0; i<5; i++) {
    dview[i].x=host_special_hal[i];
    dview[i].y=host_special_polar_piscale[i];
    dview[i].z=host_special_polar_pscale[i];
    dview[i].w=host_special_mpole[i];
  }
  ucl_copy(sp_amoeba,dview,5,false);

  // buffered 14-7 coefficients for each pair of classes, classes start at 1

  _nclass = n_amclass+1;
  UCL_H_Vec<numtyp4> host_write3(_nclass*_nclass, *(this->ucl_device), UCL_WRITE_ONLY);
  for (int i = 0; i < _nclass; i++)
    for (int j = 0; j < _nclass; j++) {
      numtyp4 v;
      v.x = v.y = v.z = v.w = (numtyp)0;
      if (i > 0 && j > 0) {
        v.x = host_radmin[i][j];
        v.y = host_epsilon[i][j];
        v.z = host_radmin4[i][j];
        v.w = host_epsilon4[i][j];
      }
      host_write3[i*_nclass+j] = v;
    }

  coeff_hal.alloc(_nclass*_nclass,*(this->ucl_device), UCL_READ_ONLY);
  ucl_copy(coeff_hal,host_write3,false);

  _polar_dscale = polar_dscale;
  _polar_uscale = polar_uscale;

  _allocated=true;
  this->_max_bytes=coeff_amtype.row_bytes() + coeff_amclass.row_bytes()
    + coeff_hal.row_bytes() + sp_amoeba.row_bytes() + this->_tep.row_bytes()
    + this->_fieldp.row_bytes() + this->_thetai1.row_bytes()
    + this->_thetai2.row_bytes()  + this->_thetai3.row_bytes()
    + this->_igrid.row_bytes() + this->_cgrid_brick.row_bytes();
  return 0;
}

template <class numtyp, class acctyp>
void AmoebaT::clear() {
  if (!_allocated)
    return;
  _allocated=false;

  coeff_amtype.clear();
  coeff_amclass.clear();
  coeff_hal.clear();
  _xred.clear();
  _fred.clear();
  _ev_hal.clear();
  sp_amoeba.clear();

  this->clear_atomic();
}

template <class numtyp, class acctyp>
double AmoebaT::host_memory_usage() const {
  return this->host_memory_usage_atomic()+sizeof(Amoeba<numtyp,acctyp>);
}

// ---------------------------------------------------------------------------
// Calculate the buffered 14-7 term, precompute() must have been called before
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void AmoebaT::compute_hal(const int nall, double **host_xred, const int *host_amtype,
                          const int *host_amtype2class, const bool eflag_in,
                          const bool vflag_in, const double dhal, const double ghal,
                          const double off2, const double cut2, double *ev,
                          void **fred_ptr) {
  for (int m = 0; m < 7; m++) ev[m] = 0.0;
  *fred_ptr = nullptr;

  const int ainum=this->ans->inum();
  if (ainum == 0) return;

  if (nall > (int)_xred.cols()) {
    const int n=static_cast<int>(static_cast<double>(nall)*1.10);
    if (_xred.cols()==0) _xred.alloc(n,*(this->ucl_device),UCL_WRITE_ONLY,UCL_READ_ONLY);
    else _xred.resize(n);
  }
  if (3*ainum > (int)_fred.cols()) {
    const int n=static_cast<int>(static_cast<double>(ainum)*1.10)+1;
    if (_fred.cols()==0) {
      _fred.alloc(3*n,*(this->ucl_device),UCL_READ_ONLY,UCL_READ_WRITE);
      _ev_hal.alloc(7*n,*(this->ucl_device),UCL_READ_ONLY,UCL_READ_WRITE);
    } else {
      _fred.resize(3*n);
      _ev_hal.resize(7*n);
    }
  }

  for (int i = 0; i < nall; i++) {
    numtyp4 v;
    v.x = host_xred[i][0];
    v.y = host_xred[i][1];
    v.z = host_xred[i][2];
    v.w = host_amtype2class[host_amtype[i]];
    _xred[i] = v;
  }
  _xred.update_device(nall,false);

  // energy and virial are returned per atom (flag = 2) and summed here,
  //   since they are not part of the answers of the other terms

  const int eflag = eflag_in ? 2 : 0;
  const int vflag = vflag_in ? 2 : 0;
  const int nbor_pitch=this->nbor->nbor_pitch();
  const double cut = sqrt(cut2);
  const double width = sqrt(off2) - cut;
  const numtyp _dhal=dhal, _ghal=ghal, _cut=cut;
  const numtyp _rtaper = (width > 0.0) ? 1.0/width : 0.0;
  this->_off2_hal = off2;

  const int BX=this->block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/
                                     (BX/this->_threads_per_atom)));

  this->time_pair.start();
  k_hal.set_size(GX,BX);
  k_hal.run(&_xred, &coeff_hal, &sp_amoeba, &this->nbor->dev_nbor,
            &this->_nbor_data->begin(), &_fred, &_ev_hal, &eflag, &vflag,
            &ainum, &nbor_pitch, &this->_threads_per_atom, &_nclass,
            &_dhal, &_ghal, &this->_off2_hal, &_cut, &_rtaper);
  this->time_pair.stop();

  _fred.update_host(3*ainum,false);
  *fred_ptr=_fred.host.begin();

  const int nev = (eflag ? 1 : 0) + (vflag ? 6 : 0);
  if (nev) {
    _ev_hal.update_host(nev*ainum,false);
    const int first = eflag ? 0 : 1;
    for (int m = 0; m < nev; m++) {
      double sum = 0.0;
      for (int i = 0; i < ainum; i++) sum += _ev_hal[m*ainum+i];
      ev[first+m] = sum;
    }
  }
}

// ---------------------------------------------------------------------------
// Calculate the multipole real-space term, returning tep
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
int AmoebaT::multipole_real(const int eflag, const int vflag) {
  int ainum=this->ans->inum();
  if (ainum == 0)
    return 0;

  int _nall=this->atom->nall();
  int nbor_pitch=this->nbor->nbor_pitch();

  // Compute the block size and grid size to keep all cores busy
  const int BX=this->block_size();
  int GX=static_cast<int>(ceil(static_cast<double>(this->ans->inum())/
                               (BX/this->_threads_per_atom)));
  this->time_pair.start();

  // Build the short neighbor list for the cutoff off2_mpole,
  //   at this point mpole is the first kernel in a time step for AMOEBA

  this->k_short_nbor.set_size(GX,BX);
  this->k_short_nbor.run(&this->atom->x, &this->nbor->dev_nbor,
                         &this->_nbor_data->begin(),
                         &this->dev_short_nbor, &this->_off2_mpole, &ainum,
                         &nbor_pitch, &this->_threads_per_atom);

  this->k_multipole.set_size(GX,BX);
  this->k_multipole.run(&this->atom->x, &this->atom->extra,
                        &coeff_amtype, &sp_amoeba,
                        &this->nbor->dev_nbor, &this->_nbor_data->begin(),
                        &this->dev_short_nbor,
                        &this->ans->force, &this->ans->engv, &this->_tep,
                        &eflag, &vflag, &ainum, &_nall, &nbor_pitch,
                        &this->_threads_per_atom,  &this->_aewald, &this->_felec,
                        &this->_off2_mpole, &_polar_dscale, &_polar_uscale);
  this->time_pair.stop();

  return GX;
}

// ---------------------------------------------------------------------------
// Launch the real-space permanent field kernel
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
int AmoebaT::udirect2b(const int /*eflag*/, const int /*vflag*/) {
  int ainum=this->ans->inum();
  if (ainum == 0)
    return 0;

  int _nall=this->atom->nall();
  int nbor_pitch=this->nbor->nbor_pitch();

  // Compute the block size and grid size to keep all cores busy
  const int BX=this->block_size();
  int GX=static_cast<int>(ceil(static_cast<double>(this->ans->inum())/
                               (BX/this->_threads_per_atom)));
  this->time_pair.start();

  // Build the short neighbor list for the cutoff _off2_polar, if not done yet
  //   this is the first kernel in a time step where _off2_polar is used

  if (!this->short_nbor_polar_avail) {
    this->k_short_nbor.set_size(GX,BX);
    this->k_short_nbor.run(&this->atom->x, &this->nbor->dev_nbor,
                           &this->_nbor_data->begin(),
                           &this->dev_short_nbor, &this->_off2_polar, &ainum,
                           &nbor_pitch, &this->_threads_per_atom);
    this->short_nbor_polar_avail = true;
  }

  this->k_udirect2b.set_size(GX,BX);
  this->k_udirect2b.run(&this->atom->x, &this->atom->extra, &coeff_amtype, &sp_amoeba,
                        &this->nbor->dev_nbor, &this->_nbor_data->begin(),
                        &this->dev_short_nbor,
                        &this->_fieldp, &ainum, &_nall, &nbor_pitch,
                        &this->_threads_per_atom, &this->_aewald, &this->_off2_polar,
                        &_polar_dscale, &_polar_uscale);

  this->time_pair.stop();
  return GX;
}

// ---------------------------------------------------------------------------
// Launch the real-space induced field kernel, returning field and fieldp
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
int AmoebaT::umutual2b(const int /*eflag*/, const int /*vflag*/) {
  int ainum=this->ans->inum();
  if (ainum == 0)
    return 0;

  int _nall=this->atom->nall();
  int nbor_pitch=this->nbor->nbor_pitch();

  // Compute the block size and grid size to keep all cores busy
  const int BX=this->block_size();
  int GX=static_cast<int>(ceil(static_cast<double>(this->ans->inum())/
                               (BX/this->_threads_per_atom)));
  this->time_pair.start();

  // Build the short neighbor list if not done yet
  if (!this->short_nbor_polar_avail) {
    this->k_short_nbor.set_size(GX,BX);
    this->k_short_nbor.run(&this->atom->x, &this->nbor->dev_nbor,
                           &this->_nbor_data->begin(), &this->dev_short_nbor,
                           &this->_off2_polar, &ainum, &nbor_pitch,
                           &this->_threads_per_atom);
    this->short_nbor_polar_avail = true;
  }

  this->k_umutual2b.set_size(GX,BX);
  this->k_umutual2b.run(&this->atom->x, &this->atom->extra, &coeff_amtype, &sp_amoeba,
                        &this->nbor->dev_nbor, &this->_nbor_data->begin(),
                        &this->dev_short_nbor, &this->_fieldp, &ainum, &_nall,
                        &nbor_pitch, &this->_threads_per_atom, &this->_aewald,
                        &this->_off2_polar, &_polar_dscale, &_polar_uscale);

  this->time_pair.stop();
  return GX;
}

// ---------------------------------------------------------------------------
// Factors of the dipole tensors, they do not change during the iterations
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
bool AmoebaT::solver_pairs(const typename BaseAmoeba<numtyp,acctyp>::SolverParams &p) {
  int ainum=this->ans->inum();
  int _nall=this->atom->nall();
  int nbor_pitch=this->nbor->nbor_pitch();
  const int BX=this->block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/(BX/this->_threads_per_atom)));

  if (!this->short_nbor_polar_avail) {
    this->k_short_nbor.set_size(GX,BX);
    this->k_short_nbor.run(&this->atom->x, &this->nbor->dev_nbor,
                           &this->_nbor_data->begin(),
                           &this->dev_short_nbor, &this->_off2_polar, &ainum,
                           &nbor_pitch, &this->_threads_per_atom);
    this->short_nbor_polar_avail = true;
  }

  this->k_pair_factors.set_size(GX,BX);
  for (int precond=0; precond<(p.precond ? 2 : 1); precond++) {
    UCL_D_Vec<int> &list=precond ? this->dev_precond_nbor : this->dev_short_nbor;
    UCL_D_Vec<numtyp> &factors=precond ? this->_pair_precond : this->_pair_field;
    if (2*list.cols()>factors.cols()) {
      factors.clear();
      if (factors.alloc(2*list.cols(),*(this->ucl_device),UCL_READ_WRITE)!=UCL_SUCCESS)
        return this->pme_fail("not enough memory for the induced dipole solver on the GPU");
    }
    this->k_pair_factors.run(&this->atom->x, &this->atom->extra, &coeff_amtype,
                             &this->nbor->dev_nbor, &this->_nbor_data->begin(), &list,
                             &factors, &ainum, &_nall, &nbor_pitch, &this->_threads_per_atom,
                             &this->_aewald, &_polar_uscale, &precond);
  }
  return true;
}

// ---------------------------------------------------------------------------
// Launch the polar real-space kernel, returning tep
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
int AmoebaT::polar_real(const int eflag, const int vflag) {
  int ainum=this->ans->inum();
  if (ainum == 0)
    return 0;

  int _nall=this->atom->nall();
  int nbor_pitch=this->nbor->nbor_pitch();

  // Compute the block size and grid size to keep all cores busy

  const int BX=this->block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/(BX/this->_threads_per_atom)));

  this->time_pair.start();

  // Build the short neighbor list if not done yet
  if (!this->short_nbor_polar_avail) {
    this->k_short_nbor.set_size(GX,BX);
    this->k_short_nbor.run(&this->atom->x, &this->nbor->dev_nbor,
                          &this->_nbor_data->begin(),
                          &this->dev_short_nbor, &this->_off2_polar, &ainum,
                          &nbor_pitch, &this->_threads_per_atom);
    this->short_nbor_polar_avail = true;
  }

  this->k_polar.set_size(GX,BX);
  this->k_polar.run(&this->atom->x, &this->atom->extra, &coeff_amtype, &sp_amoeba,
                    &this->nbor->dev_nbor, &this->_nbor_data->begin(),
                    &this->dev_short_nbor,
                    &this->ans->force, &this->ans->engv, &this->_tep,
                    &eflag, &vflag, &ainum, &_nall, &nbor_pitch,
                    &this->_threads_per_atom,  &this->_aewald, &this->_felec,
                    &this->_off2_polar, &_polar_dscale, &_polar_uscale);
  this->time_pair.stop();

  // Signal that short nbor list is not avail for the next time step
  //   do it here because polar_real() is the last kernel in a time step at this point

  this->short_nbor_polar_avail = false;

  return GX;
}

template class Amoeba<PRECISION,ACC_PRECISION>;
}
