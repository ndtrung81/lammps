/***************************************************************************
                               base_amoeba.cpp
                             -------------------
                            Trung Dac Nguyen (Northwestern)

  Base class for pair styles needing per-particle data for position,
  charge, and type.

 __________________________________________________________________________
    This file is part of the LAMMPS Accelerator Library (LAMMPS_AL)
 __________________________________________________________________________

    begin                :
    email                : trung.nguyen@northwestern.edu
 ***************************************************************************/

#if !defined(USE_OPENCL) && !defined(USE_CUDART) && !defined(USE_HIP)
#include "amoeba_pme_cubin.h"
#define LAL_AMOEBA_PME
#endif

#include "lal_base_amoeba.h"

namespace LAMMPS_AL {
#define BaseAmoebaT BaseAmoeba<numtyp, acctyp>

extern Device<PRECISION,ACC_PRECISION> global_device;

template <class numtyp, class acctyp>
BaseAmoebaT::BaseAmoeba() : _compiled(false), _max_bytes(0), _short_off2(-1) {
  device=&global_device;
  ans=new Answer<numtyp,acctyp>();
  nbor=new Neighbor();
  pair_program=nullptr;
  pme_program=nullptr;
  ucl_device=nullptr;
  _pme_qfac_version=_pme_qfac2_version=_pme_vfac_version=_pme_vfac2_version=-1;
  _pme_failed=false;
  _solver_lists_avail=false;
  _extra_device=false;
  _pcg_niter=0;
  _tq_frame_version=-1;
  _tq_collect=false;
  _tq_first=true;
  _red_blocks=0;
  _eflag_in=_vflag_in=_eatom=_vatom=false;
}

template <class numtyp, class acctyp>
BaseAmoebaT::~BaseAmoeba() {
  delete ans;
  delete nbor;
  k_multipole.clear();
  k_udirect2b.clear();
  k_umutual2b.clear();
  k_fphi_uind.clear();
  k_fphi_mpole.clear();
  k_polar.clear();
  k_special15.clear();
  k_short_nbor.clear();

  k_pme_grid_uind.clear();
  k_pme_convolution.clear();
  k_pme_field_uind.clear();
  k_pme_bspline.clear();
  k_pme_grid_mpole.clear();
  k_pme_grid_coeff.clear();
  k_pme_convolution_ev.clear();
  k_pme_fphi_mpole.clear();
  k_pme_fphi_uind.clear();
  k_pme_force_coeff.clear();

  k_precond.clear();
  k_pair_factors.clear();
  k_dipole_field.clear();
  k_pcg_scatter.clear();
  k_pcg_residual.clear();
  k_pcg_product.clear();
  k_pcg_update.clear();
  k_pcg_norm.clear();
  k_pcg_direction.clear();
  k_pcg_peek.clear();
  k_pcg_udir.clear();
  k_fmp.clear();
  k_mpole_force.clear();
  k_mpole_field.clear();
  k_polar_force.clear();
  k_tq_add.clear();
  k_tq_force.clear();
  k_tq_sum.clear();
  k_rotate_mpole.clear();

  delete pair_program;
  delete pme_program;
}

template <class numtyp, class acctyp>
int BaseAmoebaT::bytes_per_atom_atomic(const int max_nbors) const {
  return device->atom.bytes_per_atom()+ans->bytes_per_atom()+
         nbor->bytes_per_atom(max_nbors);
}

template <class numtyp, class acctyp>
int BaseAmoebaT::init_atomic(const int nlocal, const int nall,
                             const int max_nbors, const int maxspecial,
                             const int maxspecial15,
                             const double cell_size,
                             FILE *_screen, const void *pair_program,
                             const char *k_name_multipole,
                             const char *k_name_udirect2b,
                             const char *k_name_umutual2b,
                             const char *k_name_polar,
                             const char *k_name_fphi_uind,
                             const char *k_name_fphi_mpole,
                             const char *k_name_short_nbor,
                             const char* k_name_special15) {
  screen=_screen;

  int gpu_nbor=0;
  if (device->gpu_mode()==Device<numtyp,acctyp>::GPU_HYB_NEIGH)
    gpu_nbor=2;

  _threads_per_atom=device->threads_per_charge();

  bool charge = true;
  bool rot = false;
  bool vel = false;
  _extra_fields = 24; // round up to accomodate quadruples of numtyp values
                      // rpole 13; uind 3; uinp 3; amtype, amgroup; pval
  int success=device->init(*ans,charge,rot,nlocal,nall,maxspecial,vel,_extra_fields/4);
  if (success!=0)
    return success;

  if (ucl_device!=device->gpu) _compiled=false;

  ucl_device=device->gpu;
  atom=&device->atom;

  _block_size=device->pair_block_size();
  _block_bio_size=device->block_bio_pair();
  compile_kernels(*ucl_device,pair_program,k_name_multipole,
                   k_name_udirect2b, k_name_umutual2b,k_name_polar,
                   k_name_fphi_uind, k_name_fphi_mpole,
                   k_name_short_nbor, k_name_special15);

  if (_threads_per_atom>1 && gpu_nbor==0) {
    nbor->packing(true);
    _nbor_data=&(nbor->dev_packed);
  } else {
    _nbor_data=&(nbor->dev_nbor);
  }

  bool alloc_packed=false;
  success = device->init_nbor(nbor,nlocal,0,nall,maxspecial,
                              0,max_nbors,cell_size,alloc_packed,
                              _threads_per_atom);
  if (success!=0)
    return success;

  // Initialize timers for the selected GPU
  time_pair.init(*ucl_device);
  time_pair.zero();
  _timestep=0;

  pos_tex.bind_float(atom->x,4);
  q_tex.bind_float(atom->q,1);

  _max_an_bytes=ans->gpu_bytes()+nbor->gpu_bytes();
  _maxspecial=maxspecial;
  _maxspecial15=maxspecial15;

  // allocate per-atom array tep

  int ef_nall=nlocal; //nall;
  if (ef_nall==0)
    ef_nall=2000;

  dev_short_nbor.alloc(ef_nall*(2+max_nbors),*(this->ucl_device),UCL_READ_WRITE);

  _max_tep_size=static_cast<int>(static_cast<double>(ef_nall)*1.10);
  _tep.alloc(_max_tep_size*3,*(this->ucl_device),UCL_READ_WRITE,UCL_READ_WRITE);

  _max_fieldp_size = _max_tep_size;
  _fieldp.alloc(_max_fieldp_size*6,*(this->ucl_device),UCL_READ_WRITE,UCL_READ_WRITE);

  _max_thetai_size = 0;

  _nmax = nall;
  dev_nspecial15.alloc(nall,*(this->ucl_device),UCL_READ_ONLY);
  dev_special15.alloc(_maxspecial15*nall,*(this->ucl_device),UCL_READ_ONLY);
  dev_special15_t.alloc(nall*_maxspecial15,*(this->ucl_device),UCL_READ_ONLY);

  _pme_qfac_version = _pme_qfac2_version = _pme_vfac_version = _pme_vfac2_version = -1;
  _pme_failed = false;
  _solver_lists_avail = false;

  #ifdef ASYNC_DEVICE_COPY
  _end_command_queue=ucl_device->num_queues();
  ucl_device->push_command_queue();
  #endif

  return success;
}

template <class numtyp, class acctyp>
void BaseAmoebaT::estimate_gpu_overhead(const int add_kernels) {
  device->estimate_gpu_overhead(1+add_kernels,_gpu_overhead,_driver_overhead);
}

template <class numtyp, class acctyp>
void BaseAmoebaT::clear_atomic() {
  // Output any timing information
  acc_timers();
  _gpu_overhead*=_timestep;
  _driver_overhead*=_timestep;
  device->output_times(time_pair,*ans,*nbor,_max_bytes+_max_an_bytes,
                       _gpu_overhead,_driver_overhead,_threads_per_atom,screen);

  time_pair.clear();

  dev_short_nbor.clear();
  nbor->clear();
  ans->clear();

  _tep.clear();
  _fieldp.clear();
  _thetai1.clear();
  _thetai2.clear();
  _thetai3.clear();
  _igrid.clear();
  _fdip_phi1.clear();
  _fdip_phi2.clear();
  _fdip_sum_phi.clear();
  _cgrid_brick.clear();
  _pme_grid.clear();
  _pme_qfac.clear();
  _pme_fft.clear();
  _pme_qfac2.clear();
  _pme_vfac.clear();
  _pme_vfac2.clear();
  _pme_fft2.clear();
  _pme_frac.clear();
  _pme_fmp2.clear();
  _pme_fmp.clear();
  _pme_fphi.clear();
  _pme_ev.clear();

  _pcg_udir.clear();
  _pcg_uind.clear();
  _pcg_poli.clear();
  _pcg_rsd.clear();
  _pcg_zrsd.clear();
  _pcg_conj.clear();
  _pcg_vec.clear();
  _pcg_sum.clear();
  _pcg_residual.clear();
  _pcg_marker.clear();
  _pcg_owner.clear();
  dev_precond_nbor.clear();
  _pair_field.clear();
  _pair_precond.clear();
  _extra_device=false;

  _tq.clear();
  _tq_ev.clear();
  _tq_sum.clear();
  _tq_fmp.clear();
  _tq_fphi.clear();
  _tq_field.clear();
  _tq_mat.clear();
  _tq_frame.clear();
  _tq_frame_version=-1;
  _tq_collect=false;
  _mpole.clear();

  dev_nspecial15.clear();
  dev_special15.clear();
  dev_special15_t.clear();
}

// ---------------------------------------------------------------------------
// Copy neighbor list from host
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
int * BaseAmoebaT::reset_nbors(const int nall, const int inum, int *ilist,
                                   int *numj, int **firstneigh, bool &success) {
  success=true;

  int mn=nbor->max_nbor_loop(inum,numj,ilist);
  resize_atom(inum,nall,success);
  resize_local(inum,mn,success);
  if (!success)
    return nullptr;

  nbor->get_host(inum,ilist,numj,firstneigh,block_size());

  double bytes=ans->gpu_bytes()+nbor->gpu_bytes();
  if (bytes>_max_an_bytes)
    _max_an_bytes=bytes;

  return ilist;
}

// ---------------------------------------------------------------------------
// Build neighbor list on device
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
inline int BaseAmoebaT::build_nbor_list(const int inum, const int host_inum,
                                        const int nall, double **host_x,
                                        int *host_type, double *sublo,
                                        double *subhi, tagint *tag,
                                        int **nspecial, tagint **special,
                                        int *nspecial15, tagint **special15,
                                        bool &success) {
  success=true;
  resize_atom(inum,nall,success);
  resize_local(inum,host_inum,nbor->max_nbors(),success);
  if (!success)
    return 0;
  atom->cast_copy_x(host_x,host_type);

  int mn;
  nbor->build_nbor_list(host_x, inum, host_inum, nall, *atom, sublo, subhi,
                        tag, nspecial, special, success, mn, ans->error_flag);
  _solver_lists_avail = false;

  // add one-five neighbors

  if (_maxspecial15>0) {
    UCL_H_Vec<int> view_nspecial15;
    UCL_H_Vec<tagint> view_special15;
    view_nspecial15.view(nspecial15,nall,*ucl_device);
    view_special15.view(special15[0],nall*_maxspecial15,*ucl_device);
    ucl_copy(dev_nspecial15,view_nspecial15,nall,false);
    ucl_copy(dev_special15_t,view_special15,_maxspecial15*nall,false);
    nbor->transpose(dev_special15, dev_special15_t, _maxspecial15, nall);

    add_onefive_neighbors();
  }

  double bytes=ans->gpu_bytes()+nbor->gpu_bytes();
  if (bytes>_max_an_bytes)
    _max_an_bytes=bytes;
  return mn;
}

// ---------------------------------------------------------------------------
// Prepare for multiple kernel calls in a time step:
//   - reallocate per-atom arrays, if needed
//   - transfer extra data from host to device
//   - build the full neighbor lists for use by different kernels
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
int **BaseAmoebaT::precompute(const int ago, const int inum_full, const int nall, double **host_x,
                              int *host_type, int *host_amtype, int *host_amgroup,
                              double **host_rpole, double **host_uind, double **host_uinp,
                              double *host_pval, double *sublo, double *subhi, tagint *tag,
                              int **nspecial, tagint **special, int *nspecial15, tagint **special15,
                              const bool eflag_in, const bool vflag_in, const bool eatom,
                              const bool vatom, int **&ilist, int **&jnum, bool &success,
                              double *host_q, double * /*boxlo*/, double * /*prd*/)
{
  acc_timers();
  if (eatom) _eflag=2;
  else if (eflag_in) _eflag=1;
  else _eflag=0;
  if (vatom) _vflag=2;
  else if (vflag_in) _vflag=1;
  else _vflag=0;

  #ifdef LAL_NO_BLOCK_REDUCE
  if (_eflag) _eflag=2;
  if (_vflag) _vflag=2;
  #endif

  set_kernel(_eflag,_vflag);

  // ------------------- Resize 1-5 neighbor arrays ------------------------

  if (nall>_nmax) {
    _nmax = nall;
    dev_nspecial15.clear();
    dev_special15.clear();
    dev_special15_t.clear();
    dev_nspecial15.alloc(nall,*(this->ucl_device),UCL_READ_ONLY);
    dev_special15.alloc(_maxspecial15*nall,*(this->ucl_device),UCL_READ_ONLY);
    dev_special15_t.alloc(nall*_maxspecial15,*(this->ucl_device),UCL_READ_ONLY);
  }

  if (inum_full==0) {
    // Make sure textures are correct if realloc by a different hybrid style
    resize_atom(0,nall,success);
    zero_timers();
    return nullptr;
  }

  int inum=inum_full;
  _timestep++;
  ans->inum(inum);

  // Build neighbor list on GPU if necessary
  if (ago==0) {
    _max_nbors = build_nbor_list(inum, inum_full-inum, nall, host_x, host_type,
                    sublo, subhi, tag, nspecial, special, nspecial15, special15,
                    success);
    if (!success)
      return nullptr;
    atom->cast_q_data(host_q);
  } else {
    atom->cast_x_data(host_x,host_type);
    atom->cast_q_data(host_q);
    atom->add_x_data(host_x,host_type);
  }
  atom->add_q_data();
  if (host_rpole || host_uind || host_uinp || host_pval) {
    cast_extra_data(host_amtype, host_amgroup, host_rpole, host_uind, host_uinp, host_pval);
    atom->add_extra_data();
  }

  *ilist=nbor->host_ilist.begin();
  *jnum=nbor->host_acc.begin();

  // re-allocate dev_short_nbor if necessary
  if (inum_full*(2+_max_nbors) > dev_short_nbor.cols()) {
    int _nmax=static_cast<int>(static_cast<double>(inum_full)*1.10);
    dev_short_nbor.resize((2+_max_nbors)*_nmax);
  }

  return nbor->host_jlist.begin()-inum;
}

// ---------------------------------------------------------------------------
// Compute multipole real-space part
//   precompute() should be already invoked before mem (re)allocation
//   this is the first part in a time step done on the GPU for AMOEBA for now
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void BaseAmoebaT::compute_multipole_real(const int /*ago*/, const int inum_full,
                                         const int /*nall*/, double ** /*host_x*/,
                                         int * /*host_type*/, int * /*host_amtype*/,
                                         int * /*host_amgroup*/, double ** /*host_rpole*/,
                                         double *host_pval, double * /*sublo*/,
                                         double * /*subhi*/, tagint * /*tag*/,
                                         int ** /*nspecial*/, tagint ** /*special*/,
                                         int * /*nspecial15*/, tagint ** /*special15*/,
                                         const bool /*eflag_in*/, const bool /*vflag_in*/,
                                         const bool /*eatom*/, const bool /*vatom*/,
                                         int ** /*ilist*/, int ** /*jnum*/,
                                         bool & /*success*/,
                                         const double aewald, const double felec,
                                         const double off2_mpole, double * /*host_q*/,
                                         double * /*boxlo*/, double * /*prd*/, void **tep_ptr) {
  if (host_pval) send_extra(nullptr, nullptr, nullptr, nullptr, nullptr, host_pval);

  // ------------------- Resize _tep array ------------------------

  if (inum_full>_max_tep_size) {
    _max_tep_size=static_cast<int>(static_cast<double>(inum_full)*1.10);
    _tep.resize(_max_tep_size*3);
  }
  *tep_ptr=_tep.host.begin();

  _off2_mpole = off2_mpole;
  _felec = felec;
  _aewald = aewald;
  multipole_real(_eflag,_vflag);

  // leave the answers (forces, energies and virial) on the device,
  //   only copy them back in the last kernel (polar_real)
  //ans->copy_answers(eflag_in,vflag_in,eatom,vatom,red_blocks);
  //device->add_ans_object(ans);

  finish_torques();
}

// ---------------------------------------------------------------------------
// Reneighbor on GPU if necessary, and then compute the direct real space part
//    of the permanent field
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void BaseAmoebaT::compute_udirect2b(int * /*host_amtype*/, int * /*host_amgroup*/, double ** /*host_rpole*/,
                                     double **host_uind, double **host_uinp, double *host_pval,
                                     const double aewald, const double off2_polar,
                                     void** fieldp_ptr) {
  // the multipoles are already copied from host to device

  send_extra(nullptr, nullptr, nullptr, host_uind, host_uinp, host_pval);

  if (_max_tep_size>_max_fieldp_size) {
    _max_fieldp_size = _max_tep_size;
    _fieldp.resize(_max_fieldp_size*6);
  }

  *fieldp_ptr=_fieldp.host.begin();

  // specify the correct cutoff and alpha values
  _off2_polar = off2_polar;
  _aewald = aewald;
  udirect2b(_eflag,_vflag);

  // copy field and fieldp from device to host (_fieldp store both arrays, one after another)

  _fieldp.update_host(_max_fieldp_size*6,false);
}

// ---------------------------------------------------------------------------
// Reneighbor on GPU if necessary, and then compute the direct real space part
//    of the induced field
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void BaseAmoebaT::compute_umutual2b(int * /*host_amtype*/, int * /*host_amgroup*/, double ** /*host_rpole*/,
                                    double **host_uind, double **host_uinp, double * /*host_pval*/,
                                    const double aewald, const double off2_polar,
                                    void** /*fieldp_ptr*/) {
  // only copy the necessary data arrays that are updated over the iterations
  // use nullptr for the other arrays that are already copied from host to device
  send_extra(nullptr, nullptr, nullptr, host_uind, host_uinp, nullptr);

  // set the correct cutoff and alpha
  _off2_polar = off2_polar;
  _aewald = aewald;
  // launch the kernel
  umutual2b(_eflag,_vflag);

  // copy field and fieldp from device to host (_fieldp store both arrays, one after another)
  // NOTE: move this step to update_fieldp() to delay device-host transfer
  //       after umutual1 and self are done on the GPU
  // *fieldp_ptr=_fieldp.host.begin();
  // _fieldp.update_host(_max_fieldp_size*6,false);
}

// ---------------------------------------------------------------------------
// Allocate or resize the arrays for the B-spline coefficients
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
void BaseAmoebaT::alloc_splines(const int inum_full, const int bsorder) {
  // allocate or resize per-atom arrays
  // _max_thetai_size, _max_tep_size and _max_fieldp_size are essentially _nmax
  //   will be consolidated once all terms are ready

  if (_max_thetai_size == 0) {
    _max_thetai_size = static_cast<int>(static_cast<double>(inum_full)*1.10);
    _thetai1.alloc(_max_thetai_size*bsorder,*(this->ucl_device),UCL_WRITE_ONLY,UCL_READ_ONLY);
    _thetai2.alloc(_max_thetai_size*bsorder,*(this->ucl_device),UCL_WRITE_ONLY,UCL_READ_ONLY);
    _thetai3.alloc(_max_thetai_size*bsorder,*(this->ucl_device),UCL_WRITE_ONLY,UCL_READ_ONLY);
    _igrid.alloc(_max_thetai_size*4,*(this->ucl_device),UCL_WRITE_ONLY,UCL_READ_ONLY);

    _fdip_phi1.alloc(_max_thetai_size*10,*(this->ucl_device),UCL_READ_WRITE);
    _fdip_phi2.alloc(_max_thetai_size*10,*(this->ucl_device),UCL_READ_WRITE);
    _fdip_sum_phi.alloc(_max_thetai_size*20,*(this->ucl_device),UCL_READ_WRITE);
  } else {
    if (inum_full>_max_thetai_size || (int)_thetai1.cols()<_max_thetai_size*bsorder) {
      _max_thetai_size=static_cast<int>(static_cast<double>(inum_full)*1.10);
      _thetai1.resize(_max_thetai_size*bsorder);
      _thetai2.resize(_max_thetai_size*bsorder);
      _thetai3.resize(_max_thetai_size*bsorder);
      _igrid.resize(_max_thetai_size*4);

      _fdip_phi1.resize(_max_thetai_size*10);
      _fdip_phi2.resize(_max_thetai_size*10);
      _fdip_sum_phi.resize(_max_thetai_size*20);
    }
  }
}

// ---------------------------------------------------------------------------
// Prepare for umutual1() after bspline_fill() is done on host
//   - reallocate per-atom arrays, thetai1, thetai2, thetai3, and igrid if needed
//     host_thetai1, host_thetai2, host_thetai3 are allocated with nmax by bsordermax by 4
//     host_igrid is allocated with nmax by 4
//   - transfer extra data from host to device
// NOTE: can be re-used for fphi_mpole() but with a different bsorder value
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
void BaseAmoebaT::precompute_kspace(const int inum_full, const int bsorder,
                                    double ***host_thetai1, double ***host_thetai2,
                                    double ***host_thetai3, int** host_igrid,
                                    const int nzlo_out, const int nzhi_out,
                                    const int nylo_out, const int nyhi_out,
                                    const int nxlo_out, const int nxhi_out) {
  // update bsorder with that of the kspace solver
  _bsorder = bsorder;

  alloc_splines(inum_full, bsorder);

  #ifdef ASYNC_DEVICE_COPY
  _thetai1.cq(ucl_device->cq(_end_command_queue));
  _thetai2.cq(ucl_device->cq(_end_command_queue));
  _thetai3.cq(ucl_device->cq(_end_command_queue));
  #endif

  // pack host data to device

  for (int i = 0; i < inum_full; i++)
    for (int j = 0; j < bsorder; j++) {
      int idx = i*bsorder + j;
      numtyp4 v;
      v.x = host_thetai1[i][j][0];
      v.y = host_thetai1[i][j][1];
      v.z = host_thetai1[i][j][2];
      v.w = host_thetai1[i][j][3];
      _thetai1[idx] = v;
    }
  _thetai1.update_device(true);

  for (int i = 0; i < inum_full; i++)
    for (int j = 0; j < bsorder; j++) {
      int idx = i*bsorder + j;
      numtyp4 v;
      v.x = host_thetai2[i][j][0];
      v.y = host_thetai2[i][j][1];
      v.z = host_thetai2[i][j][2];
      v.w = host_thetai2[i][j][3];
      _thetai2[idx] = v;
    }
  _thetai2.update_device(true);

  for (int i = 0; i < inum_full; i++)
    for (int j = 0; j < bsorder; j++) {
      int idx = i*bsorder + j;
      numtyp4 v;
      v.x = host_thetai3[i][j][0];
      v.y = host_thetai3[i][j][1];
      v.z = host_thetai3[i][j][2];
      v.w = host_thetai3[i][j][3];
      _thetai3[idx] = v;
    }
  _thetai3.update_device(true);

  for (int i = 0; i < inum_full; i++) {
    int idx = i*4;
    _igrid[idx+0] = host_igrid[i][0];
    _igrid[idx+1] = host_igrid[i][1];
    _igrid[idx+2] = host_igrid[i][2];
  }
  _igrid.update_device(true);

  // _cgrid_brick holds the grid-based potential

  _nzlo_out = nzlo_out;
  _nzhi_out = nzhi_out;
  _nylo_out = nylo_out;
  _nyhi_out = nyhi_out;
  _nxlo_out = nxlo_out;
  _nxhi_out = nxhi_out;
  _ngridz = nzhi_out - nzlo_out + 1;
  _ngridy = nyhi_out - nylo_out + 1;
  _ngridx = nxhi_out - nxlo_out + 1;
  _num_grid_points = _ngridx * _ngridy * _ngridz;

  int numel = _num_grid_points;
  if (_cgrid_brick.cols() == 0) {
    int nsize=(int)(((double)numel)*1.1);
    _cgrid_brick.alloc(nsize, *(this->ucl_device), UCL_READ_WRITE, UCL_READ_ONLY);
  } else if (numel > (int)_cgrid_brick.cols()) {
    _cgrid_brick.resize(numel);
  }
}

// ---------------------------------------------------------------------------
// fphi_uind = induced potential from grid
// fphi_uind extracts the induced dipole potential from the particle mesh Ewald grid
// NOTE: host_grid_brick is from ic_kspace post_convolution()
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
template <class grid_t>
void BaseAmoebaT::compute_fphi_uind(grid_t ****host_grid_brick,
                                    void **host_fdip_phi1,
                                    void **host_fdip_phi2,
                                    void **host_fdip_sum_phi)
{
  int n = 0;
  for (int iz = _nzlo_out; iz <= _nzhi_out; iz++)
    for (int iy = _nylo_out; iy <= _nyhi_out; iy++)
      for (int ix = _nxlo_out; ix <= _nxhi_out; ix++) {
        numtyp2 v;
        v.x = host_grid_brick[iz][iy][ix][0];
        v.y = host_grid_brick[iz][iy][ix][1];
        _cgrid_brick[n] = v;
        n++;
      }
  _cgrid_brick.update_device(_num_grid_points, false);

  #ifdef ASYNC_DEVICE_COPY
  ucl_device->sync();
  #endif

  // launch the kernel with its execution configuration (see below)
  fphi_uind();

  // copy data from device to host
  _fdip_phi1.update_host(_max_thetai_size*10, false);
  _fdip_phi2.update_host(_max_thetai_size*10, false);
  _fdip_sum_phi.update_host(_max_thetai_size*20, false);

  // return the pointers to the host-side arrays
  *host_fdip_phi1 = _fdip_phi1.host.begin();
  *host_fdip_phi2 = _fdip_phi2.host.begin();
  *host_fdip_sum_phi = _fdip_sum_phi.host.begin();
}

// ---------------------------------------------------------------------------
// Interpolate the potential from the PME grid
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
int BaseAmoebaT::fphi_uind() {
  int ainum=ans->inum();
  if (ainum == 0)
    return 0;

  // Compute the block size and grid size to keep all cores busy

  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/BX));

  time_pair.start();
  int ngridxy = _ngridx * _ngridy;
  k_fphi_uind.set_size(GX,BX);
  k_fphi_uind.run(&_thetai1, &_thetai2, &_thetai3, &_igrid, &_cgrid_brick,
                  &_fdip_phi1, &_fdip_phi2, &_fdip_sum_phi, &_bsorder, &ainum,
                  &_nzlo_out, &_nylo_out, &_nxlo_out, &ngridxy, &_ngridx);
  time_pair.stop();

  return GX;
}

// ---------------------------------------------------------------------------
// fphi_mpole = multipole potential from grid (limited to polar_kspace for now)
// fphi_mpole extracts the permanent multipole potential from
//   the particle mesh Ewald grid
// NOTE: host_grid_brick is from p_kspace post_convolution()
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
template <class grid_t>
void BaseAmoebaT::compute_fphi_mpole(grid_t ***host_grid_brick, void **host_fphi, const double felec)
{
  int n = 0;
  for (int iz = _nzlo_out; iz <= _nzhi_out; iz++)
    for (int iy = _nylo_out; iy <= _nyhi_out; iy++)
      for (int ix = _nxlo_out; ix <= _nxhi_out; ix++) {
        numtyp2 v;
        v.x = host_grid_brick[iz][iy][ix];
        v.y = (numtyp)0;
        _cgrid_brick[n] = v;
        n++;
      }
  _cgrid_brick.update_device(_num_grid_points, false);

  _felec = felec;
  fphi_mpole();

  _fdip_sum_phi.update_host(_max_thetai_size*20, false);

  *host_fphi = _fdip_sum_phi.host.begin();
}

// ---------------------------------------------------------------------------
// Interpolate the potential from the PME grid
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
int BaseAmoebaT::fphi_mpole() {
  int ainum=ans->inum();
  if (ainum == 0)
    return 0;

  // Compute the block size and grid size to keep all cores busy

  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/BX));

  time_pair.start();
  int ngridxy = _ngridx * _ngridy;
  k_fphi_mpole.set_size(GX,BX);
  k_fphi_mpole.run(&_thetai1, &_thetai2, &_thetai3, &_igrid, &_cgrid_brick,
                  &_fdip_sum_phi, &_bsorder, &ainum, &_felec,
                  &_nzlo_out, &_nylo_out, &_nxlo_out, &ngridxy, &_ngridx);
  time_pair.stop();

  return GX;
}

// ---------------------------------------------------------------------------
// Reneighbor on GPU if necessary, and then compute polar real-space
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void BaseAmoebaT::compute_polar_real(int * /*host_amtype*/, int * /*host_amgroup*/,
                                     double ** /*host_rpole*/, double **host_uind,
                                     double **host_uinp, double * /*host_pval*/,
                                     const bool eflag_in, const bool vflag_in,
                                     const bool eatom, const bool vatom,
                                     const double aewald, const double felec,
                                     const double off2_polar, void **tep_ptr) {

  // the multipoles are already copied from host to device

  send_extra(nullptr, nullptr, nullptr, host_uind, host_uinp, nullptr);

  *tep_ptr=_tep.host.begin();

  _off2_polar = off2_polar;
  _felec = felec;
  _aewald = aewald;
  const int red_blocks=polar_real(_eflag,_vflag);

  // only copy answers (forces, energies and virial) back from the device
  //   in the last kernel in a timestep (which is polar_real here,
  //   unless compute_polar_kspace() is called next)
  if (_tq_collect) {
    _red_blocks=red_blocks;
    _eflag_in=eflag_in;
    _vflag_in=vflag_in;
    _eatom=eatom;
    _vatom=vatom;
  } else {
    ans->copy_answers(eflag_in,vflag_in,eatom,vatom,red_blocks);
    device->add_ans_object(ans);
  }
  finish_torques();
}

// ---------------------------------------------------------------------------
// Return the memory bytes allocated on the host and device
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
double BaseAmoebaT::host_memory_usage_atomic() const {
  return device->atom.host_memory_usage()+nbor->host_memory_usage()+
         4*sizeof(numtyp)+sizeof(BaseAmoeba<numtyp,acctyp>);
}

// ---------------------------------------------------------------------------
// Building blocks for the particle mesh Ewald solvers on the device
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
bool BaseAmoebaT::pme_fail(const char *msg) {
  _pme_failed=true;
  if (screen) fprintf(screen,"WARNING: %s, using the CPU instead\n",msg);
  return false;
}

// The grid is shared by all solvers, only the FFT plans are different

template <class numtyp, class acctyp>
bool BaseAmoebaT::pme_setup(const int nx, const int ny, const int nz, FFT3d &fft) {
  if (!FFT3d::available() || _pme_failed) return false;

  const int numel=nx*ny*nz;
  int success=UCL_SUCCESS;
  if (_pme_grid.cols()==0) success=_pme_grid.alloc(numel,*ucl_device,UCL_READ_WRITE);
  else if (numel>(int)_pme_grid.cols()) success=_pme_grid.resize(numel);

  if (success!=UCL_SUCCESS ||
      !fft.setup(nx,ny,nz,sizeof(numtyp)==sizeof(double),&ucl_device->cq()))
    return pme_fail("cannot set up FFTs on the GPU");
  return true;
}

// Copy pre-factors to the device, if they have changed

template <class numtyp, class acctyp>
void BaseAmoebaT::pme_factors(UCL_Vector<numtyp,numtyp> &dev, int &dev_version,
                              const double *host, const int numel, const int version) {
  if (version==dev_version && numel<=(int)dev.cols()) return;
  pme_resize(dev,numel,UCL_WRITE_ONLY,UCL_READ_ONLY);
  ucl_device->sync();
  for (int i=0; i<numel; i++) dev[i]=host[i];
  dev.update_device(numel,true);
  dev_version=version;
}

// Copy the positions of the atoms in the grid to the device, compute the B-splines there

template <class numtyp, class acctyp>
void BaseAmoebaT::pme_splines(const double *frac, const int *igrid, const int bsorder) {
  int ainum=ans->inum();
  _bsorder=bsorder;
  alloc_splines(ainum,bsorder);
  pme_resize(_pme_frac,_max_thetai_size,UCL_WRITE_ONLY,UCL_READ_ONLY);

  // the previous copy from the same buffers may not have finished
  ucl_device->sync();
  for (int i=0; i<ainum; i++) {
    numtyp4 v;
    v.x=frac[4*i];
    v.y=frac[4*i+1];
    v.z=frac[4*i+2];
    v.w=frac[4*i+3];
    _pme_frac[i]=v;
    _igrid[4*i]=igrid[4*i];
    _igrid[4*i+1]=igrid[4*i+1];
    _igrid[4*i+2]=igrid[4*i+2];
  }
  _pme_frac.update_device(ainum,true);
  _igrid.update_device(4*ainum,true);

  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/BX));
  k_pme_bspline.set_size(GX,BX);
  k_pme_bspline.run(&_pme_frac, &_thetai1, &_thetai2, &_thetai3, &_bsorder, &ainum);
}

// Forward FFT, convolution, and backward FFT

template <class numtyp, class acctyp>
bool BaseAmoebaT::pme_solve(const PMEGrid &g, FFT3d &fft, UCL_Vector<numtyp,numtyp> &qfac,
                            UCL_Vector<numtyp,numtyp> &vfac, const bool ev,
                            const bool backward, const bool two) {
  if (!fft.compute(&_pme_grid.begin(),true)) return pme_fail("FFT on the GPU failed");

  const int BX=block_size();
  if (ev) {
    int nx=g.nx, ny=g.ny, nz=g.nz;
    const int nrow=ny*nz;
    int itwo=two ? 1 : 0;
    numtyp r00=g.recip[0][0], r01=g.recip[0][1], r02=g.recip[0][2];
    numtyp r10=g.recip[1][0], r11=g.recip[1][1], r12=g.recip[1][2];
    numtyp r20=g.recip[2][0], r21=g.recip[2][1], r22=g.recip[2][2];
    pme_resize(_pme_ev,7*nrow,UCL_READ_ONLY,UCL_WRITE_ONLY);
    k_pme_convolution_ev.set_size(static_cast<int>(ceil(static_cast<double>(nrow)/BX)),BX);
    k_pme_convolution_ev.run(&_pme_grid, &qfac, &vfac, &_pme_ev, &nx, &ny, &nz,
                             &r00, &r01, &r02, &r10, &r11, &r12, &r20, &r21, &r22, &itwo);
  } else {
    int numel=g.nx*g.ny*g.nz;
    k_pme_convolution.set_size(static_cast<int>(ceil(static_cast<double>(numel)/BX)),BX);
    k_pme_convolution.run(&_pme_grid, &qfac, &numel);
  }

  if (backward && !fft.compute(&_pme_grid.begin(),false))
    return pme_fail("FFT on the GPU failed");
  return true;
}

template <class numtyp, class acctyp>
void BaseAmoebaT::pme_sum_ev(const PMEGrid &g, double *ev) {
  const int nrow=g.ny*g.nz;
  _pme_ev.update_host(7*nrow,false);
  for (int m=0; m<7; m++) ev[m]=0.0;
  for (int i=0; i<nrow; i++)
    for (int m=0; m<7; m++) ev[m]+=_pme_ev[7*i+m];
}

// ---------------------------------------------------------------------------
// Reciprocal space potential of the multipoles
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
bool BaseAmoebaT::compute_pme_mpole(const PMEGrid &g, const double *frac, const int *igrid,
                                    double **fmp, double *ev, double **fphi, double **fmp2) {
  if (g.order>PME_MAX_ORDER || g.order<4) return false;
  if (!pme_setup(g.nx,g.ny,g.nz,_pme_fft)) return false;

  int nx=g.nx, ny=g.ny, nz=g.nz;
  const int numel=nx*ny*nz;
  pme_factors(_pme_qfac,_pme_qfac_version,g.qfac,numel,g.version);
  if (ev) pme_factors(_pme_vfac,_pme_vfac_version,g.vfac,numel,g.version);
  if (frac) pme_splines(frac,igrid,g.order);
  else ucl_device->sync();

  int ainum=ans->inum();
  pme_resize(_pme_fmp,(fmp2 ? 20 : 10)*_max_thetai_size,UCL_WRITE_ONLY,UCL_READ_ONLY);
  pme_resize(_pme_fphi,40*_max_thetai_size,UCL_READ_ONLY,UCL_WRITE_ONLY);
  for (int i=0; i<ainum; i++)
    for (int m=0; m<10; m++) _pme_fmp[10*i+m]=fmp[i][m];
  if (fmp2)
    for (int i=0; i<ainum; i++)
      for (int m=0; m<10; m++) _pme_fmp[10*(ainum+i)+m]=fmp2[i][m];
  _pme_fmp.update_device((fmp2 ? 20 : 10)*ainum,true);

  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/BX));

  int second=0;
  _pme_grid.zero(numel);
  k_pme_grid_mpole.set_size(spread_size(ainum,BX),BX);
  k_pme_grid_mpole.run(&_pme_fmp, &_thetai1, &_thetai2, &_thetai3, &_igrid, &_pme_grid,
                       &_bsorder, &ainum, &nx, &ny, &nz, &second);

  if (fmp2) {
    second=1;
    _pme_fmp2.view_offset(10*ainum,_pme_fmp.device);
    k_pme_grid_mpole.run(&_pme_fmp2, &_thetai1, &_thetai2, &_thetai3, &_igrid, &_pme_grid,
                         &_bsorder, &ainum, &nx, &ny, &nz, &second);
  }

  if (!pme_solve(g,_pme_fft,_pme_qfac,_pme_vfac,ev!=nullptr,fphi!=nullptr,fmp2!=nullptr))
    return false;

  if (fphi) {
    k_pme_fphi_mpole.set_size(GX,BX);
    k_pme_fphi_mpole.run(&_thetai1, &_thetai2, &_thetai3, &_igrid, &_pme_grid, &_pme_fphi,
                         &_bsorder, &ainum, &nx, &ny, &nz);
    _pme_fphi.update_host(20*ainum,false);
    for (int i=0; i<ainum; i++)
      for (int m=0; m<20; m++) fphi[i][m]=_pme_fphi[20*i+m];
  }
  if (ev) pme_sum_ev(g,ev);
  return true;
}

// ---------------------------------------------------------------------------
// Reciprocal space potentials of the induced dipoles
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
bool BaseAmoebaT::compute_pme_uind(const PMEGrid &g, const double a[3][3], double **fphid,
                                   double **fphip, double **fphidp) {
  if (!pme_setup(g.nx,g.ny,g.nz,_pme_fft)) return false;

  int nx=g.nx, ny=g.ny, nz=g.nz;
  const int numel=nx*ny*nz;
  pme_factors(_pme_qfac,_pme_qfac_version,g.qfac,numel,g.version);
  pme_resize(_pme_fphi,40*_max_thetai_size,UCL_READ_ONLY,UCL_WRITE_ONLY);

  int ainum=ans->inum();
  int _nall=atom->nall();
  numtyp a00=a[0][0], a01=a[0][1], a02=a[0][2];
  numtyp a10=a[1][0], a11=a[1][1], a12=a[1][2];
  numtyp a20=a[2][0], a21=a[2][1], a22=a[2][2];

  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/BX));

  _pme_grid.zero(numel);
  int nset=2;
  k_pme_grid_uind.set_size(spread_size(ainum,BX),BX);
  k_pme_grid_uind.run(&atom->extra, &_thetai1, &_thetai2, &_thetai3, &_igrid,
                      &_pme_grid, &_bsorder, &ainum, &_nall, &nx, &ny, &nz,
                      &a00, &a01, &a02, &a10, &a11, &a12, &a20, &a21, &a22, &nset);

  if (!pme_solve(g,_pme_fft,_pme_qfac,_pme_vfac,false,true)) return false;

  k_pme_fphi_uind.set_size(GX,BX);
  k_pme_fphi_uind.run(&_thetai1, &_thetai2, &_thetai3, &_igrid, &_pme_grid, &_pme_fphi,
                      &_bsorder, &ainum, &nx, &ny, &nz);
  _pme_fphi.update_host(40*ainum,false);
  for (int i=0; i<ainum; i++) {
    for (int m=0; m<10; m++) {
      fphid[i][m]=_pme_fphi[40*i+m];
      fphip[i][m]=_pme_fphi[40*i+10+m];
    }
    for (int m=0; m<20; m++) fphidp[i][m]=_pme_fphi[40*i+20+m];
  }
  return true;
}

// ---------------------------------------------------------------------------
// Reciprocal space forces for one coefficient per atom
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
bool BaseAmoebaT::compute_pme_coeff(const PMEGrid &g, const double *frac, const int *igrid,
                                    double *ev) {
  if (g.order>PME_MAX_ORDER || g.order<4) return false;
  if (!pme_setup(g.nx,g.ny,g.nz,_pme_fft2)) return false;

  int nx=g.nx, ny=g.ny, nz=g.nz;
  const int numel=nx*ny*nz;
  pme_factors(_pme_qfac2,_pme_qfac2_version,g.qfac,numel,g.version);
  if (ev) pme_factors(_pme_vfac2,_pme_vfac2_version,g.vfac,numel,g.version);
  pme_splines(frac,igrid,g.order);

  int ainum=ans->inum();
  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/BX));

  _pme_grid.zero(numel);
  k_pme_grid_coeff.set_size(spread_size(ainum,BX),BX);
  k_pme_grid_coeff.run(&_pme_frac, &_thetai1, &_thetai2, &_thetai3, &_igrid, &_pme_grid,
                       &_bsorder, &ainum, &nx, &ny, &nz);

  if (!pme_solve(g,_pme_fft2,_pme_qfac2,_pme_vfac2,ev!=nullptr,true)) return false;

  // both sides of a pair contribute to the derivative: factor of 2

  numtyp b00=2.0*nx*g.recip[0][0], b01=2.0*ny*g.recip[0][1], b02=2.0*nz*g.recip[0][2];
  numtyp b10=2.0*nx*g.recip[1][0], b11=2.0*ny*g.recip[1][1], b12=2.0*nz*g.recip[1][2];
  numtyp b20=2.0*nx*g.recip[2][0], b21=2.0*ny*g.recip[2][1], b22=2.0*nz*g.recip[2][2];

  k_pme_force_coeff.set_size(GX,BX);
  k_pme_force_coeff.run(&_pme_frac, &_thetai1, &_thetai2, &_thetai3, &_igrid, &_pme_grid,
                        &ans->force, &_bsorder, &ainum, &nx, &ny, &nz,
                        &b00, &b01, &b02, &b10, &b11, &b12, &b20, &b21, &b22);
  if (ev) pme_sum_ev(g,ev);
  return true;
}

// ---------------------------------------------------------------------------
// Reciprocal space and self terms of the mutual field on the device:
//   spread uind and uinp onto the grid, forward FFT, convolution, backward FFT,
//   interpolate the field and add it to _fieldp
// uind and uinp must have been copied to the device by compute_umutual2b(),
//   and the B-spline coefficients by precompute_kspace()
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
bool BaseAmoebaT::compute_umutual1(const int nx, const int ny, const int nz,
                                   const double *qfac, const int qfac_version,
                                   const double a[3][3], const double self, const int nset)
{
  const int numel=nx*ny*nz;
  if (!pme_setup(nx,ny,nz,_pme_fft)) return false;
  pme_factors(_pme_qfac,_pme_qfac_version,qfac,numel,qfac_version);

  int ainum=ans->inum();
  int _nall=atom->nall();
  int ngridx=nx, ngridy=ny, ngridz=nz, ngrid=numel;
  numtyp a00=a[0][0], a01=a[0][1], a02=a[0][2];
  numtyp a10=a[1][0], a11=a[1][1], a12=a[1][2];
  numtyp a20=a[2][0], a21=a[2][1], a22=a[2][2];
  numtyp aself=self;
  int nsets=nset;

  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/BX));
  const int GXgrid=static_cast<int>(ceil(static_cast<double>(numel)/BX));

  _pme_grid.zero(numel);
  k_pme_grid_uind.set_size(spread_size(ainum,BX),BX);
  k_pme_grid_uind.run(&atom->extra, &_thetai1, &_thetai2, &_thetai3, &_igrid,
                      &_pme_grid, &_bsorder, &ainum, &_nall,
                      &ngridx, &ngridy, &ngridz,
                      &a00, &a01, &a02, &a10, &a11, &a12, &a20, &a21, &a22, &nsets);

  bool fft_ok=_pme_fft.compute(&_pme_grid.begin(),true);
  if (fft_ok) {
    k_pme_convolution.set_size(GXgrid,BX);
    k_pme_convolution.run(&_pme_grid, &_pme_qfac, &ngrid);
    fft_ok=_pme_fft.compute(&_pme_grid.begin(),false);
  }
  if (!fft_ok) return pme_fail("FFT on the GPU failed");

  k_pme_field_uind.set_size(GX,BX);
  k_pme_field_uind.run(&atom->extra, &_thetai1, &_thetai2, &_thetai3, &_igrid,
                       &_pme_grid, &_fieldp, &_bsorder, &ainum, &_nall,
                       &ngridx, &ngridy, &ngridz,
                       &a00, &a01, &a02, &a10, &a11, &a12, &a20, &a21, &a22, &aself,
                       &nsets);
  return true;
}

// ---------------------------------------------------------------------------
// Setup the FFT plan: only placeholder for now
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
void BaseAmoebaT::setup_fft(const int /*numel*/, const int /*element_type*/)
{
  // TODO: setting up FFT plan based on the backend (cuFFT or hipFFT)
}

// ---------------------------------------------------------------------------
// Compute FFT on the device: only placeholder for now
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
void BaseAmoebaT::compute_fft1d(void * /*in*/, void * /*out*/,
                                const int /*numel*/, const int /*mode*/)
{
  // TODO: setting up FFT plan based on the backend (cuFFT or hipFFT)
  #if 0 // !defined(USE_OPENCL) && !defined(USE_HIP)
  if (fft_plan_created == false) {
    int m = numel/2;
    cufftPlan1d(&plan, m, CUFFT_Z2Z, 1);
    fft_plan_created = true;
  }

  // n = number of double complex
  int n = numel/2;

  // copy the host array to the device (data)
  UCL_Vector<cufftDoubleComplex,cufftDoubleComplex> data;
  data.alloc(n, *(this->ucl_device), UCL_READ_WRITE, UCL_READ_WRITE);
  int m = 0;
  double* d_in = (double*)in;
  for (int i = 0; i < n; i++) {
    data[i].x = d_in[m];
    data[i].y = d_in[m+1];
    m += 2;
  }
  data.update_device(false);

  // perform the in-place forward FFT

  cufftResult result = cufftExecZ2Z(plan, (cufftDoubleComplex*)&data.device,
    (cufftDoubleComplex*)&data.device, CUFFT_FORWARD);
  if (result != CUFFT_SUCCESS) printf("failed cufft %d\n", result);
  ucl_device->sync();
  data.update_host(false);

  // copy back the data to the host array

  m = 0;
  double* d_out = (double*)out;
  for (int i = 0; i < n; i++) {
    d_out[m] = data[i].x;
    d_out[m+1] = data[i].y;
    m += 2;
  }

  data.clear();
  #endif
}

// ---------------------------------------------------------------------------
// Copy the extra data from host to device
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
void BaseAmoebaT::cast_extra_data(int* amtype, int* amgroup, double** rpole,
                                  double** uind, double** uinp, double* pval) {
  // signal that we need to transfer extra data from the host

  atom->extra_data_unavail();

  int _nall=atom->nall();
  numtyp4 *pextra=reinterpret_cast<numtyp4*>(&(atom->extra[0]));

  int n = 0;
  int nstride = 1; //4;
  if (rpole) {
    for (int i = 0; i < _nall; i++) {
      int idx = n+i*nstride;
      pextra[idx].x = rpole[i][0];
      pextra[idx].y = rpole[i][1];
      pextra[idx].z = rpole[i][2];
      pextra[idx].w = rpole[i][3];
    }

    n += nstride*_nall;
    for (int i = 0; i < _nall; i++) {
      int idx = n+i*nstride;
      pextra[idx].x = rpole[i][4];
      pextra[idx].y = rpole[i][5];
      pextra[idx].z = rpole[i][6];
      pextra[idx].w = rpole[i][8];
    }

    n += nstride*_nall;
    for (int i = 0; i < _nall; i++) {
      int idx = n+i*nstride;
      pextra[idx].x = rpole[i][9];
      pextra[idx].y = rpole[i][12];
      pextra[idx].z = (numtyp)amtype[i];
      pextra[idx].w = (numtyp)amgroup[i];
    }
  } else {
    n += 2*nstride*_nall;
  }

  n += nstride*_nall;
  if (uind) {
    for (int i = 0; i < _nall; i++) {
      int idx = n+i*nstride;
      pextra[idx].x = uind[i][0];
      pextra[idx].y = uind[i][1];
      pextra[idx].z = uind[i][2];
      pextra[idx].w = 0;
    }
  }

  n += nstride*_nall;
  if (uinp) {
    for (int i = 0; i < _nall; i++) {
      int idx = n+i*nstride;
      pextra[idx].x = uinp[i][0];
      pextra[idx].y = uinp[i][1];
      pextra[idx].z = uinp[i][2];
      pextra[idx].w = 0;
    }
  }

  n += nstride*_nall;
  if (pval) {
    for (int i = 0; i < _nall; i++) {
      int idx = n+i*nstride;
      pextra[idx].x = pval[i];
      pextra[idx].y = 0;
      pextra[idx].z = 0;
      pextra[idx].w = 0;
    }
  }
}

// ---------------------------------------------------------------------------
// Compile (load) the kernel strings and set the kernels
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
void BaseAmoebaT::compile_kernels(UCL_Device &dev, const void *pair_str,
                                  const char *kname_multipole,
                                  const char *kname_udirect2b,
                                  const char *kname_umutual2b,
                                  const char *kname_polar,
                                  const char *kname_fphi_uind,
                                  const char *kname_fphi_mpole,
                                  const char *kname_short_nbor,
                                  const char* kname_special15) {
  if (_compiled)
    return;

  delete pair_program;
  pair_program=new UCL_Program(dev);
  std::string oclstring = device->compile_string()+" -DEVFLAG=1";
  pair_program->load_string(pair_str, oclstring.c_str(),nullptr, screen);

  k_multipole.set_function(*pair_program, kname_multipole);
  k_udirect2b.set_function(*pair_program, kname_udirect2b);
  k_umutual2b.set_function(*pair_program, kname_umutual2b);
  k_polar.set_function(*pair_program, kname_polar);
  k_fphi_uind.set_function(*pair_program, kname_fphi_uind);
  k_fphi_mpole.set_function(*pair_program, kname_fphi_mpole);
  k_short_nbor.set_function(*pair_program, kname_short_nbor);
  k_special15.set_function(*pair_program, kname_special15);
  pos_tex.get_texture(*pair_program, "pos_tex");
  q_tex.get_texture(*pair_program, "q_tex");

  #ifdef LAL_AMOEBA_PME
  delete pme_program;
  pme_program=new UCL_Program(dev);
  pme_program->load_string(amoeba_pme, oclstring.c_str(),nullptr, screen);
  k_pme_grid_uind.set_function(*pme_program, "k_pme_grid_uind");
  k_pme_convolution.set_function(*pme_program, "k_pme_convolution");
  k_pme_field_uind.set_function(*pme_program, "k_pme_field_uind");
  k_pme_bspline.set_function(*pme_program, "k_pme_bspline");
  k_pme_grid_mpole.set_function(*pme_program, "k_pme_grid_mpole");
  k_pme_grid_coeff.set_function(*pme_program, "k_pme_grid_coeff");
  k_pme_convolution_ev.set_function(*pme_program, "k_pme_convolution_ev");
  k_pme_fphi_mpole.set_function(*pme_program, "k_pme_fphi_mpole");
  k_pme_fphi_uind.set_function(*pme_program, "k_pme_fphi_uind");
  k_pme_force_coeff.set_function(*pme_program, "k_pme_force_coeff");
  k_pcg_scatter.set_function(*pme_program, "k_pcg_scatter");
  k_pcg_residual.set_function(*pme_program, "k_pcg_residual");
  k_pcg_product.set_function(*pme_program, "k_pcg_product");
  k_pcg_update.set_function(*pme_program, "k_pcg_update");
  k_pcg_norm.set_function(*pme_program, "k_pcg_norm");
  k_pcg_direction.set_function(*pme_program, "k_pcg_direction");
  k_pcg_peek.set_function(*pme_program, "k_pcg_peek");
  k_fmp.set_function(*pme_program, "k_pme_fmp");
  k_mpole_force.set_function(*pme_program, "k_pme_mpole_force");
  k_mpole_field.set_function(*pme_program, "k_pme_mpole_field");
  k_polar_force.set_function(*pme_program, "k_pme_polar_force");
  k_tq_add.set_function(*pme_program, "k_tq_add");
  k_tq_force.set_function(*pme_program, "k_tq_force");
  k_tq_sum.set_function(*pme_program, "k_tq_sum");
  k_rotate_mpole.set_function(*pme_program, "k_rotate_mpole");
  k_pcg_udir.set_function(*pme_program, "k_pcg_udir");
  #endif

  _compiled=true;

  #if defined(USE_OPENCL) && (defined(CL_VERSION_2_1) || defined(CL_VERSION_3_0))
  if (dev.has_subgroup_support()) {
    int mx_subgroup_sz = k_polar.max_subgroup_size(_block_size);
    if (_threads_per_atom > mx_subgroup_sz)
      _threads_per_atom = mx_subgroup_sz;
    device->set_simd_size(mx_subgroup_sz);
  }
  #endif

}

// ---------------------------------------------------------------------------
//  Specify 1-5 neighbors from the current neighbor list
// ---------------------------------------------------------------------------

template <class numtyp, class acctyp>
int BaseAmoebaT::add_onefive_neighbors() {
  // Compute the block size and grid size to keep all cores busy
  const int BX=block_size();
  int GX=static_cast<int>(ceil(static_cast<double>(ans->inum())/
                               (BX/_threads_per_atom)));

  int _nall=atom->nall();
  int ainum=ans->inum();
  int nbor_pitch=nbor->nbor_pitch();

  k_special15.set_size(GX,BX);
  k_special15.run(&nbor->dev_nbor, &_nbor_data->begin(),
                  &atom->dev_tag, &dev_nspecial15, &dev_special15,
                  &ainum, &_nall, &nbor_pitch,
                  &_threads_per_atom);

  return GX;
}

// ---------------------------------------------------------------------------
// Build the short neighbor list, unless the current one has the same cutoff
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void BaseAmoebaT::build_short_nbor(numtyp off2) {
  if (off2==_short_off2) return;
  int ainum=ans->inum();
  int nbor_pitch=nbor->nbor_pitch();
  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/(BX/_threads_per_atom)));
  k_short_nbor.set_size(GX,BX);
  k_short_nbor.run(&atom->x, &nbor->dev_nbor, &_nbor_data->begin(),
                   &dev_short_nbor, &off2, &ainum, &nbor_pitch,
                   &_threads_per_atom);
  _short_off2=off2;
}

// ---------------------------------------------------------------------------
// Allocate the vectors of the induced dipole solver
// After reneighboring, also update what depends on the neighbor lists
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void BaseAmoebaT::solver_setup(const SolverParams &p, const int *owner, const double *pol) {
  int ainum=ans->inum();
  UCL_Device &dev=*ucl_device;

  if (3*p.nset*ainum>(int)_pcg_udir.cols()) {
    const int n=static_cast<int>(static_cast<double>(ainum)*1.10)+1;
    const int n3=3*p.nset*n;
    _pcg_udir.clear();
    _pcg_uind.clear();
    _pcg_poli.clear();
    _pcg_rsd.clear();
    _pcg_zrsd.clear();
    _pcg_conj.clear();
    _pcg_vec.clear();
    _pcg_udir.alloc(n3,dev,UCL_READ_WRITE,UCL_READ_WRITE);
    _pcg_uind.alloc(n3,dev,UCL_READ_WRITE,UCL_READ_WRITE);
    _pcg_poli.alloc(n,dev,UCL_WRITE_ONLY,UCL_READ_ONLY);
    _pcg_rsd.alloc(n3,dev,UCL_READ_WRITE);
    _pcg_zrsd.alloc(n3,dev,UCL_READ_WRITE);
    _pcg_conj.alloc(n3,dev,UCL_READ_WRITE);
    _pcg_vec.alloc(n3,dev,UCL_READ_WRITE);
  }

  if (_solver_lists_avail) return;

  if (!_extra_device) send_owner(owner);

  const double polmin=0.00000001;
  for (int i=0; i<ainum; i++) _pcg_poli[i]=(pol[i]>polmin) ? pol[i] : polmin;
  _pcg_poli.update_device(ainum,false);

  if (p.precond) {
    if (dev_short_nbor.cols()>dev_precond_nbor.cols()) {
      dev_precond_nbor.clear();
      dev_precond_nbor.alloc(dev_short_nbor.cols(),dev,UCL_READ_WRITE);
    }
    int nbor_pitch=nbor->nbor_pitch();
    numtyp off2=p.off2_precond;
    const int BX=block_size();
    const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/(BX/_threads_per_atom)));
    k_short_nbor.set_size(GX,BX);
    k_short_nbor.run(&atom->x, &nbor->dev_nbor,
                           &_nbor_data->begin(), &dev_precond_nbor, &off2, &ainum,
                           &nbor_pitch, &_threads_per_atom);
  }
  _solver_lists_avail=true;
}

// ---------------------------------------------------------------------------
// Copy the index of the owned atom of each atom to the device
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void BaseAmoebaT::send_owner(const int *owner) {
  int _nall=atom->nall();
  if (_nall>(int)_pcg_owner.cols()) {
    _pcg_owner.clear();
    _pcg_owner.alloc(static_cast<int>(static_cast<double>(_nall)*1.10)+1,*(ucl_device),
                     UCL_WRITE_ONLY,UCL_READ_ONLY);
  }
  for (int i=0; i<_nall; i++) _pcg_owner[i]=owner[i];
  _pcg_owner.update_device(_nall,false);
}

// ---------------------------------------------------------------------------
// Mutual field of the dipoles in vec, stored in _fieldp
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
bool BaseAmoebaT::solver_field(const SolverParams &p, UCL_D_Vec<acctyp> &vec) {
  int _nall=atom->nall();
  int ainum=ans->inum();
  int nset=p.nset;
  const int BX=block_size();
  k_pcg_scatter.set_size(static_cast<int>(ceil(static_cast<double>(_nall)/BX)),BX);
  k_pcg_scatter.run(&vec, &_pcg_owner, &atom->extra, &_nall, &ainum, &nset);

  int nbor_pitch=nbor->nbor_pitch();
  k_dipole_field.set_size(static_cast<int>(ceil(static_cast<double>(ainum)/
                                                (BX/_threads_per_atom))),BX);
  k_dipole_field.run(&atom->x, &atom->extra, &nbor->dev_nbor,
                     &_nbor_data->begin(), &dev_short_nbor, &_pair_field,
                     &_fieldp, &ainum, &_nall, &nbor_pitch, &_threads_per_atom);
  return compute_umutual1(p.nx,p.ny,p.nz,p.qfac,p.qfac_version,p.a,p.self,nset);
}

// ---------------------------------------------------------------------------
// Apply the preconditioner to the residual
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void BaseAmoebaT::solver_precond(const SolverParams &p) {
  int ainum=ans->inum();
  int nbor_pitch=nbor->nbor_pitch();
  numtyp udiag=p.udiag;
  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/(BX/_threads_per_atom)));

  k_precond.set_size(GX,BX);
  k_precond.run(&atom->x, &nbor->dev_nbor, &_nbor_data->begin(),
                &dev_precond_nbor, &_pair_precond, &_pcg_owner, &_pcg_poli, &_pcg_rsd,
                &_pcg_zrsd, &ainum, &nbor_pitch, &_threads_per_atom, &udiag);
}

// ---------------------------------------------------------------------------
// Next direction, after iteration iter or the first one with iter = -1
// The kernel also writes the residual of this iteration to the memory of the host,
//   which avoids a copy operation and the waiting time of the device for it
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void BaseAmoebaT::solver_direction(const SolverParams &p, UCL_D_Vec<acctyp> &zrsd,
                                   const int iter) {
  #ifdef LAL_AMOEBA_SOLVER
  int ainum=ans->inum();
  int nset=p.nset, it=iter;
  acctyp *residual=_pcg_residual.begin();
  const int BX=block_size();
  k_pcg_direction.set_size(static_cast<int>(ceil(static_cast<double>(nset*ainum)/BX)),BX);
  k_pcg_direction.run(&zrsd, &_pcg_conj, &_pcg_sum, &residual, &ainum, &nset, &it);
  _pcg_marker.stop();
  #endif
}

// ---------------------------------------------------------------------------
// Conjugate gradient solver for the induced dipoles,
//   see PairAmoebaGPU::induce() and PairHippoGPU::induce()
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
bool BaseAmoebaT::compute_induce(const SolverParams &p, const int *owner, const double *pol,
                                 const int start, double **udir, double **udirp, double **uind,
                                 double **uinp, int &iter, double &eps, double &epsold) {
  #ifndef LAL_AMOEBA_SOLVER
  return false;
  #else
  int ainum=ans->inum();
  if (ainum==0 || _pme_failed || !FFT3d::available()) return false;

  int nset=p.nset;
  double **hdir[2]={udir,udirp};
  double **hind[2]={uind,uinp};

  solver_setup(p,owner,pol);
  _aewald=p.aewald;
  _off2_polar=p.off2_polar;

  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(nset*ainum)/BX));

  if (start==0) {
    for (int m=0; m<nset; m++)
      for (int i=0; i<ainum; i++)
        for (int j=0; j<3; j++) _pcg_udir[3*(m*ainum+i)+j]=hdir[m][i][j];
    _pcg_udir.update_device(3*nset*ainum,true);
  } else solver_direct(p);
  if (start<2) {
    for (int m=0; m<nset; m++)
      for (int i=0; i<ainum; i++)
        for (int j=0; j<3; j++) _pcg_uind[3*(m*ainum+i)+j]=hind[m][i][j];
    _pcg_uind.update_device(3*nset*ainum,true);
  }

  // number of threads for the dot products

  int nsum=static_cast<int>(ceil(1024.0/BX))*BX;
  const int GXsum=nset*nsum/BX;
  const int numsum=8*(p.maxiter+1);
  if (numsum>(int)_pcg_sum.cols()) {
    _pcg_sum.clear();
    _pcg_sum.alloc(numsum,*ucl_device,UCL_READ_WRITE);
  }
  _pcg_sum.zero(numsum);
  if (_pcg_residual.cols()==0) {
    _pcg_residual.alloc(2,*ucl_device,UCL_READ_WRITE);
    _pcg_marker.init(*ucl_device);
  }

  if (!solver_pairs(p)) return false;

  // without the preconditioner, zrsd is the same as rsd

  UCL_D_Vec<acctyp> &zrsd=p.precond ? _pcg_zrsd : _pcg_rsd;

  // initial residual and conjugate vector

  int guess=p.guess ? 1 : 0;
  if (guess && !solver_field(p,_pcg_uind.device)) return false;

  k_pcg_residual.set_size(GX,BX);
  k_pcg_residual.run(&_pcg_udir, &_pcg_uind, &_fieldp, &_pcg_poli, &_pcg_rsd,
                     &ainum, &guess, &nset);
  if (p.precond) solver_precond(p);

  solver_direction(p,zrsd,-1);
  if (!solver_field(p,_pcg_conj)) return false;

  double err=100.0, errold=100.0;
  int niter=0;

  while (true) {
    k_pcg_product.set_size(GXsum,BX);
    k_pcg_product.run(&_pcg_conj, &_fieldp, &_pcg_poli, &_pcg_rsd, &zrsd, &_pcg_vec,
                      &_pcg_sum, &ainum, &nsum, &nset, &niter);
    k_pcg_update.set_size(GX,BX);
    k_pcg_update.run(&_pcg_conj, &_pcg_vec, &_pcg_uind, &_pcg_rsd, &_pcg_sum,
                     &ainum, &nset, &niter);
    if (p.precond) solver_precond(p);
    k_pcg_norm.set_size(GXsum,BX);
    k_pcg_norm.run(&_pcg_rsd, &zrsd, &_pcg_sum, &ainum, &nsum, &nset, &niter);
    solver_direction(p,zrsd,niter);
    niter++;

    // keep the device busy while waiting for the residual: launch the field for the next
    //   iteration, unless this is likely to be the last one.  If it is not needed,
    //   it does no harm, since the direction and its field are not used any more

    const bool next=(niter<_pcg_niter) && (niter<p.maxiter);
    if (next && !solver_field(p,_pcg_conj)) return false;
    _pcg_marker.sync_stop();

    // check the convergence, same criteria as on the host

    const double rr=(nset==2 && _pcg_residual[1]>_pcg_residual[0]) ?
      _pcg_residual[1] : _pcg_residual[0];
    errold=err;
    err=p.scale*sqrt(rr);
    if (err<p.tolerance || err>errold || niter>=p.maxiter) break;
    if (!next && !solver_field(p,_pcg_conj)) return false;
  }
  _pcg_niter=niter;

  acctyp peek=p.peek;
  k_pcg_peek.set_size(GX,BX);
  k_pcg_peek.run(&_pcg_rsd, &_pcg_poli, &_pcg_uind, &ainum, &peek, &nset);

  // leave the dipoles on the device for the polar terms

  if (_extra_device) {
    int _nall=atom->nall();
    k_pcg_scatter.set_size(static_cast<int>(ceil(static_cast<double>(_nall)/BX)),BX);
    k_pcg_scatter.run(&_pcg_uind, &_pcg_owner, &atom->extra, &_nall, &ainum, &nset);
  }

  if (start>0) {
    _pcg_udir.update_host(3*nset*ainum,false);
    for (int m=0; m<nset; m++)
      for (int i=0; i<ainum; i++)
        for (int j=0; j<3; j++) hdir[m][i][j]=_pcg_udir[3*(m*ainum+i)+j];
  }
  _pcg_uind.update_host(3*nset*ainum,false);
  for (int m=0; m<nset; m++)
    for (int i=0; i<ainum; i++)
      for (int j=0; j<3; j++) hind[m][i][j]=_pcg_uind[3*(m*ainum+i)+j];

  iter=niter;
  eps=err;
  epsold=errold;
  return true;
  #endif
}

// ---------------------------------------------------------------------------
// Copy per-atom data to the device, unless rotate_multipoles() has set them there
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void BaseAmoebaT::send_extra(int *amtype, int *amgroup, double **rpole, double **uind,
                        double **uinp, double *pval) {
  if (_extra_device) return;
  cast_extra_data(amtype,amgroup,rpole,uind,uinp,pval);
  atom->add_extra_data();
}

template <class numtyp, class acctyp>
void BaseAmoebaT::update_extra(int *amtype, int *amgroup, double **rpole, double *pval) {
  _extra_device=false;
  send_extra(amtype,amgroup,rpole,nullptr,nullptr,pval);
}

// ---------------------------------------------------------------------------
// Rotate the multipoles to the global frame for owned and ghost atoms
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void BaseAmoebaT::rotate_multipoles(const int version, const int *frame, const double *mpole,
                               const int *owner) {
  int ainum=ans->inum();
  int _nall=atom->nall();
  UCL_Device &dev=*ucl_device;

  if (version!=_tq_frame_version) {
    if (8*ainum>(int)_tq_frame.cols()) {
      const int n=static_cast<int>(static_cast<double>(ainum)*1.10)+1;
      _tq_frame.clear();
      _mpole.clear();
      _tq_frame.alloc(8*n,dev,UCL_WRITE_ONLY,UCL_READ_ONLY);
      _mpole.alloc(16*n,dev,UCL_WRITE_ONLY,UCL_READ_ONLY);
    }
    for (int i=0; i<8*ainum; i++) _tq_frame[i]=frame[i];
    for (int i=0; i<16*ainum; i++) _mpole[i]=mpole[i];
    _tq_frame.update_device(8*ainum,false);
    _mpole.update_device(16*ainum,false);
    send_owner(owner);
    _tq_frame_version=version;
  }

  const int BX=block_size();
  k_rotate_mpole.set_size(static_cast<int>(ceil(static_cast<double>(_nall)/BX)),BX);
  k_rotate_mpole.run(&atom->x, &_tq_frame, &_mpole, &_pcg_owner, &atom->extra,
                     &_nall);
  _extra_device=true;
}

// ---------------------------------------------------------------------------
// Direct field times polarizability, for the solver
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
void BaseAmoebaT::solver_direct(const SolverParams &p) {
  int ainum=ans->inum();
  const int BX=block_size();
  if (_max_tep_size>_max_fieldp_size) {
    _max_fieldp_size=_max_tep_size;
    _fieldp.resize(_max_fieldp_size*6);
  }
  udirect2b(_eflag,_vflag);
  acctyp gscale=1.0/p.felec, self=p.self;
  int nset=p.nset;
  k_pcg_udir.set_size(static_cast<int>(ceil(static_cast<double>(nset*ainum)/BX)),BX);
  k_pcg_udir.run(&atom->extra, &_tq_field, &_fieldp, &_pcg_poli,
                 &_pcg_udir, &_pcg_uind, &ainum, &gscale, &self, &nset);
}

// ---------------------------------------------------------------------------
// Collect the torques of all terms on the device
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
bool BaseAmoebaT::collect_torques(const bool on) {
  _tq_collect=false;
  #ifdef LAL_AMOEBA_SOLVER
  _tq_collect=on && !_pme_failed && FFT3d::available();
  #endif
  _tq_first=true;
  _extra_device=false;
  return _tq_collect;
}

template <class numtyp, class acctyp>
void BaseAmoebaT::finish_torques() {
  if (!_tq_collect) {
    // copy tep from device to host
    _tep.update_host(_max_tep_size*3,false);
    return;
  }

  int ainum=ans->inum();
  if (ainum==0) return;
  if (3*ainum>(int)_tq.cols()) {
    // only grows in the first term of a step, when there is nothing to keep
    _tq.clear();
    _tq.alloc(3*(static_cast<int>(static_cast<double>(ainum)*1.10)+1),*ucl_device,
              UCL_READ_ONLY,UCL_READ_WRITE);
  }

  int first=_tq_first ? 1 : 0;
  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/BX));
  k_tq_add.set_size(GX,BX);
  k_tq_add.run(&_tep, &_tq, &ainum, &first);
  _tq_first=false;
}

template <class numtyp, class acctyp>
void BaseAmoebaT::collected_torques(void **tq_ptr) {
  _tq.update_host(3*ans->inum(),false);
  *tq_ptr=_tq.host.begin();
  _tq_collect=false;
}

// ---------------------------------------------------------------------------
// Reciprocal space part of the multipole term
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
bool BaseAmoebaT::compute_mpole_kspace(const PMEGrid &g, const double *frac, const int *igrid,
                                       const double *mat, const double felec,
                                       const PMEGrid *gmpole, double *evgrid) {
  int ainum=ans->inum();
  if (!_tq_collect || _tq_first || ainum==0) return false;
  if (g.order>PME_MAX_ORDER || g.order<4) return false;
  if (!pme_setup(g.nx,g.ny,g.nz,_pme_fft)) return false;

  UCL_Device &dev=*ucl_device;
  if (10*ainum>(int)_tq_fmp.cols()) {
    const int n=static_cast<int>(static_cast<double>(ainum)*1.10)+1;
    _tq_ev.clear();
    _tq_fmp.clear();
    _tq_fphi.clear();
    _tq_field.clear();
    _tq_ev.alloc(7*n,dev,UCL_READ_WRITE);
    _tq_fmp.alloc(10*n,dev,UCL_READ_WRITE);
    _tq_fphi.alloc(20*n,dev,UCL_READ_WRITE);
    _tq_field.alloc(3*n,dev,UCL_READ_WRITE);
  }

  int nx=g.nx, ny=g.ny, nz=g.nz, _nall=atom->nall();
  const int numel=nx*ny*nz;
  pme_factors(_pme_qfac,_pme_qfac_version,g.qfac,numel,g.version);
  pme_splines(frac,igrid,g.order);

  // pme_splines() waits for the device, so the previous copy has finished

  const int nmat=218;
  if (_tq_mat.cols()==0) _tq_mat.alloc(nmat,dev,UCL_WRITE_ONLY,UCL_READ_ONLY);
  for (int i=0; i<nmat; i++) _tq_mat[i]=mat[i];
  _tq_mat.update_device(nmat,true);

  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/BX));
  int dipole=0, second=0;
  k_fmp.set_size(GX,BX);
  k_fmp.run(&atom->extra, &_tq_mat, &_tq_fmp, &ainum, &_nall, &dipole);

  // with a different Ewald coefficient for the polar term, solve twice for the same multipoles
  // change the forces only after both have succeeded

  UCL_D_Vec<numtyp> *fphi_force=&_tq_fphi;
  if (gmpole) {
    pme_factors(_pme_qfac2,_pme_qfac2_version,gmpole->qfac,numel,gmpole->version);
    if (evgrid) {
      pme_factors(_pme_vfac2,_pme_vfac2_version,gmpole->vfac,numel,gmpole->version);
      pme_factors(_pme_vfac,_pme_vfac_version,g.vfac,numel,g.version);
    }
    pme_resize(_pme_fphi,40*_max_thetai_size,UCL_READ_ONLY,UCL_WRITE_ONLY);
    fphi_force=&_pme_fphi.device;
  }

  for (int m=(gmpole ? 0 : 1); m<2; m++) {
    const PMEGrid &gm=m ? g : *gmpole;
    UCL_Vector<numtyp,numtyp> &qfac=m ? _pme_qfac : _pme_qfac2;
    UCL_Vector<numtyp,numtyp> &vfac=m ? _pme_vfac : _pme_vfac2;
    const bool ev=gmpole && evgrid;

    _pme_grid.zero(numel);
    k_pme_grid_mpole.set_size(spread_size(ainum,BX),BX);
    k_pme_grid_mpole.run(&_tq_fmp, &_thetai1, &_thetai2, &_thetai3, &_igrid, &_pme_grid,
                         &_bsorder, &ainum, &nx, &ny, &nz, &second);

    if (!pme_solve(gm,_pme_fft,qfac,vfac,ev,true)) return false;
    if (ev) pme_sum_ev(gm,&evgrid[7*m]);

    k_pme_fphi_mpole.set_size(GX,BX);
    k_pme_fphi_mpole.run(&_thetai1, &_thetai2, &_thetai3, &_igrid, &_pme_grid,
                         m ? &_tq_fphi : fphi_force, &_bsorder, &ainum, &nx, &ny, &nz);
  }

  numtyp qfelec=felec;
  k_mpole_force.set_size(GX,BX);
  k_mpole_force.run(&atom->extra, &_tq_mat, &_tq_fmp, fphi_force, &ans->force, &_tq,
                    &_tq_ev, &_tq_field, &ainum, &_nall, &qfelec);
  if (gmpole) {
    k_mpole_field.set_size(GX,BX);
    k_mpole_field.run(&_tq_mat, &_tq_fphi, &_tq_field, &ainum, &qfelec);
  }
  return true;
}

// ---------------------------------------------------------------------------
// Reciprocal space part of the polar term, and forces from all torques
// ---------------------------------------------------------------------------
template <class numtyp, class acctyp>
bool BaseAmoebaT::compute_polar_kspace(const PMEGrid &g, const double felec, const double self,
                                       double *evgrid, double *ev, const int nset) {
  int ainum=ans->inum();
  if (!pme_setup(g.nx,g.ny,g.nz,_pme_fft)) return false;

  UCL_Device &dev=*ucl_device;
  int nx=g.nx, ny=g.ny, nz=g.nz, _nall=atom->nall();
  const int numel=nx*ny*nz;
  pme_factors(_pme_qfac,_pme_qfac_version,g.qfac,numel,g.version);
  if (evgrid)
    pme_factors(_pme_vfac,_pme_vfac_version,g.vfac,numel,g.version);
  pme_resize(_pme_fphi,40*_max_thetai_size,UCL_READ_ONLY,UCL_WRITE_ONLY);

  const int BX=block_size();
  const int GX=static_cast<int>(ceil(static_cast<double>(ainum)/BX));

  // potentials of the induced dipoles

  numtyp a00=_tq_mat[200], a01=_tq_mat[201], a02=_tq_mat[202];
  numtyp a10=_tq_mat[203], a11=_tq_mat[204], a12=_tq_mat[205];
  numtyp a20=_tq_mat[206], a21=_tq_mat[207], a22=_tq_mat[208];

  int two=2;
  _pme_grid.zero(numel);
  k_pme_grid_uind.set_size(spread_size(ainum,BX),BX);
  k_pme_grid_uind.run(&atom->extra, &_thetai1, &_thetai2,
                            &_thetai3, &_igrid, &_pme_grid,
                            &_bsorder, &ainum, &_nall, &nx, &ny, &nz,
                            &a00, &a01, &a02, &a10, &a11, &a12, &a20, &a21, &a22, &two);

  if (!pme_solve(g,_pme_fft,_pme_qfac,_pme_vfac,false,true))
    return false;

  k_pme_fphi_uind.set_size(GX,BX);
  k_pme_fphi_uind.run(&_thetai1, &_thetai2, &_thetai3, &_igrid,
                            &_pme_grid, &_pme_fphi, &_bsorder, &ainum,
                            &nx, &ny, &nz);

  // forces on the atoms, and forces from all torques

  numtyp qfelec=felec, qself=self;
  k_polar_force.set_size(GX,BX);
  k_polar_force.run(&atom->extra, &_tq_mat, &_tq_fmp, &_tq_fphi, &_pme_fphi,
                    &ans->force, &_tq, &_tq_ev, &ainum, &_nall, &qfelec, &qself);

  k_tq_force.set_size(GX,BX);
  k_tq_force.run(&atom->x, &_tq_frame, &_tq, &ans->force, &_tq_ev, &ainum);

  ans->copy_answers(_eflag_in,_vflag_in,_eatom,_vatom,_red_blocks);
  device->add_ans_object(ans);

  const int GXsum=static_cast<int>(ceil(1024.0/BX));
  int nsum=GXsum*BX;
  if (_tq_sum.cols()==0) _tq_sum.alloc(7*nsum,dev,UCL_READ_ONLY,UCL_WRITE_ONLY);
  k_tq_sum.set_size(GXsum,BX);
  k_tq_sum.run(&_tq_ev, &_tq_sum, &ainum, &nsum);

  // virial of the multipoles and induced dipoles on the grid

  if (evgrid) {
    int dipole=1, second=0;
    k_fmp.set_size(GX,BX);
    k_fmp.run(&atom->extra, &_tq_mat, &_tq_fmp, &ainum, &_nall, &dipole);
    _pme_grid.zero(numel);
    k_pme_grid_mpole.set_size(spread_size(ainum,BX),BX);
    k_pme_grid_mpole.run(&_tq_fmp, &_thetai1, &_thetai2, &_thetai3,
                               &_igrid, &_pme_grid, &_bsorder, &ainum,
                               &nx, &ny, &nz, &second);
    if (nset==2) {
      // the multipoles with uinp are on the real part, and those with uind on the imaginary part
      dipole=2;
      second=1;
      k_fmp.run(&atom->extra, &_tq_mat, &_tq_fmp, &ainum, &_nall, &dipole);
      k_pme_grid_mpole.run(&_tq_fmp, &_thetai1, &_thetai2, &_thetai3, &_igrid, &_pme_grid,
                           &_bsorder, &ainum, &nx, &ny, &nz, &second);
    }
    if (!pme_solve(g,_pme_fft,_pme_qfac,_pme_vfac,true,false,nset==2))
      return false;
    pme_sum_ev(g,evgrid);
  }

  _tq_sum.update_host(7*nsum,false);
  for (int k=0; k<7; k++) ev[k]=0.0;
  for (int i=0; i<nsum; i++)
    for (int k=0; k<7; k++) ev[k]+=_tq_sum[7*i+k];
  return true;
}

template class BaseAmoeba<PRECISION,ACC_PRECISION>;

// member templates for double and single precision FFT grids on the host

template void BaseAmoeba<PRECISION,ACC_PRECISION>::compute_fphi_uind<double>(double ****, void **,
                                                                             void **, void **);
template void BaseAmoeba<PRECISION,ACC_PRECISION>::compute_fphi_uind<float>(float ****, void **,
                                                                            void **, void **);
template void BaseAmoeba<PRECISION,ACC_PRECISION>::compute_fphi_mpole<double>(double ***, void **,
                                                                              const double);
template void BaseAmoeba<PRECISION,ACC_PRECISION>::compute_fphi_mpole<float>(float ***, void **,
                                                                             const double);
}
