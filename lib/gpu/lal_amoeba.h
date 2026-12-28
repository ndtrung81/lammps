/***************************************************************************
                                  amoeba.h
                             -------------------
                          Trung Dac Nguyen (Northwestern)

  Class for acceleration of the amoeba pair style.

 __________________________________________________________________________
    This file is part of the LAMMPS Accelerator Library (LAMMPS_AL)
 __________________________________________________________________________

    begin                :
    email                : trung.nguyen@northwestern.edu
 ***************************************************************************/

#ifndef LAL_AMOEBA_H
#define LAL_AMOEBA_H

#include "lal_base_amoeba.h"

namespace LAMMPS_AL {

template <class numtyp, class acctyp>
class Amoeba : public BaseAmoeba<numtyp, acctyp> {
 public:
  Amoeba();
  ~Amoeba();

  /// Clear any previous data and set up for a new LAMMPS run
  /** \param max_nbors initial number of rows in the neighbor matrix
    * \param cell_size cutoff + skin
    *
    * Returns:
    * -  0 if successful
    * - -1 if fix gpu not found
    * - -3 if there is an out of memory error
    * - -4 if the GPU library was not compiled for GPU
    * - -5 Double precision is not supported on card **/
  int init(const int ntypes, const int max_amtype, const int max_amclass,
           const double *host_pdamp, const double *host_thole,
           const double *host_dirdamp, const int *host_amtype2class,
           const double *host_special_hal,
           const double *host_special_repel,
           const double *host_special_disp,
           const double *host_special_mpole,
           const double *host_special_polar_wscale,
           const double *host_special_polar_piscale,
           const double *host_special_polar_pscale,
           const double *host_csix, const double *host_adisp,
           const int n_amclass, double **host_radmin, double **host_epsilon,
           double **host_radmin4, double **host_epsilon4,
           const int nlocal, const int nall, const int max_nbors,
           const int maxspecial, const int maxspecial15, const double cell_size,
           FILE *_screen,
           const double polar_dscale, const double polar_uscale);

  /// Clear all host and device data
  /** \note This is called at the beginning of the init() routine **/
  void clear();

  /// Compute the buffered 14-7 term
  /** \param host_xred positions with the hydrogens moved towards their heavy atoms
    * \param off2 square of the cutoff
    * \param cut2 square of the distance where the switching function starts
    * \param ev energy and 6 virial components, 0 if not requested
    * \param fred_ptr forces on the reduced positions of the local atoms, 3 per atom **/
  void compute_hal(const int nall, double **host_xred, const int *host_amtype,
                   const int *host_amtype2class, const bool eflag, const bool vflag,
                   const double dhal, const double ghal, const double off2,
                   const double cut2, double *ev, void **fred_ptr);

  /// Returns memory usage on device per atom
  int bytes_per_atom(const int max_nbors) const;

  /// Total host memory used by library for pair style
  double host_memory_usage() const;

  // --------------------------- TYPE DATA --------------------------

  /// pdamp = coeff_amtype.x; thole = coeff_amtype.y;
  /// dirdamp = coeff_amtype.z; amtype2class = coeff_amtype.w
  UCL_D_Vec<numtyp4> coeff_amtype;
  /// csix = coeff_amclass.x; adisp = coeff_amclass.y;
  UCL_D_Vec<numtyp4> coeff_amclass;
  /// radmin = coeff_hal.x; epsilon = coeff_hal.y; radmin4 = coeff_hal.z;
  /// epsilon4 = coeff_hal.w; for each pair of classes
  UCL_D_Vec<numtyp4> coeff_hal;
  /// Special amoeba values [0-4]:
  ///   sp_amoeba.x = special_hal
  ///   sp_amoeba.y = special_polar_pscale,
  ///   sp_amoeba.z = special_polar_piscale
  ///   sp_amoeba.w = special_mpole
  UCL_D_Vec<numtyp4> sp_amoeba;

  /// If atom type constants fit in shared memory, use fast kernels
  bool shared_types;

  /// Number of atom types
  int _lj_types;

  /// Number of atom classes + 1
  int _nclass;

  /// Reduced positions and classes, and the forces, energy, and virial of the hal term
  UCL_Vector<numtyp4,numtyp4> _xred;
  UCL_Vector<acctyp,acctyp> _fred, _ev_hal;

  UCL_Kernel k_hal;

  numtyp _polar_dscale, _polar_uscale;
  numtyp _qqrd2e;

 protected:
  bool _allocated;
  int multipole_real(const int eflag, const int vflag);
  int udirect2b(const int eflag, const int vflag);
  int umutual2b(const int eflag, const int vflag);
  int polar_real(const int eflag, const int vflag);
  bool solver_pairs(const typename BaseAmoeba<numtyp,acctyp>::SolverParams &p);

};

}

#endif
