/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(amoeba/gpu,PairAmoebaGPU);
// clang-format on
#else

#ifndef LMP_PAIR_AMOEBA_GPU_H
#define LMP_PAIR_AMOEBA_GPU_H

#include "pair_amoeba.h"

#include <vector>

namespace LAMMPS_NS {

class PairAmoebaGPU : public PairAmoeba {
 public:
  PairAmoebaGPU(LAMMPS *lmp);
  ~PairAmoebaGPU() override;
  void compute(int, int) override;
  void init_style() override;
  double memory_usage() override;

  enum { GPU_FORCE, GPU_NEIGH, GPU_HYB_NEIGH };

  void induce() override;

  void hal() override;
  void multipole_real() override;
  void udirect2b(double **, double **) override;
  void umutual1(double **, double **) override;
  void fphi_uind(FFT_SCALAR ****, double **, double **, double **) override;
  void umutual2b(double **, double **) override;
  void ufield0c(double **, double **) override;
  void polar_real() override;
  void polar_kspace() override;

 private:
  int gpu_mode;
  void *tq_pinned;
  void *fieldp_pinned;
  bool acc_float;
  bool precompute_done;    // true if the data of this time step is on the GPU

  bool gpu_hal_ready;
  bool gpu_repulsion_ready;
  bool gpu_dispersion_real_ready;
  bool gpu_multipole_real_ready;
  bool gpu_udirect2b_ready;
  bool gpu_umutual1_ready;
  bool gpu_fphi_uind_ready;
  bool gpu_umutual2b_ready;
  bool gpu_polar_real_ready;

  // induced dipole solver on the GPU for a single MPI rank

  std::vector<int> solver_owner;     // index of the owned atom for each atom
  std::vector<double> solver_pol;    // polarizability of the owned atoms
  bool solver_owner_current;         // false after reneighboring
  bool solver_owner_valid;           // true if all ghost atoms have an owned atom
  bool find_owners();
  bool induce_gpu(int &, double &, double &);

  void precompute();
  void udirect2b_cpu();

  template <class numtyp> void hal_force(const numtyp *);
  template <class numtyp> void compute_force_from_torque(const numtyp *, double **, double *);
};

}    // namespace LAMMPS_NS
#endif
#endif
