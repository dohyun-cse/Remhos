#ifndef REMHOS_LVPP_HPP
#define REMHOS_LVPP_HPP
#include "mfem.hpp"
#include "remap.hpp"
#include "remap_dykstra.hpp"
#include "remap_response.hpp"
#include <memory>
#include <vector>

namespace mfem
{

/// @brief Report of the stage-2 energy box construction.
struct EnergyBoxReport
{
   real_t max_tighten = 0.0;  ///< largest shrinkage of the DMP box by pressure
   real_t max_clip    =
      0.0;  ///< largest gap when the two intervals do not overlap
   /// Largest distance the issued box reaches outside the DMP box (measured
   /// after widening and the non-negativity clamp), i.e. the energy-bound
   /// relaxation admitted in order to keep the pressure bounded.
   real_t max_dmp_excursion = 0.0;
   /// Largest distance the issued box reaches outside the *pressure* interval,
   /// i.e. the pressure-bound relaxation admitted (only the non-negativity
   /// clamp can produce one; expected to be ~0).
   real_t max_p_excursion = 0.0;
   int    n_empty     = 0;    ///< dofs where the intersection was empty
};

/// @brief Build the stage-2 energy box: the intersection of the energy DMP box
/// with the pressure box converted at fixed density, e = p / (gm1*rho).
///
/// The energy now lives at the quadrature points, next to rho and the pressure
/// box, so the bound is applied pointwise: p_min <= (gamma-1)*rho(x)*e(x) <=
/// p_max at every quadrature point, using that point's own density. This is
/// exact -- no dof-to-quad association is needed.
///
/// When the per-point intersection is empty the pressure bound wins, so e may
/// leave its DMP box.
EnergyBoxReport IntersectEnergyBoxWithPressure(MPI_Comm comm,
                                               const Vector &rho_q,
                                               const Vector &p_min_q,
                                               const Vector &p_max_q,
                                               const Vector &ind_q,
                                               real_t gm1,
                                               real_t ind_tol, real_t rho_tol_rel,
                                               Vector &e_min, Vector &e_max);

/// @brief Two-stage pressure-controlled Bregman remap.
///
/// Stage 1 projects (eta, rho, p, v), i.e. the specific internal energy is
/// replaced by the pressure p, which is then bounded by construction through
/// the Fermi-Dirac generator. The internal energy enters conservation as
/// int eta*p/gm1, the same quantity as int eta*rho*e but only
/// bilinear. No constraint ties (rho, e) to p, so the pressure box constrains a
/// primary variable and cannot make the feasible set empty (which it does when
/// P(rho, e) is bounded directly, since rho, e and 0.4*rho*e are then coupled).
///
/// Stage 2 freezes (eta, rho, v) and projects the energy alone onto the
/// energy-related global conservation law -- a single linear constraint plus a
/// box -- where the box is the intersection of the energy DMP box with the
/// pressure box converted at the frozen density.
///
/// Volume, mass and momentum depend only on (eta, rho, v) and so survive
/// stage 2 untouched; the energy law is enforced by stage 2 itself. All
/// conservation constraints therefore hold at the end.
class TwoStagePressureRemap
{
public:
   struct Options
   {
      Vector gamma_minus_one;   // pressure coefficient per material: p = (g-1) rho e
      real_t atol              = 1e-10;
      int    max_iter          = 100;
      /// Project e toward p/((gamma-1)*rho) from stage 1 rather than toward
      /// the interpolated energy.
      bool   e_target_from_pressure = true;
      /// Indicator threshold below which a point is treated as material-free,
      /// where the pressure bound is neither enforced nor reported.
      real_t ind_tol           = 1e-6;
      /// Density floor, RELATIVE to the largest density present, below which
      /// the pressure bound carries no information about the energy (p = rho*e
      /// is insensitive to e there) and the DMP box is kept.
      real_t rho_tol_rel       = 1e-6;
      /// Anderson-acceleration window for the Dykstra projection (0 disables).
      int    anderson_window   = 5;
      real_t anderson_beta     = 1.0;
   };

   /// @param qspace         final-mesh quadrature space (eta, rho, e, p live here).
   /// @param pfes_v_scalar  final-mesh scalar velocity space (H1).
   /// @param mass_q,mass_h1  matching mass operators, supplied by the caller so
   ///        they are assembled once.
   TwoStagePressureRemap(QuadratureSpace &qspace,
                         ParFiniteElementSpace &pfes_v_scalar,
                         MassOperator &mass_q, MassOperator &mass_h1,
                         int num_materials, int dim, bool remap_v,
                         const Options &opts);

   /// @brief Run both stages.
   ///
   /// All (eta, rho, e, v_0 ... v_{dim-1}) vectors are global T-vectors with
   /// per-material blocks [size_qf, size_qf, size_e, size_v1 x dim].
   ///
   /// @param[in]  x_min,x_max  DMP boxes.
   /// @param[in]  p_min,p_max  pressure box at the quadrature points, per material.
   /// @param[in]  volume_0,mass_0  per-material conservation targets.
   /// @param[in]  energy_0     per-material energy target: the internal energy
   ///                          when remap_v is false, the total energy when true.
   /// @param[in]  moment_0     per-material momentum targets, size num_materials*dim.
   /// @param[in,out] x         interpolated state in, remapped state out.
   void Solve(const Vector &x_min, const Vector &x_max,
              const std::vector<Vector> &p_min,
              const std::vector<Vector> &p_max,
              const Vector &volume_0, const Vector &mass_0,
              const Vector &energy_0, const Vector &moment_0,
              Vector &x);

private:
   QuadratureSpace &qspace;
   ParFiniteElementSpace &pfes_v_scalar;
   MassOperator &mass_q, &mass_h1;
   const int num_materials, dim;
   const bool remap_v;
   const Options opts;
   const int size_qf, size_v1;
   const int n_vel;     // shared velocity fields: dim when remap_v, else 0
   const int per_mat;   // per-material size of the interleaved state

   // Field ids: per material eta, rho, p, e, then the shared velocity.
   int Eta(int k) const { return 4*k; }
   int Rho(int k) const { return 4*k + 1; }
   int P(int k) const { return 4*k + 2; }
   int E(int k) const { return 4*k + 3; }
   int Vel(int d) const { return 4*num_materials + d; }

};

}

#endif // REMHOS_LVPP_HPP
