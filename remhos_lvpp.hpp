#ifndef REMHOS_LVPP_HPP
#define REMHOS_LVPP_HPP
#include "mfem.hpp"
#include "remap_dykstra.hpp"
#include "remap_response.hpp"
#include <vector>

namespace mfem
{

namespace remap
{
/// @brief Conservation functionals in the (eta, rho, p, v) variables, i.e. with
/// the specific internal energy e replaced by the pressure p = gm1*rho*e.
/// The pointwise argument is u = [eta, rho, p, v_1, ..., v_dim].
///
/// These mirror remap::potential_f / remap::energy_f via eta*rho*e = eta*p/gm1;
/// the internal energy becomes bilinear in (eta, p) instead of trilinear.

/// @brief int eta * p / gm1 dx  (internal energy)
inline real_t p_potential_f(const Vector &u, real_t gm1)
{ return u[0]*u[2] / gm1; }
inline void p_potential_df(const Vector &u, Vector &grad_u, real_t gm1)
{
   grad_u.SetSize(u.Size()); grad_u = 0.0;
   grad_u[0] = u[2] / gm1;
   grad_u[2] = u[0] / gm1;
}

/// @brief int eta * p + 0.5 * eta * rho * |v|^2 dx  (total energy)
inline real_t p_energy_f(const Vector &u, real_t gm1)
{
   MFEM_ASSERT(u.Size() > 3,
               "p_energy_f requires at least 4 components: [eta, rho, p, v1, ...]");
   real_t kinetic = 0.0;
   for (int i = 3; i < u.Size(); i++) { kinetic += u[i]*u[i]*0.5; }
   return u[0]*u[2]/gm1 + u[0]*u[1]*kinetic;
}
inline void p_energy_df(const Vector &u, Vector &grad_u, real_t gm1)
{
   MFEM_ASSERT(u.Size() > 3,
               "p_energy_df requires at least 4 components: [eta, rho, p, v1, ...]");
   grad_u.SetSize(u.Size()); grad_u = 0.0;
   real_t kinetic = 0.0;
   for (int i = 3; i < u.Size(); i++) { kinetic += u[i]*u[i]*0.5; }
   grad_u[0] = u[2]/gm1 + u[1]*kinetic;
   grad_u[1] = u[0]*kinetic;
   grad_u[2] = u[0]/gm1;
   const real_t mass = u[0]*u[1];
   for (int i = 3; i < u.Size(); i++) { grad_u[i] = mass*u[i]; }
}
} // namespace remap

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
   const int num_vel;                // dim if remap_v, else 0
   const int per_mat;                // per material in Solve: [eta, rho, e, v]
   // Fields of the problem: per material (eta, rho, p), the shared velocity
   // components, then e per material. Stage 1 is the leading fields and stage
   // 2 the trailing ones, so each is a contiguous part of the state.
   // (eta_k, rho_k, p_k) = 3k, 3k+1, 3k+2; v_d = iv + d; e_k = ie + k
   const int iv, ie;
   std::vector<ParFiniteElementSpace*> fes;

   /// Stage 1: project (eta, rho, p, v), the leading fields of @a X.
   void SolveStage1(const OptimizationProblem &prob, const Array<int> &funcs,
                    BlockVector &X, const std::vector<Vector> &p_min,
                    const std::vector<Vector> &p_max);

   /// Stage 2: project e with (eta, rho, v) frozen at their stage-1 values.
   /// Sets the energy box in @a lo, @a hi and the target in @a Xt.
   void SolveStage2(const OptimizationProblem &prob, const Array<int> &funcs,
                    BlockVector &X, BlockVector &lo, BlockVector &hi,
                    BlockVector &Xt, const std::vector<Vector> &p_min,
                    const std::vector<Vector> &p_max, const Vector &e_interp);
};

}

#endif // REMHOS_LVPP_HPP
