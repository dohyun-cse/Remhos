#ifndef REMAP_DYKSTRA_HPP
#define REMAP_DYKSTRA_HPP

#include "mfem.hpp"
#include "remap.hpp"
#include "legendre.hpp"
#include <vector>

namespace mfem
{

inline real_t allreduce(MPI_Comm comm, real_t val, MPI_Op op)
{
   real_t recv;
   MPI_Allreduce(&val, &recv, 1, MPITypeMap<real_t>::mpi_type, op, comm);
   return recv;
}

// MPI-global Euclidean inner product of two distributed vectors.
inline real_t GlobalDot(MPI_Comm comm, const Vector &a, const Vector &b)
{
   return allreduce(comm, a * b, MPI_SUM);
}

// Anderson acceleration (type II, Walker-Ni difference form) for a fixed-point
// iteration x <- G(x). Given the current iterate x_k and g_k = G(x_k), Step()
// returns the accelerated iterate, mixing the last m residual/iterate
// differences by solving a small regularized least-squares problem. Inner
// products are MPI-reduced, so it works on distributed vectors. History is
// cleared by Restart() (e.g. when a safeguard rejects the step).
class AndersonAccelerator
{
   MPI_Comm comm;
   int m;             // window (max stored differences)
   real_t beta;       // relaxation (1.0 = no damping)
   real_t reg;        // relative Tikhonov regularization of the normal matrix
   std::vector<Vector> dF, dG; // columns Delta f_i, Delta g_i (newest at back)
   Vector f_prev, g_prev;
   bool have_prev = false;
public:
   AndersonAccelerator(MPI_Comm comm_, int m_, real_t beta_ = 1.0,
                       real_t reg_ = 1e-12)
      : comm(comm_), m(m_), beta(beta_), reg(reg_) { }
   void Restart() { dF.clear(); dG.clear(); have_prev = false; }
   // x_next = accelerated update from x_k and g_k = G(x_k).
   void Step(const Vector &x_k, const Vector &g_k, Vector &x_next);
};


/// Dykstra projection with Bregman divergence, as an OptimizationSolver.
///
/// Projects x0 onto the equality constraints of the problem, in the Bregman
/// divergence of the Fermi-Dirac entropy of the field bounds. The objective is
/// not evaluated: @a mass gives the metric, and must match the problem's
/// objective, M (x - x0), in field order. All fields must have bounds.
class Dykstra : public OptimizationSolver
{
   MPI_Comm comm = MPI_COMM_NULL;
   MassOperator &mass;
   Vector xmin, xmax, target;
   std::unique_ptr<PointwiseFermiDirac> legendre;
   Array<int> field_offsets;
   real_t tol;
   int max_iter;

   Array<int> sum_to_one_fields;
   Array<int> sum_to_one_idx_start;
   int sum_to_one_block_size = 0;

   // Anderson acceleration of the outer fixed-point loop. Disabled when
   // anderson_window == 0. The accelerated state is the full Dykstra state
   // (psi and all correction vectors q_i); every AA step is safeguarded
   // against the plain sweep, so it can only help.
   int    anderson_window    = 5;
   real_t anderson_beta      = 1.0;
   bool   anderson_safeguard = true;
   // Accelerate the full state (psi + all q_i) vs. psi only. Psi alone controls
   // the constraint residual through MapLatent; the q_i keep adjusting at
   // convergence, so including them makes AA chase the wrong residual.
   bool   anderson_full_state = false;

public:
   Dykstra(MPI_Comm comm, MassOperator &mass, real_t tol=1e-10,
           int max_iter=1000)
      : OptimizationSolver(comm), comm(comm), mass(mass)
      , tol(tol), max_iter(max_iter) { }
   void SetAbsTol(real_t tol) { this->tol = tol; }
   void SetMaxIter(int max_iter) { this->max_iter = max_iter; }
   /// Enforce sum_k x_k = 1 pointwise over @a fields, which have equal sizes.
   void EnforceSumToOne(const Array<int> &fields) { sum_to_one_fields = fields; }

   // Enable Anderson acceleration with the given window (0 disables it).
   void SetAndersonAcceleration(int window, real_t beta = 1.0,
                                bool safeguard = true)
   {
      anderson_window    = window;
      anderson_beta      = beta;
      anderson_safeguard = safeguard;
   }

   void SetOptimizationProblem(const OptimizationProblem &prob) override;

   // Dykstra projection with Bregman divergence
   // At each iteration, we project onto the tangent plane of each constraint
   // psi_k = inv_sigmoid(Project_{k mod N}(sigmoid(psi_{k-1} + q_{k mod N})))
   // q_{k mod N} = psi_{k-1} + q_{k - N mod N} - psi_k
   // where Project_k is the projection onto the k-th constraint (tangent plane)
   void Mult(const Vector &x0, Vector &x) const override;
private:
   // c_i(x) - target_i

   // max |sum_k x_k - 1| over the sum-to-one fields; 0 without them
   real_t SumViolation(const Vector &x) const;

   void ProjectSumToOne(Vector &psi, Vector &qi) const;

   void Project(Vector &psi, const Vector &grad, const real_t targ,
                Vector &psi_aux, Vector &projected_x) const;

   void MapLatent(const Vector &psi_, Vector &x_) const
   { legendre->gradinv(psi_, x_); }

   void MapPrimal(const Vector &x_, Vector &psi_) const
   { legendre->grad(x_, psi_); }
};

} // namespace mfem

#endif // REMAP_DYKSTRA_HPP
