#ifndef REMAP_DYKSTRA_HPP
#define REMAP_DYKSTRA_HPP

#include "mfem.hpp"
#include <memory>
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
// iteration x <- G(x). Given the current iterate x_k and g_k = G(x_k),
// StepMV() returns the accelerated iterate, mixing the last m residual/iterate
// differences by solving a small regularized least-squares problem. The
// iterates may have several blocks; inner products sum over them and are
// MPI-reduced over comm unless it is MPI_COMM_NULL. History is cleared by
// Restart() (e.g. when a safeguard rejects the step).
class AndersonAccelerator
{
   MPI_Comm comm;
   int m;             // window (max stored differences)
   real_t beta;       // relaxation (1.0 = no damping)
   real_t reg;        // relative Tikhonov regularization of the normal matrix
   std::vector<MultiVector> dF, dG; // Delta f_i, Delta g_i; ring buffer
   int count = 0, head = 0; // stored columns, next slot to overwrite
   DenseMatrix gram;        // dF^T dF over the stored columns
   Vector red;              // packed new Gram row and rhs, for one Allreduce
   MultiVector f_k, f_prev, g_prev;
   bool have_prev = false;

public:
   AndersonAccelerator(MPI_Comm comm_, int m_, real_t beta_ = 1.0,
                       real_t reg_ = 1e-12)
      : comm(comm_), m(m_), beta(beta_), reg(reg_), dF(m_), dG(m_),
        gram(m_), red(2*m_) { }
   void Restart() { count = head = 0; have_prev = false; }
   // x_next = accelerated update from x_k and g_k = G(x_k).
   void StepMV(const MultiVector &x_k, const MultiVector &g_k,
               MultiVector &x_next);
   // Single-block version of StepMV().
   void Step(const Vector &x_k, const Vector &g_k, Vector &x_next)
   {
      const MultiVector X(x_k), G(g_k);
      MultiVector Y(x_next);
      StepMV(X, G, Y);
   }
};

/** @brief Bregman-Dykstra projection onto the constraints of an
    OptimizationProblem; its objective, if any, is ignored.

    Each bounded field has the mirror map of a scaled Fermi-Dirac entropy on
    its bounds (MapPrimal(), MapDual()); a field without bounds uses the
    identity. Constraints are swept cyclically, each projected onto its
    tangent plane <dc, x> = <dc, x_k> - (c(x_k) - t), t the nearest bound, by
    psi += s R dc with the scalar s from a 1D root find. dc is the dual vector
    from EvalConstraintDerivative(), and R the Riesz map of each field
    (SetRiesz()), e.g. the inverse mass.

    EnforceSumToOne() adds the pointwise set sum_k x_{f_k} = 1 over fields of
    equal size (e.g. volume fractions), projected after each sweep.

    Inputs and outputs concatenate the fields, as in GetFieldSizes(). */
class BregmanDykstra : public OptimizationSolver
{
   int num_fields;
   std::vector<std::shared_ptr<const Operator>> riesz;
   Array<int> field_sizes;
   int max_tangent = 6;
   real_t entropy_tol = 1e-12;

   // Anderson acceleration of the outer sweep (window 0 disables). A step is
   // kept only if it lowers ||c(x) - t|| below the plain sweep's. By default
   // (full_state) the corrections q are mixed, on the fields of each
   // constraint, and psi = psi_0 - sum q, which keeps the limit the Bregman
   // projection of x0; otherwise psi alone is mixed, which drifts from it.
   int aa_window = 5;
   real_t aa_beta = 1.0;
   bool aa_safeguard = true;
   bool aa_full_state = true;

   mutable std::vector<MultiVector> q; // one correction per constraint
   mutable MultiVector psi, psi_prev, psi_aux, dc, grad;

   Array<int> sum_fields;      // fields with sum_k x_k = 1, dofwise
   mutable MultiVector q_sum;  // its correction, one block per sum field
   mutable MultiVector psi0; // initial psi, with Anderson full_state

   /// Global sum_i <a_i, b_i> over the fields.
   real_t DotMV(const MultiVector &a, const MultiVector &b) const;
   /// grad = R dc, field by field; a field without a Riesz map uses identity.
   void ApplyRiesz(const MultiVector &dc, MultiVector &grad) const;
   /** Move psi along grad, psi += s grad, so that <dc, x(psi)> = @a target,
       with x(psi) written to @a x. Returns false if no root is bracketed. */
   bool LineProject(const Array<const Vector*> &lo,
                    const Array<const Vector*> &hi, real_t target,
                    real_t tol, MultiVector &x) const;
   /** Shift psi on the sum fields by -lambda, dofwise, so that the x(psi)
       sum to one. With @a step, psi + q_sum is projected and q_sum is set to
       lambda (the Dykstra step); otherwise psi itself is projected, and with
       @a keep_invariant lambda is added to q_sum. */
   void ProjectSumToOne(const Array<const Vector*> &lo,
                        const Array<const Vector*> &hi, real_t tol,
                        bool step, bool keep_invariant) const;
   /// Global max over the dofs of |sum_k x_k - 1| on the sum fields.
   real_t SumViolation(const MultiVector &x) const;
public:
   BregmanDykstra(int n_fields) : num_fields(n_fields), riesz(n_fields) {}
#ifdef MFEM_USE_MPI
   BregmanDykstra(MPI_Comm comm, int n_fields)
      : OptimizationSolver(comm), num_fields(n_fields), riesz(n_fields) {}
#endif

   /// Riesz map of field @a i, e.g. the inverse mass; owned if @a own.
   void SetRiesz(int i, const Operator *op, bool own = true)
   {
      MFEM_VERIFY(i >= 0 && i < num_fields, "invalid field index");
      if (own) { riesz[i].reset(op); }
      else { riesz[i].reset(op, [](const Operator*) {}); }
   }

   void SetOptimizationProblem(const OptimizationProblem &prob) override
   {
      MFEM_VERIFY(prob.GetFieldSizes().Size() == num_fields,
                  "problem has " << prob.GetFieldSizes().Size()
                  << " fields, expected " << num_fields);
      problem = &prob;
      field_sizes = prob.GetFieldSizes();
   }

   void SetEntropyTol(real_t tol) { entropy_tol = tol; }

   void SetTangentMaxIt(int max_it) { max_tangent = max_it; }

   /// Also enforce sum_k x_{fields[k]} = 1 at every dof; the fields must be
   /// bounded and of equal size.
   void EnforceSumToOne(const Array<int> &fields) { sum_fields = fields; }

   /// Anderson acceleration with window @a m (0 disables) and relaxation
   /// @a beta; see the members above for @a safeguard and @a full_state.
   void SetAndersonAcceleration(int m, real_t beta = 1.0,
                                bool safeguard = true, bool full_state = true)
   {
      aa_window = m; aa_beta = beta;
      aa_safeguard = safeguard; aa_full_state = full_state;
   }

   void Mult(const Vector &xt, Vector &x) const override;

   void MultMV(const MultiVector &x0, MultiVector &x) const override;

   void MapPrimal(const Vector &x, const Vector *lo, const Vector *hi,
                  Vector &psi) const;
   void MapDual(const Vector &psi, const Vector *lo, const Vector *hi,
                Vector &x) const;
};

} // namespace mfem

#endif // REMAP_DYKSTRA_HPP
