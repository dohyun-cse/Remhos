#ifndef MFEM_REMAP_HPP
#define MFEM_REMAP_HPP

#include "mfem.hpp"

namespace mfem
{
MFEM_HOST_DEVICE
inline real_t sigmoid(const real_t x)
{
   return x > 0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x));
}

MFEM_HOST_DEVICE
inline real_t sigmoid(const real_t x, const real_t l, const real_t u)
{
   const real_t scale = (u - l);
   return l + scale*sigmoid(x);
}

MFEM_HOST_DEVICE
inline real_t logit(const real_t x)
{
   const real_t x_clamped = std::min(std::max(x, 1e-10), 1.0 - 1e-10);
   return std::log(x_clamped / (1.0 - x_clamped));
}

MFEM_HOST_DEVICE
inline real_t logit(const real_t x, const real_t l, const real_t u)
{
   const real_t scale = (u - l);
   return scale < 1e-08 ? 0.0 : logit((x - l) / scale);
}

MFEM_HOST_DEVICE
inline real_t der_sigmoid(const real_t x)
{
   const real_t s = sigmoid(x);
   return s * (1.0 - s);
}

inline real_t der_sigmoid(const real_t x, const real_t l, const real_t u)
{
   real_t scale = (u - l);
   return scale*der_sigmoid(x);
}
// Mask Gradient g using normal cone conditions:
// g_i = min { g_i, 0 } if x_i < xmin_i - tol
//       max { g_i, 0 } if x_i > xmax_i + tol
//       g_i otherwise
real_t kkt_res(const BlockVector &x,
               const BlockVector &xmin, const BlockVector &xmax,
               const BlockVector &g, const real_t tol=1e-10);

std::vector<FiniteElementSpace*> par2normal(
   std::vector<ParFiniteElementSpace*> &par_spaces);


template <typename T>
inline std::vector<T*> ToRawPtrVector(const std::vector<std::unique_ptr<T>> &v)
{
   std::vector<T*> raw_ptrs;
   for (const auto &ptr : v) { raw_ptrs.push_back(ptr.get()); }
   return raw_ptrs;
}

std::vector<Vector*> ToRawPtrVector(const std::vector<Vector> &v);

// Extract a single component from a vector-valued QuadratureFunction
void VecQF2QF(const QuadratureFunction &qf_vec,
              const int comp,
              QuadratureFunction &qf);

// Set a single component of a vector-valued QuadratureFunction
void QF2VecQF(const QuadratureFunction &qf,
              const int comp,
              QuadratureFunction &qf_vec);


class MassOperator : public Operator
{
private:
   mutable Vector aux, aux2;
   std::unique_ptr<Operator> M;
   std::unique_ptr<Operator> M_inv;
   std::unique_ptr<Solver> M_prec;
#ifdef MFEM_USE_MPI
   Array<HYPRE_BigInt> cols;
   MPI_Comm comm=MPI_COMM_NULL;
#endif
public:
   MassOperator() = default;
   MassOperator(QuadratureSpace &qspace);
   MassOperator(FiniteElementSpace &fespace);

   // y = M*x
   void Mult(const Vector &x, Vector &y) const override;

   // y = M^{-1}*x
   virtual void Riesz(const Vector &x, Vector &y) const;

   // M
   Operator &GetGradient(const Vector &x) const override
   { return *M; }

   // M^{-1}
   const Operator &GetInverse() const { return *M_inv; }

   // z = M*(x-y)
   virtual void MultDiff(const Vector &x, const Vector &y, Vector &z) const;

   // y^T*M*x
   virtual real_t InnerProduct(const Vector &x, const Vector &y) const;

   // ||(x-y)||_M^2 = sqrt((x-y)^T*M*(x-y))^2
   virtual real_t DistanceSquaredTo(const Vector &x, const Vector &y) const;

   // ||(x-y)||_M = sqrt((x-y)^T*M*(x-y))
   virtual real_t DistanceTo(const Vector &x, const Vector &y) const;
};


namespace remap
{
/// @brief A collection of conservative quantities that are considered in remap problems.

/// @brief int eta dx
real_t volume_f(const Vector &u);
void volume_df(const Vector &u, Vector &grad_u);

/// @brief int eta * rho dx
real_t mass_f(const Vector &u);
void mass_df(const Vector &u, Vector &grad_u);

/// @brief int eta * rho * e dx
real_t potential_f(const Vector &u);
void potential_df(const Vector &u, Vector &grad_u);

/// @brief int eta * rho * e + 0.5 * eta * rho * |v|^2 dx
real_t energy_f(const Vector &u);
void energy_df(const Vector &u, Vector &grad_u);

/// @brief int eta * rho * v[comp] dx
real_t momentum_f(const Vector &u, const int comp);
void momentum_df(const Vector &u, Vector &grad_u, const int comp);

} // namespace remap

class MappedGridFunctionCoefficient : public GridFunctionCoefficient
{
protected:
   std::function<real_t(const real_t x, ElementTransformation &T, const IntegrationPoint &ip)>
   F;
public:
   MappedGridFunctionCoefficient(GridFunction &gf,
                                 std::function<real_t(const real_t x, ElementTransformation &T, const IntegrationPoint &ip)>
                                 F)
      : GridFunctionCoefficient(&gf), F(F) {}
   real_t Eval(ElementTransformation &T, const IntegrationPoint &ip);
};

} // namespace mfem

#endif // MFEM_REMAP_HPP
