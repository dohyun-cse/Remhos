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
inline real_t kkt_res(const BlockVector &x,
                      const BlockVector &xmin, const BlockVector &xmax,
                      const BlockVector &g, const real_t tol=1e-10)
{
   real_t res = 0.0;
   for (int iblock = 0; iblock < x.NumBlocks(); iblock++)
   {
      const Vector &x_block = x.GetBlock(iblock);
      const Vector &xmin_block = xmin.GetBlock(iblock);
      const Vector &xmax_block = xmax.GetBlock(iblock);
      const Vector &g_block = g.GetBlock(iblock);
      if (xmin_block.Size() == 0)
      {
         for (auto &gval : g_block)
         {
            res += std::min(abs(gval), 1.0);
         }
         continue;
      }
      for (int i = 0; i < x_block.Size(); i++)
      {
         real_t gval = g_block[i];
         if (x_block[i] < xmin_block[i] + tol && g_block[i] > 0.0)
         {
            gval = 0.0;
         }
         if (x_block[i] > xmax_block[i] - tol && g_block[i] < 0.0)
         {
            gval = 0.0;
         }
         res += std::min(abs(gval), 1.0);
      }
   }
   return res;
}

inline std::vector<FiniteElementSpace*> par2normal(
   std::vector<ParFiniteElementSpace*> &par_spaces)
{
   std::vector<FiniteElementSpace*> fespaces(0);
   for (auto &p : par_spaces) { fespaces.push_back(p); }
   return fespaces;
}


template <typename T>
inline std::vector<T*> ToRawPtrVector(const std::vector<std::unique_ptr<T>> &v)
{
   std::vector<T*> raw_ptrs;
   for (const auto &ptr : v) { raw_ptrs.push_back(ptr.get()); }
   return raw_ptrs;
}

inline std::vector<Vector*> ToRawPtrVector(const std::vector<Vector> &v)
{
   std::vector<Vector*> raw_ptrs;
   for (const auto &vec : v) { raw_ptrs.push_back(const_cast<Vector*>(&vec)); }
   return raw_ptrs;
}

// Extract a single component from a vector-valued QuadratureFunction
inline void VecQF2QF(const QuadratureFunction &qf_vec,
                     const int comp,
                     QuadratureFunction &qf)
{
   MFEM_VERIFY(qf_vec.GetSpace() == qf.GetSpace(),
               "QuadratureFunction spaces do not match.");
   MFEM_VERIFY(qf_vec.GetVDim() > comp,
               "QuadratureFunction dimension is smaller than component index.");
   MFEM_VERIFY(qf.GetVDim() == 1,
               "QuadratureFunction vector dimension is not 1.");
   const int dim = qf_vec.GetVDim();
   const int N = qf_vec.GetSpace()->GetSize();
   const real_t *qf_vec_data = qf_vec.GetData();
   real_t *qf_data = qf.GetData();
   for (int i=comp, j=0; j<N; i+=dim, j++)
   {
      qf_data[j] = qf_vec_data[i];
   }
}

// Set a single component of a vector-valued QuadratureFunction
inline void QF2VecQF(const QuadratureFunction &qf,
                     const int comp,
                     QuadratureFunction &qf_vec)
{
   MFEM_VERIFY(qf_vec.GetSpace() == qf.GetSpace(),
               "QuadratureFunction spaces do not match.");
   MFEM_VERIFY(qf_vec.GetVDim() > comp,
               "QuadratureFunction dimension is smaller than component index.");
   MFEM_VERIFY(qf.GetVDim() == 1,
               "QuadratureFunction vector dimension is not 1.");
   const int dim = qf_vec.GetVDim();
   const int N = qf_vec.GetSpace()->GetSize();
   real_t *qf_vec_data = qf_vec.GetData();
   const real_t *qf_data = qf.GetData();
   for (int i=comp, j=0; j<N; i+=dim, j++)
   {
      qf_vec_data[i] = qf_data[j];
   }
}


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
   void Mult(const Vector &x, Vector &y) const override
   {
      y.SetSize(height);
      M->Mult(x, y);
   }

   // y = M^{-1}*x
   virtual void Riesz(const Vector &x, Vector &y) const
   {
      y.SetSize(height);
      M_inv->Mult(x, y);
   }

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
   virtual real_t DistanceTo(const Vector &x, const Vector &y) const
   {
      return std::sqrt(DistanceSquaredTo(x, y));
   }
};


namespace remap
{
/// @brief A collection of conservative quantities that are considered in remap problems.

/// @brief int eta dx
inline real_t volume_f(const Vector &u) { return u[0]; }
inline void volume_df(const Vector &u, Vector &grad_u)
{
   grad_u.SetSize(u.Size()); grad_u = 0.0;
   grad_u[0] = 1.0;
}

/// @brief int eta * rho dx
inline real_t mass_f(const Vector &u) { return u[0]*u[1]; }
inline void mass_df(const Vector &u, Vector &grad_u)
{
   grad_u.SetSize(u.Size()); grad_u = 0.0;
   grad_u[0] = u[1];
   grad_u[1] = u[0];
}

/// @brief int eta * rho * e dx
inline real_t potential_f(const Vector &u) { return u[0]*u[1]*u[2]; }
inline void potential_df(const Vector &u, Vector &grad_u)
{
   grad_u.SetSize(u.Size()); grad_u = 0.0;
   grad_u[0] = u[1]*u[2];
   grad_u[1] = u[0]*u[2];
   grad_u[2] = u[0]*u[1];

}

/// @brief int eta * rho * e + 0.5 * eta * rho * |v|^2 dx
inline real_t energy_f(const Vector &u)
{
   MFEM_ASSERT(u.Size() > 3,
               "energy_f: Energy functional requires at least 4 components: [eta, rho, e, v1, v2, ...]");
   real_t energy = u[2];
   for (int i=3; i<u.Size(); i++) { energy += u[i]*u[i]*0.5; }
   return u[0]*u[1]*energy;
}
inline void energy_df(const Vector &u, Vector &grad_u)
{
   MFEM_ASSERT(u.Size() > 3,
               "energy_df: Energy functional requires at least 4 components: [eta, rho, e, v1, v2, ...]");
   grad_u.SetSize(u.Size()); grad_u = 0.0;
   real_t potential = u[2];
   real_t kinetic_energy = 0.0;
   for (int i=3; i<u.Size(); i++) { kinetic_energy += u[i]*u[i]*0.5; }
   real_t energy = potential + kinetic_energy;
   real_t mass = u[0]*u[1];
   grad_u[0] = u[1]*energy;
   grad_u[1] = u[0]*energy;
   grad_u[2] = u[0]*u[1];
   for (int i=3; i<u.Size(); i++)
   {
      grad_u[i] = mass*u[i];
   }
}

/// @brief int eta * rho * v[comp] dx
inline real_t momentum_f(const Vector &u, const int comp)
{
   MFEM_ASSERT(u.Size() > 3,
               "momentum_f: Momentum functional requires at least 4 components: [eta, rho, e, v1, v2, ...]");
   return u[0]*u[1]*u[3+comp];
}
inline void momentum_df(const Vector &u, Vector &grad_u, const int comp)
{
   MFEM_ASSERT(u.Size() > 3,
               "momentum_df: Momentum functional requires at least 4 components: [eta, rho, e, v1, v2, ...]");
   grad_u.SetSize(u.Size()); grad_u = 0.0;
   grad_u[0] = u[1]*u[3+comp];
   grad_u[1] = u[0]*u[3+comp];
   grad_u[3+comp] = u[0]*u[1];
}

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
   real_t Eval(ElementTransformation &T, const IntegrationPoint &ip)
   {
      return F(GridFunctionCoefficient::Eval(T, ip), T, ip);
   }
};

} // namespace mfem

#endif // MFEM_REMAP_HPP
