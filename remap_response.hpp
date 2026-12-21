#ifndef REMAP_RESPONSE_HPP
#define REMAP_RESPONSE_HPP

#include "mfem.hpp"
#include <map>
#include <memory>
#include <vector>

namespace mfem
{
/** @brief QuadratureFunction to dual vector, <q, v> = int q v dx.

    Mult() maps quadrature point values to the true-dof dual vector
    y = P^T R^T B^T (w .* q). Scalar spaces, one element type, uniform order. */
class QuadratureLinearForm : public Operator
{
private:
   QuadratureSpace &qspace;
   const Operator *P;     // true dofs -> local dofs, may be null
   const Operator *R;     // local dofs -> element dofs, native ordering
   const DofToQuad *maps; // dense basis at the quadrature points
   mutable Vector E_vec, L_vec;

public:
   QuadratureLinearForm(QuadratureSpace &qs, const FiniteElementSpace &fes)
      : Operator(fes.GetTrueVSize(), qs.GetSize()), qspace(qs)
   {
      const Mesh &mesh = *fes.GetMesh();
      MFEM_VERIFY(&mesh == qs.GetMesh(), "Spaces are on different meshes.");
      MFEM_VERIFY(mesh.GetNumGeometries(mesh.Dimension()) <= 1,
                  "Mixed meshes are not supported.");
      MFEM_VERIFY(fes.GetVDim() == 1, "Only scalar spaces are supported.");
      MFEM_VERIFY(!fes.IsVariableOrder(), "Variable order is not supported.");
      MFEM_VERIFY(fes.FEColl()->GetMapType(mesh.Dimension())
                  == FiniteElement::VALUE, "Only value maps are supported.");
      P = fes.GetProlongationMatrix();
      R = fes.GetElementRestriction(ElementDofOrdering::NATIVE);
      MFEM_VERIFY(R, "The space has no element restriction.");
      maps = &fes.GetTypicalFE()->GetDofToQuad(qs.GetIntRule(0),
                                               DofToQuad::FULL);
      E_vec.SetSize(R->Height());
      E_vec.UseDevice(true);
      L_vec.SetSize(P ? fes.GetVSize() : 0);
      L_vec.UseDevice(true);
   }

   void Mult(const Vector &q, Vector &y) const override
   {
      MFEM_VERIFY(q.Size() == width, "Wrong quadrature vector size.");
      y.SetSize(height);
      const int nd = maps->ndof, nq = maps->nqpt, ne = qspace.GetNE();
      const auto B = Reshape(maps->B.Read(), nq, nd);
      const auto W = Reshape(qspace.GetWeights().Read(), nq, ne);
      const auto Q = Reshape(q.Read(), nq, ne);
      const auto E = Reshape(E_vec.Write(), nd, ne);
      mfem::forall(nd * ne, [=] MFEM_HOST_DEVICE (int k)
      {
         const int e = k / nd, j = k % nd;
         real_t s = 0.0;
         for (int i = 0; i < nq; i++) { s += B(i, j) * W(i, e) * Q(i, e); }
         E(j, e) = s;
      });
      if (P)
      {
         R->MultTranspose(E_vec, L_vec);
         P->MultTranspose(L_vec, y);
      }
      else { R->MultTranspose(E_vec, y); }
   }
};

/** @brief Base for F(u_0,...,u_{n-1}) = int f(u_0,...,u_{n-1}) dx, evaluated
    with the quadrature rule of a QuadratureSpace.

    Handles the n variables: interpolation of the inputs to the quadrature
    points, and the transpose map of pointwise derivatives to dual vectors.
    Derived classes evaluate f and its derivative at the quadrature points.

    Variable i is a quadrature function on the given space (input block:
    quadrature point values), unless SetFESpace(i, fes) makes it a scalar
    finite element function (input block: true dofs).

    Derivative() returns the dual vector: w .* df/du_i for a quadrature
    variable, and the true-dof vector int df/du_i phi_j dx for a finite
    element variable. */
class IntegralFunctionalBase : public ResponseFunction
{
private:
   /// Data relating one finite element space to the quadrature space.
   struct FEData
   {
      const Operator *P;                // true dofs -> local dofs, may be null
      const Operator *R;                // local dofs -> element dofs
      const QuadratureInterpolator *qi; // element dofs -> quadrature points
      Vector L_vec, E_vec;
      std::unique_ptr<QuadratureLinearForm> qlf; // quadrature points -> dual
   };

   class Gradient : public Operator
   {
      const IntegralFunctionalBase &J;
   public:
      Gradient(const IntegralFunctionalBase &J_)
         : Operator(J_.InputSizes().Sum(), J_.InputSizes().Sum()), J(J_) {}
      void MultMV(const MultiVector &X, MultiVector &DF) const override
      { J.EvalDerivative(X, DF); }
      void Mult(const Vector &x, Vector &y) const override
      {
         MFEM_VERIFY(x.Size() == width && y.Size() == width, "Wrong size.");
         const MultiVector X(const_cast<Vector&>(x), J.InputSizes());
         MultiVector DF(y, J.InputSizes());
         J.EvalDerivative(X, DF);
         y.SyncMemory(DF[J.NumVariables() - 1]); // the blocks alias y
      }
   };

   std::vector<const FiniteElementSpace*> fespaces; // null: quadrature
   mutable std::map<const FiniteElementSpace*, FEData> fe_data;

   static Array<int> QuadratureSizes(const QuadratureSpace &qs, int n)
   {
      Array<int> sizes(n);
      sizes = qs.GetSize();
      return sizes;
   }

protected:
   QuadratureSpace &qspace;
   mutable MultiVector Xq, DFq; // variables and derivatives at quadrature
   mutable Vector Fq;           // integrand at quadrature

   /// X -> Xq: the values of all variables at the quadrature points.
   void Interpolate(const MultiVector &X, MultiVector &Xq_) const
   {
      const int n = NumVariables();
      MFEM_VERIFY(X.NumBlocks() == n, "Expected " << n << " input blocks.");
      for (int i = 0; i < n; i++)
      {
         MFEM_VERIFY(X[i].Size() == InputSizes()[i],
                     "Input block " << i << " has the wrong size.");
         if (!fespaces[i]) { Xq_.MakeRef(i, X[i]); continue; }

         FEData &fe = fe_data.at(fespaces[i]);
         if (fe.P) { fe.P->Mult(X[i], fe.L_vec); }
         fe.R->Mult(fe.P ? fe.L_vec : X[i], fe.E_vec);
         fe.qi->Values(fe.E_vec, Xq_[i]);
      }
   }

   /// DFq -> DF: pointwise derivatives to the dual vector of each variable.
   void InterpolateTranspose(const MultiVector &DFq_, MultiVector &DF) const
   {
      const int n = NumVariables();
      DF.SetNumBlocks(n);
      for (int i = 0; i < n; i++)
      {
         if (fespaces[i])
         {
            fe_data.at(fespaces[i]).qlf->Mult(DFq_[i], DF[i]);
            continue;
         }
         DF[i].SetSize(qspace.GetSize());
         const real_t *w = qspace.GetWeights().Read();
         const real_t *dfq = DFq_[i].Read();
         real_t *df = DF[i].Write(true);
         mfem::forall(qspace.GetSize(), [=] MFEM_HOST_DEVICE (int q)
         { df[q] = w[q] * dfq[q]; });
      }
   }

   /// Return sum_q w_q fq_q, summed over all MPI ranks.
   real_t Integrate(const Vector &fq) const
   {
      return GlobalSum(qspace.GetWeights() * fq);
   }

   /// X -> DF, the dual vector of each variable; see Interpolate() and
   /// InterpolateTranspose().
   virtual void EvalDerivative(const MultiVector &X, MultiVector &DF) const = 0;

public:
   /// All @a n variables start as quadrature functions on @a qs.
   IntegralFunctionalBase(QuadratureSpace &qs, int n)
      : ResponseFunction(QuadratureSizes(qs, n)), fespaces(n, nullptr), qspace(qs),
        Xq(n), DFq(QuadratureSizes(qs, n), Device::GetDeviceMemoryType()),
        Fq(qs.GetSize())
   {
      MFEM_VERIFY(n > 0, "The number of variables must be positive.");
      Fq.UseDevice(true);
#ifdef MFEM_USE_MPI
      if (auto *pmesh = dynamic_cast<ParMesh*>(qs.GetMesh()))
      { SetComm(pmesh->GetComm()); }
#endif
   }

   int NumVariables() const { return static_cast<int>(fespaces.size()); }

   /// Make variable @a i a scalar finite element function, given by true dofs.
   void SetFESpace(int i, const FiniteElementSpace &fes)
   {
      MFEM_VERIFY(0 <= i && i < NumVariables(),
                  "Variable " << i << " is out of range.");
      if (fe_data.find(&fes) == fe_data.end())
      {
         FEData &fe = fe_data[&fes];
         // also checks the mesh and that the space is scalar
         fe.qlf = std::make_unique<QuadratureLinearForm>(qspace, fes);
         const bool tensor = UsesTensorBasis(fes);
         fe.P = fes.GetProlongationMatrix();
         fe.R = fes.GetElementRestriction(
                   tensor ? ElementDofOrdering::LEXICOGRAPHIC
                   : ElementDofOrdering::NATIVE);
         fe.qi = fes.GetQuadratureInterpolator(qspace);
         MFEM_VERIFY(fe.R && fe.qi, "Unsupported finite element space.");
         fe.qi->DisableTensorProducts(!tensor);
         fe.qi->SetOutputLayout(QVectorLayout::byNODES);
         fe.L_vec.SetSize(fe.P ? fes.GetVSize() : 0);
         fe.L_vec.UseDevice(true);
         fe.E_vec.SetSize(fe.R->Height());
         fe.E_vec.UseDevice(true);
      }
      fespaces[i] = &fes;

      // Xq[i] now holds data instead of referring to the input block.
      Xq.MakeRef(i, DFq[i], 0, 0);
      Xq[i].SetSize(qspace.GetSize(), Device::GetDeviceMemoryType());

      Array<int> sizes(InputSizes());
      sizes[i] = fes.GetTrueVSize();
      SetSizes(sizes);
   }

   /** @brief The derivative operator; MultMV() maps the input blocks to the
       dual vector blocks. It refers to this functional, which must outlive
       it, and has the input sizes current when it is requested. */
   std::shared_ptr<Operator> Derivative() const override
   { return std::make_shared<Gradient>(*this); }
};

/** @brief IntegralFunctionalBase with the pointwise integrand @a Integrand.

    @a Integrand (f) is trivially copyable, copied into the kernels, and
    provides

        static constexpr int N;
        MFEM_HOST_DEVICE real_t eval(const real_t *x) const;
        MFEM_HOST_DEVICE void derivative(const real_t *x, real_t *dx) const;

    where x holds the N variables at one quadrature point. The functions may
    be static when f has no data. */
template <typename Integrand>
class IntegralFunctional : public IntegralFunctionalBase
{
   static_assert(Integrand::N > 0, "Integrand::N must be positive.");

   Integrand f;

protected:
   void EvalDerivative(const MultiVector &X, MultiVector &DF) const override
   {
      constexpr int n = Integrand::N;
      const Integrand fi = f;
      Interpolate(X, Xq);
      const real_t *x[n];
      real_t *dx[n];
      for (int i = 0; i < n; i++)
      {
         x[i] = std::as_const(Xq)[i].Read();
         dx[i] = DFq[i].Write();
      }
      mfem::forall(qspace.GetSize(), [=] MFEM_HOST_DEVICE (int q)
      {
         real_t xq[n], dxq[n];
         for (int i = 0; i < n; i++) { xq[i] = x[i][q]; }
         fi.derivative(xq, dxq);
         for (int i = 0; i < n; i++) { dx[i][q] = dxq[i]; }
      });
      InterpolateTranspose(DFq, DF);
   }

public:
   IntegralFunctional(QuadratureSpace &qs, const Integrand &f_ = Integrand())
      : IntegralFunctionalBase(qs, Integrand::N), f(f_) {}

   /// Return int f(x_0,...,x_{N-1}) dx, summed over all MPI ranks.
   real_t Eval(const MultiVector &X) const override
   {
      constexpr int n = Integrand::N;
      const Integrand fi = f;
      Interpolate(X, Xq);
      const real_t *x[n];
      for (int i = 0; i < n; i++) { x[i] = std::as_const(Xq)[i].Read(); }
      real_t *fq = Fq.Write();
      mfem::forall(qspace.GetSize(), [=] MFEM_HOST_DEVICE (int q)
      {
         real_t xq[n];
         for (int i = 0; i < n; i++) { xq[i] = x[i][q]; }
         fq[q] = fi.eval(xq);
      });
      return Integrate(Fq);
   }
};

// f(eta) = eta
struct Volume
{
   static constexpr int N = 1;
   MFEM_HOST_DEVICE static real_t eval(const real_t *x)
   { return x[0]; }
   MFEM_HOST_DEVICE static void derivative(const real_t *, real_t *df)
   { df[0] = 1.0; }
};
// f(eta, rho) = eta*rho
struct Mass
{
   static constexpr int N = 2;
   MFEM_HOST_DEVICE static real_t eval(const real_t *x)
   { return x[0]*x[1]; }
   MFEM_HOST_DEVICE static void derivative(const real_t *x, real_t *df)
   { df[0] = x[1]; df[1] = x[0]; }
};
// f(eta, rho, e) = eta*rho*e
struct InternalEnergy
{
   static constexpr int N = 3;
   MFEM_HOST_DEVICE static real_t eval(const real_t *x)
   { return x[0]*x[1]*x[2]; }
   MFEM_HOST_DEVICE static void derivative(const real_t *x, real_t *df)
   { df[0] = x[1]*x[2]; df[1] = x[2]*x[0]; df[2] = x[0]*x[1]; }
};

// f(eta, rho, u) = eta*rho*u
struct DirMomentum
{
   static constexpr int N = 3;
   MFEM_HOST_DEVICE static real_t eval(const real_t *x)
   { return x[0]*x[1]*x[2]; }
   MFEM_HOST_DEVICE static void derivative(const real_t *x, real_t *df)
   { df[0] = x[1]*x[2]; df[1] = x[2]*x[0]; df[2] = x[0]*x[1]; }
};

// f(eta, rho, u1, ..., uDIM) = 0.5*eta*rho* sum_i u_i^2
template<int DIM>
struct KineticEnergy
{
   static_assert(DIM > 0);
   static constexpr int N = 2 + DIM;
   MFEM_HOST_DEVICE static real_t eval(const real_t *x)
   {
      real_t vel_sqrd = 0.0;
      for (int d = 0; d < DIM; d++)
      {
         vel_sqrd += x[2 + d]*x[2 + d];
      }
      return 0.5*x[0]*x[1] * vel_sqrd;
   }

   MFEM_HOST_DEVICE static void derivative(const real_t *x, real_t *df)
   {
      real_t vel_sqrd = 0.0;
      for (int d = 0; d < DIM; d++)
      {
         vel_sqrd += x[2 + d]*x[2 + d];
      }
      df[0] = 0.5*x[1] * vel_sqrd;
      df[1] = 0.5*x[0] * vel_sqrd;
      const real_t density = x[0]*x[1];
      for (int d = 0; d < DIM; d++)
      {
         df[2 + d] = density * x[2 + d];
      }
   }
};

// f(eta, p) = eta*p/gm1, the internal energy with p = gm1*rho*e
struct PressureInternalEnergy
{
   static constexpr int N = 2;
   real_t gm1;
   MFEM_HOST_DEVICE real_t eval(const real_t *x) const
   { return x[0]*x[1]/gm1; }
   MFEM_HOST_DEVICE void derivative(const real_t *x, real_t *df) const
   { df[0] = x[1]/gm1; df[1] = x[0]/gm1; }
};

// f(eta, rho, p, u1, ..., uDIM) = eta*p/gm1 + 0.5*eta*rho*sum_i u_i^2,
// the total energy with p = gm1*rho*e
template<int DIM>
struct PressureTotalEnergy
{
   static_assert(DIM > 0);
   static constexpr int N = 3 + DIM;
   real_t gm1;
   MFEM_HOST_DEVICE real_t eval(const real_t *x) const
   {
      real_t vel_sqrd = 0.0;
      for (int d = 0; d < DIM; d++) { vel_sqrd += x[3 + d]*x[3 + d]; }
      return x[0]*x[2]/gm1 + 0.5*x[0]*x[1]*vel_sqrd;
   }
   MFEM_HOST_DEVICE void derivative(const real_t *x, real_t *df) const
   {
      real_t vel_sqrd = 0.0;
      for (int d = 0; d < DIM; d++) { vel_sqrd += x[3 + d]*x[3 + d]; }
      df[0] = x[2]/gm1 + 0.5*x[1]*vel_sqrd;
      df[1] = 0.5*x[0]*vel_sqrd;
      df[2] = x[0]/gm1;
      const real_t density = x[0]*x[1];
      for (int d = 0; d < DIM; d++) { df[3 + d] = density * x[3 + d]; }
   }
};

// f(eta, rho, e, u1, ..., uDIM) = eta*rho*(e + 0.5*sum_i u_i^2)
template<int DIM>
struct TotalEnergy
{
   static_assert(DIM > 0);
   static constexpr int N = 3 + DIM;
   MFEM_HOST_DEVICE static real_t eval(const real_t *x)
   {
      real_t vel_sqrd = 0.0;
      for (int d = 0; d < DIM; d++)
      {
         vel_sqrd += x[3 + d]*x[3 + d];
      }
      return x[0]*x[1] * (x[2] + 0.5*vel_sqrd);
   }

   MFEM_HOST_DEVICE static void derivative(const real_t *x, real_t *df)
   {
      real_t vel_sqrd = 0.0;
      for (int d = 0; d < DIM; d++)
      {
         vel_sqrd += x[3 + d]*x[3 + d];
      }
      const real_t energy = x[2] + 0.5*vel_sqrd;
      df[0] = x[1] * energy;
      df[1] = x[0] * energy;
      const real_t density = x[0]*x[1];
      df[2] = density;
      for (int d = 0; d < DIM; d++)
      {
         df[3 + d] = density * x[3 + d];
      }
   }
};

}

#endif // REMAP_RESPONSE_HPP
