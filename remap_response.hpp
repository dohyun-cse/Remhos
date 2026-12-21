#ifndef REMAP_RESPONSE_HPP
#define REMAP_RESPONSE_HPP

#include "remap.hpp"

namespace mfem
{

/// @brief F: (u1, ..., un) |-> int f(u1, u2, ..., un) dx
/// with discrete functions ui, where ui is either a QuadratureFunction or a
/// GridFunction. The input has one block per variable: quadrature point values
/// for a QuadratureFunction, true dofs for a GridFunction.
///
/// User must provide the composition function f and its gradient df,
/// f(const Vector &u)->real_t and
/// df(const Vector &u, const Vector &grad_u)
/// For example, f(u1, u2) = u1 + u2
///   f(const Vector &u) { return u[0] + u[1]; }
///   df(const Vector &u, Vector &grad_u) { grad_u[0] = 1.0, grad_u[1] = 1.0; }
///
/// Derivative() returns [int f_1 v1 dx, ..., int f_n vn dx], where f_i is the
/// derivative of f with respect to u_i. When ui is a QuadratureFunction, vi is
/// just 1. Otherwise, vi is the FE basis function.
class ComposedFunctional : public ResponseFunction
{
   typedef std::function<real_t(const Vector &)> FuncType;
   typedef std::function<void(const Vector &, Vector &)> GradType;
public:
   /// @param f Function f:R^n->R
   /// @param g Gradient df:R^n->R^n
   /// @param qspace A QuadratureSpace defining the quadrature points
   /// @param fes A vector of FiniteElementSpace pointers
   /// @param space_idx Space index, where -1 indicates a QuadratureFunction
   /// and >= 0 indicates a FiniteElementSpace index.
   ComposedFunctional(FuncType f,
                      GradType g,
                      QuadratureSpace &qspace,
                      std::vector<FiniteElementSpace*> fes,
                      const Array<int> space_idx);

   ComposedFunctional(FuncType f,
                      GradType g,
                      QuadratureSpace &qspace,
                      std::vector<ParFiniteElementSpace*> fes,
                      const Array<int> space_idx)
      : ComposedFunctional(f, g, qspace, par2normal(fes), space_idx)
   {}

   void SetFunction(FuncType f, GradType g) { this->f = f; this->df = g; }

   real_t Eval(const MultiVector &x) const override;

   std::shared_ptr<Operator> Derivative() const override { return grad; }

protected:
   mutable FuncType f;
   mutable GradType df;
private:
   class Gradient : public Operator
   {
      const ComposedFunctional &F;
   public:
      Gradient(const ComposedFunctional &F, int n) : Operator(n), F(F) {}
      void MultMV(const MultiVector &x, MultiVector &y) const override;
      void Mult(const Vector &x, Vector &y) const override;
   };

   const Array<int> space_idx; // -1: QF, >= 0: FESpace index
   const int num_vars; // number of variables, i.e., the input size of f

   QuadratureSpace &qspace;
   std::vector<FiniteElementSpace*> fespace;
   mutable std::vector<std::unique_ptr<GridFunction>> gfs;
   mutable std::vector<std::unique_ptr<QuadratureLinearForm>> qlf; // int qf*v

   mutable QuadratureFunction qf; // for integration
   mutable QuadratureFunction
   qf_in; // store input quadrature function vdim = num_vars
   mutable QuadratureFunction
   qf_out; // store output quadrature function vdim = num_vars
   std::shared_ptr<Operator> grad;

   void Initialize();

   // convert evaluation point x to quadrature functions and store in qf_in
   void ProcessX(const MultiVector &x) const;

   // y = [int f_1 v1 dx, ..., int f_n vn dx] at the processed point
   void EvalGradientCurrent(MultiVector &y) const;
};

template <int n>
class ComposedADFunctional : public ComposedFunctional
{
public:
   /// @brief Construct an CompsedFunctional with multiple functions and gradients.
   /// This is useful for evaluating multiple functionals at once.
   /// @param funcs A vector of functions f:R^n->R
   /// @param grads A vector of gradients df:R^n->R^n
   /// @param qspace A QuadratureSpace defining the quadrature points
   /// @param fes A vector of FiniteElementSpace pointers, one for each variable
   /// @param space_idx Space index, where -1 indicates a QuadratureFunction
   /// and >= 0 indicates a FiniteElementSpace index.
   ComposedADFunctional(
      std::function<void(Vector &, ad::ADVectorType&, ad::ADVectorType&)> f,
      QuadratureSpace &qspace,
      std::vector<FiniteElementSpace*> fes,
      const Array<int> space_idx)
      : ComposedFunctional(nullptr, nullptr, qspace, fes, space_idx)
      , funct(f)
      , ad_dummy(0) // dummy vector for AD param
   {
      this->f = [this](const Vector &x)
      {
         ad::ADVectorType ad_x(x);
         ad::ADVectorType y(1);
         this->funct(this->ad_dummy, ad_x, y); return y[0].value;
      };

      VectorFuncAutoDiff<1,n,0> adfunc(this->funct);
      this->df = [this, adfunc](const Vector &x, Vector &grad_x)
      {
         // Vector &xview = const_cast<Vector&>(x);
         Vector &xx = const_cast<Vector&>(x);
         grad_x.SetSize(n);
         DenseMatrix grad_mat(grad_x.GetData(), 1, n);
         adfunc.Jacobian(this->ad_dummy, xx, grad_mat);
      };
   }
private:
   std::function<void(Vector &, ad::ADVectorType&, ad::ADVectorType&)> funct;
   mutable Vector ad_dummy;
};

} // namespace mfem

#endif // REMAP_RESPONSE_HPP
