// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.
//
// This file is part of CEED, a collection of benchmarks, miniapps, software
// libraries and APIs for efficient high-order finite element and spectral
// element discretizations for exascale applications. For more information and
// source code availability see http://github.com/ceed.
//
// The CEED research is supported by the Exascale Computing Project 17-SC-20-SC,
// a collaborative effort of two U.S. Department of Energy organizations (Office
// of Science and the National Nuclear Security Administration) responsible for
// the planning and preparation of a capable exascale ecosystem, including
// software, applications, hardware, advanced system engineering and early
// testbed platforms, in support of the nation's exascale computing imperative.

#include "remap_response.hpp"

namespace mfem
{

QuadratureLinearForm::QuadratureLinearForm(QuadratureSpace &qs,
                                           const FiniteElementSpace &fes)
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

void QuadratureLinearForm::Mult(const Vector &q, Vector &y) const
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

void IntegralFunctionalBase::Interpolate(const MultiVector &X,
                                         MultiVector &Xq_) const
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

void IntegralFunctionalBase::InterpolateTranspose(const MultiVector &DFq_,
                                                  MultiVector &DF) const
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

IntegralFunctionalBase::IntegralFunctionalBase(QuadratureSpace &qs, int n)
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

void IntegralFunctionalBase::SetFESpace(int i, const FiniteElementSpace &fes)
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

void IntegralFunctionalBase::Gradient::Mult(const Vector &x, Vector &y) const
{
   MFEM_VERIFY(x.Size() == width && y.Size() == width, "Wrong size.");
   const MultiVector X(const_cast<Vector&>(x), J.InputSizes());
   MultiVector DF(y, J.InputSizes());
   J.EvalDerivative(X, DF);
   y.SyncMemory(DF[J.NumVariables() - 1]); // the blocks alias y
}

Array<int> IntegralFunctionalBase::QuadratureSizes(const QuadratureSpace &qs,
                                                   int n)
{
   Array<int> sizes(n);
   sizes = qs.GetSize();
   return sizes;
}

real_t IntegralFunctionalBase::Integrate(const Vector &fq) const
{
   return GlobalSum(qspace.GetWeights() * fq);
}

std::shared_ptr<Operator> IntegralFunctionalBase::Derivative() const
{ return std::make_shared<Gradient>(*this); }

} // namespace mfem
