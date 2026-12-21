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

ComposedFunctional::ComposedFunctional(FuncType f,
                                       GradType g,
                                       QuadratureSpace &qspace,
                                       std::vector<FiniteElementSpace*> fes,
                                       const Array<int> space_idx)
   : ResponseFunction(Array<int>())
   , f(f)
   , df(g)
   , space_idx(space_idx)
   , num_vars(space_idx.Size())
   , qspace(qspace)
   , fespace(fes)
   , gfs(fespace.size())
   , qlf(fespace.size())
   , qf(qspace)
   , qf_in(qspace, space_idx.Size())
   , qf_out(qspace, space_idx.Size())
{
   MFEM_VERIFY(space_idx.Max() < (int)fespace.size() && space_idx.Min() >= -1,
               "CompsedFunctional: Space index out of range.");
   Initialize();
}

real_t ComposedFunctional::Eval(const MultiVector &x) const
{
   ProcessX(x);
   // view of [u1, ..., un] at given quadrature point
   Vector qf_in_view((real_t*)nullptr, num_vars);
   real_t *qf_in_data = qf_in.GetData();

   // integration
   const Vector &w = qspace.GetWeights();
   real_t y0 = 0.0;
   for (int i=0; i<qspace.GetSize(); i++) // for all quadrature points
   {
      // Update viewpoint
      qf_in_view.SetData(qf_in_data + i*num_vars);
      // Evaluate and accumulate with weight
      y0 += f(qf_in_view)*w[i];
   }
   return GlobalSum(y0);
}

void ComposedFunctional::Gradient::MultMV(const MultiVector &x,
                                          MultiVector &y) const
{
   F.ProcessX(x);
   y.SetNumBlocks(F.num_vars);
   F.EvalGradientCurrent(y);
}

void ComposedFunctional::Gradient::Mult(const Vector &x, Vector &y) const
{
   y.SetSize(width);
   const MultiVector X(const_cast<Vector&>(x), F.InputSizes());
   MultiVector Y(y, F.InputSizes());
   MultMV(X, Y);
}

/// Evaluate the derivative of <f, v> = \int f(u1, u2, ..., un) dx
/// That is, y = [int f_i(u1, ..., un) * v1 dx, ..., int f_n(u1, ..., un) * vn dx]
/// where f_i is the derivative of f with respect to u_i.
void ComposedFunctional::EvalGradientCurrent(MultiVector &y) const
{
   Vector qf_in_view((real_t*)nullptr, num_vars);
   Vector qf_out_view((real_t*)nullptr, num_vars);

   // quadrature point evaluation
   for (int qid=0; qid<qspace.GetSize(); qid++)
   {
      qf_in_view.MakeRef(qf_in, qid*num_vars, num_vars);
      qf_out_view.MakeRef(qf_out, qid*num_vars, num_vars);
      df(qf_in_view, qf_out_view);
   }

   // integration
   const Vector &w = qspace.GetWeights();
   for (int vid=0; vid<num_vars; vid++)
   {
      const int sid = space_idx[vid];
      y[vid].SetSize(InputSizes()[vid]);
      // Copy ith component to quadrature function
      VecQF2QF(qf_out, vid, qf);
      if (sid < 0) // QuadratureFunction: scale by weights
      {
         y[vid] = qf;
         y[vid] *= w;
      }
      else // FiniteElementSpace: integrate using QuadratureLinearForm
      {
         qlf[sid]->Mult(qf, y[vid]);
      }
   }
}

void ComposedFunctional::Initialize()
{
#ifdef MFEM_USE_MPI
   // Use the communicator of the parallel spaces, if any
   for (auto &fes : fespace)
   {
      auto pfes = dynamic_cast<ParFiniteElementSpace*>(fes);
      if (pfes) { SetComm(pfes->GetComm()); break; }
   }
#endif

   // for each FESpace, create a GridFunction and QuadratureLinearForm
   for (int sid=0; sid<fespace.size(); sid++)
   {
      MFEM_VERIFY(fespace[sid] != nullptr,
                  "CompsedFunctional::Initialize(): FiniteElementSpace pointer is null at index "
                  << sid);
#ifdef MFEM_USE_MPI
      auto pfes = dynamic_cast<ParFiniteElementSpace*>(fespace[sid]);
      if (pfes)
      {
         gfs[sid] = std::make_unique<ParGridFunction>(pfes);
         qlf[sid] = std::make_unique<QuadratureLinearForm>(qspace, *pfes);
         continue;
      }
#endif
      gfs[sid] = std::make_unique<GridFunction>(fespace[sid]);
      qlf[sid] = std::make_unique<QuadratureLinearForm>(qspace, *fespace[sid]);
   }

   // Size of each input block
   Array<int> sizes(num_vars);
   for (int vid=0; vid<num_vars; vid++)
   {
      const int sid = space_idx[vid];
      sizes[vid] = sid < 0 ? qspace.GetSize() : fespace[sid]->GetTrueVSize();
   }
   SetSizes(sizes);
   grad = std::make_shared<Gradient>(*this, sizes.Sum());
}

// convert evaluation point x to quadrature functions and store in qf_in
void ComposedFunctional::ProcessX(const MultiVector &x) const
{
   MFEM_VERIFY(x.NumBlocks() == num_vars, "ComposedFunctional: wrong input.");
   for (int vid=0; vid<num_vars; vid++)
   {
      const int sid = space_idx[vid];
      if (sid < 0) // QuadratureFunction
      {
         qf = x[vid];
      }
      else // FiniteElementSpace
      {
         // T-Vector to L-Vector to Q-Vector
         gfs[sid]->SetFromTrueDofs(x[vid]);
         qf.ProjectGridFunction(*gfs[sid]);
      }
      // Copy to qf_in. qf_in[i*num_vars + j] = qf[j]
      QF2VecQF(qf, vid, qf_in);
   }
}

} // namespace mfem
