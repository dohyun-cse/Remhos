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

#include "remap_dykstra.hpp"

#include <limits>

namespace mfem
{

void AndersonAccelerator::Step(const Vector &x_k, const Vector &g_k,
                               Vector &x_next)
{
   const int n = x_k.Size();
   Vector f_k(n);
   subtract(g_k, x_k, f_k);            // f_k = g_k - x_k

   // First call: no history yet, take the plain fixed-point step.
   if (!have_prev)
   {
      x_next = g_k;
      f_prev = f_k; g_prev = g_k;
      have_prev = true;
      return;
   }

   // Append the newest differences, keeping at most m columns.
   {
      Vector df(n), dg(n);
      subtract(f_k, f_prev, df);
      subtract(g_k, g_prev, dg);
      dF.push_back(df); dG.push_back(dg);
      if ((int)dF.size() > m) { dF.erase(dF.begin()); dG.erase(dG.begin()); }
   }
   f_prev = f_k; g_prev = g_k;

   const int mk = (int)dF.size();

   // Regularized normal equations for gamma = argmin || f_k - dF gamma ||:
   //   (dF^T dF + reg*tr I) gamma = dF^T f_k, inner products MPI-reduced.
   DenseMatrix A(mk, mk);
   Vector rhs(mk), gamma(mk);
   for (int i = 0; i < mk; i++)
   {
      rhs(i) = GlobalDot(comm, dF[i], f_k);
      for (int j = i; j < mk; j++)
      {
         const real_t aij = GlobalDot(comm, dF[i], dF[j]);
         A(i, j) = aij; A(j, i) = aij;
      }
   }
   real_t trace = 0.0;
   for (int i = 0; i < mk; i++) { trace += A(i, i); }
   const real_t ridge = reg * (trace / mk + 1e-300);
   for (int i = 0; i < mk; i++) { A(i, i) += ridge; }

   DenseMatrixInverse Ainv(A);
   Ainv.Mult(rhs, gamma);

   // x_next = x_k + beta*f_k - sum_i gamma_i ( dG_i + (beta-1) dF_i ).
   x_next = x_k;
   x_next.Add(beta, f_k);
   for (int i = 0; i < mk; i++)
   {
      x_next.Add(-gamma(i), dG[i]);
      if (beta != 1.0) { x_next.Add(-gamma(i) * (beta - 1.0), dF[i]); }
   }
}

void Dykstra::SetOptimizationProblem(const OptimizationProblem &prob)
{
   MFEM_VERIFY(prob.IsFinalized(), "Dykstra: the problem is not finalized.");
   MFEM_VERIFY(prob.GetNumEqualities() == prob.GetNumConstraints(),
               "Dykstra: only equality constraints are supported.");
   problem = &prob;
   const Array<int> &sizes = prob.GetFieldSizes();
   field_offsets.SetSize(sizes.Size() + 1);
   field_offsets[0] = 0;
   for (int i = 0; i < sizes.Size(); i++)
   {
      field_offsets[i+1] = field_offsets[i] + sizes[i];
   }
   const int N = field_offsets.Last();
   MFEM_VERIFY(mass.Height() == N, "Dykstra: mass and problem sizes differ.");
   xmin.SetSize(N); xmax.SetSize(N);
   for (int i = 0; i < sizes.Size(); i++)
   {
      MFEM_VERIFY(prob.HasFieldBounds(i), "Dykstra: field " << i
                  << " has no bounds.");
      xmin.SetVector(prob.GetFieldLowerBounds(i), field_offsets[i]);
      xmax.SetVector(prob.GetFieldUpperBounds(i), field_offsets[i]);
   }
   legendre = std::make_unique<PointwiseFermiDirac>(xmin, xmax);
   target = prob.GetConstraintsLowerBounds();

   sum_to_one_idx_start.SetSize(sum_to_one_fields.Size());
   for (int k = 0; k < sum_to_one_fields.Size(); k++)
   {
      sum_to_one_idx_start[k] = field_offsets[sum_to_one_fields[k]];
      sum_to_one_block_size = sizes[sum_to_one_fields[k]];
   }
}

void Dykstra::Mult(const Vector &x0, Vector &projected_x) const
{
   MFEM_VERIFY(problem, "Dykstra: no problem is set.");
   projected_x = x0;
   const bool enforce_sum_to_one = sum_to_one_fields.Size() > 0;
   const int num_con = problem->GetNumConstraints();
   Vector con_res(num_con);
   const int N = projected_x.Size();
   int total_dof;
   MPI_Allreduce(&N, &total_dof, 1, MPI_INT, MPI_SUM, comm);
   if (Mpi::Root())
   {
      out << "Dykstra::Project with " << num_con << " constraints over " << total_dof
          << std::endl;
   }

   const MultiVector X(projected_x, problem->GetFieldSizes());
   problem->EvalConstraints(X, con_res);
   con_res -= target;
   if (con_res.Normlinf() < tol)
   {
      if (Mpi::Root())
      {
         out << "Constraint violation is already small enough. Terminate without iterations"
             << std::endl;
      }
      return;
   }

   std::vector<std::unique_ptr<Vector>> q(num_con + enforce_sum_to_one);
   Vector grad(N), deriv(N);
   for (int i = 0; i < num_con + enforce_sum_to_one; ++i)
   {
      q[i] = std::make_unique<Vector>(N);
      *q[i] = 0.0;
   }

   Vector psi(N);
   psi = 0.0;
   MapPrimal(projected_x, psi);
   Vector psi_aux(psi);
   Vector psi_prev(psi);
   Vector psi_full_prev(psi);
   Vector x_full_prev(psi);
   Vector primal_dir(N);
   Vector latent_dir(N);
   MultiVector deriv_mv(deriv, problem->GetFieldSizes());

   // Anderson acceleration setup (optional). The accelerated state packs psi
   // and every correction vector q_i into one contiguous vector; one full
   // Dykstra sweep is the fixed-point map. Each AA step is safeguarded against
   // the plain sweep, so it never worsens the residual.
   const bool use_aa = anderson_window > 0;
   // Number of q-blocks folded into the accelerated state (0 = psi only).
   const int  nq     = anderson_full_state ? num_con + enforce_sum_to_one : 0;
   AndersonAccelerator acc(comm, anderson_window, anderson_beta);
   Vector aa_w, aa_g, aa_cand, con_res_plain(num_con);
   if (use_aa)
   {
      aa_w.SetSize((1+nq)*N); aa_g.SetSize((1+nq)*N); aa_cand.SetSize((1+nq)*N);
   }
   auto aa_pack = [&](Vector &w)
   {
      Vector v; v.MakeRef(w, 0, N); v = psi;
      for (int i = 0; i < nq; i++) { v.MakeRef(w, (1+i)*N, N); v = *q[i]; }
   };
   auto aa_unpack = [&](Vector &w)
   {
      Vector v; v.MakeRef(w, 0, N); psi = v;
      for (int i = 0; i < nq; i++) { v.MakeRef(w, (1+i)*N, N); *q[i] = v; }
   };

   // return;
   for (int iter=0; iter<max_iter; iter++)
   {
      psi_full_prev = psi;
      x_full_prev = projected_x;
      if (use_aa) { aa_pack(aa_w); }
      // Cyclic projection
      for (int i=0; i<num_con; i++)
      {
         // Get current set information
         Vector &qi = *q[i];

         // Store previous
         psi_prev = psi;
         psi += qi;
         MapLatent(psi, projected_x); // linearize at x(psi + q_i)
         // apply a few iteration of tangential projection
         for (int j=0; j<6; j++)
         {
            // Projection target:
            // c(x) + <grad c(x), x_proj - x> = 0
            // -> <grad c(x), x_proj> = <grad c(x), x> - c(x)
            const real_t con_val = (problem->EvalConstraint(i, X) - target[i]);
            problem->EvalConstraintDerivative(i, X, deriv_mv);
            mass.Riesz(deriv, grad);
            real_t targ = mass.InnerProduct(grad, projected_x) - con_val;

            Project(psi, grad, targ, psi_aux, projected_x);
            if (std::abs((problem->EvalConstraint(i, X) - target[i]))<tol) { break; }
         }

         // Update perturbation
         qi += psi_prev;
         qi -= psi;
      } // full cycle done
      if (enforce_sum_to_one)
      {
         ProjectSumToOne(psi, *q[num_con]);
      }

      MapLatent(psi, projected_x);
      problem->EvalConstraints(X, con_res);
      con_res -= target;

      // Anderson step: replace the plain sweep result by the accelerated
      // iterate when it lowers the residual; otherwise keep the plain step.
      bool aa_accepted = false;
      if (use_aa)
      {
         con_res_plain = con_res;
         const real_t plain_norm = std::max(con_res.Normlinf(),
                                            SumViolation(projected_x));
         aa_pack(aa_g);
         acc.Step(aa_w, aa_g, aa_cand);
         aa_unpack(aa_cand);
         // AA mixes psi linearly, which does NOT preserve the nonlinear
         // sum-to-one manifold (a sum of sigmoids). Re-project the candidate
         // back onto sum_k eta_k = 1 so an accepted step stays a physical
         // partition of unity. The safeguard counts its violation too.
         if (enforce_sum_to_one)
         {
            Vector qzero(N); qzero = 0.0;
            ProjectSumToOne(psi, qzero);
         }
         MapLatent(psi, projected_x);
         problem->EvalConstraints(X, con_res);
         con_res -= target;
         const real_t cand_norm = std::max(con_res.Normlinf(),
                                           SumViolation(projected_x));
         if (!anderson_safeguard || cand_norm < plain_norm)
         {
            aa_accepted = true;
         }
         else
         {
            // Reject the candidate but keep the plain step; crucially, do NOT
            // clear the AA history -- it accelerates the actually-taken iterate
            // sequence and needs several iterations to build a useful window.
            // Restart only on a genuine blow-up (divergence / NaN).
            aa_unpack(aa_g);
            MapLatent(psi, projected_x);
            con_res = con_res_plain;
            if (!std::isfinite(cand_norm) || cand_norm > 1e3 * plain_norm)
            {
               acc.Restart();
            }
         }
      }

      if (Mpi::Root())
      {
         out << "  Dykstra iteration " << iter << ": constraint violations = (";
         for (int i=0; i<con_res.Size(); i++)
         {
            out << con_res[i] << " ";
         }
         out << "\b)";
         if (use_aa) { out << (aa_accepted ? " [AA]" : " [AA rej]"); }
         out << "\n" << std::flush;
      }
      if (con_res.Normlinf() < tol)
      {
         if (Mpi::Root())
         {
            out << "Dykstra converged in " << iter << " iterations" << std::endl;
         }
         break;
      }
   }
}
real_t Dykstra::SumViolation(const Vector &x) const
{
   real_t v = 0.0;
   for (int i=0; i<sum_to_one_block_size; i++)
   {
      real_t s = -1.0;
      for (int k=0; k<sum_to_one_idx_start.Size(); k++)
      {
         s += x[sum_to_one_idx_start[k] + i];
      }
      v = std::max(v, std::abs(s));
   }
   return allreduce(comm, v, MPI_MAX);
}

void Dykstra::ProjectSumToOne(Vector &psi, Vector &qi) const
{
   const int num_materials = sum_to_one_idx_start.Size();
   Vector curr_psi(num_materials),
          curr_min(num_materials), curr_max(num_materials);
   for (int i=0; i<sum_to_one_block_size; i++) // per quadrature
   {
      real_t psimax = 0.0;
      for (int j=0; j<num_materials; j++)
      {
         const int idx = sum_to_one_idx_start[j] + i;
         // Trial psi: apply Dykstra correction.
         curr_psi[j] = psi[idx] + qi[idx];
         psimax = std::max(psimax, std::abs(curr_psi[j]));
         curr_min[j] = xmin[idx];
         curr_max[j] = xmax[idx];
      }
      // min D_R(x, x0) s.t. sum_j x_j = 1
      // The optimality condition is
      // grad R(x) - grad R(x0) + lambda 1 = 0
      // -> psi = psi0 - lambda 1
      // Here, grad R^* is the scaled sigmoid function.
      // We can solve for lambda using Illinois method
      // f(lambda) = sum_j sigmoid(curr_psi[j] - lambda, ...) - 1
      // f is monotone decreasing in lambda.
      // For the initial bracket, we use (-1,1)*||psi||_inf.
      real_t a = -psimax, b = psimax;
      auto eval = [&](real_t lam) -> real_t
      {
         real_t s = 0.0;
         for (int j=0; j<num_materials; j++)
         {
            s += sigmoid(curr_psi[j] - lam, curr_min[j], curr_max[j]);
         }
         return s - 1.0;
      };
      if (fabs(eval(0.0)) < tol)
      {
         continue;
      }

      real_t fa = eval(a), fb = eval(b);
      // f is decreasing, so fa >= fb. Expand bracket until root is enclosed.
      real_t diff = b - a;
      while (fa * fb > 0)
      {
         diff *= 2;
         if (fa > 0) // both positive: root is to the right, expand right
         {
            a = b; fa = fb;
            b += diff; fb = eval(b);
         }
         else        // both negative: root is to the left, expand left
         {
            b = a; fb = fa;
            a -= diff; fa = eval(a);
         }
      }
      real_t a0 = a, b0 = b; // for debugging
      real_t fa0 = fa, fb0 = fb;

      // Illinois method (same structure as Dykstra::Project).
      int side = 0; real_t lambda;
      for (int i=0; i<100; i++)
      {
         lambda = (fa*b - fb*a)/(fa - fb);
         real_t f = eval(lambda);
         if (f * fb > 0)
         {
            b = lambda; fb = f;
            if (side == -1) { fa *= 0.5; }
            side = -1;
         }
         else
         {
            a = lambda; fa = f;
            if (side == 1) { fb *= 0.5; }
            side = 1;
         }
         if (std::abs(f) < tol)
         {
            break;
         }
      }
      // out << "      ProjectSumToOne: lambda = " << lambda << ", f(lambda) = " << eval(
      //        lambda)
      //     << ", initial bracket = (" << a0 << ", " << b0 << ") with "
      //     << "f(a0) = " << fa0 << ", f(b0) = " << fb0 << std::endl;

      // Apply shift and update psi and qi (Dykstra pattern).
      // qi_new = old_qi + psi_prev - psi_new = lambda (simplifies algebraically)
      for (int j=0; j<num_materials; j++)
      {
         const int idx = sum_to_one_idx_start[j] + i;
         const real_t psi_prev = psi[idx];
         psi[idx] = curr_psi[j] - lambda;
         qi[idx] += psi_prev - psi[idx];
      }
   }
}

void Dykstra::Project(Vector &psi, const Vector &grad, const real_t targ,
                      Vector &psi_aux, Vector &projected_x) const
{
   MapLatent(psi, projected_x);
   real_t b = 1e03;
   real_t a = -1e03;
   real_t diff = b - a;

   // update projected_x,
   // psi_aux = psi + shift*grad
   // and compute the linear residual
   // int g dot (sigmoid(psi + shift*grad)) - targ
   auto eval = [&](real_t shift) -> real_t
   {
      add(psi, shift, grad, psi_aux);
      MapLatent(psi_aux, projected_x);
      return mass.InnerProduct(grad, projected_x) - targ;
   };
   if (fabs(eval(0.0)) < tol)
   {
      return;
   }

   real_t fa = eval(a);
   real_t fb = eval(b);
   MFEM_VERIFY(fa <= fb,
               "Dykstra::Project: Initial values must satisfy f(a) < f(b). "
               "This is not the case for a = " << a << ", b = " << b
               << ", f(a) = " << fa << ", f(b) = " << fb);

   // if there is no root between a and b
   // shift the interval
   while (fa*fb > 0)
   {
      diff *= 2;
      // Note that int g dot sigmoid(psi + mu*grad) is stritly increasing.
      // Therefore, either (0<fa<fb) or (fa<fb<0)
      if (fa > 0)
      {
         b = a; fb = fa;
         a -= diff; fa = eval(a);
      }
      else
      {
         a = b; fa = fb;
         b += diff; fb = eval(b);
      }
      if (Mpi::Root())
      {
         out << "      Initial values: a = " << a << ", b = " << b
             << ", f(a) = " << fa << ", f(b) = " << fb << std::endl;
      }
   }
   // Now we have a root in (a,b).
   // Search using Illinois method
   int side = 0;
   for (int i=0; i<100; i++)
   {
      real_t c = (fa*b - fb*a)/(fa - fb);
      real_t fc = eval(c);
      if (fc * fb > 0)
      {
         b = c; fb = fc;
         if (side == -1) { fa *= 0.5; }
         side = -1;
      }
      else
      {
         a = c; fa = fc;
         if (side == 1) { fb *= 0.5; }
         side = 1;
      }
      if (std::abs(fc) < tol)
      {
         psi.Add(c, grad);
         break;
      }
   }
}

} // namespace mfem
