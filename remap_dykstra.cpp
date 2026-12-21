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

namespace
{
// x(psi) of the scaled Fermi-Dirac entropy on [lo, hi]; midpoint if fixed
MFEM_HOST_DEVICE inline real_t FermiDiracDual(real_t p, real_t lo, real_t hi,
                                              real_t tol)
{
   const real_t w = hi - lo;
   if (w <= tol*fmax(1.0, fabs(hi))) { return 0.5*(lo + hi); }
   // x = lo + w sigmoid(4 psi/w), stable
   const real_t z = 4.0*p/w;
   const real_t e = exp(-fabs(z));
   return lo + w*(z >= 0.0 ? 1.0/(1.0 + e) : e/(1.0 + e));
}
} // anonymous namespace

namespace
{

Array<int> BlockSizes(const MultiVector &v)
{
   Array<int> sizes(v.NumBlocks());
   for (int i = 0; i < v.NumBlocks(); i++) { sizes[i] = v[i].Size(); }
   return sizes;
}

// y = a - b, blockwise; y owns its blocks
void Subtract(const MultiVector &a, const MultiVector &b, MultiVector &y)
{
   y.SetSizes(BlockSizes(a));
   for (int i = 0; i < a.NumBlocks(); i++) { subtract(a[i], b[i], y[i]); }
}

// y = a, blockwise; y owns its blocks
void Copy(const MultiVector &a, MultiVector &y)
{
   y.SetSizes(BlockSizes(a));
   for (int i = 0; i < a.NumBlocks(); i++) { y[i] = a[i]; }
}

} // anonymous namespace

void AndersonAccelerator::StepMV(const MultiVector &x_k,
                                 const MultiVector &g_k, MultiVector &x_next)
{
   const int nb = x_k.NumBlocks();
   Subtract(g_k, x_k, f_k);            // f_k = g_k - x_k

   // First call: no history yet, take the plain fixed-point step.
   if (!have_prev)
   {
      for (int i = 0; i < nb; i++) { x_next[i] = g_k[i]; }
      Copy(f_k, f_prev); Copy(g_k, g_prev);
      have_prev = true;
      return;
   }

   // Overwrite the oldest slot with the newest differences.
   const int h = head;
   Subtract(f_k, f_prev, dF[h]);
   Subtract(g_k, g_prev, dG[h]);
   head = (head + 1) % m;
   count = std::min(count + 1, m);
   Copy(f_k, f_prev); Copy(g_k, g_prev);

   // New Gram row dF_h^T dF_i and rhs dF_i^T f_k, reduced together.
   const int mk = count;
   red.SetSize(2*mk);
   red = 0.0;
   for (int i = 0; i < mk; i++)
   {
      for (int b = 0; b < nb; b++)
      {
         red(i) += dF[h][b] * dF[i][b];
         red(mk + i) += dF[i][b] * f_k[b];
      }
   }
   if (comm != MPI_COMM_NULL)
   {
      MPI_Allreduce(MPI_IN_PLACE, red.GetData(), 2*mk,
                    MPITypeMap<real_t>::mpi_type, MPI_SUM, comm);
   }
   for (int i = 0; i < mk; i++) { gram(h, i) = gram(i, h) = red(i); }

   // Regularized normal equations for gamma = argmin || f_k - dF gamma ||:
   //   (dF^T dF + reg*tr I) gamma = dF^T f_k.
   DenseMatrix A(mk, mk);
   Vector rhs(red.GetData() + mk, mk), gamma(mk);
   for (int i = 0; i < mk; i++)
   {
      for (int j = 0; j < mk; j++) { A(i, j) = gram(i, j); }
   }
   real_t trace = 0.0;
   for (int i = 0; i < mk; i++) { trace += A(i, i); }
   const real_t ridge = reg * (trace / mk + 1e-300);
   for (int i = 0; i < mk; i++) { A(i, i) += ridge; }

   DenseMatrixInverse Ainv(A);
   Ainv.Mult(rhs, gamma);

   // x_next = x_k + beta*f_k - sum_i gamma_i ( dG_i + (beta-1) dF_i ).
   for (int b = 0; b < nb; b++)
   {
      Vector &y = x_next[b];
      add(x_k[b], beta, f_k[b], y);
      for (int i = 0; i < mk; i++)
      {
         y.Add(-gamma(i), dG[i][b]);
         if (beta != 1.0) { y.Add(-gamma(i) * (beta - 1.0), dF[i][b]); }
      }
   }
}

void BregmanDykstra::Mult(const Vector &xt, Vector &x) const
{
   MFEM_VERIFY(problem, "OptimizationProblem not set");
   const MultiVector mv_xt(const_cast<Vector&>(xt), problem->GetFieldSizes());
   MultiVector mv_x(x, problem->GetFieldSizes());
   MultMV(mv_xt, mv_x);
}

void BregmanDykstra::MultMV(const MultiVector &x0, MultiVector &x) const
{
   MFEM_VERIFY(problem, "OptimizationProblem not set");
   MFEM_VERIFY(problem->IsFinalized(), "OptimizationProblem must be finalized");
   MFEM_VERIFY(x0.NumBlocks() == num_fields, "x0.NumBlocks() = "
               << x0.NumBlocks() << " != num_fields = " << num_fields);
   MFEM_VERIFY(problem->GetNumEqualities() == problem->GetNumConstraints(),
               "Inequality constraints are not supported by BregmanDykstra.");

   x.SetNumBlocks(num_fields);

   for (int i=0; i<num_fields; i++) { x[i] = x0[i]; }

   Array<const Vector *> x_lo(num_fields), x_hi(num_fields);
   x_lo = nullptr; x_hi = nullptr;
   for (int i=0; i<num_fields; i++)
   {
      if (!problem->HasFieldBounds(i)) { continue; }
      x_lo[i] = &problem->GetFieldLowerBounds(i);
      x_hi[i] = &problem->GetFieldUpperBounds(i);
   }

   int num_constraints = problem->GetNumConstraints();
   const Vector &c_target = problem->GetConstraintsLowerBounds();

   const int ns = sum_fields.Size();
   for (int k=0; k<ns; k++)
   {
      MFEM_VERIFY(x_lo[sum_fields[k]], "Sum-to-one fields must be bounded.");
      MFEM_VERIFY(field_sizes[sum_fields[k]] == field_sizes[sum_fields[0]],
                  "Sum-to-one fields must have equal sizes.");
   }

   // ||c(x) - t||, and the sum-to-one violation if any; infinite if not
   // finite (Vector::Norml2 skips NaN)
   Vector c(num_constraints);
   auto residual = [&]()
   {
      problem->EvalConstraints(x, c);
      c -= c_target;
      real_t r = std::sqrt(c*c);
      r = std::max(r, SumViolation(x));
      return std::isfinite(r) ? r : std::numeric_limits<real_t>::infinity();
   };
   // DIAGNOSTIC (2026-12-20): on the first non-finite residual, report where
   // it comes from: non-finite x0, x, psi or bounds, inverted bounds, and the
   // constraints that are non-finite. Collective: all ranks see the same
   // (global) residual, so all ranks enter together.
   bool diag_done = false;
   auto diagnose = [&](const char *where, bool with_psi)
   {
      if (diag_done) { return; }
      diag_done = true;
      int rank = 0;
#ifdef MFEM_USE_MPI
      if (GetComm() != MPI_COMM_NULL) { MPI_Comm_rank(GetComm(), &rank); }
#endif
      for (int i=0; i<num_fields; i++)
      {
         const real_t *x0d = x0[i].HostRead();
         const real_t *xd = x[i].HostRead();
         const bool has_psi = with_psi && psi.NumBlocks() == num_fields &&
                              psi[i].Size() == x[i].Size();
         const real_t *pd = has_psi ? psi[i].HostRead() : nullptr;
         const real_t *ld = x_lo[i] ? x_lo[i]->HostRead() : nullptr;
         const real_t *hd = x_hi[i] ? x_hi[i]->HostRead() : nullptr;
         int n_x0 = 0, n_x = 0, n_psi = 0, n_lo = 0, n_hi = 0, n_inv = 0;
         int first = -1;
         for (int d=0; d<x[i].Size(); d++)
         {
            bool bad = false;
            if (!std::isfinite(x0d[d])) { n_x0++; bad = true; }
            if (!std::isfinite(xd[d])) { n_x++; bad = true; }
            if (pd && !std::isfinite(pd[d])) { n_psi++; bad = true; }
            if (ld)
            {
               if (!std::isfinite(ld[d])) { n_lo++; bad = true; }
               if (!std::isfinite(hd[d])) { n_hi++; bad = true; }
               if (ld[d] > hd[d]) { n_inv++; bad = true; }
            }
            if (bad && first < 0) { first = d; }
         }
         if (first >= 0)
         {
            mfem::out << "  [diag rank " << rank << ", " << where << "] field "
                      << i << " (size " << x[i].Size() << "): nonfinite x0 "
                      << n_x0 << ", x " << n_x << ", psi " << n_psi
                      << ", lo " << n_lo << ", hi " << n_hi
                      << "; lo > hi " << n_inv << "; first dof " << first
                      << ": x0 " << x0d[first] << ", x " << xd[first];
            if (pd) { mfem::out << ", psi " << pd[first]; }
            if (ld) { mfem::out << ", lo " << ld[first] << ", hi " << hd[first]; }
            mfem::out << '\n';
         }
      }
      problem->EvalConstraints(x, c);
      const real_t sv = SumViolation(x);
      if (rank == 0)
      {
         for (int k=0; k<num_constraints; k++)
         {
            if (!std::isfinite(c(k)) || !std::isfinite(c_target(k)))
            {
               mfem::out << "  [diag " << where << "] constraint " << k
                         << ": value " << c(k) << ", target " << c_target(k)
                         << '\n';
            }
         }
         mfem::out << "  [diag " << where << "] sum-to-one violation " << sv
                   << '\n';
      }
   };

   real_t norm_c = residual();
   if (!std::isfinite(norm_c)) { diagnose("initial", false); }

   initial_norm = norm_c;
   if (norm_c < abs_tol)
   {
      converged = true;
      final_iter = 0;
      final_norm = norm_c;
      return;
   }
   real_t target = std::max(rel_tol * initial_norm, abs_tol);
   const real_t inner_tol = 1e-2 * target;

   q.resize(num_constraints);
   for (MultiVector &qk : q)
   {
      qk.SetSizes(field_sizes);
      for (int i=0; i<num_fields; i++) { qk[i].UseDevice(true); qk[i] = 0.0; }
   }
   for (MultiVector *v : {&psi, &psi_prev, &psi_aux, &dc, &grad})
   {
      v->SetSizes(field_sizes);
      for (int i=0; i<num_fields; i++) { (*v)[i].UseDevice(true); }
   }
   for (int i=0; i<num_fields; i++)
   {
      MapPrimal(x[i], x_lo[i], x_hi[i], psi[i]);
   }
   auto to_primal = [&]()
   {
      for (int i=0; i<num_fields; i++)
      { MapDual(psi[i], x_lo[i], x_hi[i], x[i]); }
   };
   q_sum.SetNumBlocks(ns);
   for (int k=0; k<ns; k++)
   {
      q_sum[k].SetSize(field_sizes[sum_fields[k]]);
      q_sum[k].UseDevice(true);
      q_sum[k] = 0.0;
   }

   // Anderson state: psi, or with aa_full_state the corrections q on the
   // fields of their constraints (zero elsewhere); aa_x references these
   // blocks, aa_w and aa_g hold copies
   const bool use_aa = aa_window > 0;
   const bool full = use_aa && aa_full_state;
   MultiVector aa_x, aa_w, aa_g;
   if (full)
   {
      psi0.SetSizes(field_sizes);
      for (int i=0; i<num_fields; i++) { psi0[i] = psi[i]; }
   }
   // psi = psi_0 - sum_k q_k, invariant under the plain sweep
   auto psi_from_q = [&]()
   {
      for (int i=0; i<num_fields; i++) { psi[i] = psi0[i]; }
      for (int k=0; k<num_constraints; k++)
      {
         for (int i : problem->GetConstraintFieldIds(k)) { psi[i] -= q[k][i]; }
      }
      for (int k=0; k<ns; k++) { psi[sum_fields[k]] -= q_sum[k]; }
   };
   if (use_aa && !full)
   {
      aa_x.SetNumBlocks(num_fields);
      for (int i=0; i<num_fields; i++) { aa_x.MakeRef(i, psi[i]); }
   }
   if (full)
   {
      int nb = ns;
      for (int k=0; k<num_constraints; k++)
      { nb += problem->GetConstraintFieldIds(k).Size(); }
      aa_x.SetNumBlocks(nb);
      int b = 0;
      for (int k=0; k<num_constraints; k++)
      {
         for (int i : problem->GetConstraintFieldIds(k))
         { aa_x.MakeRef(b++, q[k][i]); }
      }
      for (int k=0; k<ns; k++) { aa_x.MakeRef(b++, q_sum[k]); }
   }
   if (use_aa)
   {
      Array<int> sizes(aa_x.NumBlocks());
      for (int b=0; b<sizes.Size(); b++) { sizes[b] = aa_x[b].Size(); }
      aa_w.SetSizes(sizes);
      aa_g.SetSizes(sizes);
   }
   auto copy = [](const MultiVector &a, MultiVector &y)
   { for (int b=0; b<a.NumBlocks(); b++) { y[b] = a[b]; } };
   AndersonAccelerator acc(GetComm(), aa_window, aa_beta);

   converged = false;
   for (int it=0; it<max_iter; it++)
   {
      if (use_aa) { copy(aa_x, aa_w); }
      for (int j=0; j<num_constraints; j++)
      {
         // psi <- psi + q_j, then project onto constraint j along its
         // linearization, and q_j <- (psi_prev + q_j) - psi
         for (int i=0; i<num_fields; i++)
         {
            psi_prev[i] = psi[i];
            psi[i] += q[j][i];
            MapDual(psi[i], x_lo[i], x_hi[i], x[i]);
         }
         for (int k=0; k<max_tangent; k++)
         {
            const real_t viol = problem->EvalConstraint(j, x) - c_target(j);
            if (std::abs(viol) < inner_tol) { break; }
            problem->EvalConstraintDerivative(j, x, dc);
            ApplyRiesz(dc, grad);
            const real_t lin_target = DotMV(dc, x) - viol;
            if (!LineProject(x_lo, x_hi, lin_target, inner_tol, x)) { break; }
         }
         for (int i=0; i<num_fields; i++)
         {
            q[j][i] += psi_prev[i];
            q[j][i] -= psi[i];
         }
      }
      if (ns > 0)
      {
         ProjectSumToOne(x_lo, x_hi, inner_tol, true, false);
         to_primal();
      }
      norm_c = residual();
      if (!std::isfinite(norm_c)) { diagnose("after sweep", true); }

      bool aa_accepted = false;
      if (use_aa)
      {
         const real_t plain = norm_c;
         copy(aa_x, aa_g);
         acc.StepMV(aa_w, aa_g, aa_x);
         if (full) { psi_from_q(); }
         // the mixed psi leaves the sum-to-one set; project it back
         if (ns > 0) { ProjectSumToOne(x_lo, x_hi, inner_tol, false, full); }
         to_primal();
         const real_t cand = residual();
         if (!aa_safeguard || cand < plain)
         {
            aa_accepted = true;
            norm_c = cand;
         }
         else
         {
            // keep the plain sweep, and the history unless the step blew up
            copy(aa_g, aa_x);
            if (full) { psi_from_q(); }
            to_primal();
            norm_c = plain;
            if (!std::isfinite(cand) || cand > 1e3*plain) { acc.Restart(); }
         }
      }

      if (print_options.iterations)
      {
         mfem::out << "  BregmanDykstra " << it << ": residual " << norm_c;
         if (use_aa) { mfem::out << (aa_accepted ? " [AA]" : " [AA rej]"); }
         mfem::out << '\n';
      }

      if (norm_c < target)
      {
         converged = true;
         final_iter = it + 1;
         final_norm = norm_c;
         return;
      }
   }

   MFEM_WARNING("Convergence not reached after " << max_iter << " iterations, "
                << "||c|| = " << norm_c << ", target = " << target);
   final_iter = max_iter;
   final_norm = norm_c;
}

void BregmanDykstra::ProjectSumToOne(const Array<const Vector*> &lo,
                                     const Array<const Vector*> &hi,
                                     real_t tol, bool step,
                                     bool keep_invariant) const
{
   // f(lam) = sum_k x_k(y_k - lam) - 1 is nonincreasing; y = psi (+ q_sum)
   const int ns = sum_fields.Size(), n = field_sizes[sum_fields[0]];
   // the sum itself is only exact to roundoff
   tol = std::max(tol, 4.0*ns*std::numeric_limits<real_t>::epsilon());
   const real_t etol = entropy_tol;
   std::vector<real_t*> p(ns), qs(ns);
   std::vector<const real_t*> l(ns), h(ns);
   for (int k=0; k<ns; k++)
   {
      const int f = sum_fields[k];
      p[k] = psi[f].HostReadWrite();
      qs[k] = q_sum[k].HostReadWrite();
      l[k] = lo[f]->HostRead();
      h[k] = hi[f]->HostRead();
   }
   std::vector<real_t> y(ns);
   for (int d=0; d<n; d++)
   {
      real_t ymin = std::numeric_limits<real_t>::max(), ymax = -ymin, wmax = 0;
      for (int k=0; k<ns; k++)
      {
         y[k] = p[k][d] + (step ? qs[k][d] : 0.0);
         ymin = std::min(ymin, y[k]); ymax = std::max(ymax, y[k]);
         wmax = std::max(wmax, h[k][d] - l[k][d]);
      }
      auto f = [&](real_t lam)
      {
         real_t s = -1.0;
         for (int k=0; k<ns; k++)
         { s += FermiDiracDual(y[k] - lam, l[k][d], h[k][d], etol); }
         return s;
      };
      real_t lam = 0.0, fl = f(0.0);
      if (std::abs(fl) >= tol)
      {
         // bracket fa >= 0 >= fb, stopping once x saturates at its bounds.
         // The bounds can miss sum = 1 by roundoff (fixed fields sit at their
         // midpoints); then the closest end is taken and the residual shows it.
         real_t a = ymin - wmax, b = ymax + wmax, fa = f(a), fb = f(b);
         for (int it=0; it<200 && fa <= -tol; it++)
         {
            const real_t a2 = a - 2.0*(b - a), fa2 = f(a2);
            if (fa2 == fa) { break; }
            a = a2; fa = fa2;
         }
         for (int it=0; it<200 && fb >= tol; it++)
         {
            const real_t b2 = b + 2.0*(b - a), fb2 = f(b2);
            if (fb2 == fb) { break; }
            b = b2; fb = fb2;
         }
         // Illinois, unless an end is taken
         lam = fa <= -tol ? a : fb >= tol ? b
               : std::abs(fa) < std::abs(fb) ? a : b;
         for (int side=0, it=0; it<100 && fa > -tol && fb < tol &&
              std::abs(fa) >= tol && std::abs(fb) >= tol; it++)
         {
            lam = (fa*b - fb*a)/(fa - fb);
            fl = f(lam);
            if (std::abs(fl) < tol) { break; }
            if (fl < 0.0)
            {
               b = lam; fb = fl;
               if (side == -1) { fa *= 0.5; }
               side = -1;
            }
            else
            {
               a = lam; fa = fl;
               if (side == 1) { fb *= 0.5; }
               side = 1;
            }
         }
      }
      for (int k=0; k<ns; k++)
      {
         p[k][d] = y[k] - lam;
         if (step) { qs[k][d] = lam; }
         else if (keep_invariant) { qs[k][d] += lam; }
      }
   }
}

real_t BregmanDykstra::SumViolation(const MultiVector &x) const
{
   const int ns = sum_fields.Size();
   if (ns == 0) { return 0.0; }
   const int n = field_sizes[sum_fields[0]];
   std::vector<const real_t*> xs(ns);
   for (int k=0; k<ns; k++) { xs[k] = x[sum_fields[k]].HostRead(); }
   real_t v = 0.0;
   for (int d=0; d<n; d++)
   {
      real_t s = -1.0;
      for (int k=0; k<ns; k++) { s += xs[k][d]; }
      if (!std::isfinite(s)) { v = std::numeric_limits<real_t>::infinity(); }
      v = std::max(v, std::abs(s));
   }
#ifdef MFEM_USE_MPI
   if (GetComm() != MPI_COMM_NULL)
   {
      MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX,
                    GetComm());
   }
#endif
   return v;
}

real_t BregmanDykstra::DotMV(const MultiVector &a, const MultiVector &b) const
{
   real_t s = 0.0;
   for (int i=0; i<num_fields; i++) { s += a[i] * b[i]; }
#ifdef MFEM_USE_MPI
   if (GetComm() != MPI_COMM_NULL)
   {
      MPI_Allreduce(MPI_IN_PLACE, &s, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                    GetComm());
   }
#endif
   return s;
}

void BregmanDykstra::ApplyRiesz(const MultiVector &dc,
                                MultiVector &grad) const
{
   for (int i=0; i<num_fields; i++)
   {
      if (riesz[i]) { riesz[i]->Mult(dc[i], grad[i]); }
      else { grad[i] = dc[i]; }
   }
}

bool BregmanDykstra::LineProject(const Array<const Vector*> &lo,
                                 const Array<const Vector*> &hi, real_t target,
                                 real_t tol, MultiVector &x) const
{
   // f(s) = <dc, x(psi + s grad)> - target, nondecreasing in s
   auto f = [&](real_t s)
   {
      for (int i=0; i<num_fields; i++)
      {
         add(psi[i], s, grad[i], psi_aux[i]);
         MapDual(psi_aux[i], lo[i], hi[i], x[i]);
      }
      return DotMV(dc, x) - target;
   };

   const real_t f0 = f(0.0);
   if (std::abs(f0) < tol) { return true; }

   // bracket the root
   real_t a = 0.0, fa = f0, b = 0.0, fb = f0, step = 1.0;
   for (int k = 0; k < 200 && fa * fb > 0.0; k++, step *= 2.0)
   {
      if (f0 < 0.0) { a = b; fa = fb; b += step; fb = f(b); }
      else          { b = a; fb = fa; a -= step; fa = f(a); }
   }
   if (fa * fb > 0.0)
   {
      // the constraint cannot move along grad; keep psi
      f(0.0);
      return false;
   }

   // Illinois
   real_t s = fa == 0.0 ? a : b;
   for (int side = 0, it = 0; it < 100 && fa != 0.0 && fb != 0.0; it++)
   {
      s = (a*fb - b*fa) / (fb - fa);
      const real_t fs = f(s);
      if (std::abs(fs) < tol) { break; }
      if (fs * fb > 0.0)
      {
         b = s; fb = fs;
         if (side == -1) { fa *= 0.5; }
         side = -1;
      }
      else
      {
         a = s; fa = fs;
         if (side == 1) { fb *= 0.5; }
         side = 1;
      }
   }
   const real_t fs = f(s);
   for (int i=0; i<num_fields; i++) { psi[i] = psi_aux[i]; }
   return fs == 0.0 || std::abs(fs) < tol;
}

// psi = grad h(x) = w/4 log((x - lo)/(hi - x)), w = hi - lo, for the entropy
// h(x) = w^2/4 phi((x - lo)/w), phi(t) = t log t + (1-t) log(1-t), which has
// h'' = 1 at the midpoint and tends to (x - mid)^2/2 as w grows. Distances to
// the bounds are floored at entropy_tol*w; psi = 0 at fixed dofs, those with
// w <= entropy_tol*max(1, |hi|). Without bounds psi = x.
void BregmanDykstra::MapPrimal(const Vector &x, const Vector *lo,
                               const Vector *hi, Vector &psi) const
{
   MFEM_VERIFY(!lo == !hi, "One-sided bounds are not supported.");
   if (!lo) { psi = x; return; }

   const int N = x.Size();
   const real_t tol = entropy_tol;
   const bool use_dev = psi.UseDevice() || x.UseDevice();
   const real_t *xd = x.Read(use_dev);
   real_t *pd = psi.Write(use_dev);
   const real_t *ld = lo->Read(use_dev);
   const real_t *hd = hi->Read(use_dev);
   mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i)
   {
      const real_t w = hd[i] - ld[i];
      if (w <= tol*fmax(1.0, fabs(hd[i]))) { pd[i] = 0.0; return; }
      const real_t d = tol*w;
      pd[i] = 0.25*w*(log(fmax(xd[i] - ld[i], d))
                      - log(fmax(hd[i] - xd[i], d)));
   });
}

// x = (grad h)^{-1}(psi), the inverse of MapPrimal().
void BregmanDykstra::MapDual(const Vector &psi, const Vector *lo,
                             const Vector *hi, Vector &x) const
{
   MFEM_VERIFY(!lo == !hi, "One-sided bounds are not supported.");
   if (!lo) { x = psi; return; }

   const int N = x.Size();
   const real_t tol = entropy_tol;
   const bool use_dev = psi.UseDevice() || x.UseDevice();
   const real_t *pd = psi.Read(use_dev);
   real_t *xd = x.Write(use_dev);
   const real_t *ld = lo->Read(use_dev);
   const real_t *hd = hi->Read(use_dev);
   mfem::forall_switch(use_dev, N, [=] MFEM_HOST_DEVICE (int i)
   { xd[i] = FermiDiracDual(pd[i], ld[i], hd[i], tol); });
}

real_t allreduce(MPI_Comm comm, real_t val, MPI_Op op)
{
   real_t recv;
   MPI_Allreduce(&val, &recv, 1, MPITypeMap<real_t>::mpi_type, op, comm);
   return recv;
}

real_t GlobalDot(MPI_Comm comm, const Vector &a, const Vector &b)
{
   return allreduce(comm, a * b, MPI_SUM);
}

void AndersonAccelerator::Step(const Vector &x_k, const Vector &g_k,
                               Vector &x_next)
{
   const MultiVector X(x_k), G(g_k);
   MultiVector Y(x_next);
   StepMV(X, G, Y);
}

void BregmanDykstra::SetRiesz(int i, const Operator *op, bool own)
{
   MFEM_VERIFY(i >= 0 && i < num_fields, "invalid field index");
   if (own) { riesz[i].reset(op); }
   else { riesz[i].reset(op, [](const Operator*) {}); }
}

void BregmanDykstra::SetOptimizationProblem(const OptimizationProblem &prob)
{
   MFEM_VERIFY(prob.GetFieldSizes().Size() == num_fields,
               "problem has " << prob.GetFieldSizes().Size()
               << " fields, expected " << num_fields);
   problem = &prob;
   field_sizes = prob.GetFieldSizes();
}

void BregmanDykstra::SetAndersonAcceleration(int m, real_t beta,
                                             bool safeguard, bool full_state)
{
   aa_window = m; aa_beta = beta;
   aa_safeguard = safeguard; aa_full_state = full_state;
}

} // namespace mfem
