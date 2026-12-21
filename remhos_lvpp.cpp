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

#include "remhos_lvpp.hpp"

#include <limits>

namespace mfem
{

EnergyBoxReport IntersectEnergyBoxWithPressure(MPI_Comm comm,
                                               const Vector &rho_q,
                                               const Vector &p_min_q,
                                               const Vector &p_max_q,
                                               const Vector &ind_q,
                                               real_t gm1,
                                               real_t ind_tol, real_t rho_tol_rel,
                                               Vector &e_min, Vector &e_max)
{
   EnergyBoxReport rep;
   // Energy and the pressure box share the quadrature points, so the pressure
   // bound is applied at each point with that point's own density -- pointwise
   // exact, no dof-to-quad association needed.
   const int n = e_min.Size();
   MFEM_VERIFY(e_max.Size() == n && rho_q.Size() == n,
               "IntersectEnergyBoxWithPressure: size mismatch.");

   real_t rho_scale = 0.0;
   for (int q = 0; q < rho_q.Size(); q++)
   { rho_scale = std::max(rho_scale, std::abs(rho_q(q))); }
   // Global, so the floor does not depend on the MPI partition.
   rho_scale = allreduce(comm, rho_scale, MPI_MAX);
   const real_t rho_floor = rho_tol_rel * rho_scale;

   for (int i = 0; i < n; i++)
   {
      const real_t dmp_lo = e_min(i), dmp_hi = e_max(i);
      const real_t dmp_w  = dmp_hi - dmp_lo;
      if (dmp_w <= 0.0) { continue; }
      // Skip only where rho is negligible; the pressure bound carries no
      // information about e there (p = rho*e is insensitive to e).
      if (rho_q(i) <= rho_floor) { continue; }

      // Pressure requirement at this quadrature point, from its own density.
      const real_t scale = 1.0 / (gm1 * rho_q(i));
      const real_t p_lo = p_min_q(i) * scale, p_hi = p_max_q(i) * scale;

      real_t lo = std::max(dmp_lo, p_lo), hi = std::min(dmp_hi, p_hi);
      if (hi < lo)
      {
         // Incompatible: the pressure bound wins, so e leaves its DMP box
         // rather than the pressure leaving its own.
         rep.n_empty++;
         rep.max_clip = std::max(rep.max_clip, lo - hi);
         lo = p_lo; hi = p_hi;
      }

      // A thin or degenerate box is issued as is: the Fermi-Dirac generator
      // handles zero width directly (diff <= tol -> the point is pinned), the
      // same path the empty points [0,0] already take, so no widening is needed.

      // Internal energy is non-negative: e < 0 is a negative temperature and
      // gives a negative pressure. Applied only when the DMP box is itself
      // non-negative, so a genuinely negative-e problem is left alone.
      if (dmp_lo >= 0.0)
      {
         lo = std::max(lo, 0.0);
         hi = std::max(hi, lo);
      }

      // Report the box as finally issued -- after the widening and clamp above.
      // Measuring before them understates both the tightening and the excursion.
      rep.max_tighten = std::max(rep.max_tighten, dmp_w - (hi - lo));
      rep.max_dmp_excursion = std::max(rep.max_dmp_excursion,
                                       std::max(std::max(dmp_lo - lo, hi - dmp_hi),
                                                0.0));
      rep.max_p_excursion = std::max(rep.max_p_excursion,
                                     std::max(std::max(p_lo - lo, hi - p_hi),
                                              0.0));
      e_min(i) = lo;
      e_max(i) = hi;
   }

   return rep;
}


// DIAGNOSTIC (2026-12-20): non-finite entries of a vector, first index.
static void DiagNonFinite(MPI_Comm comm, const char *tag, int k,
                          const Vector &v, const Vector *a = nullptr,
                          const Vector *b = nullptr, const Vector *c = nullptr,
                          const Vector *d = nullptr)
{
   const real_t *x = v.HostRead();
   int nbad = 0, first = -1;
   for (int i = 0; i < v.Size(); i++)
   { if (!std::isfinite(x[i])) { if (first < 0) { first = i; } nbad++; } }
   if (nbad == 0) { return; }
   int r; MPI_Comm_rank(comm, &r);
   mfem::out << "  [stage2 diag rank " << r << "] " << tag << " mat " << k
             << ": " << nbad << "/" << v.Size() << " non-finite; first " << first
             << " val " << x[first];
   if (a) { mfem::out << " a " << (*a)(first); }
   if (b) { mfem::out << " b " << (*b)(first); }
   if (c) { mfem::out << " c " << (*c)(first); }
   if (d) { mfem::out << " d " << (*d)(first); }
   mfem::out << '\n';
}

// Pressure p = gm1 * rho * e at the quadrature points, with rho and e both
// quadrature functions.
static void PressureQF(real_t gm1, const QuadratureFunction &rho,
                       const Vector &e, QuadratureFunction &p)
{
   p.SetSize(rho.Size());
   p.Set(gm1, rho);
   p *= e;
}

TwoStagePressureRemap::TwoStagePressureRemap(
   QuadratureSpace &qspace_,
   ParFiniteElementSpace &pfes_v_scalar_,
   MassOperator &mass_q_, MassOperator &mass_h1_,
   int num_materials_, int dim_, bool remap_v_, const Options &opts_)
   : qspace(qspace_), pfes_v_scalar(pfes_v_scalar_)
   , mass_q(mass_q_), mass_h1(mass_h1_)
   , num_materials(num_materials_), dim(dim_), remap_v(remap_v_), opts(opts_)
   , size_qf(qspace_.GetSize()), size_v1(pfes_v_scalar_.GetTrueVSize())
   , n_vel(remap_v_ ? dim_ : 0), per_mat(3*size_qf + n_vel*size_v1)
{ }

void TwoStagePressureRemap::Solve(const Vector &x_min, const Vector &x_max,
                                  const std::vector<Vector> &p_min,
                                  const std::vector<Vector> &p_max,
                                  const Vector &volume_0, const Vector &mass_0,
                                  const Vector &energy_0, const Vector &moment_0,
                                  Vector &x)
{
   MFEM_VERIFY(x.Size() == num_materials*per_mat &&
               x_min.Size() == x.Size() && x_max.Size() == x.Size(),
               "TwoStagePressureRemap::Solve: unexpected state size.");
   MFEM_VERIFY((int)p_min.size() == num_materials &&
               (int)p_max.size() == num_materials,
               "TwoStagePressureRemap::Solve: pressure box size mismatch.");
   MPI_Comm comm = pfes_v_scalar.GetComm();
   Vector &xmin = const_cast<Vector&>(x_min);
   Vector &xmax = const_cast<Vector&>(x_max);

   // One problem for both stages: per material eta, rho, p, e, then the
   // shared velocity. Stage 1 solves over (eta, rho, p, v), stage 2 over e.
   OptimizationProblem prob;
   for (int k = 0; k < num_materials; k++)
   {
      for (int i = 0; i < 4; i++) { prob.RegisterField(size_qf); }
   }
   for (int d = 0; d < n_vel; d++) { prob.RegisterField(size_v1); }
   const Array<int> &sizes = prob.GetFieldSizes();
   Vector y(sizes.Sum());
   MultiVector Y(y, sizes);

   // Fields from the interleaved state. p is the interpolated pressure,
   // clamped into its box; e gets its box in stage 2.
   Vector s, lo, hi;
   real_t pviol_interp = 0.0;
   for (int k = 0; k < num_materials; k++)
   {
      for (int i = 0; i < 3; i++)
      {
         s.MakeRef(x, k*per_mat + i*size_qf, size_qf);
         Y[i < 2 ? 4*k + i : E(k)] = s;
         if (i == 2) { continue; }
         lo.MakeRef(xmin, k*per_mat + i*size_qf, size_qf);
         hi.MakeRef(xmax, k*per_mat + i*size_qf, size_qf);
         prob.SetFieldBounds(4*k + i, lo, hi);
      }
      const Vector &eta = Y[Eta(k)], &rho = Y[Rho(k)], &e = Y[E(k)];
      Vector &p = Y[P(k)];
      for (int i = 0; i < size_qf; i++)
      {
         const real_t pi = opts.gamma_minus_one[k] * rho(i) * e(i);
         if (eta(i) > opts.ind_tol)
         {
            pviol_interp = std::max(pviol_interp, std::max(pi - p_max[k](i),
                                                           p_min[k](i) - pi));
         }
         p(i) = std::min(std::max(pi, p_min[k](i)), p_max[k](i));
      }
      prob.SetFieldBounds(P(k), p_min[k], p_max[k]);
   }
   for (int d = 0; d < n_vel; d++)
   {
      s.MakeRef(x, 3*size_qf + d*size_v1, size_v1);
      lo.MakeRef(xmin, 3*size_qf + d*size_v1, size_v1);
      hi.MakeRef(xmax, 3*size_qf + d*size_v1, size_v1);
      Y[Vel(d)] = s;
      prob.SetFieldBounds(Vel(d), lo, hi);
   }
   pviol_interp = allreduce(comm, pviol_interp, MPI_MAX);

   // Conservation: stage 1 uses the energy in p, stage 2 the energy in e.
   Array<int> funcs1, funcs2;
   for (int k = 0; k < num_materials; k++)
   {
      const real_t gm1 = opts.gamma_minus_one[k];
      funcs1.Append(prob.RegisterResponse(
                       ResponseRole::Equality(volume_0(k)),
                       Array<int>({Eta(k)}),
                       new IntegralFunctional<Volume>(qspace), true));
      funcs1.Append(prob.RegisterResponse(
                       ResponseRole::Equality(mass_0(k)),
                       Array<int>({Eta(k), Rho(k)}),
                       new IntegralFunctional<Mass>(qspace), true));
      IntegralFunctionalBase *energy_p, *energy_e;
      Array<int> pvars({Eta(k), Rho(k), P(k)}), evars({Eta(k), Rho(k), E(k)});
      if (!remap_v)
      {
         energy_p = new IntegralFunctional<PressureInternalEnergy>(
            qspace, PressureInternalEnergy{gm1});
         energy_e = new IntegralFunctional<InternalEnergy>(qspace);
         pvars = Array<int>({Eta(k), P(k)});
      }
      else if (dim == 2)
      {
         energy_p = new IntegralFunctional<PressureTotalEnergy<2>>(
            qspace, PressureTotalEnergy<2> {gm1});
         energy_e = new IntegralFunctional<TotalEnergy<2>>(qspace);
      }
      else
      {
         energy_p = new IntegralFunctional<PressureTotalEnergy<3>>(
            qspace, PressureTotalEnergy<3> {gm1});
         energy_e = new IntegralFunctional<TotalEnergy<3>>(qspace);
      }
      for (int d = 0; d < n_vel; d++)
      {
         energy_p->SetFESpace(3 + d, pfes_v_scalar);
         energy_e->SetFESpace(3 + d, pfes_v_scalar);
         pvars.Append(Vel(d));
         evars.Append(Vel(d));
      }
      funcs1.Append(prob.RegisterResponse(ResponseRole::Equality(energy_0(k)),
                                          pvars, energy_p, true));
      funcs2.Append(prob.RegisterResponse(ResponseRole::Equality(energy_0(k)),
                                          evars, energy_e, true));
      for (int d = 0; d < n_vel; d++)
      {
         auto *moment = new IntegralFunctional<DirMomentum>(qspace);
         moment->SetFESpace(2, pfes_v_scalar);
         funcs1.Append(prob.RegisterResponse(
                          ResponseRole::Equality(moment_0(k*dim + d)),
                          Array<int>({Eta(k), Rho(k), Vel(d)}), moment, true));
      }
   }

   // Stage 1: project (eta, rho, p, v), e frozen.
   if (Mpi::Root())
   {
      out << "\nPressure control, stage 1: project (ind, rho, p"
          << (remap_v ? ", v)" : ")") << "\n"
          << "  Interpolated pressure-bound violation (where material present)"
          << " = " << pviol_interp << std::endl;
   }
   Array<int> active1, eta1;
   for (int k = 0; k < num_materials; k++)
   {
      eta1.Append(active1.Size());
      active1.Append(Eta(k)); active1.Append(Rho(k)); active1.Append(P(k));
   }
   for (int d = 0; d < n_vel; d++) { active1.Append(Vel(d)); }
   {
      prob.Finalize();
      SubOptimizationProblem sub = prob.MakeSubProblem(active1, funcs1, &Y);
      const Array<int> &sub_sizes = sub.GetFieldSizes();
      BregmanDykstra projector(comm, active1.Size());
      for (int a = 0; a < active1.Size(); a++)
      {
         const MassOperator &m = active1[a] < Vel(0) ? mass_q : mass_h1;
         projector.SetRiesz(a, &m.GetInverse(), false);
      }
      projector.SetAndersonAcceleration(opts.anderson_window,
                                        opts.anderson_beta);
      // Sum-to-one couples the per-material indicators; with a single material
      // it would force eta == 1 everywhere, contradicting the volume constraint.
      if (num_materials > 1) { projector.EnforceSumToOne(eta1); }
      projector.SetOptimizationProblem(sub);
      projector.SetAbsTol(opts.atol);
      projector.SetRelTol(0.0);
      projector.SetMaxIter(opts.max_iter);
      projector.SetPrintLevel(1);
      Vector z0(sub_sizes.Sum()), z(sub_sizes.Sum());
      MultiVector Z0(z0, sub_sizes), Z(z, sub_sizes);
      for (int a = 0; a < active1.Size(); a++) { Z0[a] = Y[active1[a]]; }
      projector.Mult(z0, z);
      for (int a = 0; a < active1.Size(); a++) { Y[active1[a]] = Z[a]; }
   }

   // The pressure is bounded by construction; report it as a sanity check.
   real_t pviol = 0.0;
   for (int k = 0; k < num_materials; k++)
   {
      const Vector &pk = Y[P(k)];
      for (int i = 0; i < size_qf; i++)
      {
         pviol = std::max(pviol, std::max(pk(i) - p_max[k](i),
                                          p_min[k](i) - pk(i)));
      }
   }
   pviol = allreduce(comm, pviol, MPI_MAX);
   if (Mpi::Root())
   {
      out << "  Stage 1 auxiliary-pressure bound violation = " << pviol
          << "\n\nPressure control, stage 2: project e at frozen (ind, rho"
          << (remap_v ? ", v)" : ")") << std::endl;
   }

   // Stage 2: box and target for e from the stage-1 state, then project e.
   EnergyBoxReport rep_all;
   Array<int> active2;
   for (int k = 0; k < num_materials; k++)
   {
      const real_t gm1 = opts.gamma_minus_one[k];
      const Vector &ind_star = Y[Eta(k)], &rho_star = Y[Rho(k)];
      const Vector &p_star = Y[P(k)];
      Vector &e_k = Y[E(k)];
      active2.Append(E(k));

      // Density floor, relative to the material's largest density so it does
      // not depend on units. Same convention as the box construction.
      real_t rho_scale = 0.0;
      for (int i = 0; i < size_qf; i++)
      { rho_scale = std::max(rho_scale, std::abs(rho_star(i))); }
      rho_scale = allreduce(comm, rho_scale, MPI_MAX);
      const real_t rho_floor = opts.rho_tol_rel * rho_scale;

      // Target: the energy consistent with the stage-1 pressure,
      // g = p/((gamma-1)*rho). Where the density is negligible p carries no
      // information about e, and the interpolated energy (still in e_k) is
      // kept.
      if (opts.e_target_from_pressure)
      {
         for (int i = 0; i < size_qf; i++)
         {
            if (rho_star(i) > rho_floor)
            {
               e_k(i) = p_star(i) / (gm1 * rho_star(i));
            }
         }
      }

      // Box: the energy values admissible for both the energy DMP bound and
      // the pressure bound at the frozen density.
      lo.MakeRef(xmin, k*per_mat + 2*size_qf, size_qf);
      hi.MakeRef(xmax, k*per_mat + 2*size_qf, size_qf);
      Vector e_lo(lo), e_hi(hi);
      const EnergyBoxReport r =
         IntersectEnergyBoxWithPressure(comm, rho_star, p_min[k], p_max[k],
                                        ind_star, gm1, opts.ind_tol,
                                        opts.rho_tol_rel, e_lo, e_hi);
      rep_all.max_tighten = std::max(rep_all.max_tighten, r.max_tighten);
      rep_all.max_clip    = std::max(rep_all.max_clip, r.max_clip);
      rep_all.max_dmp_excursion = std::max(rep_all.max_dmp_excursion,
                                           r.max_dmp_excursion);
      rep_all.max_p_excursion = std::max(rep_all.max_p_excursion,
                                         r.max_p_excursion);
      rep_all.n_empty    += r.n_empty;
      // DIAGNOSTIC (2026-12-20): a = ind*, b = rho*, c = p*, d = e_lo / e_hi.
      DiagNonFinite(comm, "stage1 ind", k, ind_star);
      DiagNonFinite(comm, "stage1 rho", k, rho_star, &ind_star);
      DiagNonFinite(comm, "stage1 p", k, p_star, &ind_star, &rho_star);
      DiagNonFinite(comm, "e target (pre-clamp)", k, e_k, &ind_star, &rho_star, &p_star);
      DiagNonFinite(comm, "e_lo", k, e_lo, &ind_star, &rho_star, &p_star, &e_hi);
      DiagNonFinite(comm, "e_hi", k, e_hi, &ind_star, &rho_star, &p_star, &e_lo);
      for (int i = 0; i < size_qf; i++)
      {
         e_k(i) = std::min(std::max(e_k(i), e_lo(i)), e_hi(i));
      }
      prob.SetFieldBounds(E(k), e_lo, e_hi);
   }
   int n_empty = (int)allreduce(comm, (real_t)rep_all.n_empty, MPI_SUM);
   real_t tighten = allreduce(comm, rep_all.max_tighten, MPI_MAX);
   real_t clip    = allreduce(comm, rep_all.max_clip, MPI_MAX);
   real_t excur   = allreduce(comm, rep_all.max_dmp_excursion, MPI_MAX);
   real_t p_excur = allreduce(comm, rep_all.max_p_excursion, MPI_MAX);
   if (Mpi::Root())
   {
      out << "  Energy box: max tightening by pressure = " << tighten
          << ", empty intersections = " << n_empty
          << " (max gap " << clip << ")\n"
          << "  Energy box resolved in favour of pressure: max excursion "
          << "outside the energy DMP box = " << excur
          << ", max excursion outside the pressure box = "
          << p_excur << std::endl;
   }
   {
      prob.Finalize();
      SubOptimizationProblem sub = prob.MakeSubProblem(active2, funcs2, &Y);
      const Array<int> &sub_sizes = sub.GetFieldSizes();
      BregmanDykstra projector(comm, num_materials);
      for (int k = 0; k < num_materials; k++)
      { projector.SetRiesz(k, &mass_q.GetInverse(), false); }
      projector.SetAndersonAcceleration(opts.anderson_window, opts.anderson_beta);
      projector.SetOptimizationProblem(sub);
      projector.SetAbsTol(opts.atol);
      projector.SetRelTol(0.0);
      projector.SetMaxIter(opts.max_iter);
      projector.SetPrintLevel(1);
      Vector z0(sub_sizes.Sum()), z(sub_sizes.Sum());
      MultiVector Z0(z0, sub_sizes), Z(z, sub_sizes);
      for (int k = 0; k < num_materials; k++) { Z0[k] = Y[E(k)]; }
      projector.Mult(z0, z);
      for (int k = 0; k < num_materials; k++) { Y[E(k)] = Z[k]; }
   }
   // DIAGNOSTIC (2026-12-20): stage-2 output, a = ind, b = rho.
   for (int k = 0; k < num_materials; k++)
   { DiagNonFinite(comm, "stage2 e out", k, Y[E(k)], &Y[Eta(k)], &Y[Rho(k)]); }

   // Back to the interleaved state; the velocity goes to every material.
   for (int k = 0; k < num_materials; k++)
   {
      for (int i = 0; i < 3; i++)
      {
         s.MakeRef(x, k*per_mat + i*size_qf, size_qf);
         s = Y[i < 2 ? 4*k + i : E(k)];
      }
      for (int d = 0; d < n_vel; d++)
      {
         s.MakeRef(x, k*per_mat + 3*size_qf + d*size_v1, size_v1);
         s = Y[Vel(d)];
      }
   }

   // Physical pressure of the recovered state, against the pressure box. The
   // masked figure is the meaningful one: a pressure bound at a quadrature
   // point that carries no material does not constrain anything physical.
   real_t pviol_all = 0.0, pviol_mat = 0.0, maxP = 0.0;
   for (int k = 0; k < num_materials; k++)
   {
      const Vector &ind_k = Y[Eta(k)];
      QuadratureFunction rho_k(&qspace, Y[Rho(k)].GetData());
      QuadratureFunction P_k(&qspace);
      PressureQF(opts.gamma_minus_one[k], rho_k, Y[E(k)], P_k);
      for (int i = 0; i < size_qf; i++)
      {
         const real_t v = std::max(P_k(i) - p_max[k](i), p_min[k](i) - P_k(i));
         pviol_all = std::max(pviol_all, v);
         if (ind_k(i) > opts.ind_tol)
         {
            pviol_mat = std::max(pviol_mat, v);
            maxP = std::max(maxP, P_k(i));
         }
      }
   }
   pviol_all = allreduce(comm, pviol_all, MPI_MAX);
   pviol_mat = allreduce(comm, pviol_mat, MPI_MAX);
   maxP      = allreduce(comm, maxP,      MPI_MAX);
   if (Mpi::Root())
   {
      out << "  Final pressure-bound violation = " << pviol_mat
          << " where material is present, " << pviol_all << " raw"
          << " (maxP = " << maxP << ")" << std::endl;
   }
}

}
