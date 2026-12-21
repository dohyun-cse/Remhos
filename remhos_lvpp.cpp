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

// Pressure p = gm1 * rho * e at the quadrature points, with rho and e both
// quadrature functions.
static void PressureQF(real_t gm1, const QuadratureFunction &rho,
                       const Vector &e, QuadratureFunction &p)
{
   const int n = rho.Size();
   p.SetSize(n);
   for (int i = 0; i < n; i++) { p(i) = gm1 * rho(i) * e(i); }
}

TwoStagePressureRemap::TwoStagePressureRemap(
   QuadratureSpace &qspace_,
   ParFiniteElementSpace &pfes_v_scalar_,
   MassOperator &mass_q_, MassOperator &mass_h1_,
   int num_materials_, int dim_, bool remap_v_, const Options &opts_)
   : qspace(qspace_), pfes_v_scalar(pfes_v_scalar_)
   , mass_q(mass_q_), mass_h1(mass_h1_)
   , num_materials(num_materials_), dim(dim_), remap_v(remap_v_), opts(opts_)
   , size_qf(qspace_.GetSize())
   , size_v1(pfes_v_scalar_.GetTrueVSize())
   , num_vel(dim_ * (int)remap_v_)
   , per_mat(3*size_qf + num_vel*size_v1)
   , iv(3*num_materials)
   , ie(iv + num_vel)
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

   if (Mpi::Root())
   {
      out << "\nPressure control, stage 1: project (ind, rho, p"
          << (remap_v ? ", v)" : ")") << std::endl;
   }

   // State, bounds and objective target, one block per field. The velocity is
   // shared: material 0's copy in x is used.
   const int nf = ie + num_materials;
   Array<int> sizes(nf), offsets(nf + 1);
   for (int i = 0; i < nf; i++)
   {
      sizes[i] = (i >= iv && i < ie) ? size_v1 : size_qf;
   }
   offsets[0] = 0;
   for (int i = 0; i < nf; i++) { offsets[i+1] = offsets[i] + sizes[i]; }
   BlockVector X(offsets), lo(offsets), hi(offsets), Xt(offsets);

   // The interpolated energy is needed in stage 2 as a fallback target.
   Vector e_interp(num_materials*size_qf);
   real_t pviol_interp = 0.0;
   for (int k = 0; k < num_materials; k++)
   {
      const int b = k*per_mat;
      auto get = [&](Vector &dst, const Vector &v, int slot)
      {
         const Vector src(const_cast<real_t*>(v.GetData()) + b + slot*size_qf,
                          size_qf);
         dst = src;
      };
      get(X.GetBlock(3*k), x, 0);
      get(lo.GetBlock(3*k), x_min, 0);
      get(hi.GetBlock(3*k), x_max, 0);
      get(X.GetBlock(3*k + 1), x, 1);
      get(lo.GetBlock(3*k + 1), x_min, 1);
      get(hi.GetBlock(3*k + 1), x_max, 1);
      get(X.GetBlock(ie + k), x, 2);
      get(lo.GetBlock(ie + k), x_min, 2);
      get(hi.GetBlock(ie + k), x_max, 2);
      e_interp.SetVector(X.GetBlock(ie + k), k*size_qf);

      // The interpolated pressure rho_interp*e_interp, clamped into the
      // pressure box, with the box itself as the bound.
      QuadratureFunction rho_k(&qspace, X.GetBlock(3*k + 1).GetData());
      QuadratureFunction p_init(&qspace);
      PressureQF(opts.gamma_minus_one[k], rho_k, X.GetBlock(ie + k), p_init);
      Vector &p0 = X.GetBlock(3*k + 2);
      const Vector &ind_k = X.GetBlock(3*k);
      for (int i = 0; i < size_qf; i++)
      {
         if (ind_k(i) > opts.ind_tol)
         {
            pviol_interp = std::max(pviol_interp,
                                    std::max(p_init(i) - p_max[k](i),
                                             p_min[k](i) - p_init(i)));
         }
         p0(i) = std::min(std::max(p_init(i), p_min[k](i)), p_max[k](i));
      }
      lo.GetBlock(3*k + 2) = p_min[k];
      hi.GetBlock(3*k + 2) = p_max[k];
   }
   for (int d = 0; d < num_vel; d++)
   {
      const int b = 3*size_qf + d*size_v1;
      for (int i = 0; i < size_v1; i++)
      {
         X.GetBlock(iv + d)(i)  = x(b + i);
         lo.GetBlock(iv + d)(i) = x_min(b + i);
         hi.GetBlock(iv + d)(i) = x_max(b + i);
      }
   }
   Xt = X;
   pviol_interp = allreduce(comm, pviol_interp, MPI_MAX);
   if (Mpi::Root())
   {
      out << "  Interpolated pressure-bound violation (where material present)"
          << " = " << pviol_interp << std::endl;
   }

   // Problem: 0.5 |X - Xt|_M^2 subject to the conservation laws, in both the
   // (eta, rho, p, v) and the (eta, rho, e, v) variables. The bounds are
   // borrowed, so that stage 2 can set the energy box.
   OptimizationProblem prob;
   for (int i = 0; i < nf; i++)
   {
      prob.RegisterField(sizes[i]);
      prob.SetFieldBounds(i, lo.GetBlock(i), hi.GetBlock(i), false);
   }
   Vector dummy;
   BlockOperator M(offsets);
   for (int i = 0; i < nf; i++)
   {
      const bool vel = i >= iv && i < ie;
      M.SetDiagonalBlock(i, &(vel ? mass_h1 : mass_q).GetGradient(dummy));
   }
   QuadraticResponse obj(comm, M);
   obj.SetShift(Xt);
   Array<int> all_fields(nf);
   for (int i = 0; i < nf; i++) { all_fields[i] = i; }
   const int obj_id = prob.RegisterResponse(ResponseRole::Objective(),
                                            all_fields, &obj);

   std::vector<std::unique_ptr<IntegralFunctionalBase>> laws;
   Array<int> funcs1({obj_id}), funcs2({obj_id});
   // int f(eta_k, rho_k, ...) dx = target on fields ids
   auto add = [&](IntegralFunctionalBase *f, const Array<int> &ids, real_t target,
                  Array<int> &stage)
   {
      laws.emplace_back(f);
      stage.Append(prob.RegisterResponse(ResponseRole::Equality(target), ids, f));
   };
   for (int k = 0; k < num_materials; k++)
   {
      const real_t gm1 = opts.gamma_minus_one[k];
      const int eta = 3*k, rho = 3*k + 1, p = 3*k + 2, e = ie + k;
      add(new IntegralFunctional<Volume>(qspace), Array<int>({eta}), volume_0(k), funcs1);
      add(new IntegralFunctional<Mass>(qspace), Array<int>({eta, rho}), mass_0(k), funcs1);
      if (!remap_v)
      {
         add(new IntegralFunctional<PressureInternalEnergy>(
                qspace, PressureInternalEnergy{gm1}), Array<int>({eta, p}), energy_0(k), funcs1);
         add(new IntegralFunctional<InternalEnergy>(qspace), Array<int>({eta, rho, e}),
             energy_0(k), funcs2);
         continue;
      }
      // total energy, with v as H1 inputs
      IntegralFunctionalBase *energy_p, *energy_e;
      if (dim == 2)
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
      Array<int> ids_p({eta, rho, p}), ids_e({eta, rho, e});
      for (int d = 0; d < dim; d++)
      {
         energy_p->SetFESpace(3 + d, pfes_v_scalar);
         energy_e->SetFESpace(3 + d, pfes_v_scalar);
         ids_p.Append(iv + d);
         ids_e.Append(iv + d);
      }
      add(energy_p, ids_p, energy_0(k), funcs1);
      for (int d = 0; d < dim; d++)
      {
         auto *moment = new IntegralFunctional<DirMomentum>(qspace);
         moment->SetFESpace(2, pfes_v_scalar);
         add(moment, Array<int>({eta, rho, iv + d}), moment_0(k*dim + d), funcs1);
      }
      add(energy_e, ids_e, energy_0(k), funcs2);
   }

   SolveStage1(prob, funcs1, X, p_min, p_max);
   SolveStage2(prob, funcs2, X, lo, hi, Xt, p_min, p_max, e_interp);

   // Back to the per-material layout, with the shared velocity in every copy.
   for (int k = 0; k < num_materials; k++)
   {
      const int b = k*per_mat;
      x.SetVector(X.GetBlock(3*k), b);
      x.SetVector(X.GetBlock(3*k + 1), b + size_qf);
      x.SetVector(X.GetBlock(ie + k), b + 2*size_qf);
      for (int d = 0; d < num_vel; d++)
      {
         x.SetVector(X.GetBlock(iv + d), b + 3*size_qf + d*size_v1);
      }
   }

}

void TwoStagePressureRemap::SolveStage1(const OptimizationProblem &prob,
                                        const Array<int> &funcs,
                                        BlockVector &X,
                                        const std::vector<Vector> &p_min,
                                        const std::vector<Vector> &p_max)
{
   MPI_Comm comm = pfes_v_scalar.GetComm();

   // The leading fields, with the energy frozen.
   const int nf = ie;
   Array<int> fields(nf);
   MultiMassOperator mass;
   for (int i = 0; i < nf; i++)
   {
      fields[i] = i;
      mass.Append(i < iv ? mass_q : mass_h1);
   }
   const MultiVector Xmv(X, prob.GetFieldSizes());
   SubOptimizationProblem sub = prob.MakeSubProblem(fields, funcs, &Xmv);
   sub.Finalize();

   Dykstra projector(comm, mass, opts.atol, opts.max_iter);
   projector.SetAndersonAcceleration(opts.anderson_window, opts.anderson_beta);
   // Sum-to-one couples the per-material indicators; with a single material it
   // would force eta == 1 everywhere, contradicting the volume constraint.
   if (num_materials > 1)
   {
      Array<int> ind_fields(num_materials);
      for (int k = 0; k < num_materials; k++) { ind_fields[k] = 3*k; }
      projector.EnforceSumToOne(ind_fields);
   }
   projector.SetOptimizationProblem(sub);

   Vector x1(X, 0, X.GetBlock(ie).GetData() - X.GetData());
   const Vector x1_0(x1);
   projector.Mult(x1_0, x1);

   // The pressure is bounded by construction; report it as a sanity check.
   real_t pviol = 0.0;
   for (int k = 0; k < num_materials; k++)
   {
      const Vector &pk = X.GetBlock(3*k + 2);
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
          << std::endl;
   }
}

void TwoStagePressureRemap::SolveStage2(const OptimizationProblem &prob,
                                        const Array<int> &funcs,
                                        BlockVector &X, BlockVector &lo,
                                        BlockVector &hi, BlockVector &Xt,
                                        const std::vector<Vector> &p_min,
                                        const std::vector<Vector> &p_max,
                                        const Vector &e_interp)
{
   MPI_Comm comm = pfes_v_scalar.GetComm();
   if (Mpi::Root())
   {
      out << "\nPressure control, stage 2: project e at frozen (ind, rho"
          << (remap_v ? ", v)" : ")") << std::endl;
   }

   EnergyBoxReport rep_all;
   Vector g_quad(size_qf);

   for (int k = 0; k < num_materials; k++)
   {
      const real_t gm1 = opts.gamma_minus_one[k];
      const Vector &ind_star = X.GetBlock(3*k);
      const Vector &rho_star = X.GetBlock(3*k + 1);
      const Vector &p_star   = X.GetBlock(3*k + 2);
      Vector &e_lo = lo.GetBlock(ie + k), &e_hi = hi.GetBlock(ie + k);

      // Density floor, relative to the material's largest density so it does
      // not depend on units. Same convention as the box construction.
      real_t rho_scale = 0.0;
      for (int i = 0; i < size_qf; i++)
      { rho_scale = std::max(rho_scale, std::abs(rho_star(i))); }
      rho_scale = allreduce(comm, rho_scale, MPI_MAX);
      const real_t rho_floor = opts.rho_tol_rel * rho_scale;

      // Target first, since the box is required to keep it feasible. The energy
      // consistent with the stage-1 pressure, evaluated at the quadrature
      // points. Where the material is absent the pressure carries no
      // information and the interpolated energy is used instead.
      Vector &e_k = X.GetBlock(ie + k);
      const Vector e_int_k(const_cast<Vector&>(e_interp).GetData() + k*size_qf,
                           size_qf);
      if (opts.e_target_from_pressure)
      {
         // g = p/((gamma-1)*rho) at the quadrature points. Where the material is
         // absent or the density is negligible, p carries no info about e, so the
         // interpolated energy is used there instead.
         for (int i = 0; i < size_qf; i++)
         {
            const bool informative = rho_star(i) > rho_floor;
            g_quad(i) = informative ? p_star(i) / (gm1 * rho_star(i)) : e_int_k(i);
         }
         e_k = g_quad;
      }
      else { e_k = e_int_k; }
      Xt.GetBlock(ie + k) = e_k;

      // Box: the energy values admissible for both the energy DMP bound and
      // the pressure bound at the frozen density. e_lo, e_hi hold the DMP box.
      const EnergyBoxReport r =
         IntersectEnergyBoxWithPressure(comm,
                                        rho_star, p_min[k], p_max[k], ind_star,
                                        gm1,
                                        opts.ind_tol, opts.rho_tol_rel,
                                        e_lo, e_hi);
      rep_all.max_tighten = std::max(rep_all.max_tighten, r.max_tighten);
      rep_all.max_clip    = std::max(rep_all.max_clip, r.max_clip);
      rep_all.max_dmp_excursion = std::max(rep_all.max_dmp_excursion,
                                           r.max_dmp_excursion);
      rep_all.max_p_excursion = std::max(rep_all.max_p_excursion,
                                         r.max_p_excursion);
      rep_all.n_empty    += r.n_empty;

      for (int i = 0; i < size_qf; i++)
      {
         e_k(i) = std::min(std::max(e_k(i), e_lo(i)), e_hi(i));
      }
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

   // The trailing fields: one energy law per material, everything else frozen.
   Array<int> fields(num_materials);
   MultiMassOperator mass;
   for (int k = 0; k < num_materials; k++)
   {
      fields[k] = ie + k;
      mass.Append(mass_q);
   }
   const MultiVector Xmv(X, prob.GetFieldSizes());
   SubOptimizationProblem sub = prob.MakeSubProblem(fields, funcs, &Xmv);
   sub.Finalize();

   Dykstra projector(comm, mass, opts.atol, opts.max_iter);
   projector.SetAndersonAcceleration(opts.anderson_window, opts.anderson_beta);
   projector.SetOptimizationProblem(sub);

   Vector x2(X, X.GetBlock(ie).GetData() - X.GetData(),
             num_materials*size_qf);
   const Vector x2_0(x2);
   projector.Mult(x2_0, x2);

   // Physical pressure of the recovered state, against the pressure box. The
   // masked figure is the meaningful one: a pressure bound at a quadrature
   // point that carries no material does not constrain anything physical.
   real_t pviol = 0.0, pviol_mat = 0.0, maxP = 0.0;
   for (int k = 0; k < num_materials; k++)
   {
      const Vector &ind_k = X.GetBlock(3*k);
      QuadratureFunction rho_k(&qspace, X.GetBlock(3*k + 1).GetData());
      QuadratureFunction P_k(&qspace);
      PressureQF(opts.gamma_minus_one[k], rho_k, X.GetBlock(ie + k), P_k);
      for (int i = 0; i < size_qf; i++)
      {
         const real_t v = std::max(P_k(i) - p_max[k](i), p_min[k](i) - P_k(i));
         pviol = std::max(pviol, v);
         if (ind_k(i) > opts.ind_tol)
         {
            pviol_mat = std::max(pviol_mat, v);
            maxP = std::max(maxP, P_k(i));
         }
      }
   }
   pviol     = allreduce(comm, pviol,     MPI_MAX);
   pviol_mat = allreduce(comm, pviol_mat, MPI_MAX);
   maxP      = allreduce(comm, maxP,      MPI_MAX);
   if (Mpi::Root())
   {
      out << "  Final pressure-bound violation = " << pviol_mat
          << " where material is present, " << pviol << " raw"
          << " (maxP = " << maxP << ")" << std::endl;
   }
}

}
