#include "remap.hpp"

namespace mfem
{


MassOperator::MassOperator(QuadratureSpace &qspace)
   : Operator(qspace.GetSize())
{
   M = std::make_unique<SparseMatrix>(qspace.GetWeights());
   static_cast<SparseMatrix&>(*M).Finalize();
   Vector w_inv = qspace.GetWeights();
   w_inv.Reciprocal();
   M_inv = std::make_unique<SparseMatrix>(w_inv);
   static_cast<SparseMatrix&>(*M_inv).Finalize();
#ifdef MFEM_USE_MPI
   ParMesh *pm = dynamic_cast<ParMesh*>(qspace.GetMesh());
   if (pm)
   {
      comm = pm->GetComm();

      std::unique_ptr<Operator> M_ser(std::move(M));
      std::unique_ptr<Operator> M_inv_ser(std::move(M_inv));
      Array<HYPRE_BigInt> * glb_cols(&cols);

      HYPRE_BigInt n = qspace.GetSize();
      pm->GenerateOffsets(1, &n, &glb_cols);
      int * Jloc = static_cast<SparseMatrix&>(*M_ser).GetJ();
      Array<HYPRE_BigInt> Jglb(M_ser->Width());
      for (int i=0; i<n; i++) { Jglb[i] = Jloc[i] + cols[0]; }

      M = std::make_unique<HypreParMatrix>(
             comm, n, cols.Last(), cols.Last(),
             static_cast<SparseMatrix&>(*M_ser).GetI(),
             Jglb.GetData(),
             static_cast<SparseMatrix&>(*M_ser).GetData(),
             cols.GetData(), cols.GetData()); // constructor with 9 arguments
      M_inv = std::make_unique<HypreParMatrix>(
                 comm, n, cols.Last(), cols.Last(),
                 static_cast<SparseMatrix&>(*M_inv_ser).GetI(),
                 Jglb.GetData(),
                 static_cast<SparseMatrix&>(*M_inv_ser).GetData(),
                 cols.GetData(), cols.GetData()); // constructor with 9 arguments
   }
#endif
}

MassOperator::MassOperator(FiniteElementSpace &fespace)
   : Operator(fespace.GetTrueVSize())
{
   std::unique_ptr<BilinearForm> mass;
   std::unique_ptr<BilinearForm> inv_mass;
   BilinearFormIntegrator *mass_intg = nullptr;
   BilinearFormIntegrator *inv_mass_intg = nullptr;
   if (fespace.GetVDim() == 1)
   {
      mass_intg = new MassIntegrator();
      if (fespace.IsDGSpace())
      {
         inv_mass_intg = new InverseIntegrator(new MassIntegrator());
      }
   }
   else if (fespace.FEColl()->GetMapType(fespace.GetMesh()->Dimension()) ==
            FiniteElement::MapType::VALUE)
   {
      mass_intg = new VectorMassIntegrator();
      if (fespace.IsDGSpace())
      {
         inv_mass_intg = new InverseIntegrator(new VectorMassIntegrator());
      }
   }
   else
   {
      mass_intg = new VectorFEMassIntegrator();
      if (fespace.IsDGSpace())
      {
         inv_mass_intg = new InverseIntegrator(new VectorFEMassIntegrator());
      }
   }
#ifdef MFEM_USE_MPI
   ParFiniteElementSpace *pfes =
      dynamic_cast<ParFiniteElementSpace*>(&fespace);
   if (pfes)
   {
      comm = pfes->GetComm();
      mass = std::make_unique<ParBilinearForm>(pfes);
      mass->AddDomainIntegrator(mass_intg);
      mass->Assemble();
      mass->Finalize();
      M.reset(static_cast<ParBilinearForm&>(*mass).ParallelAssemble());
      if (pfes->IsDGSpace())
      {
         inv_mass = std::make_unique<ParBilinearForm>(pfes);
         inv_mass->AddDomainIntegrator(inv_mass_intg);
         inv_mass->Assemble();
         inv_mass->Finalize();
         M_inv.reset(static_cast<ParBilinearForm&>(*inv_mass).ParallelAssemble());
      }
      else
      {
         M_prec = std::make_unique<HypreBoomerAMG>(static_cast<HypreParMatrix&>(*M));
         static_cast<HypreBoomerAMG&>(*M_prec).SetPrintLevel(0);

         M_inv = std::make_unique<HyprePCG>(comm);
         static_cast<HyprePCG&>(*M_inv).SetPrintLevel(0);
         static_cast<HyprePCG&>(*M_inv).SetPreconditioner(
            static_cast<HypreBoomerAMG&>(*M_prec));
         static_cast<HyprePCG&>(*M_inv).SetOperator(
            static_cast<HypreParMatrix&>(*M));
         static_cast<HyprePCG&>(*M_inv).SetAbsTol(1e-10);
         static_cast<HyprePCG&>(*M_inv).SetMaxIter(1e06);
         // No caller of Riesz warm-starts the solve, so the result must not
         // depend on the (caller-provided, often uninitialized) output vector.
         // With iterative_mode = false the solver ignores it and starts from
         // zero. Previously this was true, so an uninitialized y seeded the CG
         // and could return NaN.
         static_cast<HyprePCG&>(*M_inv).iterative_mode = false;
      }
   }
#endif
   if (!mass) // either serial build or non-parallel space
   {
      mass = std::make_unique<BilinearForm>(&fespace);
      mass->AddDomainIntegrator(mass_intg);
      mass->Assemble();
      mass->Finalize();
      M.reset(mass->LoseMat());
      if (fespace.IsDGSpace())
      {
         inv_mass = std::make_unique<BilinearForm>(&fespace);
         inv_mass->AddDomainIntegrator(inv_mass_intg);
         inv_mass->Assemble();
         inv_mass->Finalize();
         M_inv.reset(inv_mass->LoseMat());
      }
      else
      {
         M_prec = std::make_unique<GSSmoother>();
         M_inv = std::make_unique<CGSolver>();
         static_cast<CGSolver&>(*M_inv).SetPrintLevel(0);
         static_cast<CGSolver&>(*M_inv).SetPreconditioner(static_cast<GSSmoother&>
                                                          (*M_prec));
         static_cast<CGSolver&>(*M_inv).SetOperator(static_cast<const SparseMatrix&>
                                                    (*M));
         static_cast<CGSolver&>(*M_inv).SetAbsTol(1e-10);
         static_cast<CGSolver&>(*M_inv).SetRelTol(1e-10);
         static_cast<CGSolver&>(*M_inv).SetMaxIter(1e06);
         // Same reason as the parallel HyprePCG above: IterativeSolver defaults
         // iterative_mode to true, so Riesz's uninitialized output vector would
         // seed the solve. No caller warm-starts, so start from zero.
         static_cast<CGSolver&>(*M_inv).iterative_mode = false;
      }
   }


}

// z = M*(x-y)
void MassOperator::MultDiff(const Vector &x, const Vector &y, Vector &z) const
{
   MPI_Barrier(comm);
   aux = x;
   aux -= y;
   z = y;
   z.SetSize(height);
   M->Mult(aux, z);
}
// y^T*M*x
real_t MassOperator::InnerProduct(const Vector &x, const Vector &y) const
{
   aux.SetSize(height);
   M->Mult(x, aux);
   real_t result = aux*y;
#ifdef MFEM_USE_MPI
   if (comm != MPI_COMM_NULL)
   {
      MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_SUM, comm);
   }
#endif
   return result;
}

// ||(x-y)||_M^2 = sqrt((x-y)^T*M*(x-y))^2
real_t MassOperator::DistanceSquaredTo(const Vector &x, const Vector &y) const
{
   MultDiff(x, y, aux2);
   real_t result = aux2*aux;
#ifdef MFEM_USE_MPI
   if (comm != MPI_COMM_NULL)
   {
      MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_SUM, comm);
   }
#endif
   return result;
}

real_t kkt_res(const BlockVector &x,
               const BlockVector &xmin, const BlockVector &xmax,
               const BlockVector &g, const real_t tol)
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

std::vector<FiniteElementSpace*> par2normal(
   std::vector<ParFiniteElementSpace*> &par_spaces)
{
   std::vector<FiniteElementSpace*> fespaces(0);
   for (auto &p : par_spaces) { fespaces.push_back(p); }
   return fespaces;
}

std::vector<Vector*> ToRawPtrVector(const std::vector<Vector> &v)
{
   std::vector<Vector*> raw_ptrs;
   for (const auto &vec : v) { raw_ptrs.push_back(const_cast<Vector*>(&vec)); }
   return raw_ptrs;
}

void VecQF2QF(const QuadratureFunction &qf_vec,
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

void QF2VecQF(const QuadratureFunction &qf,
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

void MassOperator::Mult(const Vector &x, Vector &y) const
{
   y.SetSize(height);
   M->Mult(x, y);
}

void MassOperator::Riesz(const Vector &x, Vector &y) const
{
   y.SetSize(height);
   M_inv->Mult(x, y);
}

real_t MassOperator::DistanceTo(const Vector &x, const Vector &y) const
{
   return std::sqrt(DistanceSquaredTo(x, y));
}

real_t remap::volume_f(const Vector &u)
{ return u[0]; }

void remap::volume_df(const Vector &u, Vector &grad_u)
{
   grad_u.SetSize(u.Size()); grad_u = 0.0;
   grad_u[0] = 1.0;
}

real_t remap::mass_f(const Vector &u)
{ return u[0]*u[1]; }

void remap::mass_df(const Vector &u, Vector &grad_u)
{
   grad_u.SetSize(u.Size()); grad_u = 0.0;
   grad_u[0] = u[1];
   grad_u[1] = u[0];
}

real_t remap::potential_f(const Vector &u)
{ return u[0]*u[1]*u[2]; }

void remap::potential_df(const Vector &u, Vector &grad_u)
{
   grad_u.SetSize(u.Size()); grad_u = 0.0;
   grad_u[0] = u[1]*u[2];
   grad_u[1] = u[0]*u[2];
   grad_u[2] = u[0]*u[1];

}

real_t remap::energy_f(const Vector &u)
{
   MFEM_ASSERT(u.Size() > 3,
               "energy_f: Energy functional requires at least 4 components: [eta, rho, e, v1, v2, ...]");
   real_t energy = u[2];
   for (int i=3; i<u.Size(); i++) { energy += u[i]*u[i]*0.5; }
   return u[0]*u[1]*energy;
}

void remap::energy_df(const Vector &u, Vector &grad_u)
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

real_t remap::momentum_f(const Vector &u, const int comp)
{
   MFEM_ASSERT(u.Size() > 3,
               "momentum_f: Momentum functional requires at least 4 components: [eta, rho, e, v1, v2, ...]");
   return u[0]*u[1]*u[3+comp];
}

void remap::momentum_df(const Vector &u, Vector &grad_u, const int comp)
{
   MFEM_ASSERT(u.Size() > 3,
               "momentum_df: Momentum functional requires at least 4 components: [eta, rho, e, v1, v2, ...]");
   grad_u.SetSize(u.Size()); grad_u = 0.0;
   grad_u[0] = u[1]*u[3+comp];
   grad_u[1] = u[0]*u[3+comp];
   grad_u[3+comp] = u[0]*u[1];
}

real_t MappedGridFunctionCoefficient::Eval(ElementTransformation &T,
                                           const IntegrationPoint &ip)
{
   return F(GridFunctionCoefficient::Eval(T, ip), T, ip);
}

} // namespace mfem

