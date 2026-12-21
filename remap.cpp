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

} // namespace mfem

