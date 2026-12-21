#include "remap.hpp"

namespace mfem
{


QuadratureDomainLFIntegrator::QuadratureDomainLFIntegrator(
   const QuadratureFunction &qf,
   FiniteElementSpace &fes)
   : qf(qf)
   , qspace(dynamic_cast<const QuadratureSpace*>(qf.GetSpace()))
   , fespace(&fes)
{
   MFEM_VERIFY(fes.FEColl()->GetMapType(fes.GetMesh()->Dimension())
               == FiniteElement::MapType::VALUE,
               "QuadratureLinearForm only supports finite element space with value maps.");
   MFEM_VERIFY(fes.GetVDim() == 1,
               "QuadratureLinearForm only supports scalar finite element spaces.");
   MFEM_VERIFY(qspace != nullptr,
               "QuadratureFunction must be defined on a QuadratureSpace.");
   dof2q.resize(fes.GetMaxElementOrder()+1);
   for (int elem=0; elem<fes.GetNE(); elem++)
   {
      const FiniteElement &fe = *fespace->GetFE(elem);
      const IntegrationRule &ir = qspace->GetIntRule(elem);
      int fe_order = fe.GetOrder();
      int ir_order = ir.GetOrder();
      if (ir_order >= dof2q[fe_order].size())
      {
         dof2q[fe_order].resize(ir_order+1);
      }
      if (dof2q[fe_order][ir_order]) { continue; }

      // Create the matrix that maps quadrature points to element dofs
      const int dof = fe.GetDof();
      const int nq = ir.GetNPoints();
      dof2q[fe_order][ir_order]  = std::make_unique<DenseMatrix>(dof, nq);
      DenseMatrix &Q2E = *dof2q[fe_order][ir_order];
      Vector shape;
      for (int i=0; i<nq; i++)
      {
         Q2E.GetColumnReference(i, shape);
         fe.CalcShape(ir.IntPoint(i), shape);
      }
   }
   this->qf *= qspace->GetWeights();
}

void QuadratureDomainLFIntegrator::AssembleRHSElementVect(
   const FiniteElement &el,
   ElementTransformation &Tr,
   Vector &elvect)
{
   const int i = Tr.ElementNo;
   const int fe_order = el.GetOrder();
   const int dof = el.GetDof();
   elvect.SetSize(dof);

   const IntegrationRule &ir = qspace->GetIntRule(i);

   const int ir_order = ir.GetOrder();
   qf.GetValues(i, qvals);

   const DenseMatrix &Q2E = *dof2q[fe_order][ir_order];
   Q2E.Mult(qvals, elvect);
}

// QuadratureFunction to dual vector, <qf, v> = \int qf v dx
// The returned vector is a T-vector in dual space.
QuadratureLinearForm::QuadratureLinearForm(QuadratureSpace &qs,
                                           FiniteElementSpace &fes)
   : Operator(fes.GetTrueVSize(), qs.GetSize())
   , qspace(qs)
   , fespace(fes)
   , parallel(false)
{
   MFEM_VERIFY(fes.FEColl()->GetMapType(fes.GetMesh()->Dimension())
               == FiniteElement::MapType::VALUE,
               "QuadratureLinearForm only supports finite element space with value maps.");
   MFEM_VERIFY(fes.GetVDim() == 1,
               "QuadratureLinearForm only supports scalar finite element spaces.");
   dof2q.resize(fes.GetMaxElementOrder()+1);
   for (int elem=0; elem<fes.GetNE(); elem++)
   {
      const FiniteElement &fe = *fespace.GetFE(elem);
      const IntegrationRule &ir = qspace.GetIntRule(elem);
      int fe_order = fe.GetOrder();
      int ir_order = ir.GetOrder();
      if (ir_order >= dof2q[fe_order].size())
      {
         dof2q[fe_order].resize(ir_order+1);
      }
      if (dof2q[fe_order][ir_order]) { continue; }

      // Create the matrix that maps quadrature points to element dofs
      const int dof = fe.GetDof();
      const int nq = ir.GetNPoints();
      dof2q[fe_order][ir_order]  = std::make_unique<DenseMatrix>(dof, nq);
      DenseMatrix &Q2E = *dof2q[fe_order][ir_order];
      Vector shape;
      for (int i=0; i<nq; i++)
      {
         Q2E.GetColumnReference(i, shape);
         fe.CalcShape(ir.IntPoint(i), shape);
      }
   }
#ifdef MFEM_USE_MPI
   ParFiniteElementSpace *pfes =
      dynamic_cast<ParFiniteElementSpace*>(&fes);
   if (pfes)
   {
      parallel = true;
      L_vec.SetSize(fes.GetVSize());
   }
#endif
}

void QuadratureLinearForm::Mult(const Vector &x, Vector &y) const
{
   y.SetSize(height);
   if (!parallel) { y = 0.0; L_vec.MakeRef(y, 0); }
   else { L_vec = 0.0; }

   Q_vec = x;
   Q_vec *= qspace.GetWeights();
   QuadratureFunction qf(&qspace, Q_vec.GetData());
   Array<int> vdofs;
   Vector elvect, qvals;
   for (int i=0; i<fespace.GetNE(); i++)
   {
      const FiniteElement &fe = *fespace.GetFE(i);
      fespace.GetElementVDofs(i, vdofs);
      const int fe_order = fe.GetOrder();
      const int dof = fe.GetDof();
      elvect.SetSize(dof);

      const IntegrationRule &ir = qspace.GetIntRule(i);
      const int ir_order = ir.GetOrder();
      qf.GetValues(i, qvals);

      const DenseMatrix &Q2E = *dof2q[fe_order][ir_order];
      Q2E.Mult(qvals, elvect);
      L_vec.AddElementVector(vdofs, elvect);
   }
   if (parallel)
   {
      const Operator* prolong = fespace.GetProlongationMatrix();
      prolong->MultTranspose(L_vec, y);
   }
}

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
void MultiMassOperator::Append(MassOperator &m)
{
   mass.Append(&m);
   offsets.Append(offsets.Last() + m.Height());
   height += m.Height();
   width += m.Height();
}
// y = M*x
void MultiMassOperator::Mult(const Vector &x, Vector &y) const
{
   const BlockVector x_block(x.GetData(), offsets);
   y.SetSize(height);
   BlockVector y_block(y.GetData(), offsets);
   for (int i=0; i<mass.Size(); i++)
   {
      mass[i]->Mult(x_block.GetBlock(i), y_block.GetBlock(i));
   }
}
// y = M^{-1}*x
void MultiMassOperator::Riesz(const Vector &x, Vector &y) const
{
   const BlockVector x_block(x.GetData(), offsets);
   y.SetSize(height);
   BlockVector y_block(y.GetData(), offsets);
   for (int i=0; i<mass.Size(); i++)
   {
      mass[i]->Riesz(x_block.GetBlock(i), y_block.GetBlock(i));
   }
}
// M
Operator &MultiMassOperator::GetGradient(const Vector &x) const
{
   M = std::make_unique<BlockOperator>(offsets);
   for (int i=0; i<mass.Size(); i++)
   {
      M->SetBlock(i, i, mass[i]);
   }
   return *M;
}
// z = M*(x-y)
void MultiMassOperator::MultDiff(const Vector &x, const Vector &y,
                                 Vector &z) const
{
   const BlockVector x_block(x.GetData(), offsets);
   const BlockVector y_block(y.GetData(), offsets);
   z.SetSize(height);
   BlockVector z_block(z.GetData(), offsets);
   for (int i=0; i<mass.Size(); i++)
   {
      mass[i]->MultDiff(x_block.GetBlock(i), y_block.GetBlock(i),
                        z_block.GetBlock(i));
   }
}
// y^T*M*x
real_t MultiMassOperator::InnerProduct(const Vector &x, const Vector &y) const
{
   const BlockVector x_block(x.GetData(), offsets);
   const BlockVector y_block(y.GetData(), offsets);
   real_t result = 0.0;
   for (int i=0; i<mass.Size(); i++)
   {
      result += mass[i]->InnerProduct(x_block.GetBlock(i),
                                      y_block.GetBlock(i));
   }
   return result;
}
// ||(x-y)||_M^2 = sqrt((x-y)^T*M*(x-y))^2
real_t MultiMassOperator::DistanceSquaredTo(const Vector &x,
                                            const Vector &y) const
{
   const BlockVector x_block(x.GetData(), offsets);
   const BlockVector y_block(y.GetData(), offsets);
   real_t result = 0.0;
   for (int i=0; i<mass.Size(); i++)
   {
      result += mass[i]->DistanceSquaredTo(x_block.GetBlock(i),
                                           y_block.GetBlock(i));
   }
   return result;
}
// ||(x-y)||_M = sqrt((x-y)^T*M*(x-y))

MultiL2RieszMap::MultiL2RieszMap(QuadratureSpace &qspace,
                                 std::vector<ParFiniteElementSpace*> fes,
                                 const Array<int> space_idx)
   : qspace(qspace)
   , fespace(fes)
   , space_idx(space_idx)
   , num_vars(space_idx.Size())
   , mass(fes.size())
   , mass_prec(fes.size())
   , projector(fes.size())
{
   for (int i=0; i<fespace.size(); i++)
   {
      ParBilinearForm curr_mass(fespace[i]);
      curr_mass.AddDomainIntegrator(new MassIntegrator());
      curr_mass.Assemble();
      curr_mass.Finalize();
      mass[i].reset(curr_mass.ParallelAssemble());
      if (dynamic_cast<const L2_FECollection*>(fespace[i]->FEColl()))
      {
         ParBilinearForm curr_mass_inv(fespace[i]);
         curr_mass_inv.AddDomainIntegrator(new InverseIntegrator(new MassIntegrator()));
         curr_mass_inv.Assemble();
         curr_mass_inv.Finalize();
         projector[i].reset(curr_mass_inv.ParallelAssemble());
      }
      else if (fespace[i]->FEColl()->GetMapType(fes[i]->GetMesh()->Dimension()) ==
               FiniteElement::VALUE)
      {
         mass_prec[i] = std::make_unique<HypreBoomerAMG>(static_cast<HypreParMatrix&>
                                                         (*mass[i]));
         projector[i] = std::make_unique<HyprePCG>(fespace[i]->GetComm());
         HyprePCG *solver = static_cast<HyprePCG*>(projector[i].get());
         mass_prec[i]->SetPrintLevel(0);
         solver->SetAbsTol(1e-10);
         solver->SetMaxIter(1e06);
         solver->SetPrintLevel(0);
         solver->SetPreconditioner(*mass_prec[i]);
         solver->SetOperator(static_cast<const HypreParMatrix&>(*mass[i]));
         // HyprePCG defaults iterative_mode to true, i.e. it treats the output
         // vector as the initial guess. Mult() below does not initialize it, so
         // start from zero to keep the result independent of caller-supplied
         // memory (see the matching note in MassOperator).
         solver->iterative_mode = false;
      }
      else
      {
         MFEM_ABORT("MultiL2Projector: Only L2 or H1 spaces are supported.");
      }
   }
   offsets.SetSize(0);
   offsets.Append(0);
   for (auto s : space_idx)
   {
      s == -1 ? offsets.Append(qspace.GetSize())
      : offsets.Append(fespace[s]->GetTrueVSize());
   }
   offsets.PartialSum();
   width = height = offsets.Last();
}

// From Dual to Primal (mass inverse)
void MultiL2RieszMap::Mult(const Vector &x, Vector &y) const
{
   y.SetSize(height);
   BlockVector x_block(const_cast<Vector&>(x), offsets);
   BlockVector y_block(y, offsets);

   for (int i=0; i<num_vars; i++)
   {
      const int sid = space_idx[i];
      if (sid < 0) // QuadratureFunction
      {
         // just copy the data
         y_block.GetBlock(i) = x_block.GetBlock(i);
         y_block.GetBlock(i) /= qspace.GetWeights();
      }
      else // FiniteElementSpace
      {
         projector[sid]->Mult(x_block.GetBlock(i), y_block.GetBlock(i));
      }
   }
}
// From Primal to Dual (mass)
void MultiL2RieszMap::MultTranspose(const Vector &x, Vector &y) const
{
   y.SetSize(height);
   BlockVector x_block(const_cast<Vector&>(x), offsets);
   BlockVector y_block(y, offsets);

   for (int i=0; i<num_vars; i++)
   {
      const int sid = space_idx[i];
      if (sid < 0) // QuadratureFunction
      {
         // just copy the data
         y_block.GetBlock(i) = x_block.GetBlock(i);
         y_block.GetBlock(i) *= qspace.GetWeights();
      }
      else // FiniteElementSpace
      {
         mass[sid]->Mult(x_block.GetBlock(i), y_block.GetBlock(i));
      }
   }
}
// return u^T M v
real_t MultiL2RieszMap::InnerProduct(const Vector &x, const Vector &y) const
{
   BlockVector x_block(const_cast<Vector&>(x), offsets);
   BlockVector y_block(const_cast<Vector&>(y), offsets);
   real_t result = 0.0;
   aux.resize(fespace.size() + 1);

   for (int i=0; i<num_vars; i++)
   {
      const int sid = space_idx[i];
      if (sid < 0) // QuadratureFunction
      {
         aux.back() = x_block.GetBlock(i);
         aux.back() *= qspace.GetWeights();
         result += aux.back() * y_block.GetBlock(i);
      }
      else // FiniteElementSpace
      {
         aux[sid].SetSize(fespace[sid]->GetTrueVSize());
         mass[sid]->Mult(x_block.GetBlock(i), aux[sid]);
         result += aux[sid]*y_block.GetBlock(i);
      }
   }
   MPI_Allreduce(MPI_IN_PLACE, &result, 1,
                 MPITypeMap<real_t>::mpi_type, MPI_SUM, MPI_COMM_WORLD);
   return result;
}

namespace remap
{
/// @brief A collection of conservative quantities that are considered in remap problems.


void remap_functionals(const int optType, const int dim,
                       std::vector<std::function<real_t(const Vector &)>> &f,
                       std::vector<std::function<void(const Vector &, Vector &)>> &df,
                       Array<int> &space_idx)
{
   f.resize(0);
   df.resize(0);
   space_idx.SetSize(0);

   f.push_back(volume_f);
   df.push_back(volume_df);
   space_idx.Append(-1);
   if (optType == 0) { return; }

   f.push_back(mass_f);
   df.push_back(mass_df);
   space_idx.Append(-1);
   if (optType == 1) { return; }

   if (optType == 2)
   {
      f.push_back(potential_f);
      df.push_back(potential_df);
      space_idx.Append(0); // L2
      return;
   }
   f.push_back(energy_f);
   df.push_back(energy_df);
   space_idx.Append(0); // L2
   for (int i=0; i<dim; i++)
   {
      f.push_back([i](const Vector &u) { return momentum_f(u, i); });
      df.push_back([i](const Vector &u, Vector &g) { momentum_df(u, g, i); });
      space_idx.Append(1); // H1
   }
}



} // namespace remap

} // namespace mfem

