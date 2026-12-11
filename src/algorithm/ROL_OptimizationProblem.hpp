// @HEADER
// *****************************************************************************
//               Rapid Optimization Library (ROL) Package
//
// Copyright 2014 NTESS and the ROL contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef ROL_OPTIMIZATIONPROBLEM_HPP
#define ROL_OPTIMIZATIONPROBLEM_HPP

#include <utility>

#include "ROL_ConstraintManager.hpp"
#include "ROL_SlacklessObjective.hpp"

// Stochastic Includes
#include "ROL_SampleGenerator.hpp"
#include "ROL_RiskVector.hpp"
#include "ROL_RiskBoundConstraint.hpp"
// Objective includes
#include "ROL_RiskNeutralObjective.hpp" 
#include "ROL_StochasticObjective.hpp"
#include "ROL_RiskLessObjective.hpp"
// Constraint includes
#include "ROL_RiskNeutralConstraint.hpp" 
#include "ROL_StochasticConstraint.hpp" 
#include "ROL_RiskLessConstraint.hpp"
// Almost sure constraint includes
#include "ROL_AlmostSureConstraint.hpp"
#include "ROL_SimulatedBoundConstraint.hpp"
#include "ROL_SimulatedVector.hpp"

namespace ROL {

template <class Real>
struct OptimizationProblemCheckData {
  std::vector<Real> checkSolutionVector;
  std::vector<std::vector<Real>> checkGradient;
  std::vector<std::vector<Real>> checkHessVec;
  std::vector<Real> checkHessSym;
  std::vector<Real> checkMultiplierVector;
  std::vector<std::vector<Real>> checkApplyJacobian;
  std::vector<std::vector<Real>> checkApplyAdjointJacobian;
  std::vector<std::vector<Real>> checkApplyAdjointHessian;
  Real checkAdjointConsistencyJacobian;
};

/* Represents optimization problems in Type-EB form 
 */

template<class Real>
class OptimizationProblem {
private:
  Ptr<Objective<Real>>                    INPUT_obj_;
  Ptr<Vector<Real>>                       INPUT_sol_;
  Ptr<BoundConstraint<Real>>              INPUT_bnd_;
  std::vector<Ptr<Constraint<Real>>>      INPUT_econ_;
  std::vector<Ptr<Vector<Real>>>          INPUT_emul_;
  std::vector<Ptr<Constraint<Real>>>      INPUT_icon_;
  std::vector<Ptr<Vector<Real>>>          INPUT_imul_;
  std::vector<Ptr<BoundConstraint<Real>>> INPUT_ibnd_;

  Ptr<Objective<Real>>                    INTERMEDIATE_obj_;
  Ptr<Vector<Real>>                       INTERMEDIATE_sol_;
  Ptr<BoundConstraint<Real>>              INTERMEDIATE_bnd_;
  std::vector<Ptr<Constraint<Real>>>      INTERMEDIATE_econ_;
  std::vector<Ptr<Vector<Real>>>          INTERMEDIATE_emul_;
  std::vector<Ptr<Constraint<Real>>>      INTERMEDIATE_icon_;
  std::vector<Ptr<Vector<Real>>>          INTERMEDIATE_imul_;
  std::vector<Ptr<BoundConstraint<Real>>> INTERMEDIATE_ibnd_;

  Ptr<SampleGenerator<Real>>              vsampler_;
  Ptr<SampleGenerator<Real>>              gsampler_;
  Ptr<SampleGenerator<Real>>              hsampler_;
  std::vector<Ptr<SampleGenerator<Real>>> exsampler_;
  std::vector<Ptr<BatchManager<Real>>>    ecbman_;
  std::vector<Ptr<SampleGenerator<Real>>> ixsampler_;
  std::vector<Ptr<BatchManager<Real>>>    icbman_;

  Ptr<ParameterList>                      parlistObj_;
  std::vector<Ptr<ParameterList>>         parlistCon_;

  Ptr<Objective<Real>>       obj_;
  Ptr<Vector<Real>>          sol_;
  Ptr<BoundConstraint<Real>> bnd_;
  Ptr<Constraint<Real>>      con_;
  Ptr<Vector<Real>>          mul_;

  Ptr<ConstraintManager<Real>> conManager_;

  EProblem problemType_;

  bool isInitialized_;

  bool              needRiskLessObj_;
  std::vector<bool> needRiskLessEcon_;
  std::vector<bool> needRiskLessIcon_;
  bool              isStochastic_;

  void initialize( const Ptr<Objective<Real>>                    &obj,
                   const Ptr<Vector<Real>>                       &x,
                   const Ptr<BoundConstraint<Real>>              &bnd,
                   const std::vector<Ptr<Constraint<Real>>>      &econ,
                   const std::vector<Ptr<Vector<Real>>>          &emul,
                   const std::vector<Ptr<Constraint<Real>>>      &icon,
                   const std::vector<Ptr<Vector<Real>>>          &imul,
                   const std::vector<Ptr<BoundConstraint<Real>>> &ibnd );

  const Ptr<Constraint<Real>> setRiskLessCon(const Ptr<Constraint<Real>> &con, const bool needRiskLess) const;

  const Ptr<Objective<Real>> setRiskLessObj(const Ptr<Objective<Real>> &obj, const bool needRiskLess) const;

  std::vector<Real> computeSampleMean(const Ptr<SampleGenerator<Real>> &sampler) const;

  void initStochastic(void);

  void buildRiskVec(Ptr<Vector<Real>> &x);

  void buildRiskBnd(Ptr<BoundConstraint<Real>> &bnd);

public:
  virtual ~OptimizationProblem(void);

  // Default constructor [0]
  OptimizationProblem(void);

  // Complete option constructor [1]
  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const Ptr<BoundConstraint<Real>>              &bnd,
                       const std::vector<Ptr<Constraint<Real>>>      &econ,
                       const std::vector<Ptr<Vector<Real>>>          &emul,
                       const std::vector<Ptr<Constraint<Real>>>      &icon,
                       const std::vector<Ptr<Vector<Real>>>          &imul,
                       const std::vector<Ptr<BoundConstraint<Real>>> &ibnd );

  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const Ptr<BoundConstraint<Real>>              &bnd,
                       const Ptr<Constraint<Real>>                   &econ,
                       const Ptr<Vector<Real>>                       &emul,
                       const std::vector<Ptr<Constraint<Real>>>      &icon,
                       const std::vector<Ptr<Vector<Real>>>          &imul,
                       const std::vector<Ptr<BoundConstraint<Real>>> &ibnd );

  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const Ptr<BoundConstraint<Real>>              &bnd,
                       const std::vector<Ptr<Constraint<Real>>>      &econ,
                       const std::vector<Ptr<Vector<Real>>>          &emul,
                       const Ptr<Constraint<Real>>                   &icon,
                       const Ptr<Vector<Real>>                       &imul,
                       const Ptr<BoundConstraint<Real>>              &ibnd );

  OptimizationProblem( const Ptr<Objective<Real>>                     &obj,
                       const Ptr<Vector<Real>>                        &x,
                       const Ptr<BoundConstraint<Real>>               &bnd,
                       const Ptr<Constraint<Real>>                    &econ,
                       const Ptr<Vector<Real>>                        &emul,
                       const Ptr<Constraint<Real>>                    &icon,
                       const Ptr<Vector<Real>>                        &imul,
                       const Ptr<BoundConstraint<Real>>               &ibnd );

  // No bound constuctor [2]
  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const std::vector<Ptr<Constraint<Real>>>      &econ,
                       const std::vector<Ptr<Vector<Real>>>          &emul,
                       const std::vector<Ptr<Constraint<Real>>>      &icon,
                       const std::vector<Ptr<Vector<Real>>>          &imul,
                       const std::vector<Ptr<BoundConstraint<Real>>> &ibnd );

  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const Ptr<Constraint<Real>>                   &econ,
                       const Ptr<Vector<Real>>                       &emul,
                       const std::vector<Ptr<Constraint<Real>>>      &icon,
                       const std::vector<Ptr<Vector<Real>>>          &imul,
                       const std::vector<Ptr<BoundConstraint<Real>>> &ibnd );

  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const std::vector<Ptr<Constraint<Real>>>      &econ,
                       const std::vector<Ptr<Vector<Real>>>          &emul,
                       const Ptr<Constraint<Real>>                   &icon,
                       const Ptr<Vector<Real>>                       &imul,
                       const Ptr<BoundConstraint<Real>>              &ibnd );

  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const Ptr<Constraint<Real>>                   &econ,
                       const Ptr<Vector<Real>>                       &emul,
                       const Ptr<Constraint<Real>>                   &icon,
                       const Ptr<Vector<Real>>                       &imul,
                       const Ptr<BoundConstraint<Real>>              &ibnd );

  // No inequality constraint [3]
  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const Ptr<BoundConstraint<Real>>              &bnd,
                       const std::vector<Ptr<Constraint<Real>>>      &econ,
                       const std::vector<Ptr<Vector<Real>>>          &emul );

  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const Ptr<BoundConstraint<Real>>              &bnd,
                       const Ptr<Constraint<Real>>                   &econ,
                       const Ptr<Vector<Real>>                       &emul );

  // No equality constraint [4]
  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const Ptr<BoundConstraint<Real>>              &bnd,
                       const std::vector<Ptr<Constraint<Real>>>      &icon,
                       const std::vector<Ptr<Vector<Real>>>          &imul,
                       const std::vector<Ptr<BoundConstraint<Real>>> &ibnd );

  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const Ptr<BoundConstraint<Real>>              &bnd,
                       const Ptr<Constraint<Real>>                   &icon,
                       const Ptr<Vector<Real>>                       &imul,
                       const Ptr<BoundConstraint<Real>>              &ibnd );

  // No inequality or bound constraint [5]
  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const std::vector<Ptr<Constraint<Real>>>      &econ,
                       const std::vector<Ptr<Vector<Real>>>          &emul );

  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const Ptr<Constraint<Real>>                   &econ,
                       const Ptr<Vector<Real>>                       &emul );

  // No equality or bound constraint [6]
  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const std::vector<Ptr<Constraint<Real>>>      &icon,
                       const std::vector<Ptr<Vector<Real>>>          &imul,
                       const std::vector<Ptr<BoundConstraint<Real>>> &ibnd );

  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const Ptr<Constraint<Real>>                   &icon,
                       const Ptr<Vector<Real>>                       &imul,
                       const Ptr<BoundConstraint<Real>>              &ibnd );

  // Bound constrained problem [7]
  OptimizationProblem( const Ptr<Objective<Real>>                    &obj,
                       const Ptr<Vector<Real>>                       &x,
                       const Ptr<BoundConstraint<Real>>              &bnd );

  // Unconstrained problem [8]
  OptimizationProblem( const Ptr<Objective<Real>> &obj,
                       const Ptr<Vector<Real>>    &x );

  /* Get methods */

  virtual Ptr<Objective<Real>> getObjective(void);

  virtual Ptr<Vector<Real>> getSolutionVector(void);

  virtual Ptr<BoundConstraint<Real>> getBoundConstraint(void);

  virtual Ptr<Constraint<Real>> getConstraint(void);

  virtual Ptr<Vector<Real>> getMultiplierVector(void);

  EProblem getProblemType(void);

  /* Set Stochastic Methods */

  /* Objective function */
  /** \brief Set objective function to mean value objective.

      We assume the objective function is parametrized by an additional
      variable (other than the optimization variable).  This variable could,
      e.g., be random.  The mean value objective function evaluates the
      the parametrized objective function at the sample average of the
      auxiliary variable.

      @param[in]    sampler  is the SampleGenerator defining the distribution of the auxiliary parameter
  */
  void setMeanValueObjective(const Ptr<SampleGenerator<Real>> &sampler);

  /** \brief Set objective function to risk neutral objective.

      We assume the objective function is parametrized by an additional
      variable (other than the optimization variable).  This variable could,
      e.g., be random.  The risk neutral objective function evaluates the
      the average of parametrized objective function.

      @param[in]    vsampler  is the SampleGenerator defining the distribution of the auxiliary parameter for the value
      @param[in]    gsampler  is the SampleGenerator defining the distribution of the auxiliary parameter for the gradient
      @param[in]    hsampler  is the SampleGenerator defining the distribution of the auxiliary parameter for the Hessian
      @param[in]    storage   whether or not to store the sampled value and gradient
  */
  void setRiskNeutralObjective(const Ptr<SampleGenerator<Real>> &vsampler,
                               const Ptr<SampleGenerator<Real>> &gsampler = nullPtr,
                               const Ptr<SampleGenerator<Real>> &hsampler = nullPtr,
                               const bool storage = true);

  /** \brief Set objective function to risk averse objective.

      We assume the objective function is parametrized by an additional
      variable (other than the optimization variable).  This variable could,
      e.g., be random.  The risk averse objective function evaluates the
      the ``risk'' of parametrized objective function.

      @param[in]    parlist   contains the information defining the risk measure
      @param[in]    vsampler  is the SampleGenerator defining the distribution of the auxiliary parameter for the value
      @param[in]    gsampler  is the SampleGenerator defining the distribution of the auxiliary parameter for the gradient
      @param[in]    hsampler  is the SampleGenerator defining the distribution of the auxiliary parameter for the Hessian
  */
  void setRiskAverseObjective(ParameterList &parlist,
                              const Ptr<SampleGenerator<Real>> &vsampler,
                              const Ptr<SampleGenerator<Real>> &gsampler = nullPtr,
                              const Ptr<SampleGenerator<Real>> &hsampler = nullPtr);

  void setStochasticObjective(ParameterList &parlist,
                              const Ptr<SampleGenerator<Real>> &vsampler,
                              const Ptr<SampleGenerator<Real>> &gsampler = nullPtr,
                              const Ptr<SampleGenerator<Real>> &hsampler = nullPtr);

  /* Equality Constraint */
  void setMeanValueEquality(const Ptr<SampleGenerator<Real>> &sampler, const int index = 0);

  void setRiskNeutralEquality(const Ptr<SampleGenerator<Real>> &xsampler,
                              const Ptr<BatchManager<Real>>    &cbman,
                              const int index = 0);

  void setAlmostSureEquality(const Ptr<SampleGenerator<Real>> &sampler,
                             const int index = 0);

  void setStochasticEquality(std::vector<ParameterList> &parlist,
                             const std::vector<Ptr<SampleGenerator<Real>>> &xsampler,
                             const std::vector<Ptr<BatchManager<Real>>> &cbman);

  void setStochasticEquality(ParameterList &parlist,
                             const Ptr<SampleGenerator<Real>> &xsampler,
                             const Ptr<BatchManager<Real>> &cbman);

  /* Inequality constraint */
  void setMeanValueInequality(const Ptr<SampleGenerator<Real>> &sampler,
                              const int index = 0);

  void setRiskNeutralInequality(const Ptr<SampleGenerator<Real>> &xsampler,
                                const Ptr<BatchManager<Real>>    &cbman,
                                const int index = 0);

  void setRiskAverseInequality(ParameterList &parlist,
                               const Ptr<SampleGenerator<Real>> &sampler,
                               const int index = 0);

  void setAlmostSureInequality(const Ptr<SampleGenerator<Real>> &sampler,
                               const int index = 0);

  void setStochasticInequality(std::vector<ParameterList> &parlist,
                               const std::vector<Ptr<SampleGenerator<Real>>> &xsampler,
                               const std::vector<Ptr<BatchManager<Real>>>    &cbman);

  void setStochasticInequality(ParameterList &parlist,
                               const Ptr<SampleGenerator<Real>> &xsampler,
                               const Ptr<BatchManager<Real>> &cbman);

  /** \brief Returns the statistic from the soluton vector.

      @param[in]    comp   is the component of the risk vector (0 for objective, 1 for inequality constraint)
      @param[in]    index  is the inequality constraint index
  */
  Real getSolutionStatistic(int comp = 0, int index = 0);

  std::vector<Real> getObjectiveStatistic(void) const;

  std::vector<Real> getConstraintStatistic(const int index = 0) const;

  void reset(void);

  // Check derivatives, and consistency 
  void checkSolutionVector( Vector<Real> &x, // Optimization space
                            Vector<Real> &y, // Optimization space
                            Vector<Real> &u, // Optimization space
                            std::ostream &outStream = std::cout );

  void checkSolutionVector( OptimizationProblemCheckData<Real> &data,
                            Vector<Real> &x, // Optimization space
                            Vector<Real> &y, // Optimization space
                            Vector<Real> &u, // Optimization space
                            std::ostream &outStream = std::cout );

  void checkObjective( Vector<Real> &x, // Optimization space
                       Vector<Real> &u, // Optimization space
                       Vector<Real> &v, // Optimization space
                       std::ostream &outStream = std::cout,
                       const int numSteps = ROL_NUM_CHECKDERIV_STEPS,
                       const int order = 1 );

  void checkObjective( OptimizationProblemCheckData<Real> &data,
                       Vector<Real> &x, // Optimization space
                       Vector<Real> &u, // Optimization space
                       Vector<Real> &v, // Optimization space
                       std::ostream &outStream = std::cout,
                       const int numSteps = ROL_NUM_CHECKDERIV_STEPS,
                       const int order = 1 );

  void checkMultiplierVector( Vector<Real> &w, // Dual constraint space
                              Vector<Real> &q, // Dual constraint space
                              Vector<Real> &l, // Dual constraint space
                              std::ostream &outStream = std::cout );

  void checkMultiplierVector( OptimizationProblemCheckData<Real> &data,
                              Vector<Real> &w, // Dual constraint space
                              Vector<Real> &q, // Dual constraint space
                              Vector<Real> &l, // Dual constraint space
                              std::ostream &outStream = std::cout );

  void checkConstraint( Vector<Real> &x, // Optimization space
                        Vector<Real> &u, // Optimization space
                        Vector<Real> &v, // Optimization space
                        Vector<Real> &c, // Constraint space
                        Vector<Real> &l, // Dual constraint space
                        std::ostream &outStream = std::cout,
                        const int numSteps = ROL_NUM_CHECKDERIV_STEPS,
                        const int order = 1 );

  void checkConstraint( OptimizationProblemCheckData<Real> &data,
                        Vector<Real> &x, // Optimization space
                        Vector<Real> &u, // Optimization space
                        Vector<Real> &v, // Optimization space
                        Vector<Real> &c, // Constraint space
                        Vector<Real> &l, // Dual constraint space
                        std::ostream &outStream = std::cout,
                        const int numSteps = ROL_NUM_CHECKDERIV_STEPS,
                        const int order = 1 );

  // Check derivatives, and consistency 
  void check( std::ostream &outStream = std::cout,
              const int numSteps = ROL_NUM_CHECKDERIV_STEPS,
              const int order = 1 );

  void check( OptimizationProblemCheckData<Real> &data,
              std::ostream &outStream = std::cout,
              const int numSteps = ROL_NUM_CHECKDERIV_STEPS,
              const int order = 1 );

}; // class OptimizationProblem


template<template<typename> class V, 
         template<typename> class Obj, 
         typename Real,typename P=Ptr<OptimizationProblem<Real>>,typename...Args>
inline typename std::enable_if<std::is_base_of<Objective<Real>,Obj<Real>>::value &&
                               std::is_base_of<Vector<Real>, V<Real>>::value,P>::type
make_OptimizationProblem( const Ptr<Obj<Real>> &obj, const Ptr<V<Real>> &x, Args&&...args) {
  return makePtr<OptimizationProblem<Real>>(obj,x,std::forward<Args>(args)...);
}

}  // namespace ROL

#include "ROL_OptimizationProblem_Def.hpp"

#if defined(ROL_USE_EXPLICIT_INSTANTIATION)
#include "instantiations/ROL_OptimizationProblem_instantiation_decl.hpp"
#endif

#endif // ROL_OPTIMIZATIONPROBLEM_HPP
