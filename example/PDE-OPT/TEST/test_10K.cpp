// @HEADER
// *****************************************************************************
//               Rapid Optimization Library (ROL) Package
//
// Copyright 2014 NTESS and the ROL contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

/*! \file  test_10K.cpp
    \brief Unit test for the LTI_Objective class.
*/

#include "ROL_Types.hpp"

#include "ROL_Stream.hpp"
#include "ROL_GlobalMPISession.hpp"
#include "ROL_StdVector.hpp"

#include <iomanip>

#include "../TOOLS/ltiobjectiveK.hpp"

using RealT = double;

// f(u,z) = (a/2) u.u + (b/2) z.z + c u.z, with u and z of the same size.
template <class Real>
class Objective_Quadratic : public ROL::Objective_SimOpt<Real> {
private:
  const Real a_, b_, c_;

public:
  Objective_Quadratic(const Real a, const Real b, const Real c) : a_(a), b_(b), c_(c) {}

  Real value(const ROL::Vector<Real> &u, const ROL::Vector<Real> &z, Real &tol) {
    const Real half(0.5);
    return half*a_*u.dot(u) + half*b_*z.dot(z) + c_*u.dot(z);
  }

  void gradient_1(ROL::Vector<Real> &g, const ROL::Vector<Real> &u, const ROL::Vector<Real> &z, Real &tol) {
    g.set(u); g.scale(a_); g.axpy(c_,z);
  }

  void gradient_2(ROL::Vector<Real> &g, const ROL::Vector<Real> &u, const ROL::Vector<Real> &z, Real &tol) {
    g.set(z); g.scale(b_); g.axpy(c_,u);
  }

  void hessVec_11(ROL::Vector<Real> &hv, const ROL::Vector<Real> &v,
                  const ROL::Vector<Real> &u, const ROL::Vector<Real> &z, Real &tol) {
    hv.set(v); hv.scale(a_);
  }

  void hessVec_12(ROL::Vector<Real> &hv, const ROL::Vector<Real> &v,
                  const ROL::Vector<Real> &u, const ROL::Vector<Real> &z, Real &tol) {
    hv.set(v); hv.scale(c_);
  }

  void hessVec_21(ROL::Vector<Real> &hv, const ROL::Vector<Real> &v,
                  const ROL::Vector<Real> &u, const ROL::Vector<Real> &z, Real &tol) {
    hv.set(v); hv.scale(c_);
  }

  void hessVec_22(ROL::Vector<Real> &hv, const ROL::Vector<Real> &v,
                  const ROL::Vector<Real> &u, const ROL::Vector<Real> &z, Real &tol) {
    hv.set(v); hv.scale(b_);
  }
}; // class Objective_Quadratic

int main(int argc, char *argv[]) {

  ROL::GlobalMPISession mpiSession(&argc, &argv);
  Kokkos::ScopeGuard kokkosScope(argc, argv);
  // This little trick lets us print to std::cout only if a (dummy) command-line argument is provided.
  int iprint     = argc - 1;
  ROL::Ptr<std::ostream> outStream;
  ROL::nullstream bhs; // outputs nothing
  if (iprint > 0)
    outStream = ROL::makePtrFromRef(std::cout);
  else
    outStream = ROL::makePtrFromRef(bhs);

  int errorFlag  = 0;

  // *** Example body.
  try {

    const RealT zero(0), one(1), theta(0.25), T(1);
    RealT tol = std::sqrt(ROL::ROL_EPSILON<RealT>());

    ROL::ParameterList parlist;
    parlist.sublist("Time Discretization").set("Theta",    theta);
    parlist.sublist("Time Discretization").set("End Time", T);

    // Integrated cost f and final time cost fT.
    ROL::Ptr<ROL::Objective_SimOpt<RealT>> f
      = ROL::makePtr<Objective_Quadratic<RealT>>(2.0, 3.0, 0.5);
    ROL::Ptr<ROL::Objective_SimOpt<RealT>> fT
      = ROL::makePtr<Objective_Quadratic<RealT>>(5.0, 7.0, 1.5);

    // Old state, new state, control and direction.
    ROL::StdVector<RealT> uo({ 1.0, -2.0,   0.5});
    ROL::StdVector<RealT> un({ 0.3,  1.5,  -1.0});
    ROL::StdVector<RealT> z ({ 2.0,  0.25, -0.75});
    ROL::StdVector<RealT> v ({-1.0,  0.5,   2.0});
    // Computed, expected and work vectors.
    ROL::StdVector<RealT> x(3), y(3), s(3), w(3);

    // A step inside the time interval and the last step.
    ROL::TimeStamp<RealT> ts, tsT;
    ts.k  = 0; ts.t  = {0.2, 0.5};
    tsT.k = 1; tsT.t = {0.7, T};
    const RealT dt = ts.t[1]-ts.t[0], dtT = tsT.t[1]-tsT.t[0];

    auto checkValue = [&](const std::string &name, const RealT val, const RealT ref) {
      const RealT err = std::abs(val-ref);
      *outStream << std::left << std::setw(28) << name << " error = " << err << std::endl;
      if (err > tol) errorFlag = -1;
    };
    auto checkVector = [&](const std::string &name, const ROL::Vector<RealT> &val, const ROL::Vector<RealT> &ref) {
      w.set(val); w.axpy(-one,ref);
      checkValue(name,w.norm(),zero);
    };

    const RealT fo = f->value(uo,z,tol), fn = f->value(un,z,tol), fTn = fT->value(un,z,tol);

    /*** Integrated cost only. ***/
    LTI_Objective<RealT> obj(parlist,f,false);
    checkValue("value",obj.value(uo,un,z,ts),dt*((one-theta)*fo + theta*fn));

    obj.gradient_uo(x,uo,un,z,ts);
    f->gradient_1(y,uo,z,tol); y.scale(dt*(one-theta));
    checkVector("gradient_uo",x,y);

    obj.gradient_un(x,uo,un,z,ts);
    f->gradient_1(y,un,z,tol); y.scale(dt*theta);
    checkVector("gradient_un",x,y);

    obj.gradient_z(x,uo,un,z,ts);
    f->gradient_2(y,uo,z,tol); y.scale(dt*(one-theta));
    f->gradient_2(s,un,z,tol); y.axpy(dt*theta,s);
    checkVector("gradient_z",x,y);

    // hessVec_uo_uo adds to its output, so start from zero.
    x.zero();
    obj.hessVec_uo_uo(x,v,uo,un,z,ts);
    f->hessVec_11(y,v,uo,z,tol); y.scale(dt*(one-theta));
    checkVector("hessVec_uo_uo",x,y);

    obj.hessVec_uo_z(x,v,uo,un,z,ts);
    f->hessVec_12(y,v,uo,z,tol); y.scale(dt*(one-theta));
    checkVector("hessVec_uo_z",x,y);

    obj.hessVec_un_un(x,v,uo,un,z,ts);
    f->hessVec_11(y,v,un,z,tol); y.scale(dt*theta);
    checkVector("hessVec_un_un",x,y);

    obj.hessVec_un_z(x,v,uo,un,z,ts);
    f->hessVec_12(y,v,un,z,tol); y.scale(dt*theta);
    checkVector("hessVec_un_z",x,y);

    obj.hessVec_z_uo(x,v,uo,un,z,ts);
    f->hessVec_21(y,v,uo,z,tol); y.scale(dt*(one-theta));
    checkVector("hessVec_z_uo",x,y);

    obj.hessVec_z_un(x,v,uo,un,z,ts);
    f->hessVec_21(y,v,un,z,tol); y.scale(dt*theta);
    checkVector("hessVec_z_un",x,y);

    obj.hessVec_z_z(x,v,uo,un,z,ts);
    f->hessVec_22(y,v,uo,z,tol); y.scale(dt*(one-theta));
    f->hessVec_22(s,v,un,z,tol); y.axpy(dt*theta,s);
    checkVector("hessVec_z_z",x,y);

    y.zero();
    obj.hessVec_uo_un(x,v,uo,un,z,ts);
    checkVector("hessVec_uo_un",x,y);
    obj.hessVec_un_uo(x,v,uo,un,z,ts);
    checkVector("hessVec_un_uo",x,y);

    /*** Integrated cost and final time cost. ***/
    LTI_Objective<RealT> objT(parlist,f,fT);
    checkValue("value, inside",objT.value(uo,un,z,ts),dt*((one-theta)*fo + theta*fn));
    checkValue("value, last step",objT.value(uo,un,z,tsT),dtT*((one-theta)*fo + theta*fn) + fTn);

    objT.gradient_un(x,uo,un,z,tsT);
    f->gradient_1(y,un,z,tol); y.scale(dtT*theta);
    fT->gradient_1(s,un,z,tol); y.plus(s);
    checkVector("gradient_un, last step",x,y);

    objT.gradient_z(x,uo,un,z,tsT);
    f->gradient_2(y,uo,z,tol); y.scale(dtT*(one-theta));
    f->gradient_2(s,un,z,tol); y.axpy(dtT*theta,s);
    fT->gradient_2(s,un,z,tol); y.plus(s);
    checkVector("gradient_z, last step",x,y);

    objT.hessVec_un_un(x,v,uo,un,z,tsT);
    f->hessVec_11(y,v,un,z,tol); y.scale(dtT*theta);
    fT->hessVec_11(s,v,un,z,tol); y.plus(s);
    checkVector("hessVec_un_un, last step",x,y);

    /*** Final time cost only. ***/
    LTI_Objective<RealT> objF(parlist,fT,true);
    checkValue("final only, inside",objF.value(uo,un,z,ts),zero);
    checkValue("final only, last step",objF.value(uo,un,z,tsT),fTn);

    y.zero();
    objF.gradient_uo(x,uo,un,z,tsT);
    checkVector("final only, gradient_uo",x,y);

  }
  catch (std::logic_error& err) {
    *outStream << err.what() << "\n";
    errorFlag = -1000;
  }; // end try

  if (errorFlag != 0)
    std::cout << "End Result: TEST FAILED\n";
  else
    std::cout << "End Result: TEST PASSED\n";

  return 0;
}
