// @HEADER
// *****************************************************************************
//               Rapid Optimization Library (ROL) Package
//
// Copyright 2014 NTESS and the ROL contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

/*! \file  test_20.cpp
    \brief Test the compressed limited-memory SR1 operator.

    1. Before the first pair, B is B0 and H0 is the inverse of B0.
    2. The inverse of B is not available.
    3. Inputs that are not positive are rejected.
*/

#include "ROL_clSR1.hpp"
#include "ROL_StdVector.hpp"
#include "ROL_Stream.hpp"
#include "ROL_GlobalMPISession.hpp"

#include <iostream>

typedef double RealT;

int main(int argc, char *argv[]) {

  ROL::GlobalMPISession mpiSession(&argc, &argv);

  // This little trick lets us print to std::cout only if a (dummy) command-line argument is provided.
  int iprint     = argc - 1;
  ROL::Ptr<std::ostream> outStream;
  ROL::nullstream bhs; // outputs nothing
  if (iprint > 0)
    outStream = ROL::makePtrFromRef(std::cout);
  else
    outStream = ROL::makePtrFromRef(bhs);

  int errorFlag  = 0;

  // *** Test body.

  try {
    const RealT tol = std::sqrt(ROL::ROL_EPSILON<RealT>());
    const RealT zero(0), one(1), fixedScale(0.7);
    const int n(30), fewDirections(5);
    std::srand(12345);

    // 1.  Before the first pair, B is B0 and H0 is the inverse of B0.
    {
      ROL::clSR1<RealT> secant(fewDirections,false,fixedScale);
      ROL::StdVector<RealT> v(n), Bv(n), B0v(n), H0B0v(n);
      v.randomize(-one,one);
      secant.applyB(Bv,v);
      secant.applyB0(B0v,v);
      secant.applyH0(H0B0v,B0v);
      Bv.axpy(-one,B0v);
      H0B0v.axpy(-one,v);
      B0v.axpy(-fixedScale,v);
      *outStream << "no pairs: error in B " << Bv.norm() << ", error in B0 " << B0v.norm()
                 << ", error in H0*B0 " << H0B0v.norm() << std::endl;
      errorFlag += ((Bv.norm() == zero) ? 0 : 1);
      errorFlag += ((B0v.norm() < tol) ? 0 : 1);
      errorFlag += ((H0B0v.norm() < tol) ? 0 : 1);
    }

    // 2.  The inverse of B is not available.
    {
      ROL::clSR1<RealT> secant(fewDirections,false,fixedScale);
      ROL::StdVector<RealT> v(n), Hv(n);
      bool rejected = false;
      try {
        secant.applyH(Hv,v);
      }
      catch (ROL::Exception::NotImplemented &err) {
        rejected = true;
      }
      *outStream << "inverse of B: rejected " << rejected << std::endl;
      errorFlag += (rejected ? 0 : 1);
    }

    // 3.  Inputs that are not positive are rejected.
    {
      bool rejectedDirections = false, rejectedScale = false;
      try {
        ROL::clSR1<RealT> secant(0,false,fixedScale);
      }
      catch (std::invalid_argument &err) {
        rejectedDirections = true;
      }
      try {
        ROL::clSR1<RealT> secant(fewDirections,false,zero);
      }
      catch (std::invalid_argument &err) {
        rejectedScale = true;
      }
      *outStream << "0 directions: rejected " << rejectedDirections
                 << ", scale 0: rejected " << rejectedScale << std::endl;
      errorFlag += (rejectedDirections ? 0 : 1);
      errorFlag += (rejectedScale ? 0 : 1);
    }
  }
  catch (std::logic_error& err) {
    *outStream << err.what() << std::endl;
    errorFlag = -1000;
  }; // end try

  if (errorFlag != 0)
    std::cout << "End Result: TEST FAILED" << std::endl;
  else
    std::cout << "End Result: TEST PASSED" << std::endl;

  return 0;

}
