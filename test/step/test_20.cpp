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
    4. With at least as many directions as pairs, B equals the SR1 recursion
       started from B0 and applied to all pairs, also with default scaling.
    5. The same holds with a weighted inner product.
    6. More directions than pairs do not change B.
    7. A pair with s'(y - Bs) = 0 is skipped.
    8. A pair whose correction to B is too large is not used.
    9. An eigenvalue of the middle matrix below the cutoff is not used.
   10. With as many represented pairs as directions, B equals the SR1
       recursion applied to the most recent pairs, also with default scaling.
   11. With fewer directions than represented pairs, B stays symmetric and
       the number of represented pairs is bounded.
   12. If the oldest pair is removed and the middle matrix of the remaining
       pair is singular, B is B0.
   13. Fewer represented pairs than directions are rejected.
   14. The trust-region algorithm runs with the new secant type.
*/

#include "ROL_SecantFactory.hpp"
#include "ROL_TypeU_TrustRegionAlgorithm.hpp"
#include "ROL_Zakharov.hpp"
#include "ROL_StdVector.hpp"
#include "ROL_ScaledStdVector.hpp"
#include "ROL_Stream.hpp"
#include "ROL_GlobalMPISession.hpp"

#include <iostream>

typedef double RealT;

// Entries of a vector.
std::vector<RealT>& entries(ROL::Vector<RealT> &v) {
  return *dynamic_cast<ROL::StdVector<RealT>&>(v).getVector();
}

// Gradient of f(x) = 1/2 x'Tx - 1/2 sum cos(x_i) with T tridiagonal, so that
// the pairs do not come from a quadratic.
void testGradient(std::vector<RealT> &g, const std::vector<RealT> &x) {
  const RealT two(2), half(0.5), offDiag(0.3);
  const int n = static_cast<int>(x.size());
  for (int i = 0; i < n; ++i) {
    g[i] = (two + static_cast<RealT>(i)/static_cast<RealT>(n))*x[i] + half*std::sin(x[i]);
    if (i > 0) {
      g[i] += offDiag*x[i-1];
    }
    if (i < n-1) {
      g[i] += offDiag*x[i+1];
    }
  }
}

// Feed numPairs pairs to the secant object and keep a copy of them.  The
// iterates are copies of primal and the gradients are copies of dual.
void feedPairs(ROL::Secant<RealT> &secant, std::vector<std::vector<RealT>> &S,
               std::vector<std::vector<RealT>> &Y, const ROL::Vector<RealT> &primal,
               const ROL::Vector<RealT> &dual, const int numPairs) {
  const RealT one(1), stepScale(0.5);
  ROL::Ptr<ROL::Vector<RealT>> x = primal.clone(), xnew = primal.clone(), s = primal.clone();
  ROL::Ptr<ROL::Vector<RealT>> g = dual.clone(),   gnew = dual.clone(),   y = dual.clone();
  S.clear();
  Y.clear();
  std::srand(12345);
  x->randomize(-one,one);
  testGradient(entries(*g),entries(*x));
  for (int k = 0; k < numPairs; ++k) {
    s->randomize(-one,one);
    s->scale(stepScale/static_cast<RealT>(k+1));
    xnew->set(*x);
    xnew->plus(*s);
    testGradient(entries(*gnew),entries(*xnew));
    secant.updateStorage(*xnew,*gnew,*g,*s,s->norm(),k+1);
    y->set(*gnew);
    y->axpy(-one,*g);
    S.push_back(entries(*s));
    Y.push_back(entries(*y));
    x->set(*xnew);
    g->set(*gnew);
  }
}

// Dense SR1 recursion B <- B + w w'/(w's), w = y - B s, started from
// gamma*diag(weight) and applied to the pairs first, ..., last.
std::vector<RealT> denseSR1(const std::vector<std::vector<RealT>> &S,
                            const std::vector<std::vector<RealT>> &Y,
                            const int first, const int last, const RealT gamma,
                            const std::vector<RealT> &weight) {
  const int n = static_cast<int>(weight.size());
  std::vector<RealT> B(n*n,static_cast<RealT>(0)), w(n);
  for (int i = 0; i < n; ++i) {
    B[i+i*n] = gamma*weight[i];
  }
  for (int k = first; k <= last; ++k) {
    const std::vector<RealT> &s = S.at(k);
    const std::vector<RealT> &y = Y.at(k);
    RealT ws(0);
    for (int i = 0; i < n; ++i) {
      w[i] = y[i];
      for (int j = 0; j < n; ++j) {
        w[i] -= B[i+j*n]*s[j];
      }
      ws += w[i]*s[i];
    }
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        B[i+j*n] += w[i]*w[j]/ws;
      }
    }
  }
  return B;
}

// Largest relative difference between B v and the dense matrix times v over
// a few random v.
RealT compareWithDense(const ROL::Secant<RealT> &secant, const std::vector<RealT> &Bdense,
                       const ROL::Vector<RealT> &primal, const ROL::Vector<RealT> &dual) {
  const RealT one(1);
  const int numTrials(5), n(primal.dimension());
  ROL::Ptr<ROL::Vector<RealT>> v = primal.clone(), Bv = dual.clone(), Bref = dual.clone();
  RealT err(0);
  for (int t = 0; t < numTrials; ++t) {
    v->randomize(-one,one);
    secant.applyB(*Bv,*v);
    const std::vector<RealT> &vv = entries(*v);
    std::vector<RealT> &br = entries(*Bref);
    for (int i = 0; i < n; ++i) {
      br[i] = static_cast<RealT>(0);
      for (int j = 0; j < n; ++j) {
        br[i] += Bdense[i+j*n]*vv[j];
      }
    }
    const RealT normBref = Bref->norm();
    Bref->axpy(-one,*Bv);
    err = std::max(err,Bref->norm()/normBref);
  }
  return err;
}

// Scaling of B0, read from the operator itself.
RealT scalingOfB0(const ROL::Secant<RealT> &secant, const ROL::Vector<RealT> &primal,
                  const ROL::Vector<RealT> &dual) {
  const RealT one(1);
  ROL::Ptr<ROL::Vector<RealT>> e = primal.clone(), B0e = dual.clone();
  e->zero();
  entries(*e)[0] = one;
  secant.applyB0(*B0e,*e);
  return e->apply(*B0e)/e->dot(*e);
}

// Number of represented pairs.
int numPairs(const ROL::Secant<RealT> &secant) {
  return secant.get_state()->current+1;
}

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
    const int n(30), numFed(12), manyDirections(15), moreDirections(30), fewDirections(5);
    const int veryFewDirections(4);
    std::vector<std::vector<RealT>> S, Y;
    std::srand(12345);

    // Vectors with the Euclidean inner product
    const std::vector<RealT> noWeight(n,one);
    ROL::StdVector<RealT> x0(n), g0(n);

    // Vectors with a weighted inner product
    ROL::Ptr<std::vector<RealT>> weight = ROL::makePtr<std::vector<RealT>>(n);
    for (int i = 0; i < n; ++i) {
      (*weight)[i] = one + static_cast<RealT>(i)/static_cast<RealT>(n);
    }
    ROL::PrimalScaledStdVector<RealT> x0w(ROL::makePtr<std::vector<RealT>>(n),weight);
    ROL::DualScaledStdVector<RealT>   g0w(ROL::makePtr<std::vector<RealT>>(n),weight);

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

    // 4.  At least as many directions as pairs.
    for (bool useDefaultScaling : {false, true}) {
      ROL::clSR1<RealT> secant(manyDirections,useDefaultScaling,fixedScale);
      feedPairs(secant,S,Y,x0,g0,numFed);
      const RealT gamma = scalingOfB0(secant,x0,g0);
      const std::vector<RealT> Bdense = denseSR1(S,Y,0,numFed-1,gamma,noWeight);
      const RealT err = compareWithDense(secant,Bdense,x0,g0);
      *outStream << "all pairs, " << manyDirections << " directions, default scaling " << useDefaultScaling
                 << ": pairs " << numPairs(secant) << ", scaling " << gamma
                 << ", error in B " << err << std::endl;
      errorFlag += ((err < tol) ? 0 : 1);
      errorFlag += ((numPairs(secant) == numFed) ? 0 : 1);
    }

    // 5.  The same with a weighted inner product.
    for (bool useDefaultScaling : {false, true}) {
      ROL::clSR1<RealT> secant(manyDirections,useDefaultScaling,fixedScale);
      feedPairs(secant,S,Y,x0w,g0w,numFed);
      const RealT gamma = scalingOfB0(secant,x0w,g0w);
      const std::vector<RealT> Bdense = denseSR1(S,Y,0,numFed-1,gamma,*weight);
      const RealT err = compareWithDense(secant,Bdense,x0w,g0w);
      *outStream << "weighted inner product, default scaling " << useDefaultScaling
                 << ": pairs " << numPairs(secant) << ", scaling " << gamma
                 << ", error in B " << err << std::endl;
      errorFlag += ((err < tol) ? 0 : 1);
      errorFlag += ((numPairs(secant) == numFed) ? 0 : 1);
    }

    // 6.  More directions than pairs do not change B.
    {
      ROL::clSR1<RealT> secantA(manyDirections,false,fixedScale);
      ROL::clSR1<RealT> secantB(moreDirections,false,fixedScale);
      feedPairs(secantA,S,Y,x0,g0,numFed);
      feedPairs(secantB,S,Y,x0,g0,numFed);
      ROL::StdVector<RealT> v(n), Ba(n), Bb(n);
      v.randomize(-one,one);
      secantA.applyB(Ba,v);
      secantB.applyB(Bb,v);
      const RealT normBa = Ba.norm();
      Ba.axpy(-one,Bb);
      const RealT err = Ba.norm()/normBa;
      *outStream << manyDirections << " and " << moreDirections << " directions: difference " << err << std::endl;
      errorFlag += ((err < tol) ? 0 : 1);
    }

    // 7.  A pair with s'(y - Bs) = 0 is skipped.
    {
      ROL::clSR1<RealT> secant(fewDirections,false,fixedScale);
      ROL::StdVector<RealT> x(n), s(n), g(n), gnew(n), v(n), Bv(n), B0v(n);
      x.zero();
      g.zero();
      s.zero();
      gnew.zero();
      (*s.getVector())[0]    = one;
      (*gnew.getVector())[0] = fixedScale;
      (*gnew.getVector())[1] = one;
      secant.updateStorage(x,gnew,g,s,s.norm(),1);
      v.randomize(-one,one);
      secant.applyB(Bv,v);
      secant.applyB0(B0v,v);
      Bv.axpy(-one,B0v);
      *outStream << "pair with s'(y - Bs) = 0: pairs " << numPairs(secant)
                 << ", change of B " << Bv.norm() << std::endl;
      errorFlag += ((numPairs(secant) == 0) ? 0 : 1);
      errorFlag += ((Bv.norm() == zero) ? 0 : 1);
    }

    // 8.  A pair whose correction to B is too large is not used.  Here
    //     y - B0 s has the norm 100 and the cosine 1e-7 with s, so that the
    //     SR1 correction has the norm 1e9.
    {
      const RealT largeNorm(100), smallCosine(1e-7);
      ROL::clSR1<RealT> secant(fewDirections,false,fixedScale);
      ROL::StdVector<RealT> x(n), s(n), g(n), gnew(n), v(n), Bv(n), B0v(n);
      x.zero();
      g.zero();
      s.zero();
      gnew.zero();
      (*s.getVector())[0]    = one;
      (*gnew.getVector())[0] = fixedScale + largeNorm*smallCosine;
      (*gnew.getVector())[1] = largeNorm;
      secant.updateStorage(x,gnew,g,s,s.norm(),1);
      v.randomize(-one,one);
      secant.applyB(Bv,v);
      secant.applyB0(B0v,v);
      Bv.axpy(-one,B0v);
      *outStream << "pair with a correction of norm 1e9: pairs " << numPairs(secant)
                 << ", change of B " << Bv.norm() << std::endl;
      errorFlag += ((numPairs(secant) == 1) ? 0 : 1);
      errorFlag += ((Bv.norm() == zero) ? 0 : 1);
    }

    // 9.  An eigenvalue of the middle matrix below the cutoff is not used.
    //     The middle matrix of the two pairs is diag(1e6, 1e-7).
    {
      const RealT stiff(1e6), slight(1e-7);
      ROL::clSR1<RealT> secant(fewDirections,false,fixedScale);
      ROL::StdVector<RealT> x(n), s(n), g(n), gnew(n), Bs(n), B0s(n);
      x.zero();
      g.zero();
      s.zero();
      gnew.zero();
      (*s.getVector())[0]    = one;
      (*gnew.getVector())[0] = fixedScale + stiff;
      secant.updateStorage(x,gnew,g,s,s.norm(),1);
      secant.applyB(Bs,s);
      Bs.axpy(-one,gnew);
      const RealT errFirst = Bs.norm()/gnew.norm();
      s.zero();
      gnew.zero();
      (*s.getVector())[1]    = one;
      (*gnew.getVector())[1] = fixedScale + slight;
      secant.updateStorage(x,gnew,g,s,s.norm(),2);
      secant.applyB(Bs,s);
      secant.applyB0(B0s,s);
      Bs.axpy(-one,B0s);
      *outStream << "eigenvalues 1e6 and 1e-7: pairs " << numPairs(secant)
                 << ", error in B s for the first pair " << errFirst
                 << ", change of B s for the second pair " << Bs.norm() << std::endl;
      errorFlag += ((numPairs(secant) == 2) ? 0 : 1);
      errorFlag += ((errFirst < tol) ? 0 : 1);
      errorFlag += ((Bs.norm() == zero) ? 0 : 1);
    }

    // 10.  As many represented pairs as directions.
    for (bool useDefaultScaling : {false, true}) {
      ROL::clSR1<RealT> secant(fewDirections,useDefaultScaling,fixedScale,ROL::SECANTMODE_FORWARD,fewDirections);
      feedPairs(secant,S,Y,x0,g0,numFed);
      const RealT gamma = scalingOfB0(secant,x0,g0);
      const std::vector<RealT> Bdense = denseSR1(S,Y,numFed-fewDirections,numFed-1,gamma,noWeight);
      const RealT err = compareWithDense(secant,Bdense,x0,g0);
      *outStream << "last " << fewDirections << " pairs, default scaling " << useDefaultScaling
                 << ": pairs " << numPairs(secant) << ", scaling " << gamma
                 << ", error in B " << err << std::endl;
      errorFlag += ((err < tol) ? 0 : 1);
      errorFlag += ((numPairs(secant) == fewDirections) ? 0 : 1);
    }

    // 11.  Fewer directions than represented pairs.
    {
      ROL::clSR1<RealT> secant(veryFewDirections,false,fixedScale);
      feedPairs(secant,S,Y,x0,g0,numFed);
      ROL::StdVector<RealT> v(n), w(n), Bv(n), Bw(n);
      v.randomize(-one,one);
      w.randomize(-one,one);
      secant.applyB(Bv,v);
      secant.applyB(Bw,w);
      const RealT err = std::abs(Bv.apply(w)-Bw.apply(v))/(Bv.norm()*w.norm());
      const int maxPairs = 2*veryFewDirections+1;
      *outStream << veryFewDirections << " directions: pairs " << numPairs(secant)
                 << ", symmetry error " << err << std::endl;
      errorFlag += ((err < tol) ? 0 : 1);
      errorFlag += ((numPairs(secant) == maxPairs) ? 0 : 1);
    }

    // 12.  The oldest pair is removed and the middle matrix of the remaining
    //      pair is singular.  The second pair is accepted, since
    //      s'(y - Bs) = -1 with the first pair in B, but s'(y - B0 s) = 0.
    {
      const int oneDirection(1), onePair(1);
      ROL::clSR1<RealT> secant(oneDirection,false,fixedScale,ROL::SECANTMODE_FORWARD,onePair);
      ROL::StdVector<RealT> x(n), s(n), g(n), gnew(n), v(n), Bv(n), B0v(n);
      x.zero();
      g.zero();
      s.zero();
      gnew.zero();
      (*s.getVector())[0]    = one;
      (*gnew.getVector())[0] = fixedScale + one;
      secant.updateStorage(x,gnew,g,s,s.norm(),1);
      (*gnew.getVector())[0] = fixedScale;
      (*gnew.getVector())[1] = one;
      secant.updateStorage(x,gnew,g,s,s.norm(),2);
      v.randomize(-one,one);
      secant.applyB(Bv,v);
      secant.applyB0(B0v,v);
      Bv.axpy(-one,B0v);
      *outStream << "singular middle matrix after a removal: pairs " << numPairs(secant)
                 << ", change of B " << Bv.norm() << std::endl;
      errorFlag += ((numPairs(secant) == onePair) ? 0 : 1);
      errorFlag += ((Bv.norm() == zero) ? 0 : 1);
    }

    // 13.  Fewer represented pairs than directions are rejected.
    {
      bool rejected = false;
      try {
        ROL::clSR1<RealT> secant(fewDirections,false,fixedScale,ROL::SECANTMODE_FORWARD,fewDirections-1);
      }
      catch (std::invalid_argument &err) {
        rejected = true;
      }
      *outStream << fewDirections-1 << " pairs for " << fewDirections << " directions: rejected "
                 << rejected << std::endl;
      errorFlag += (rejected ? 0 : 1);
    }

    // 14.  Trust-region algorithm with the new secant type.
    {
      const int dim(10), maxStorage(3), maxIter(100);
      const RealT gtol(1e-8);
      ROL::ParameterList parlist;
      parlist.sublist("Status Test").set("Gradient Tolerance",gtol);
      parlist.sublist("Status Test").set("Iteration Limit",maxIter);
      parlist.sublist("Step").sublist("Trust Region").set("Subproblem Solver","Truncated CG");
      parlist.sublist("General").sublist("Secant").set("Type","Compressed Limited-Memory SR1");
      parlist.sublist("General").sublist("Secant").set("Use as Hessian",true);
      parlist.sublist("General").sublist("Secant").set("Maximum Storage",maxStorage);

      ROL::Ptr<ROL::StdVector<RealT>> k = ROL::makePtr<ROL::StdVector<RealT>>(dim);
      for (int i = 0; i < dim; ++i) {
        (*k->getVector())[i] = static_cast<RealT>(i+1);
      }
      ROL::ZOO::Objective_Zakharov<RealT> obj(k);
      ROL::StdVector<RealT> x(dim);
      x.setScalar(one);

      ROL::TypeU::TrustRegionAlgorithm<RealT> algo(parlist);
      algo.run(x,obj,*outStream);
      const RealT gnorm = algo.getState()->gnorm;
      *outStream << "trust region: iterations " << algo.getState()->iter
                 << ", gradient norm " << gnorm << std::endl;
      errorFlag += ((gnorm <= gtol) ? 0 : 1);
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
