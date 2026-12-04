// @HEADER
// *****************************************************************************
//               Rapid Optimization Library (ROL) Package
//
// Copyright 2014 NTESS and the ROL contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef ROL_CLSR1_H
#define ROL_CLSR1_H

/** \class ROL::clSR1
    \brief Provides definitions for compressed limited-memory SR1 operators.
*/

#include "ROL_Secant.hpp"
#include "ROL_CompressedHistory.hpp"
#include "ROL_Types.hpp"

namespace ROL {

template<class Real>
class clSR1 : public Secant<Real> {
private:

  // Compressed pair histories S ~ US*CS and Y ~ UY*CY
  CompressedHistory<Real> S_, Y_;

  using Secant<Real>::useDefaultScaling_;
  using Secant<Real>::Bscaling_;

public:
  /** \brief Constructor.

      @param[in] M                 is the number of directions kept in each
                                   of the two histories.
      @param[in] useDefaultScaling if true, \f$B_0\f$ is scaled by
                                   \f$s^\top y/s^\top s\f$ of the newest pair
                                   whenever this number is positive.
      @param[in] Bscaling          is the scaling of \f$B_0\f$ otherwise.
      @param[in] mode              is not used, only \f$B\f$ is available.

      @pre @a M and @a Bscaling are positive.
  */
  clSR1(int M, bool useDefaultScaling = true, Real Bscaling = Real(1),
        ESecantMode mode = SECANTMODE_FORWARD)
    : Secant<Real>(M,useDefaultScaling,Bscaling,mode), S_(M), Y_(M) {
    ROL_TEST_FOR_EXCEPTION(!(Bscaling > static_cast<Real>(0)), std::invalid_argument,
      ">>> ERROR (ROL::clSR1): Initial Hessian scale must be positive!");
    if (useDefaultScaling_) Bscaling_ = static_cast<Real>(1);
  }

  // Apply Initial Secant Approximate Inverse Hessian
  virtual void applyH0( Vector<Real> &Hv, const Vector<Real> &v ) const {
    Hv.set(v.dual());
    Hv.scale(static_cast<Real>(1)/Bscaling_);
  }

  // Apply clSR1 Approximate Inverse Hessian
  void applyH( Vector<Real> &Hv, const Vector<Real> &v ) const {
    throw Exception::NotImplemented(">>> ROL::clSR1::applyH : Not supported!");
  }

  // Apply Initial Secant Approximate Hessian
  virtual void applyB0( Vector<Real> &Bv, const Vector<Real> &v ) const {
    Bv.set(v.dual());
    Bv.scale(Bscaling_);
  }

  // Apply clSR1 Approximate Hessian
  void applyB( Vector<Real> &Bv, const Vector<Real> &v ) const {
    // Apply initial Hessian approximation to v
    applyB0(Bv,v);
  }
};

}

#endif
