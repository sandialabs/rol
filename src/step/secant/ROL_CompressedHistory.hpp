// @HEADER
// *****************************************************************************
//               Rapid Optimization Library (ROL) Package
//
// Copyright 2014 NTESS and the ROL contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef ROL_COMPRESSEDHISTORY_H
#define ROL_COMPRESSEDHISTORY_H

/** \class ROL::CompressedHistory
    \brief Stores a history of vectors in compressed form.

    The vectors \f$a_1,\ldots,a_p\f$ are not stored one by one.  The matrix
    \f$A=[a_1,\ldots,a_p]\f$ is kept in the factored form
    \f[
      A = U C,
    \f]
    with at most maxRank orthonormal vectors in \f$U\f$ and one column of
    coefficients per vector.  A new vector is appended by Gram-Schmidt.

    Only inner products and linear combinations of vectors are used.
*/

#include "ROL_Vector.hpp"
#include "ROL_Types.hpp"

namespace ROL {

template<class Real>
class CompressedHistory {
private:

  const int maxRank_;  // number of directions kept in U
  const int nrow_;     // rows of C

  int rank_, numColumns_;

  std::vector<Ptr<Vector<Real>>> U_;  // orthonormal directions
  std::vector<Real> C_;               // coefficients, one column per vector
  Ptr<Vector<Real>> work_;

public:
  /** \brief Constructor.

      @param[in] maxRank is the number of directions kept in \f$U\f$.

      @pre @a maxRank is positive.
  */
  CompressedHistory(int maxRank)
    : maxRank_(maxRank), nrow_(maxRank+1), rank_(0), numColumns_(0) {
    ROL_TEST_FOR_EXCEPTION(maxRank < 1, std::invalid_argument,
      ">>> ERROR (ROL::CompressedHistory): Maximum rank must be positive!");
  }

  // Append the vector a to the history
  void append(const Vector<Real> &a) {
    const Real zero(0), one(1), tol(std::sqrt(ROL_EPSILON<Real>()));
    const int  orthIt(2), col(numColumns_);
    if (work_ == nullPtr) {
      work_ = a.clone();
    }
    work_->set(a);
    const Real anorm = work_->norm();
    C_.resize(nrow_*(col+1),zero);
    // Gram-Schmidt, twice is enough
    Real proj(0);
    for (int k = 0; k < orthIt; ++k) {
      for (int i = 0; i < rank_; ++i) {
        proj = U_[i]->dot(*work_);
        work_->axpy(-proj,*U_[i]);
        C_[i+col*nrow_] += proj;
      }
    }
    const Real rho = work_->norm();
    if (rho > tol*anorm) {
      ROL_TEST_FOR_EXCEPTION(rank_ == maxRank_, std::logic_error,
        ">>> ERROR (ROL::CompressedHistory): More than maxRank directions!");
      if (static_cast<int>(U_.size()) == rank_) {
        U_.push_back(a.clone());                   // Create new memory
      }
      U_[rank_]->set(*work_);
      U_[rank_]->scale(one/rho);
      C_[rank_+col*nrow_] = rho;
      rank_++;
    }
    numColumns_++;
  }

  // Number of vectors in U
  int rank() const {
    return rank_;
  }

  // Number of vectors in the history
  int numColumns() const {
    return numColumns_;
  }

  // Vector i of U
  const Vector<Real>& basisVector(int i) const {
    return *U_[i];
  }

  // Coefficient of the vector i of U in the vector j of the history
  Real coefficient(int i, int j) const {
    return C_[i+j*nrow_];
  }
};

}

#endif
