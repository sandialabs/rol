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
      A \approx U C,
    \f]
    with at most maxRank orthonormal vectors in \f$U\f$ and one column of
    coefficients per vector.  A new vector is appended by Gram-Schmidt.  If
    \f$U\f$ then holds maxRank+1 vectors, the direction of the smallest
    singular value of \f$C\f$ is removed.  As long as no direction with a
    nonzero singular value has been removed, \f$UC\f$ equals \f$A\f$.
    The oldest vector can be removed from the history.  Its directions stay
    in \f$U\f$.

    Only inner products and linear combinations of vectors are used.
*/

#include "ROL_Vector.hpp"
#include "ROL_Types.hpp"
#include "ROL_LAPACK.hpp"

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
  LAPACK<int,Real> lapack_;

  // Remove the direction of the smallest singular value of C from U*C
  void truncate() {
    const Real zero(0), one(1), two(2);
    // Compute left singular vectors of C
    char JOBU  = 'A';
    char JOBVT = 'N';
    int  M     = nrow_;
    int  N     = numColumns_;
    int  LDA   = M;
    int  LDU   = M;
    int  LDVT  = 1;
    std::vector<Real> A(C_), S(std::min(M,N)), P(M*M), VT(1);
    std::vector<Real> WORK(1), WORK0(1);
    int  LWORK = -1;
    int  INFO;
    lapack_.GESVD(JOBU,JOBVT,M,N,&A[0],LDA,&S[0],&P[0],LDU,&VT[0],LDVT,&WORK[0],LWORK,&WORK0[0],&INFO);
    LWORK = static_cast<int>(WORK[0]);
    WORK.resize(LWORK);
    lapack_.GESVD(JOBU,JOBVT,M,N,&A[0],LDA,&S[0],&P[0],LDU,&VT[0],LDVT,&WORK[0],LWORK,&WORK0[0],&INFO);
    // If the singular values are not available, remove the newest direction
    if (INFO != 0) {
      for (int j = 0; j < N; ++j) {
        C_[maxRank_+j*M] = zero;
      }
      rank_ = maxRank_;
      return;
    }
    // Householder vector, the reflector maps the last unit vector to the
    // singular vector of the smallest singular value
    std::vector<Real> v(M);
    const Real sign = (P[(M-1)+(M-1)*M] > zero ? -one : one);
    Real vnorm2(0);
    for (int i = 0; i < M; ++i) {
      v[i] = -sign*P[i+(M-1)*M];
    }
    v[M-1] += one;
    for (int i = 0; i < M; ++i) {
      vnorm2 += v[i]*v[i];
    }
    const Real beta = two/vnorm2;
    // Rotate the basis, its last vector is the removed direction
    work_->zero();
    for (int i = 0; i < M; ++i) {
      work_->axpy(v[i],*U_[i]);
    }
    for (int i = 0; i < maxRank_; ++i) {
      U_[i]->axpy(-beta*v[i],*work_);
    }
    // Rotate the coefficients and delete the last row
    for (int j = 0; j < N; ++j) {
      Real vdotc(0);
      for (int i = 0; i < M; ++i) {
        vdotc += v[i]*C_[i+j*M];
      }
      for (int i = 0; i < maxRank_; ++i) {
        C_[i+j*M] -= beta*vdotc*v[i];
      }
      C_[maxRank_+j*M] = zero;
    }
    rank_ = maxRank_;
  }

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
      if (static_cast<int>(U_.size()) == rank_) {
        U_.push_back(a.clone());                   // Create new memory
      }
      U_[rank_]->set(*work_);
      U_[rank_]->scale(one/rho);
      C_[rank_+col*nrow_] = rho;
      rank_++;
    }
    numColumns_++;
    if (rank_ > maxRank_) {
      truncate();
    }
  }

  // Remove the oldest vector from the history
  void removeOldest() {
    if (numColumns_ > 0) {
      C_.erase(C_.begin(),C_.begin()+nrow_);
      numColumns_--;
    }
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
