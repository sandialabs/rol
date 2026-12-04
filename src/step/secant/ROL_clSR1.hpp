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

    The secant pairs are not stored one by one.  The matrices
    \f$S=[s_1,\ldots,s_p]\f$ and \f$Y=[y_1,\ldots,y_p]\f$ of the normalized
    pairs \f$s_j/\|s_j\|\f$ and \f$y_j/\|s_j\|\f$ are kept in two compressed
    histories, see ROL::CompressedHistory,
    \f[
      S \approx U_S C_S, \qquad Y \approx U_Y C_Y,
    \f]
    with at most \f$d\f$ orthonormal vectors in \f$U_S\f$ and in \f$U_Y\f$.
    At most maxPairs pairs are represented, and the oldest one is deleted
    before a new one is appended.

    The operator is the compact SR1 representation of R. H. Byrd, J. Nocedal
    and R. B. Schnabel, Representations of quasi-Newton matrices and their use
    in limited memory methods, Math. Program. 63 (1994), Section 5, evaluated
    on the represented pairs,
    \f[
      B = B_0 + \Phi M^{-1}\Phi^\top, \qquad \Phi = Y - B_0S, \qquad
      M = D + L + L^\top - S^\top B_0S,
    \f]
    where \f$S^\top Y = L + D + U\f$ is the splitting into strictly lower,
    diagonal and strictly upper parts and \f$B_0\f$ is the scaled Riesz map.
    The inverse of \f$M\f$ is applied with its eigenvalues.  An eigenvalue
    is not used if it is small against the largest one, or if its correction
    to \f$B\f$ is too large.
*/

#include "ROL_Secant.hpp"
#include "ROL_CompressedHistory.hpp"
#include "ROL_Types.hpp"
#include "ROL_LAPACK.hpp"

namespace ROL {

template<class Real>
class clSR1 : public Secant<Real> {
private:

  const int  maxPairs_; // number of represented pairs
  const Real tolMid_;   // relative eigenvalue cutoff of the middle matrix
  const Real capB_;     // bound on the correction of one eigenvalue to B

  bool isInitialized_;
  int  numEig_;

  // Compressed pair histories S ~ US*CS and Y ~ UY*CY
  CompressedHistory<Real> S_, Y_;

  // Eigenvectors and eigenvalues of the middle matrix
  std::vector<Real> Vmid_, Emid_;

  Ptr<Vector<Real>> Bs_, prim_, sbar_, ybar_;
  LAPACK<int,Real> lapack_;

  using Secant<Real>::state_;
  using Secant<Real>::y_;
  using Secant<Real>::useDefaultScaling_;
  using Secant<Real>::Bscaling_;

  // Rebuild the middle matrix from the factors and compute its eigenpairs
  void refactor() {
    const int p = S_.numColumns(), rankS = S_.rank(), rankY = Y_.rank();
    // Pairings of the two bases, US'*UY
    std::vector<Real> USUY(rankS*rankY);
    for (int k = 0; k < rankY; ++k) {
      for (int i = 0; i < rankS; ++i) {
        USUY[i+k*rankS] = S_.basisVector(i).apply(Y_.basisVector(k));
      }
    }
    // SY = S'*Y, SS = S'*S and YY = Y'*Y from the coefficients
    std::vector<Real> USY(rankS*p), SY(p*p), SS(p*p), YY(p*p);
    for (int j = 0; j < p; ++j) {
      for (int i = 0; i < rankS; ++i) {
        Real sum(0);
        for (int k = 0; k < rankY; ++k) {
          sum += USUY[i+k*rankS]*Y_.coefficient(k,j);
        }
        USY[i+j*rankS] = sum;
      }
    }
    for (int j = 0; j < p; ++j) {
      for (int i = 0; i < p; ++i) {
        Real sy(0), ss(0), yy(0);
        for (int k = 0; k < rankS; ++k) {
          sy += S_.coefficient(k,i)*USY[k+j*rankS];
          ss += S_.coefficient(k,i)*S_.coefficient(k,j);
        }
        for (int k = 0; k < rankY; ++k) {
          yy += Y_.coefficient(k,i)*Y_.coefficient(k,j);
        }
        SY[i+j*p] = sy;
        SS[i+j*p] = ss;
        YY[i+j*p] = yy;
      }
    }
    // Mmid = D + L + L' - S'*B0*S and G = Phi'*Phi with Phi = Y - B0*S
    std::vector<Real> Mmid(p*p), G(p*p);
    for (int j = 0; j < p; ++j) {
      for (int i = 0; i < p; ++i) {
        const Real lower = (i >= j ? SY[i+j*p] : SY[j+i*p]);
        Mmid[i+j*p] = lower - Bscaling_*SS[i+j*p];
        G[i+j*p]    = YY[i+j*p] - Bscaling_*(SY[i+j*p]+SY[j+i*p])
                    + Bscaling_*Bscaling_*SS[i+j*p];
      }
    }
    // Compute eigenvalues and eigenvectors of Mmid
    char JOBZ  = 'V';
    char UPLO  = 'U';
    int  N     = p;
    int  LDA   = p;
    std::vector<Real> W(p), WORK(1);
    int  LWORK = -1;
    int  INFO;
    lapack_.SYEV(JOBZ,UPLO,N,&Mmid[0],LDA,&W[0],&WORK[0],LWORK,&INFO);
    LWORK = static_cast<int>(WORK[0]);
    WORK.resize(LWORK);
    lapack_.SYEV(JOBZ,UPLO,N,&Mmid[0],LDA,&W[0],&WORK[0],LWORK,&INFO);
    // Keep the eigenvalues above the cutoff whose correction to B is bounded
    Real Wmax(0);
    for (int j = 0; j < p; ++j) {
      Wmax = std::max(Wmax,std::abs(W[j]));
    }
    Vmid_.clear();
    Emid_.clear();
    for (int j = 0; j < p && INFO == 0; ++j) {
      if (std::abs(W[j]) > tolMid_*Wmax) {
        Real cj(0);
        for (int k = 0; k < p; ++k) {
          for (int i = 0; i < p; ++i) {
            cj += Mmid[i+j*p]*G[i+k*p]*Mmid[k+j*p];
          }
        }
        if (cj <= capB_*std::abs(W[j])) {
          Emid_.push_back(W[j]);
          Vmid_.insert(Vmid_.end(),Mmid.begin()+j*p,Mmid.begin()+(j+1)*p);
        }
      }
    }
    numEig_ = static_cast<int>(Emid_.size());
  }

public:
  /** \brief Constructor.

      @param[in] M                 is the number of directions kept in each
                                   of the two histories.
      @param[in] useDefaultScaling if true, \f$B_0\f$ is scaled by
                                   \f$s^\top y/s^\top s\f$ of the newest pair
                                   whenever this number is positive.
      @param[in] Bscaling          is the scaling of \f$B_0\f$ otherwise.
      @param[in] mode              is not used, only \f$B\f$ is available.
      @param[in] maxPairs          is the number of represented pairs; zero
                                   selects \f$2M+1\f$.

      @pre @a M and @a Bscaling are positive, and @a maxPairs is zero or at
           least @a M.
  */
  clSR1(int M, bool useDefaultScaling = true, Real Bscaling = Real(1),
        ESecantMode mode = SECANTMODE_FORWARD, int maxPairs = 0)
    : Secant<Real>(M,useDefaultScaling,Bscaling,mode),
      maxPairs_(maxPairs > 0 ? maxPairs : 2*M+1),
      tolMid_(static_cast<Real>(1e-12)), capB_(static_cast<Real>(1e8)),
      isInitialized_(false), numEig_(0), S_(M), Y_(M) {
    ROL_TEST_FOR_EXCEPTION(maxPairs_ < M, std::invalid_argument,
      ">>> ERROR (ROL::clSR1): Fewer represented pairs than directions!");
    ROL_TEST_FOR_EXCEPTION(!(Bscaling > static_cast<Real>(0)), std::invalid_argument,
      ">>> ERROR (ROL::clSR1): Initial Hessian scale must be positive!");
    if (useDefaultScaling_) Bscaling_ = static_cast<Real>(1);
  }

  // Update Secant Approximation
  void updateStorage( const Vector<Real> &x,  const Vector<Real> &grad,
                      const Vector<Real> &gp, const Vector<Real> &s,
                      const Real snorm,       const int iter ) {
    const Real zero(0), one(1), tol(std::sqrt(ROL_EPSILON<Real>()));
    if ( !isInitialized_ ) {
      state_->iterate = x.clone();
      y_              = grad.clone();
      Bs_   = grad.clone(); ybar_ = grad.clone();
      prim_ = x.clone();    sbar_ = x.clone();
      isInitialized_ = true;
    }

    // Update iterate
    state_->iter = iter;
    state_->iterate->set(x);

    // Compute gradient difference
    y_->set(grad);
    y_->axpy(-one,gp);

    // Compute y - Bs and <s, y - Bs>
    applyB(*Bs_,s);
    Bs_->scale(-one);
    Bs_->plus(*y_);
    const Real dotF = s.apply(*Bs_);
    const Real tolF = tol*snorm*Bs_->norm();
    if (std::abs(dotF) > tolF) {
      // Drop the oldest pair if the storage is full
      if (S_.numColumns() == maxPairs_) {
        S_.removeOldest();
        Y_.removeOldest();
      }
      // Append the normalized pair
      sbar_->set(s);
      sbar_->scale(one/snorm);
      ybar_->set(*y_);
      ybar_->scale(one/snorm);
      S_.append(*sbar_);
      Y_.append(*ybar_);
      state_->current = S_.numColumns()-1;
      // Scale the initial Hessian approximation
      const Real sy = s.apply(*y_);
      if (useDefaultScaling_ && sy > zero) {
        Bscaling_ = sy/(snorm*snorm);
      }
      refactor();
    }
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
    if (numEig_ > 0) {
      const int p = S_.numColumns(), rankS = S_.rank(), rankY = Y_.rank();
      // t = Phi'*v with Phi = Y - B0*S
      std::vector<Real> UYv(rankY), USv(rankS), t(p), c(numEig_), w(p);
      for (int i = 0; i < rankY; ++i) {
        UYv[i] = Y_.basisVector(i).apply(v);
      }
      for (int i = 0; i < rankS; ++i) {
        USv[i] = S_.basisVector(i).dot(v);
      }
      for (int j = 0; j < p; ++j) {
        Real CYv(0), CSv(0);
        for (int i = 0; i < rankY; ++i) {
          CYv += Y_.coefficient(i,j)*UYv[i];
        }
        for (int i = 0; i < rankS; ++i) {
          CSv += S_.coefficient(i,j)*USv[i];
        }
        t[j] = CYv - Bscaling_*CSv;
      }
      // w = Mmid^{-1}*t with the kept eigenvalues
      for (int k = 0; k < numEig_; ++k) {
        Real sum(0);
        for (int j = 0; j < p; ++j) {
          sum += Vmid_[j+k*p]*t[j];
        }
        c[k] = sum/Emid_[k];
      }
      for (int j = 0; j < p; ++j) {
        Real sum(0);
        for (int k = 0; k < numEig_; ++k) {
          sum += Vmid_[j+k*p]*c[k];
        }
        w[j] = sum;
      }
      // Bv += Phi*w
      for (int i = 0; i < rankY; ++i) {
        Real CYw(0);
        for (int j = 0; j < p; ++j) {
          CYw += Y_.coefficient(i,j)*w[j];
        }
        Bv.axpy(CYw,Y_.basisVector(i));
      }
      prim_->zero();
      for (int i = 0; i < rankS; ++i) {
        Real CSw(0);
        for (int j = 0; j < p; ++j) {
          CSw += S_.coefficient(i,j)*w[j];
        }
        prim_->axpy(CSw,S_.basisVector(i));
      }
      Bv.axpy(-Bscaling_,prim_->dual());
    }
  }
};

}

#endif
