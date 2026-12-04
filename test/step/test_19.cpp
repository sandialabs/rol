// @HEADER
// *****************************************************************************
//               Rapid Optimization Library (ROL) Package
//
// Copyright 2014 NTESS and the ROL contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

/*! \file  test_19.cpp
    \brief Test the compressed history of vectors.

    1. The vectors are reproduced by U*C and U is orthonormal.
    2. A vector in the span of U and a zero vector do not add a direction.
    3. A maximum rank that is not positive is rejected.
    4. One vector more than the maximum rank: the error of U*C is the
       smallest singular value of the matrix of the vectors.
    5. After many truncations U is still orthonormal.
    6. After the oldest vector is removed, the other vectors are reproduced.
*/

#include "ROL_CompressedHistory.hpp"
#include "ROL_StdVector.hpp"
#include "ROL_LAPACK.hpp"
#include "ROL_Stream.hpp"
#include "ROL_GlobalMPISession.hpp"

#include <iostream>

typedef double RealT;

// Largest entry of U'*U - I.
RealT orthogonalityError(const ROL::CompressedHistory<RealT> &history) {
  const RealT zero(0), one(1);
  RealT err(0);
  for (int i = 0; i < history.rank(); ++i) {
    for (int j = 0; j < history.rank(); ++j) {
      const RealT uiuj = history.basisVector(i).dot(history.basisVector(j));
      err = std::max(err,std::abs(uiuj - (i == j ? one : zero)));
    }
  }
  return err;
}

// Frobenius norm of A - U*C, where the columns of A are the vectors A[first],
// A[first+1], ... of the history.
RealT reconstructionError(const ROL::CompressedHistory<RealT> &history,
                          const std::vector<ROL::Ptr<ROL::Vector<RealT>>> &A,
                          const int first = 0) {
  const RealT one(1);
  ROL::Ptr<ROL::Vector<RealT>> column = A.at(first)->clone();
  RealT err2(0);
  for (int j = 0; j < history.numColumns(); ++j) {
    column->zero();
    for (int i = 0; i < history.rank(); ++i) {
      column->axpy(history.coefficient(i,j),history.basisVector(i));
    }
    column->axpy(-one,*A.at(first+j));
    err2 += column->dot(*column);
  }
  return std::sqrt(err2);
}

// Append numVectors random vectors to the history and keep a copy of them.
void appendRandomVectors(ROL::CompressedHistory<RealT> &history,
                         std::vector<ROL::Ptr<ROL::Vector<RealT>>> &A,
                         const int n, const int numVectors) {
  const RealT one(1);
  for (int j = 0; j < numVectors; ++j) {
    A.push_back(ROL::makePtr<ROL::StdVector<RealT>>(n));
    A.back()->randomize(-one,one);
    history.append(*A.back());
  }
}

// Smallest singular value of the matrix with the columns A[0], A[1], ...,
// from the eigenvalues of A'*A.
RealT smallestSingularValue(const std::vector<ROL::Ptr<ROL::Vector<RealT>>> &A) {
  ROL::LAPACK<int,RealT> lapack;
  char JOBZ  = 'N';
  char UPLO  = 'U';
  int  N     = static_cast<int>(A.size());
  int  LDA   = N;
  std::vector<RealT> AtA(N*N), W(N), WORK(1);
  int  LWORK = -1;
  int  INFO;
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {
      AtA[i+j*N] = A[i]->dot(*A[j]);
    }
  }
  lapack.SYEV(JOBZ,UPLO,N,&AtA[0],LDA,&W[0],&WORK[0],LWORK,&INFO);
  LWORK = static_cast<int>(WORK[0]);
  WORK.resize(LWORK);
  lapack.SYEV(JOBZ,UPLO,N,&AtA[0],LDA,&W[0],&WORK[0],LWORK,&INFO);
  return std::sqrt(W[0]);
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
    const RealT half(0.5);
    const int n(30), maxRank(8), numVectors(6), manyVectors(24);
    std::srand(12345);

    // 1.  The vectors are reproduced and U is orthonormal.
    {
      ROL::CompressedHistory<RealT> history(maxRank);
      std::vector<ROL::Ptr<ROL::Vector<RealT>>> A;
      appendRandomVectors(history,A,n,numVectors);
      const RealT errU = orthogonalityError(history);
      const RealT errA = reconstructionError(history,A);
      *outStream << numVectors << " vectors: rank " << history.rank()
                 << ", error in U'*U " << errU << ", error in U*C " << errA << std::endl;
      errorFlag += ((errU < tol) ? 0 : 1);
      errorFlag += ((errA < tol) ? 0 : 1);
      errorFlag += ((history.rank() == numVectors) ? 0 : 1);
      errorFlag += ((history.numColumns() == numVectors) ? 0 : 1);
    }

    // 2.  A vector in the span of U and a zero vector do not add a direction.
    {
      ROL::CompressedHistory<RealT> history(maxRank);
      std::vector<ROL::Ptr<ROL::Vector<RealT>>> A;
      appendRandomVectors(history,A,n,numVectors);
      ROL::Ptr<ROL::Vector<RealT>> dependent = A[0]->clone();
      dependent->set(*A[0]);
      dependent->axpy(-half,*A[numVectors-1]);
      A.push_back(dependent);
      history.append(*dependent);
      ROL::Ptr<ROL::Vector<RealT>> nothing = A[0]->clone();
      nothing->zero();
      A.push_back(nothing);
      history.append(*nothing);
      const RealT errA = reconstructionError(history,A);
      *outStream << "dependent vector and zero vector: rank " << history.rank()
                 << ", vectors " << history.numColumns() << ", error in U*C " << errA << std::endl;
      errorFlag += ((errA < tol) ? 0 : 1);
      errorFlag += ((history.rank() == numVectors) ? 0 : 1);
      errorFlag += ((history.numColumns() == numVectors+2) ? 0 : 1);
    }

    // 3.  A maximum rank that is not positive is rejected.
    {
      bool rejected = false;
      try {
        ROL::CompressedHistory<RealT> history(0);
      }
      catch (std::invalid_argument &err) {
        rejected = true;
      }
      *outStream << "maximum rank 0: rejected " << rejected << std::endl;
      errorFlag += (rejected ? 0 : 1);
    }

    // 4.  One vector more than the maximum rank.
    {
      ROL::CompressedHistory<RealT> history(maxRank);
      std::vector<ROL::Ptr<ROL::Vector<RealT>>> A;
      appendRandomVectors(history,A,n,maxRank+1);
      const RealT errA   = reconstructionError(history,A);
      const RealT sigma  = smallestSingularValue(A);
      *outStream << maxRank+1 << " vectors: rank " << history.rank() << ", error in U*C " << errA
                 << ", smallest singular value " << sigma << std::endl;
      errorFlag += ((std::abs(errA-sigma) < tol*sigma) ? 0 : 1);
      errorFlag += ((history.rank() == maxRank) ? 0 : 1);
    }

    // 5.  After many truncations U is still orthonormal.
    {
      ROL::CompressedHistory<RealT> history(maxRank);
      std::vector<ROL::Ptr<ROL::Vector<RealT>>> A;
      appendRandomVectors(history,A,n,manyVectors);
      const RealT errU = orthogonalityError(history);
      *outStream << manyVectors << " vectors: rank " << history.rank()
                 << ", vectors " << history.numColumns() << ", error in U'*U " << errU << std::endl;
      errorFlag += ((errU < tol) ? 0 : 1);
      errorFlag += ((history.rank() == maxRank) ? 0 : 1);
      errorFlag += ((history.numColumns() == manyVectors) ? 0 : 1);
    }

    // 6.  The oldest vector is removed.
    {
      ROL::CompressedHistory<RealT> history(maxRank);
      std::vector<ROL::Ptr<ROL::Vector<RealT>>> A;
      appendRandomVectors(history,A,n,numVectors);
      history.removeOldest();
      const RealT errA = reconstructionError(history,A,1);
      *outStream << "oldest vector removed: rank " << history.rank()
                 << ", vectors " << history.numColumns() << ", error in U*C " << errA << std::endl;
      errorFlag += ((errA < tol) ? 0 : 1);
      errorFlag += ((history.rank() == numVectors) ? 0 : 1);
      errorFlag += ((history.numColumns() == numVectors-1) ? 0 : 1);
      // An empty history stays empty
      ROL::CompressedHistory<RealT> empty(maxRank);
      empty.removeOldest();
      errorFlag += ((empty.numColumns() == 0) ? 0 : 1);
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
