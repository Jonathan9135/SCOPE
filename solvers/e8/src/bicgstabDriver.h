// SPDX-License-Identifier: BSD-3-Clause
// bicgstabDriver.h -- backend-independent BiCGSTAB driver for gpl InitialPlace.
//
// It transcribes Eigen 3.3/3.4 internal::bicgstab (IterativeLinearSolvers/BiCGSTAB.h)
// with an IdentityPreconditioner, statement by statement, so that a backend that runs
// it reproduces gpl's cpuSparseSolve semantics:
//   BiCGSTAB<SparseMatrix<float,RowMajor>, IdentityPreconditioner>
//   setMaxIterations(maxSolverIter); (no setTolerance -> NumTraits<float>::epsilon())
//   compute(A); x = solveWithGuess(b, x); error() = sqrt(|r_rec|^2 / |b|^2)
// Same stopping test, same restart rule, same iteration/error bookkeeping (including
// Eigen's b == 0 early return, which leaves iterations() = maxIters and
// error() = tolerance).  Only the summation order of dot products differs from
// Eigen's SIMD order, so results agree to rounding, not bit for bit.
//
// No CUDA, Eigen or OpenROAD dependency: the CUDA backend (cudaBicgstab.cu) and the
// host test (tests/host_driver_test.cpp) both instantiate it.
#pragma once

#include <cmath>
#include <limits>

namespace gpl {

struct BicgstabResult
{
  long iterations = 0;    // Eigen iterations()
  float error = 0.0f;     // Eigen error(): recursive relative residual
  int restarts = 0;       // Eigen's "rho too small" restarts taken
  bool rhsZero = false;   // b == 0: x set to 0 (Eigen early return)
  bool finite = true;     // all entries of x finite (set by the backend caller)
};

// Backend interface (all vectors live in the backend; names as in Eigen):
//   pointers  x b r r0 p v s t
//   resid(r, b, x)            r = b - A x
//   spmv(y, x)                y = A x
//   copy(dst, src)  zero(dst)
//   dot2(a, b, c, d, o1, o2)  o1 = a.b, o2 = c.d (c == nullptr: only o1)
//   updP(beta, w)             p = r + beta (p - w v)
//   updS(alpha)               s = r - alpha v
//   updXR(alpha, w)           x += alpha p + w s ;  r = s - w t
template <class Backend>
BicgstabResult bicgstabEigenOrder(Backend& be, float tol, long maxIters)
{
  using std::abs;
  BicgstabResult res;
  be.resid(be.r, be.b, be.x);  // VectorType r  = rhs - mat * x;
  be.copy(be.r0, be.r);        // VectorType r0 = r;
  float r0_sqnorm = 0, rhs_sqnorm = 0;
  be.dot2(be.r0, be.r0, be.b, be.b, r0_sqnorm, rhs_sqnorm);
  if (rhs_sqnorm == 0.0f) {  // x.setZero(); return true;  (iters/error untouched)
    be.zero(be.x);
    res.rhsZero = true;
    res.iterations = maxIters;
    res.error = tol;
    return res;
  }
  float rho = 1, alpha = 1, w = 1;
  be.zero(be.v);
  be.zero(be.p);
  const float tol2 = tol * tol * rhs_sqnorm;
  const float eps2 = std::numeric_limits<float>::epsilon()
                     * std::numeric_limits<float>::epsilon();
  long i = 0;
  long restarts = 0;
  float rr = 0, r0r = 0;
  for (;;) {
    be.dot2(be.r, be.r, be.r0, be.r, rr, r0r);  // r.squaredNorm(), r0.dot(r)
    if (!(rr > tol2 && i < maxIters)) {
      break;  // while (r.squaredNorm() > tol2 && i < maxIters)
    }
    const float rho_old = rho;
    rho = r0r;  // rho = r0.dot(r);
    if (abs(rho) < eps2 * r0_sqnorm) {
      be.resid(be.r, be.b, be.x);  // r = rhs - mat * x;
      be.copy(be.r0, be.r);        // r0 = r;
      float unused = 0;
      be.dot2(be.r, be.r, nullptr, nullptr, r0_sqnorm, unused);
      rho = r0_sqnorm;  // rho = r0_sqnorm = r.squaredNorm();
      if (restarts++ == 0) {
        i = 0;
      }
      ++res.restarts;
    }
    const float beta = (rho / rho_old) * (alpha / w);
    be.updP(beta, w);       // p = r + beta * (p - w * v);
    be.spmv(be.v, be.p);    // y = p; v.noalias() = mat * y;
    float r0v = 0, unused = 0;
    be.dot2(be.r0, be.v, nullptr, nullptr, r0v, unused);
    alpha = rho / r0v;      // alpha = rho / r0.dot(v);
    be.updS(alpha);         // s = r - alpha * v;
    be.spmv(be.t, be.s);    // z = s; t.noalias() = mat * z;
    float tt = 0, ts = 0;
    be.dot2(be.t, be.t, be.t, be.s, tt, ts);
    if (tt > 0.0f) {        // RealScalar tmp = t.squaredNorm();
      w = ts / tt;          // w = t.dot(s) / tmp;
    } else {
      w = 0.0f;
    }
    be.updXR(alpha, w);     // x += alpha * y + w * z;  r = s - w * t;
    ++i;
  }
  res.error = std::sqrt(rr / rhs_sqnorm);  // tol_error = sqrt(|r|^2/|b|^2)
  res.iterations = i;
  return res;
}

}  // namespace gpl
