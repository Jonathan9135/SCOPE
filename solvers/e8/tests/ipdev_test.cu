// ipdev_test.cu -- bicgstab_device (scalars on the device) against bicgstabEigenOrder (scalars on the host), bit by bit.
// Built on the host emulation it is a logic test, NOT CUDA; with nvcc the same file tests a real device:
//   nvcc -std=c++17 -O3 --fmad=false -Xcompiler -ffp-contract=off -Isrc tests/ipdev_test.cu -o ipdev_test
#include "e8_backend_cuda.h"
#ifndef __CUDA_ARCH__
namespace e8 { bool g_parallel = false; }
#endif
#include "e8_initial.h"
#include "e8_nesterov.h"
#include <cstdio>
#include <cstring>
using namespace e8;
static int n_ok = 0, n_bad = 0, n_restart = 0, n_zero = 0, n_limit = 0, n_start = 0, n_nan = 0;
struct Out { gpl::BicgstabResult r; std::vector<float> x; };
static bool same(const void* a, const void* b, size_t n) { return !std::memcmp(a, b, n); }
static void system(const char* nm, const HostCsr& A, const std::vector<float>& x0, int max_it) {
  Out ref; bool have = false;
  for (const char* o : {"none", "final", "final+batch", "all"}) for (int poll : {1, 2, 3, 8, 500}) {
    Backend be(1, 0); be.opt = parse_gpu_opt(o); be.opt.poll = poll;
    Out t; t.x = x0; { IpSolve<Backend> S(be, (i64) x0.size()); t.r = S.solve(A, t.x, max_it); t.r = S.solve(A, t.x = x0, max_it); }      // twice: no state may survive
    if (!have) { ref = t; have = true; n_restart += t.r.restarts > 0; n_zero += t.r.rhsZero; n_limit += t.r.iterations == max_it && !t.r.rhsZero; n_start += t.r.iterations == 0; n_nan += !t.r.finite; continue; }
    const bool ok = t.r.iterations == ref.r.iterations && t.r.restarts == ref.r.restarts && t.r.rhsZero == ref.r.rhsZero && t.r.finite == ref.r.finite && (same(&t.r.error, &ref.r.error, 4) || (std::isnan(t.r.error) && std::isnan(ref.r.error)))
                    && (same(t.x.data(), ref.x.data(), 4 * t.x.size()) || !t.r.finite);
    ok ? ++n_ok : ++n_bad; if (!ok) std::printf("FAIL %s %s poll %d: %ld it %d restarts, reference %ld it %d restarts\n", nm, o, poll, t.r.iterations, t.r.restarts, ref.r.iterations, ref.r.restarts);
  }
}
int main() {
  Rng g{7};
  auto dense = [&](int n, auto&& a) { HostCsr A; A.ptr = {0}; for (int i = 0; i < n; ++i) { for (int j = 0; j < n; ++j) { const float v = a(i, j); if (v != 0) { A.idx.push_back(j); A.val.push_back(v); } } A.ptr.push_back((int) A.idx.size()); } return A; };
  for (int c = 0; c < 12; ++c) {                                      // diagonally dominant, as the placement systems
    const int n = 5 + 23 * c; HostCsr A = dense(n, [&](int i, int j) { return i == j ? 8.0f : g.unit() < 0.1 ? (float) -g.unit() : 0.0f; });
    std::vector<float> x(n); for (auto& v : x) v = (float) g.unit() * 100; for (int i = 0; i < n; ++i) A.rhs.push_back((float) (g.unit() * 50));
    for (int m : {1, 7, 8, 9, 100}) system("dominant", A, x, m);
    if (c == 3) { HostCsr Z = A; Z.rhs.assign(n, 0.0f); system("zero right-hand side", Z, x, 100); }
  }
  for (int n : {2, 4, 6, 10}) {                                       // skew-symmetric and permutation matrices: r0 . r vanishes
    HostCsr A = dense(n, [&](int i, int j) { return (i ^ 1) == j ? (i < j ? 1.0f : -1.0f) : 0.0f; }), P = dense(n, [&](int i, int j) { return (i + 1) % n == j ? 1.0f : 0.0f; });
    std::vector<float> x(n, 0.0f); for (int i = 0; i < n; ++i) { A.rhs.push_back((float) (i + 1)); P.rhs.push_back(i == 0 ? 1.0f : 0.0f); }
    for (int m : {1, 2, 5, 40, 100}) { system("skew", A, x, m); system("permutation", P, x, m); }
    for (int c = 0; c < 8; ++c) { for (auto& v : P.rhs) v = (float) ((int) (g.unit() * 3) - 1); for (auto& v : A.rhs) v = (float) ((int) (g.unit() * 3) - 1); system("skew, small integers", A, x, 60); system("permutation, small integers", P, x, 60); }
  }
  { HostCsr I = dense(6, [](int i, int j) { return i == j ? 1.0f : 0.0f; }); I.rhs.assign(6, 3.0f); system("exact guess", I, std::vector<float>(6, 3.0f), 100); system("identity", I, std::vector<float>(6, 0.0f), 100);
    I.val[2] = INFINITY; system("infinite entry", I, std::vector<float>(6, 1.0f), 100); }
  std::printf("%d ok, %d failed (%s). Systems with restarts %d, zero right-hand side %d, iteration limit %d, finished at the start %d, non-finite %d\n", n_ok, n_bad, Backend::kind(), n_restart, n_zero, n_limit, n_start, n_nan);
  return n_bad || !n_restart || !n_zero || !n_limit || !n_start || !n_nan;
}
