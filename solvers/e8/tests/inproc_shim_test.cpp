// inproc_shim_test.cpp -- logic test of inproc_ip/cudaBicgstab.cu on the host emulation (NOT CUDA): kernels with
// __syncthreads run as fibers; the same driver with plain serial sums is the reference. The test generator rewrites
// "k<<<B, T>>>(args);" to E8_FIB(k, B, T, args); and the block size 256 to 16 (emulation speed only).
// usage: inproc_shim_test SYSTEM ITERS   SYSTEM: n nnz, then "i j v" rows in CSR order, then n right-hand sides
#include <ucontext.h>
#include "cuda_runtime.h"
#define __shared__ static
#include <functional>
#include <vector>
static ucontext_t g_main, g_fib[256]; static char g_stack[256][32768]; static bool g_done[256]; static int g_cur; static std::function<void()> g_body;
static void fib_entry() { g_body(); g_done[g_cur] = true; swapcontext(&g_fib[g_cur], &g_main); }
static void fib_barrier() { const unsigned t = threadIdx.x; const int c = g_cur; swapcontext(&g_fib[c], &g_main); threadIdx.x = t; }
#define __syncthreads() fib_barrier()
static void fib_launch(unsigned B, unsigned T, std::function<void()> f) {
  e8shim::Open o; blockDim.x = T; g_body = std::move(f);
  for (unsigned b = 0; b < B; ++b) {
    for (unsigned t = 0; t < T; ++t) { getcontext(&g_fib[t]); g_fib[t].uc_stack.ss_sp = g_stack[t]; g_fib[t].uc_stack.ss_size = sizeof g_stack[t]; g_fib[t].uc_link = nullptr; makecontext(&g_fib[t], fib_entry, 0); g_done[t] = false; }
    for (bool any = true; any;) { any = false; for (unsigned t = T; t-- > 0;) if (!g_done[t]) { blockIdx.x = b; threadIdx.x = t; g_cur = (int) t; swapcontext(&g_main, &g_fib[t]); any = any || !g_done[t]; } }
  }
}
#define E8_FIB(K, B, T, ...) fib_launch((unsigned) (B), (unsigned) (T), [&]() { K(__VA_ARGS__); })
inline const char* cudaGetErrorName(cudaError_t) { return "shimError"; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k) { return cudaMemcpy(d, s, n, k); }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n) { return cudaMemset(p, v, n); }
inline unsigned __float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
inline int atomicAdd(int* p, int v) { const int o = *p; *p = o + v; return o; }
#include "cudaBicgstab_shim.cu"
struct Ref { int n; std::vector<int> P, I; std::vector<float> V, b, x, r, r0, p, v, s, t;
  struct Be { Ref& R; float *x, *b, *r, *r0, *p, *v, *s, *t;
    float row(const float* g, int i) { float q = 0; for (int k = R.P[i]; k < R.P[i + 1]; ++k) q += R.V[k] * g[R.I[k]]; return q; }
    void resid(float* o, const float* h, const float* g) { for (int i = 0; i < R.n; ++i) o[i] = h[i] - row(g, i); }
    void spmv(float* y, const float* g) { for (int i = 0; i < R.n; ++i) y[i] = row(g, i); }
    void copy(float* d, const float* q) { std::copy(q, q + R.n, d); } void zero(float* d) { std::fill(d, d + R.n, 0.0f); }
    void dot2(const float* a, const float* c, const float* e, const float* f, float& o1, float& o2) { double q1 = 0, q2 = 0; for (int i = 0; i < R.n; ++i) { q1 += (double) a[i] * c[i]; if (e) q2 += (double) e[i] * f[i]; } o1 = (float) q1; o2 = (float) q2; }
    void updP(float B, float w) { for (int i = 0; i < R.n; ++i) p[i] = r[i] + B * (p[i] - w * v[i]); }
    void updS(float a) { for (int i = 0; i < R.n; ++i) s[i] = r[i] - a * v[i]; }
    void updXR(float a, float w) { for (int i = 0; i < R.n; ++i) { x[i] += a * p[i] + w * s[i]; r[i] = s[i] - w * t[i]; } } }; };
int main(int c, char** a) {
  if (c != 3) return 2;
  FILE* f = std::fopen(a[1], "r"); Ref R; int nnz; if (!f || std::fscanf(f, "%d %d", &R.n, &nnz) != 2) return 2;
  R.P.assign(R.n + 1, 0); for (int k = 0; k < nnz; ++k) { int i, j; float v; if (std::fscanf(f, "%d %d %a", &i, &j, &v) != 3) return 2; ++R.P[i + 1]; R.I.push_back(j); R.V.push_back(v); }
  for (int i = 0; i < R.n; ++i) R.P[i + 1] += R.P[i];
  for (int i = 0; i < R.n; ++i) { float v; if (std::fscanf(f, "%a", &v) != 1) return 2; R.b.push_back(v); }
  for (auto* q : {&R.x, &R.r, &R.r0, &R.p, &R.v, &R.s, &R.t}) q->assign(R.n, 0.0f);
  Ref::Be be{R, R.x.data(), R.b.data(), R.r.data(), R.r0.data(), R.p.data(), R.v.data(), R.s.data(), R.t.data()}; const long it = std::atol(a[2]);
  const gpl::BicgstabResult q = gpl::bicgstabEigenOrder(be, 1.1920929e-7f, it);
  std::vector<float> x(R.n, 0.0f); gpl::CudaBicgstab S(0); gpl::CudaBicgstab::Timing tm;
  gpl::BicgstabResult r; for (int rep = 0; rep < 2; ++rep) { std::fill(x.begin(), x.end(), 0.0f); r = S.solve(R.n, nnz, R.P.data(), R.I.data(), R.V.data(), R.b.data(), x.data(), 1.1920929e-7f, it, &tm); }
  double d = 0, n2 = 0; for (int i = 0; i < R.n; ++i) { d += std::pow((double) x[i] - R.x[i], 2); n2 += std::pow((double) R.x[i], 2); }
  // a non-finite right-hand side must be reported and must leave x untouched
  std::vector<float> bb = R.b, y(R.n, 7.0f); bb[R.n / 2] = INFINITY; const auto z = S.solve(R.n, nnz, R.P.data(), R.I.data(), R.V.data(), bb.data(), y.data(), 1.1920929e-7f, 3, &tm);
  const bool kept = std::all_of(y.begin(), y.end(), [](float v) { return v == 7.0f; });
  std::printf("iters %ld %ld error %.3e %.3e difference %.3e nonfinite_reported %d x_kept %d device \"%s\"\n", r.iterations, q.iterations, r.error, q.error, std::sqrt(d / n2), !z.finite, kept, S.info().name.c_str());
  return r.finite && r.iterations == q.iterations && std::sqrt(d / n2) < 1e-3 && !z.finite && kept ? 0 : 1;
}
