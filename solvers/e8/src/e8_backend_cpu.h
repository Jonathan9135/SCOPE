// e8_backend_cpu.h -- CPU arm: the functors of e8_ops.h in plain loops (OpenMP when threads > 1).
// Results do not depend on the thread count: element loops are independent, density sums are integers and every
// reduction keeps the lanes of the CUDA arm. FFTs run row pair by row pair (cache friendly, same operations).
#pragma once
#include <omp.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "e8_common.h"

namespace e8 {
bool g_parallel = false;

struct Backend {
  static const char* kind() { return "cpu"; }
  static constexpr bool is_cuda() { return false; }
  int threads;
  Transfer tr;                 // stays zero: host memory only
  GpuOpt opt;                  // stays at none
  std::vector<void*> mem;
  explicit Backend(int nthreads, int /*device*/) : threads(nthreads < 1 ? 1 : nthreads) { omp_set_num_threads(threads); }
  ~Backend() { for (void* p : mem) std::free(p); }
  std::string info() const { return "{\"device\": \"host CPU\", \"threads\": " + std::to_string(threads) + "}"; }
  template <class T> T* alloc(i64 n) {
    void* p = nullptr;
    if (posix_memalign(&p, 64, sizeof(T) * (size_t) std::max<i64>(n, 1))) throw std::runtime_error("out of memory");
    std::memset(p, 0, sizeof(T) * (size_t) std::max<i64>(n, 1));
    mem.push_back(p); return (T*) p;
  }
  template <class T> void release(T* p) { auto it = std::find(mem.begin(), mem.end(), (void*) p); if (it != mem.end()) { std::free(p); mem.erase(it); } }
  template <class T> void to_dev(T* d, const T* s, i64 n) { std::memcpy(d, s, sizeof(T) * (size_t) n); }
  template <class T> void to_host(T* d, const T* s, i64 n) { std::memcpy(d, s, sizeof(T) * (size_t) n); }
  void sync() {}
  std::string profile() const { return ""; }
  std::string graph_json() const { return ""; }      // no graphs here: result.json stays as it was

  template <class F> void parfor(i64 n, const F& f) {
    if (threads == 1) { for (i64 i = 0; i < n; ++i) f(i); return; }
    g_parallel = true;
#pragma omp parallel for schedule(static)
    for (i64 i = 0; i < n; ++i) f(i);
    g_parallel = false;
  }
  template <class T, class F> void reduce(i64 n, const F& f, T out[2]) {
    static thread_local std::vector<T> acc;
    acc.assign(2 * LANES, T(0));
    T* a = acc.data();
    if (threads == 1) {
      for (i64 b = 0; b < n; b += LANES) { const int m = (int) std::min<i64>(LANES, n - b); for (int j = 0; j < m; ++j) f(b + j, a + 2 * j); }
    } else {
#pragma omp parallel
      {
        const int t = omp_get_thread_num(), nt = omp_get_num_threads();
        const int j0 = (int) ((i64) LANES * t / nt), j1 = (int) ((i64) LANES * (t + 1) / nt);
        for (i64 b = 0; b < n; b += LANES) for (int j = j0; j < j1 && b + j < n; ++j) f(b + j, a + 2 * j);
      }
    }
    fold_lanes(a, out);
  }
  // item ranges of one row pair at a time, all stages: the same operations as stage by stage
  template <class Pre, class Post> void transform(int lg, i64 rows, const Pre& pre, const Post& post, int sgn, const c2* tw, c2* z0, c2* z1) {
    const int N = 1 << lg;
    if (threads > 1) g_parallel = true;
#pragma omp parallel for schedule(static) if (threads > 1)
    for (i64 q = 0; q < rows / 2; ++q) {
      c2 *a = z0, *b = z1;
      for (i64 i = q * N; i < (q + 1) * N; ++i) pre(i);
      for (int lp = 0; lp < lg; ++lp) {
        const OpFft s = {lg, lp, sgn, a, tw, b};
        for (i64 i = q * (N / 2); i < (q + 1) * (N / 2); ++i) s(i);
        std::swap(a, b);
      }
      for (i64 i = q * N; i < (q + 1) * N; ++i) post(i);
    }
    g_parallel = false;
  }
  void transpose(int rows, int cols, const float* in, float* out) {
    const int B = 32;
#pragma omp parallel for schedule(static) if (threads > 1)
    for (int c0 = 0; c0 < cols; c0 += B) for (int r0 = 0; r0 < rows; r0 += B)
      for (int c = c0; c < std::min(c0 + B, cols); ++c) for (int r = r0; r < std::min(r0 + B, rows); ++r) out[(i64) c * rows + r] = in[(i64) r * cols + c];
  }
};
}  // namespace e8
