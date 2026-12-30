// e8_common.h -- pieces both backends share on the host side.
#pragma once
#include <chrono>
#include <stdexcept>
#include <string>
#include "e8_ops.h"
namespace e8 {
constexpr int LANES = 4096;      // reduction lanes: element i is added to lane i % LANES, in index order
constexpr int GROUP = 64;        // lanes folded per group, then groups in order on the host
static_assert(LANES % GROUP == 0, "lanes");
struct CudaUnavailable : std::runtime_error { using std::runtime_error::runtime_error; };
struct Transfer { double h2d_ms = 0, d2h_ms = 0, wait_ms = 0; i64 h2d_bytes = 0, d2h_bytes = 0, h2d_calls = 0, d2h_calls = 0, kernels = 0, syncs = 0; };
// Switches of the CUDA arm (--gpu-opt). All off = the baseline path. Results are the same bits in every setting.
//   final  the last fold of a reduction runs on the device (2 values come back instead of 128)
//   batch  fewer host syncs, needs final: solver scalars stay on the device, the host looks every `poll` iterations;
//          the step length, overflow and HPWL of a Nesterov step come back in one copy
//   fuse   fewer, larger kernels: FFT stages three at a time, transposes inside their neighbours, net and cell passes joined
//   graph  (all+long+fold+graph only) full poll chunks of the initial placement solver are replayed as one CUDA graph
constexpr int LONG_PINS = 128;
struct GpuOpt { bool graph = false, fold = false, longnets = false, fin = false, batch = false, fuse = false, profile = false; int poll = 8;
  std::string str() const { std::string s; if (fin) s += "+final"; if (batch) s += "+batch"; if (fuse) s += "+fuse"; if (longnets) s += "+long"; if (fold) s += "+fold"; if (graph) s += "+graph"; return s.empty() ? "none" : s.substr(1); } };
inline GpuOpt parse_gpu_opt(const std::string& v) {
  GpuOpt o; if (v == "none") return o;
  o.graph = v == "all+long+fold+graph"; o.fold = o.graph || v == "all+long+fold"; if (o.fold || v == "all+long") o.longnets = true;
  if (v == "all" || o.longnets) { o.fin = o.batch = o.fuse = true; return o; }
  for (size_t a = 0; a <= v.size();) { size_t b = v.find('+', a); if (b == std::string::npos) b = v.size(); const std::string k = v.substr(a, b - a); a = b + 1;
    bool* p = k == "final" ? &o.fin : k == "batch" ? &o.batch : k == "fuse" ? &o.fuse : nullptr;
    if (!p || *p) throw std::invalid_argument("expected none, all or final, batch, fuse joined by +, each once");
    *p = true;
  }
  if (o.batch && !o.fin) throw std::invalid_argument("batch needs final");
  return o;
}
inline double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> inline void fold_groups(const T* g, T out[2]) {
  out[0] = out[1] = T(0);
  for (int k = 0; k < LANES / GROUP; ++k) { out[0] += g[2 * k]; out[1] += g[2 * k + 1]; }
}
template <class T> inline void fold_lanes(const T* a, T out[2]) {
  T g[2 * (LANES / GROUP)];
  for (int k = 0; k < LANES / GROUP; ++k) {
    T s0 = 0, s1 = 0;
    for (int j = 0; j < GROUP; ++j) { s0 += a[2 * (k * GROUP + j)]; s1 += a[2 * (k * GROUP + j) + 1]; }
    g[2 * k] = s0; g[2 * k + 1] = s1;
  }
  fold_groups(g, out);
}
}  // namespace e8
