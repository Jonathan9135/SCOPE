// e8_backend_cuda.h -- CUDA arm: one generic kernel per launch shape; the arithmetic is in e8_ops.h.
// Compiled by nvcc (--fmad=false). Every CUDA call is checked and throws; there is no CPU fallback anywhere.
// Transfer accounting: each copy first waits for outstanding kernels (wait_ms), so h2d_ms / d2h_ms are copies only.
// The host-emulation test build (shim/) compiles this same file with g++ and stand-ins for the CUDA runtime; it
// reports kind "cuda-shim" and is a logic test, never a CUDA measurement.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <string>
#include <typeinfo>
#include <cxxabi.h>
#include "e8_common.h"
#include "e8_fused.h"
#include "e8_long.h"

#ifndef E8_LAUNCH   // E8_LAUNCH(kernel, template args, blocks, threads, stream, call args)
#define E8_LAUNCH(K, TARGS, BLOCKS, THREADS, STREAM, ...) K<E8_UNPAREN TARGS><<<(BLOCKS), (THREADS), 0, (STREAM)>>>(__VA_ARGS__)
#define E8_UNPAREN(...) __VA_ARGS__
#define E8_CUDA_KIND "cuda"
#endif

namespace e8 {

struct CudaError : std::runtime_error { using std::runtime_error::runtime_error; };
inline void cuda_ck(cudaError_t e, const char* what, int line) {
  if (e != cudaSuccess) throw CudaError(std::string("CUDA error: ") + what + ": " + cudaGetErrorString(e) + " (e8_backend_cuda.h:" + std::to_string(line) + ")");
}
#define E8_CK(x) ::e8::cuda_ck((x), #x, __LINE__)

constexpr int BLOCK = 256;
template <class F> __global__ void k_for(i64 n, F f) {
  const i64 i = (i64) blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) f(i);
}
template <class T, class F> __global__ void k_lanes(i64 n, F f, T* lane) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  T acc[2] = {T(0), T(0)};
  for (i64 i = j; i < n; i += LANES) f(i, acc);
  lane[2 * j] = acc[0]; lane[2 * j + 1] = acc[1];
}
template <class T> __global__ void k_groups(const T* lane, T* grp) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  T s0 = T(0), s1 = T(0);
  for (int j = 0; j < GROUP; ++j) { s0 += lane[2 * (k * GROUP + j)]; s1 += lane[2 * (k * GROUP + j) + 1]; }
  grp[2 * k] = s0; grp[2 * k + 1] = s1;
}
// Each block owns one original 64-lane group. Preserve both summation orders.
template<class T, class F> __global__ void k_fold(i64 n, F f, T* dst) {
#ifdef E8_SHIM
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  T v[2][GROUP];
  for (int l = 0; l < GROUP; ++l) {
#else
  int g = blockIdx.x;
  __shared__ T v[2][GROUP];
  {
    int l = threadIdx.x;
#endif
    T a[2] = {};
    for (i64 i = g * GROUP + l; i < n; i += LANES) f(i,a);
    v[0][l] = a[0]; v[1][l] = a[1];
  }
#ifndef E8_SHIM
  __syncthreads();
  if (threadIdx.x != 0) return;
#endif
  T x = 0, y = 0;
#ifndef E8_SHIM
  #pragma unroll
#endif
  for (int l = 0; l < GROUP; ++l) { x += v[0][l]; y += v[1][l]; }
  dst[2*g] = x; dst[2*g+1] = y;
}
// the host fold of e8_common.h (fold_groups), by one device thread in the same order
struct NoOp { E8_HD void operator()(i64) const {} };
template <class T, class F> __global__ void k_final(const T* grp, T* out, F then) {     // then: a scalar step that reads out
  if (blockIdx.x * blockDim.x + threadIdx.x) return;
  T a = T(0), b = T(0);
  for (int k = 0; k < LANES / GROUP; ++k) { a += grp[2 * k]; b += grp[2 * k + 1]; }
  out[0] = a; out[1] = b; then(0);
}

// ---------------------------------------------------------------- CUDA graph of one solver chunk
// Owners of the runtime handles. Destructors never throw; a stream or graph still in use is freed by CUDA when it is done.
struct StreamHandle {
  cudaStream_t h = nullptr;
  StreamHandle() = default; StreamHandle(const StreamHandle&) = delete; StreamHandle& operator=(const StreamHandle&) = delete;
  ~StreamHandle() { if (h) (void) cudaStreamDestroy(h); }
};
struct GraphHandle {
  cudaGraph_t h = nullptr;
  GraphHandle() = default; GraphHandle(const GraphHandle&) = delete; GraphHandle& operator=(const GraphHandle&) = delete;
  ~GraphHandle() { if (h) (void) cudaGraphDestroy(h); }
};
struct ExecHandle {
  cudaGraphExec_t h = nullptr;
  ExecHandle() = default; ExecHandle(const ExecHandle&) = delete; ExecHandle& operator=(const ExecHandle&) = delete;
  ~ExecHandle() { reset(); }
  void reset() noexcept { if (h) (void) cudaGraphExecDestroy(h); h = nullptr; }
};
struct Capture {                 // the stream leaves capture mode on every path
  cudaStream_t s; bool& on;
  Capture(cudaStream_t stream, bool& flag) : s(stream), on(flag) { E8_CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)); on = true; }
  Capture(const Capture&) = delete; Capture& operator=(const Capture&) = delete;
  void end(GraphHandle& g) { on = false; E8_CK(cudaStreamEndCapture(s, &g.h)); }
  ~Capture() { if (on) { on = false; GraphHandle g; (void) cudaStreamEndCapture(s, &g.h); } }
};
// Everything a captured launch holds by value. The contents of the buffers (matrix values, scalars, limits) are not part of it.
struct GraphKey {
  const void* p[13]; i64 n; int poll; bool fuse, fold;
  bool operator==(const GraphKey& o) const { return std::equal(p, p + 13, o.p) && n == o.n && poll == o.poll && fuse == o.fuse && fold == o.fold; }
};
// chunks: full = `poll` iterations, tail = fewer. replayed_kernels are also in Transfer::kernels, which counts kernels that ran.
struct GraphStats { i64 captures = 0, replays = 0, replayed_kernels = 0, uncaptured_full_chunks = 0, tail_chunks = 0; double capture_ms = 0; std::string fallback; };

struct Backend {
  static const char* kind() { return E8_CUDA_KIND; }
  static constexpr bool is_cuda() { return true; }
  int device = 0, rt = 0, drv = 0, cc = 0;
  std::string name;
  Transfer tr;
  GpuOpt opt;
  std::map<std::string, std::pair<i64, double>> prof;      // --profile: kernel -> launches, ms (device drained after each)
  std::map<void*, i64> mem;
  double *lane = nullptr, *grp = nullptr, *hgrp = nullptr, *fin = nullptr;
  using ChunkKey = GraphKey;
  GraphStats gs;
  StreamHandle solver;                                       // declared before exec: destroyed after it
  ExecHandle exec; GraphKey exec_key{}; i64 exec_kernels = 0; // the one cached graph
  cudaStream_t stream = nullptr;                             // where kernels go; nullptr = the default stream
  bool capturing = false; i64 recorded = 0;                  // launches are being recorded, not run

  Backend(int /*threads*/, int dev) : device(dev) {
    int n = 0;
    const cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) throw CudaUnavailable(std::string("CUDA UNAVAILABLE: ") + cudaGetErrorString(e));
    if (n <= 0) throw CudaUnavailable("CUDA UNAVAILABLE: no CUDA device is visible");
    if (dev < 0 || dev >= n) throw CudaUnavailable("CUDA UNAVAILABLE: device " + std::to_string(dev) + " requested, " + std::to_string(n) + " visible");
    E8_CK(cudaSetDevice(dev));
    cudaDeviceProp p;
    E8_CK(cudaGetDeviceProperties(&p, dev));
    name = p.name; cc = p.major * 10 + p.minor;
    E8_CK(cudaRuntimeGetVersion(&rt)); E8_CK(cudaDriverGetVersion(&drv));
    lane = alloc<double>(2 * LANES); grp = alloc<double>(2 * (LANES / GROUP)); fin = alloc<double>(2);
    E8_CK(cudaMallocHost((void**) &hgrp, sizeof(double) * 2 * (LANES / GROUP)));
    // probe: the binary must carry code this device can run
    float* q = alloc<float>(4);
    parfor(4, OpFill{q, 3.5f});
    float h[4] = {0, 0, 0, 0};
    to_host(h, q, 4);
    for (float v : h) if (v != 3.5f) throw std::runtime_error("CUDA probe kernel returned wrong data");
    release(q);
    tr = Transfer();
  }
  ~Backend() { exec.reset(); for (auto& m : mem) cudaFree(m.first); if (hgrp) cudaFreeHost(hgrp); }
  std::string info() const {
    i64 b = 0; for (auto& m : mem) b += m.second;
    return "{\"device\": \"" + name + "\", \"index\": " + std::to_string(device) + ", \"sm\": " + std::to_string(cc) + ", \"cuda_runtime\": "
           + std::to_string(rt) + ", \"cuda_driver\": " + std::to_string(drv) + ", \"device_bytes\": " + std::to_string(b) + "}";
  }
  // A captured launch holds raw pointers: any change of the device allocations ends the life of the cached graph.
  void drop_graph() { if (cudaGraphExec_t g = exec.h) { exec.h = nullptr; E8_CK(cudaGraphExecDestroy(g)); } }
  template <class T> T* alloc(i64 n) {
    drop_graph();
    void* p = nullptr; const i64 b = (i64) sizeof(T) * std::max<i64>(n, 1);
    E8_CK(cudaMalloc(&p, (size_t) b)); E8_CK(cudaMemset(p, 0, (size_t) b));
    mem[p] = b; return (T*) p;
  }
  template <class T> void release(T* p) { auto it = mem.find((void*) p); if (it != mem.end()) { drop_graph(); E8_CK(cudaFree((void*) p)); mem.erase(it); } }
  void sync() { const double t = now_ms(); E8_CK(cudaDeviceSynchronize()); tr.wait_ms += now_ms() - t; ++tr.syncs; }
  template <class F> void launched(const char* what, double t) {
    E8_CK(cudaGetLastError());
    if (capturing) { ++recorded; return; }
    ++tr.kernels;
    if (!opt.profile) return;
    E8_CK(cudaDeviceSynchronize());
    int bad = 0; char* s = abi::__cxa_demangle(typeid(F).name(), nullptr, nullptr, &bad);
    auto& p = prof[std::string(what) + " " + (bad || !s ? typeid(F).name() : s)]; std::free(s); ++p.first; p.second += now_ms() - t;
  }
  std::string profile() const {
    std::string s; for (auto& p : prof) s += (s.empty() ? "" : ",\n  ") + ("\"" + p.first) + "\": [" + std::to_string(p.second.first) + ", " + std::to_string(p.second.second) + "]";
    return s;
  }
  std::string graph_json() const {
    std::string why = gs.fallback; for (char& c : why) if (c == '"' || c == '\\' || (unsigned char) c < ' ') c = '\'';
    if (opt.graph && why.empty() && !gs.replays) why = "no full poll chunk was reached";
    auto f = [](const char* k, i64 v) { return std::string(", \"") + k + "\": " + std::to_string(v); };
    return std::string(",\n \"graph\": {\"requested\": ") + (opt.graph ? "true" : "false") + ", \"ran\": " + (gs.replays ? "true" : "false") + f("captures", gs.captures) + f("replays", gs.replays)
           + f("replayed_kernels", gs.replayed_kernels) + f("uncaptured_full_chunks", gs.uncaptured_full_chunks) + f("tail_chunks", gs.tail_chunks)
           + ", \"capture_ms\": " + std::to_string(gs.capture_ms) + ", \"fallback\": " + (why.empty() ? "null" : "\"" + why + "\"") + "}";
  }
  // One solve on the solver stream (default stream without graphs). The caller's copies before and after it drain the
  // device. If the solve throws, its kernels are waited for before the buffers they use are freed.
  struct SolverStream {
    Backend& b; const int unwinding = std::uncaught_exceptions();
    explicit SolverStream(Backend& be) : b(be) {
      if (!b.opt.graph) return;
      if (b.opt.profile) { b.gs.fallback = "--profile waits for every kernel, which a graph cannot do"; return; }
      if (!b.gs.fallback.empty()) return;
      if (!b.solver.h) { const cudaError_t e = cudaStreamCreate(&b.solver.h); if (e != cudaSuccess) { b.solver.h = nullptr; b.no_graph(std::string("cudaStreamCreate: ") + cudaGetErrorString(e)); return; } }
      b.stream = b.solver.h;
    }
    SolverStream(const SolverStream&) = delete; SolverStream& operator=(const SolverStream&) = delete;
    ~SolverStream() { if (b.stream && std::uncaught_exceptions() > unwinding) (void) cudaStreamSynchronize(b.stream); b.stream = nullptr; }
  };
  // Graphs are off for the rest of the run. Only for failures before anything of the chunk has run. Earlier work must
  // have ended without an error (the wait reports it) before the same chunk is launched the ordinary way.
  void no_graph(const std::string& why) {
    exec.reset(); gs.fallback = why; (void) cudaGetLastError();
    if (stream) {
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone; E8_CK(cudaStreamIsCapturing(stream, &cs));
      if (cs != cudaStreamCaptureStatusNone) throw CudaError("CUDA error: the solver stream did not leave capture mode after: " + why);
    }
    sync();
  }
  template <class Chunk> bool capture(const GraphKey& key, const Chunk& chunk) {
    const double t = now_ms(); exec.reset();
    try {
      GraphHandle g; recorded = 0;
      { Capture c(stream, capturing); chunk(); c.end(g); }
      size_t nodes = 0; E8_CK(cudaGraphGetNodes(g.h, nullptr, &nodes));
      if ((i64) nodes != recorded) throw CudaError("captured graph has " + std::to_string(nodes) + " nodes for " + std::to_string(recorded) + " launches");
      cudaGraphExec_t x = nullptr; E8_CK(cudaGraphInstantiateWithFlags(&x, g.h, 0)); exec.h = x;
    } catch (const CudaError& e) { gs.capture_ms += now_ms() - t; no_graph(e.what()); return false; }
    exec_key = key; exec_kernels = recorded; ++gs.captures; gs.capture_ms += now_ms() - t;
    return true;
  }
  // `poll` solver iterations: replayed if possible, else launched one kernel at a time. An error of the launch itself is
  // final: part of the chunk may have run, so it is never repeated.
  template <class Chunk> void full_chunk(const GraphKey& key, const Chunk& chunk) {
    if (!stream || !gs.fallback.empty() || (!(exec.h && exec_key == key) && !capture(key, chunk))) { chunk(); ++gs.uncaptured_full_chunks; return; }
    E8_CK(cudaGraphLaunch(exec.h, stream));
    ++gs.replays; gs.replayed_kernels += exec_kernels; tr.kernels += exec_kernels;
  }
  template <class T> void to_dev(T* d, const T* s, i64 n) {
    if (n <= 0) return;
    sync(); const double t = now_ms();
    E8_CK(cudaMemcpy((void*) d, (const void*) s, sizeof(T) * (size_t) n, cudaMemcpyHostToDevice));
    E8_CK(cudaDeviceSynchronize());
    tr.h2d_ms += now_ms() - t; tr.h2d_bytes += (i64) sizeof(T) * n; ++tr.h2d_calls;
  }
  template <class T> void to_host(T* d, const T* s, i64 n) {
    if (n <= 0) return;
    sync(); const double t = now_ms();
    E8_CK(cudaMemcpy((void*) d, (const void*) s, sizeof(T) * (size_t) n, cudaMemcpyDeviceToHost));
    tr.d2h_ms += now_ms() - t; tr.d2h_bytes += (i64) sizeof(T) * n; ++tr.d2h_calls;
  }
  void net_pass(OpNetBoxSum op, int count, const int* ids) {
    parfor(op.sum.N.n_net, ShortNets{op});
    LongNets f{op,ids};
#ifdef E8_SHIM
    parfor(count,f);
#else
    double t=now_ms();
    E8_LAUNCH(k_long,(LongNets),count,32,stream,f);
    launched<LongNets>("warp",t);
#endif
  }
  template <class F> void parfor(i64 n, const F& f) {
    if (n <= 0) return;
    const double t = now_ms();
    E8_LAUNCH(k_for, (F), (unsigned) ((n + BLOCK - 1) / BLOCK), BLOCK, stream, n, f);
    launched<F>("for", t);
  }
  template <class T, class F> void reduce(i64 n, const F& f, T out[2]) {
    if (opt.fin) { reduce_dev<T>(n, f, (T*) fin); to_host(out, (const T*) fin, 2); return; }
    groups<T>(n, f);
    to_host((T*) hgrp, (const T*) grp, 2 * (LANES / GROUP));
    fold_groups((const T*) hgrp, out);
  }
  template <class T, class F> void groups(i64 n, const F& f) {
    static_assert(sizeof(T) <= sizeof(double), "lane buffer");
    if (opt.fold) {
      static_assert(LANES % GROUP == 0, "full groups");
      double t = now_ms();
#ifdef E8_SHIM
      E8_LAUNCH(k_fold, (T, F), 1, LANES / GROUP, stream, n, f, (T*) grp);
#else
      E8_LAUNCH(k_fold, (T, F), LANES / GROUP, GROUP, stream, n, f, (T*) grp);
#endif
      launched<F>("fold", t);
      return;
    }
    double t = now_ms(); E8_LAUNCH(k_lanes, (T, F), LANES / BLOCK, BLOCK, stream, n, f, (T*) lane); launched<F>("lanes", t);
    t = now_ms(); E8_LAUNCH(k_groups, (T), 1, LANES / GROUP, stream, (const T*) lane, (T*) grp); launched<T>("groups", t);
  }
  template <class T, class F> void reduce_dev(i64 n, const F& f, T* out) { reduce_then<T>(n, f, out, NoOp{}); }       // out: two values on the device, no sync
  template <class T, class F, class G> void reduce_then(i64 n, const F& f, T* out, const G& then) {
    groups<T>(n, f);
    const double t = now_ms(); E8_LAUNCH(k_final, (T, G), 1, 1, stream, (const T*) grp, out, then); launched<G>("final", t);
  }
  // fused transform: src gives the input of the first stage, dst takes the output of the last one
  template <class Src, class Dst> void fft_pass(int m, int lg, int lp, i64 rows, int sgn, const c2* tw, const Src& s, const Dst& d) {
    const i64 n = rows / 2 << (lg - m);
    if (m == 3) parfor(n, OpFftM<3, Src, Dst>{lg, lp, sgn, tw, s, d}); else if (m == 2) parfor(n, OpFftM<2, Src, Dst>{lg, lp, sgn, tw, s, d}); else parfor(n, OpFftM<1, Src, Dst>{lg, lp, sgn, tw, s, d});
  }
  template <class Src, class Dst> void transform_fused(int lg, i64 rows, const Src& src, const Dst& dst, int sgn, const c2* tw, c2* z0, c2* z1) {
    int lp = 0, left = (lg + 2) / 3; c2 *a = z0, *b = z1;                          // a holds the input of the next pass
    for (; left > 0; --left) {
      const int m = (lg - lp + left - 1) / left; const bool first = lp == 0, last = left == 1;
      if (first && last) fft_pass(m, lg, lp, rows, sgn, tw, src, dst);
      else if (first) { fft_pass(m, lg, lp, rows, sgn, tw, src, DstMem{a}); }
      else if (last) fft_pass(m, lg, lp, rows, sgn, tw, SrcMem{a}, dst);
      else { fft_pass(m, lg, lp, rows, sgn, tw, SrcMem{a}, DstMem{b}); std::swap(a, b); }
      lp += m;
    }
  }
  static c2* fused_out(int lg, c2* z0, c2* z1) { const int p = (lg + 2) / 3; return p == 1 || (p & 1) ? z0 : z1; }      // a buffer the last pass does not read
  template <class Pre, class Post> void transform(int lg, i64 rows, const Pre& pre, const Post& post, int sgn, const c2* tw, c2* z0, c2* z1) {
    const i64 n = rows / 2 << lg;
    parfor(n, pre);
    c2 *a = z0, *b = z1;
    for (int lp = 0; lp < lg; ++lp) { parfor(n / 2, OpFft{lg, lp, sgn, a, tw, b}); std::swap(a, b); }
    parfor(n, post);
  }
  void transpose(int rows, int cols, const float* in, float* out) { parfor((i64) rows * cols, OpTranspose{rows, cols, in, out}); }
};
}  // namespace e8
