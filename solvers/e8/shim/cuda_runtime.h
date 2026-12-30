// shim/cuda_runtime.h -- HOST EMULATION of the small CUDA subset used by src/e8_backend_cuda.h.
// TEST ONLY. It lets g++ compile and run the CUDA source on a machine without CUDA, to check indexing, memory
// handling, reduction order and error paths. It is not CUDA: no nvcc, no GPU, and its times mean nothing. Binaries
// built with it report backend "cuda-shim", which every comparison and cost script refuses as a CUDA result.
//   E8_SHIM_NDEV=n       visible devices (default 1; 0 = none)
//   E8_SHIM_ORDER=forward|reverse|shuffle   order in which the threads of a launch run (order dependence shows up)
//   E8_SHIM_STRICT=1     device memory is inaccessible outside launches and copies (host dereference -> SIGSEGV)
//   E8_SHIM_FAIL_AT=n    the n-th checked API call fails
//   E8_SHIM_GUARD=1      every allocation ends at an inaccessible page: a kernel that runs past its buffer -> SIGSEGV;
//                        freed memory is inaccessible too: a launch that still uses it -> SIGSEGV
//   E8_SHIM_ASYNC=1      launches wait in their stream until a synchronize; other streams then run before the default
//                        one. Weaker than CUDA (no implicit ordering with the default stream): missing syncs show up
//   E8_SHIM_FAIL_API=name[:k]   the k-th call (default 1) of this stream or graph function fails. A failing
//                        cudaGraphLaunch has run the first half of its kernels
// Streams and graphs: kernel launches on a capturing stream are recorded with their arguments by value and not run;
// copies, memsets, synchronizing and default-stream launches during a capture are errors, as in CUDA.
#pragma once
#define E8_SHIM 1
#define __CUDACC__ 1
#define __CUDA_ARCH__ 0
#define __global__ static
#define __host__
#define __device__
#define __forceinline__ inline
#include <sys/mman.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>
enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2, cudaErrorInvalidMemcpyDirection = 21, cudaErrorNoDevice = 100, cudaErrorInvalidResourceHandle = 400, cudaErrorIllegalState = 401,
                   cudaErrorStreamCaptureUnsupported = 900, cudaErrorStreamCaptureInvalidated = 901, cudaErrorStreamCaptureImplicit = 906, cudaErrorUnknown = 999 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0, cudaStreamCaptureModeThreadLocal = 1 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1, cudaStreamCaptureStatusInvalidated = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
struct cudaDeviceProp { char name[256]; int major, minor; };
struct shim_dim { unsigned x = 0, y = 0, z = 0; };
static shim_dim blockIdx, blockDim, threadIdx;
namespace e8shim {
struct Node { unsigned blocks, threads; std::function<void()> one; };
struct Stream { bool capturing = false, bad = false; std::vector<Node> rec; };
struct Graph { std::vector<Node> nodes; };
struct Exec { std::vector<Node> nodes; };
}  // namespace e8shim
typedef e8shim::Stream* cudaStream_t;
typedef e8shim::Graph* cudaGraph_t;
typedef e8shim::Exec* cudaGraphExec_t;
typedef const void* cudaGraphNode_t;
namespace e8shim {
constexpr size_t ARENA = size_t(4) << 30, ALIGN = 4096;
struct St { char* base = nullptr; size_t top = 0; bool strict = false, open = true, guard = false; int order = 0; long calls = 0, fail_at = -1; cudaError_t last = cudaSuccess; std::map<void*, size_t> live; std::mt19937 rng{1};
  bool async = false; Stream* cap = nullptr; std::vector<std::pair<Stream*, Node>> pending; long handles = 0, ran = 0; std::string fail_api; long fail_nth = 0; };      // handles: live streams, graphs and execs; ran: kernels run
inline St& st() {
  static St s; static bool init = false;
  if (!init) { init = true; const char* e;
    s.base = (char*) mmap(nullptr, ARENA, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); if (s.base == MAP_FAILED) std::abort();
    if ((e = std::getenv("E8_SHIM_STRICT")) && *e == '1') s.strict = true;
    if ((e = std::getenv("E8_SHIM_GUARD")) && *e == '1') { s.guard = true; s.strict = false; }
    if ((e = std::getenv("E8_SHIM_FAIL_AT"))) s.fail_at = std::atol(e);
    if ((e = std::getenv("E8_SHIM_ASYNC")) && *e == '1') s.async = true;
    if ((e = std::getenv("E8_SHIM_FAIL_API"))) { const char* c = std::strchr(e, ':'); s.fail_api = c ? std::string(e, c) : std::string(e); s.fail_nth = c ? std::atol(c + 1) : 1; }
    if ((e = std::getenv("E8_SHIM_ORDER"))) s.order = !std::strcmp(e, "reverse") ? 1 : !std::strcmp(e, "shuffle") ? 2 : 0; }
  return s;
}
inline void access(bool on) { St& s = st(); if (!s.strict || s.open == on || !s.top) { if (!s.strict) return; if (s.open == on) return; } s.open = on; if (s.top) mprotect(s.base, s.top, on ? PROT_READ | PROT_WRITE : PROT_NONE); }
struct Open { Open() { access(true); } ~Open() { access(false); } };
inline bool dev(const void* p) { St& s = st(); return (const char*) p >= s.base && (const char*) p < s.base + ARENA; }
inline cudaError_t ret(cudaError_t e = cudaSuccess) { St& s = st(); if (++s.calls == s.fail_at) e = cudaErrorUnknown; if (e != cudaSuccess) s.last = e; return e; }
inline cudaError_t api(const char* name, cudaError_t e = cudaSuccess) { St& s = st(); if (s.fail_api == name && --s.fail_nth == 0) e = cudaErrorUnknown; return ret(e); }
template <class Fn> void run(unsigned blocks, unsigned threads, const Fn& body) {
  St& s = st(); Open o; ++s.ran; blockDim.x = threads; const size_t n = (size_t) blocks * threads;
  auto one = [&](size_t i) { blockIdx.x = (unsigned) (i / threads); threadIdx.x = (unsigned) (i % threads); body(); };
  if (s.order == 0) for (size_t i = 0; i < n; ++i) one(i);
  else if (s.order == 1) for (size_t i = n; i-- > 0;) one(i);
  else { std::vector<uint32_t> p(n); std::iota(p.begin(), p.end(), 0u); std::shuffle(p.begin(), p.end(), s.rng); for (uint32_t i : p) one(i); }
}
inline void flush(Stream* only = nullptr) {                             // only: one stream; else all, the default one last
  St& s = st(); std::vector<std::pair<Stream*, Node>> q; q.swap(s.pending);
  for (auto& p : q) if (p.first && (!only || p.first == only)) run(p.second.blocks, p.second.threads, p.second.one);
  for (auto& p : q) if (only ? p.first != only : !p.first) { if (only) s.pending.push_back(p); else run(p.second.blocks, p.second.threads, p.second.one); }
}
inline void submit(Stream* q, const Node& n) { if (st().async) st().pending.push_back({q, n}); else run(n.blocks, n.threads, n.one); }
inline bool busy(cudaError_t& e, cudaError_t why) { St& s = st(); if (!s.cap) return false; s.cap->bad = true; e = why; return true; }      // not allowed during a capture
template <class Fn, class... A> void launch(Stream* q, unsigned blocks, unsigned threads, Fn k, const A&... a) {
  St& s = st(); if (++s.calls == s.fail_at) { s.last = cudaErrorUnknown; return; }
  if (s.cap && q != s.cap) { if (!q) { s.cap->bad = true; s.last = cudaErrorStreamCaptureImplicit; return; } }
  if (!s.async && !(q && q->capturing)) { run(blocks, threads, [&]() { k(a...); }); return; }
  const Node n{blocks, threads, [k, args = std::make_tuple(a...)]() { std::apply(k, args); }};       // arguments by value
  if (!(q && q->capturing)) { submit(q, n); return; }
  if (q->bad) { s.last = cudaErrorStreamCaptureInvalidated; return; }
  q->rec.push_back(n);
}
}  // namespace e8shim
inline const char* cudaGetErrorString(cudaError_t e) { return e == cudaErrorNoDevice ? "no CUDA-capable device is detected (shim)" : e == cudaSuccess ? "no error" : "injected or shim error"; }
inline cudaError_t cudaGetDeviceCount(int* n) { const char* e = std::getenv("E8_SHIM_NDEV"); *n = e ? std::atoi(e) : 1; return *n ? cudaSuccess : cudaErrorNoDevice; }
inline cudaError_t cudaSetDevice(int) { return e8shim::ret(); }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) { std::strcpy(p->name, "HOST EMULATION (no GPU)"); p->major = p->minor = 0; return e8shim::ret(); }
inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = 0; return e8shim::ret(); }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = 0; return e8shim::ret(); }
inline cudaError_t cudaMalloc(void** p, size_t n) {
  auto& s = e8shim::st(); const size_t want = (std::max<size_t>(n, 1) + 15) / 16 * 16; n = (std::max<size_t>(n, 1) + e8shim::ALIGN - 1) / e8shim::ALIGN * e8shim::ALIGN;
  if (s.top + n + e8shim::ALIGN > e8shim::ARENA) return cudaErrorMemoryAllocation;
  if (s.guard) {
    *p = s.base + s.top + n - want; std::memset(s.base + s.top, 0xa5, n); s.live[*p] = want; s.top += n;
    if (mprotect(s.base + s.top, e8shim::ALIGN, PROT_NONE)) return cudaErrorUnknown;
    s.top += e8shim::ALIGN; return e8shim::ret();
  }
  e8shim::access(true); *p = s.base + s.top; std::memset(*p, 0xa5, n); s.live[*p] = n; s.top += n;       // garbage, as real device memory
  s.open = true; e8shim::access(false); return e8shim::ret();
}
inline cudaError_t cudaFree(void* p) {
  auto& s = e8shim::st(); if (!p) return e8shim::ret();
  auto it = s.live.find(p); if (it == s.live.end()) return cudaErrorUnknown;
  e8shim::flush();                                                      // cudaFree waits for running work
  if (s.guard) { char* b = s.base + ((char*) p - s.base) / e8shim::ALIGN * e8shim::ALIGN; if (mprotect(b, (size_t) ((char*) p + it->second - b), PROT_NONE)) return cudaErrorUnknown; }
  s.live.erase(it); return e8shim::ret();
}
inline cudaError_t cudaMallocHost(void** p, size_t n) { *p = std::malloc(n); return e8shim::ret(*p ? cudaSuccess : cudaErrorMemoryAllocation); }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { if (!e8shim::dev(p)) return cudaErrorUnknown; cudaError_t e; if (e8shim::busy(e, cudaErrorStreamCaptureImplicit)) return e8shim::ret(e); e8shim::Open o; std::memset(p, v, n); return e8shim::ret(); }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind k) {
  if (e8shim::dev(d) != (k != cudaMemcpyDeviceToHost) || e8shim::dev(s) != (k != cudaMemcpyHostToDevice)) return cudaErrorInvalidMemcpyDirection;
  cudaError_t e; if (e8shim::busy(e, cudaErrorStreamCaptureImplicit)) return e8shim::ret(e);
  e8shim::Open o; std::memcpy(d, s, n); return e8shim::ret();
}
inline cudaError_t cudaDeviceSynchronize() { cudaError_t e; if (e8shim::busy(e, cudaErrorStreamCaptureUnsupported)) return e8shim::ret(e); e8shim::flush(); return e8shim::ret(); }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { const cudaError_t e = e8shim::api("cudaStreamCreate"); if (e == cudaSuccess) { *s = new e8shim::Stream; ++e8shim::st().handles; } return e; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) { cudaError_t e; if (e8shim::busy(e, cudaErrorStreamCaptureUnsupported)) return e8shim::ret(e); e8shim::flush(s); return e8shim::api("cudaStreamSynchronize"); }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { if (!s) return e8shim::ret(cudaErrorInvalidResourceHandle); e8shim::flush(s); if (e8shim::st().cap == s) e8shim::st().cap = nullptr; delete s; --e8shim::st().handles; return e8shim::ret(); }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode) {
  if (!s || s->capturing) return e8shim::ret(cudaErrorIllegalState);
  const cudaError_t e = e8shim::api("cudaStreamBeginCapture"); if (e == cudaSuccess) { s->capturing = true; s->bad = false; s->rec.clear(); e8shim::st().cap = s; } return e;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) {
  *g = nullptr; if (!s || !s->capturing) return e8shim::ret(cudaErrorIllegalState);
  s->capturing = false; e8shim::st().cap = nullptr; const cudaError_t e = e8shim::api("cudaStreamEndCapture", s->bad ? cudaErrorStreamCaptureInvalidated : cudaSuccess);
  if (e == cudaSuccess) { *g = new e8shim::Graph{std::move(s->rec)}; ++e8shim::st().handles; }
  s->rec.clear(); return e;
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t s, cudaStreamCaptureStatus* c) { *c = !s->capturing ? cudaStreamCaptureStatusNone : s->bad ? cudaStreamCaptureStatusInvalidated : cudaStreamCaptureStatusActive; return e8shim::api("cudaStreamIsCapturing"); }
inline cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t* out, size_t* n) { if (!g || out) return e8shim::ret(cudaErrorInvalidResourceHandle); *n = g->nodes.size(); return e8shim::api("cudaGraphGetNodes"); }      // the count only
inline cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* x, cudaGraph_t g, unsigned) { const cudaError_t e = e8shim::api("cudaGraphInstantiateWithFlags", g ? cudaSuccess : cudaErrorInvalidResourceHandle); if (e == cudaSuccess) { *x = new e8shim::Exec{g->nodes}; ++e8shim::st().handles; } return e; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t g) { if (!g) return e8shim::ret(cudaErrorInvalidResourceHandle); delete g; --e8shim::st().handles; return e8shim::ret(); }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t x) { if (!x) return e8shim::ret(cudaErrorInvalidResourceHandle); delete x; --e8shim::st().handles; return e8shim::ret(); }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t x, cudaStream_t s) {
  cudaError_t e; if (!x) return e8shim::ret(cudaErrorInvalidResourceHandle); if (e8shim::busy(e, cudaErrorStreamCaptureUnsupported)) return e8shim::ret(e);
  e = e8shim::api("cudaGraphLaunch"); const size_t m = e == cudaSuccess ? x->nodes.size() : x->nodes.size() / 2;
  for (size_t i = 0; i < m; ++i) e8shim::submit(s, x->nodes[i]);
  return e;
}
inline cudaError_t cudaGetLastError() { auto& s = e8shim::st(); const cudaError_t e = s.last; s.last = cudaSuccess; return e; }
inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { const unsigned long long o = *p; *p = o + v; return o; }
#define E8_UNPAREN(...) __VA_ARGS__
#define E8_LAUNCH(K, TARGS, BLOCKS, THREADS, STREAM, ...) e8shim::launch((STREAM), (unsigned) (BLOCKS), (unsigned) (THREADS), [](const auto&... e8_a) { K<E8_UNPAREN TARGS>(e8_a...); }, __VA_ARGS__)
#define E8_CUDA_KIND "cuda-shim"
