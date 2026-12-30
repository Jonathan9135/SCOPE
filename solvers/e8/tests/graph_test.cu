// graph_test.cu -- CUDA Graph replay of the solver chunks (all+long+fold+graph) against the same solver without graphs, bit by bit,
// with the kernel, sync and copy counts. On the host emulation it is a logic test, NOT CUDA; with nvcc the same file tests a device:
//   nvcc -std=c++17 -O3 --fmad=false -Xcompiler -ffp-contract=off -Isrc tests/graph_test.cu -o graph_test
// Injected API failures exist only on the emulation. usage: graph_test [STRIDE]   STRIDE: only every n-th system (slow emulation modes)
#include "e8_backend_cuda.h"
#ifndef __CUDA_ARCH__
namespace e8 { bool g_parallel = false; }
#endif
#include "e8_initial.h"
#include "e8_nesterov.h"
#include <cstdio>
#include <cstring>
#include <memory>
using namespace e8;
typedef std::vector<float> Vec;
static int n_ok = 0, n_bad = 0;
static bool ck(const std::string& nm, bool ok, const std::string& detail = "") { ok ? ++n_ok : ++n_bad; if (!ok) std::printf("FAIL %s %s\n", nm.c_str(), detail.c_str()); return ok; }
static const char *OFF = "all+long+fold", *ON = "all+long+fold+graph";
struct Out { gpl::BicgstabResult r; Vec x; };
struct Case { std::string name; HostCsr A; Vec x0; int max_it; };
struct Dev { Backend be; explicit Dev(const char* o, int poll) : be(1, 0) { be.opt = parse_gpu_opt(o); be.opt.poll = poll; } };
static bool eq(const Out& a, const Out& b) {
  const bool e = !std::memcmp(&a.r.error, &b.r.error, 4) || (std::isnan(a.r.error) && std::isnan(b.r.error));
  if (a.r.iterations != b.r.iterations || a.r.restarts != b.r.restarts || a.r.rhsZero != b.r.rhsZero || a.r.finite != b.r.finite || !e) return false;
  for (size_t i = 0; i < a.x.size(); ++i) if (std::memcmp(&a.x[i], &b.x[i], 4) && !(std::isnan(a.x[i]) && std::isnan(b.x[i]))) return false;
  return true;
}
static Out one(IpSolve<Backend>& S, const Case& c) { Out o; o.x = c.x0; o.r = S.solve(c.A, o.x, c.max_it); return o; }
template <class F> static HostCsr dense(int n, F&& a) { HostCsr A; A.ptr = {0}; for (int i = 0; i < n; ++i) { for (int j = 0; j < n; ++j) { const float v = a(i, j); if (v != 0) { A.idx.push_back(j); A.val.push_back(v); } } A.ptr.push_back((int) A.idx.size()); } return A; }
static Case dominant(Rng& g, int n, double fill, int max_it) {
  Case c{"dominant " + std::to_string(n), dense(n, [&](int i, int j) { return i == j ? 8.0f : g.unit() < fill ? (float) -g.unit() : 0.0f; }), Vec(n), max_it};
  for (auto& v : c.x0) v = (float) (g.unit() * 100);
  for (int i = 0; i < n; ++i) c.A.rhs.push_back((float) (g.unit() * 50));
  return c;
}

int main(int argc, char** argv) {
  const size_t stride = argc > 1 ? (size_t) std::max(1, std::atoi(argv[1])) : 1;
  Rng g{11}; std::vector<Case> cs; int restarts = 0, start = 0, limit = 0, mid = 0, zero = 0, nan = 0, tails = 0, full_end = 0; i64 replays = 0;
  for (int k = 0; k < 4; ++k) for (int m : {0, 1, 7, 8, 9, 16, 17, 100}) cs.push_back(dominant(g, 5 + 31 * k, 0.1, m));
  for (int n : {2, 4, 6, 10}) for (int m : {1, 2, 5, 40, 100}) for (int v = 0; v < 4; ++v) {                  // r0 . r vanishes: restarts, also repeated ones
    Case a{"skew", dense(n, [](int i, int j) { return (i ^ 1) == j ? (i < j ? 1.0f : -1.0f) : 0.0f; }), Vec(n, 0.0f), m}, p{"permutation", dense(n, [&](int i, int j) { return (i + 1) % n == j ? 1.0f : 0.0f; }), Vec(n, 0.0f), m};
    for (int i = 0; i < n; ++i) { a.A.rhs.push_back(v ? (float) ((int) (g.unit() * 3) - 1) : (float) (i + 1)); p.A.rhs.push_back(v ? (float) ((int) (g.unit() * 3) - 1) : i == 0 ? 1.0f : 0.0f); }
    cs.push_back(a); cs.push_back(p);
  }
  { Case c{"exact solution as the guess", dense(6, [](int i, int j) { return i == j ? 1.0f : 0.0f; }), Vec(6, 3.0f), 100}; c.A.rhs.assign(6, 3.0f); cs.push_back(c);
    c.name = "exact after one step"; c.x0.assign(6, 0.0f); cs.push_back(c); c.name = "zero right-hand side"; c.A.rhs.assign(6, 0.0f); c.x0.assign(6, 5.0f); cs.push_back(c);
    c.name = "infinite entry"; c.A.rhs.assign(6, 3.0f); c.A.val[2] = INFINITY; c.x0.assign(6, 1.0f); cs.push_back(c); }

  // same bits, same work, and exactly the full chunks of the uncaptured run are replayed
  for (size_t ci = 0; ci < cs.size(); ci += stride) for (int poll : {1, 2, 3, 8, 100, 500}) {
    const Case& c = cs[ci];
    const std::string nm = c.name + " max_it " + std::to_string(c.max_it) + " poll " + std::to_string(poll);
    Dev h("none", poll), a(OFF, poll), b(ON, poll); Out o[3][2];
    { IpSolve<Backend> S(h.be, (i64) c.x0.size()), T(a.be, (i64) c.x0.size()), U(b.be, (i64) c.x0.size());
      if (c.max_it > 0) for (auto& v : o[0]) v = one(S, c);
      for (int k = 0; k < 2; ++k) {                                                        // twice: no state may survive
        bool ta = false, tb = false;                                                       // a limit of 0 iterations throws unless b = 0
        try { o[1][k] = one(T, c); } catch (const std::runtime_error&) { ta = true; }
        try { o[2][k] = one(U, c); } catch (const std::runtime_error&) { tb = true; }
        if (ta || tb) { ck(nm + ": both fail", ta && tb); continue; }
        ck(nm + ": graphs change no bit", eq(o[2][k], o[1][k])); if (c.max_it > 0) ck(nm + ": as the host-scalar solver", eq(o[2][k], o[0][k]));
      } }
    const Transfer &x = a.be.tr, &y = b.be.tr; const GraphStats &p = a.be.gs, &q = b.be.gs;
    ck(nm + ": same kernels, syncs, copies", x.kernels == y.kernels && x.syncs == y.syncs && x.d2h_calls == y.d2h_calls && x.h2d_calls == y.h2d_calls, std::to_string(x.kernels) + " " + std::to_string(y.kernels));
    ck(nm + ": the full chunks are the replays", p.replays == 0 && p.captures == 0 && q.replays == p.uncaptured_full_chunks && q.uncaptured_full_chunks == 0 && q.tail_chunks == p.tail_chunks && q.captures == (q.replays > 0) && q.fallback.empty());
    ck(nm + ": a replay runs whole iterations", q.replayed_kernels == q.replays * b.be.exec_kernels && (!b.be.exec_kernels || b.be.exec_kernels % poll == 0));
    const Out& z = o[2][0]; restarts += z.r.restarts > 0 && q.replays; start += z.r.iterations == 0 && q.replays; limit += z.r.iterations == c.max_it && !z.r.rhsZero && q.replays; mid += poll > 1 && q.replays && z.r.iterations % poll && z.r.iterations < c.max_it;
    zero += z.r.rhsZero; nan += !z.r.finite; tails += q.tail_chunks > 0 && q.replays > 0; full_end += q.replays > 0 && q.tail_chunks == 0 && z.r.iterations == c.max_it; replays += q.replays;
  }
  if (stride == 1) ck("the systems reach restarts, start, limit, mid-chunk stop, zero, non-finite, tail and a limit on a chunk boundary", restarts && start && limit && mid && zero && nan && tails && full_end);

  // changed allocations: one solver, matrices that grow, shrink and grow again; other users of the backend in between
  { const int n = 60; std::vector<Case> m; for (double f : {0.02, 0.02, 0.3, 0.1, 0.7, 0.02}) m.push_back(dominant(g, n, f, 30));
    Dev a(OFF, 4), b(ON, 4); IpSolve<Backend> S(a.be, n), T(b.be, n); std::vector<i64> caps;
    for (const Case& c : m) { ck("growing matrix: same bits", eq(one(T, c), one(S, c))); caps.push_back(b.be.gs.captures); }
    ck("growing matrix: captured again after each new allocation and only then", caps == std::vector<i64>({1, 1, 2, 2, 3, 3}));
    float* other = b.be.alloc<float>(10); ck("another allocation drops the graph", !b.be.exec.h); one(T, m[0]); ck("captured again", b.be.gs.captures == 4 && b.be.exec.h);
    b.be.release(other); ck("a release drops the graph", !b.be.exec.h); ck("same bits after it", eq(one(T, m[1]), one(S, m[1])) && b.be.gs.captures == 5);
    b.be.opt.poll = a.be.opt.poll = 5; ck("another poll length: captured again, same bits", eq(one(T, m[1]), one(S, m[1])) && b.be.gs.captures == 6);
    Case c = m[1]; c.max_it = 11; ck("another iteration limit: same graph, same bits", eq(one(T, c), one(S, c)) && b.be.gs.captures == 6);
    c.A.rhs.assign(n, 1.0f); ck("another right-hand side: same graph, same bits", eq(one(T, c), one(S, c)) && b.be.gs.captures == 6); }
  { Dev a(OFF, 4), b(ON, 4); for (int n : {40, 300, 7}) { const Case c = dominant(g, n, 0.05, 30); IpSolve<Backend> S(a.be, n), T(b.be, n); ck("solvers of other sizes one after the other", eq(one(T, c), one(S, c))); } ck("one capture each", b.be.gs.captures == 3); }
  { const int n = 50; Dev a(OFF, 4), b(ON, 4); IpSolve<Backend> S(a.be, n), T(b.be, n), U(b.be, n); const Case c = dominant(g, n, 0.1, 30);             // two live solvers share one slot
    for (int k = 0; k < 2; ++k) { ck("two live solvers, first", eq(one(T, c), one(S, c))); ck("two live solvers, second", eq(one(U, c), one(S, c))); } }

  // profiling needs every kernel on its own
  { const Case c = dominant(g, 50, 0.1, 30); Dev a(OFF, 4), b(ON, 4); b.be.opt.profile = true; { IpSolve<Backend> S(a.be, 50), T(b.be, 50); ck("profile: same bits", eq(one(T, c), one(S, c))); }
    i64 k = 0; for (auto& p : b.be.prof) k += p.second.first;
    ck("profile: no graph, reason kept, every kernel timed", !b.be.gs.captures && !b.be.gs.replays && !b.be.gs.fallback.empty() && k == b.be.tr.kernels && k == a.be.tr.kernels); }

#ifdef E8_SHIM
  // failures before anything ran: the chunk is launched the ordinary way. After a failed launch: never again.
  auto& s = e8shim::st(); const Case c = dominant(g, 50, 0.1, 30); Out ref; i64 kernels; { Dev a(OFF, 4); { IpSolve<Backend> S(a.be, 50); ref = one(S, c); } kernels = a.be.tr.kernels; }
  for (const char* f : {"cudaStreamCreate", "cudaStreamBeginCapture", "cudaStreamEndCapture", "cudaGraphGetNodes", "cudaGraphInstantiateWithFlags"}) {
    const long handles = s.handles;
    { Dev b(ON, 4); s.fail_api = f; s.fail_nth = 1; IpSolve<Backend> T(b.be, 50); const Out o = one(T, c), o2 = one(T, c); const GraphStats& q = b.be.gs;
      ck(std::string(f) + " fails: same bits without graphs", eq(o, ref) && eq(o2, ref)); ck(std::string(f) + " fails: recorded, not tried again", !q.replays && !q.captures && q.uncaptured_full_chunks > 0 && q.fallback.find(f) != std::string::npos && b.be.tr.kernels == 2 * kernels, q.fallback); }
    ck(std::string(f) + " fails: no handle is lost", s.handles == handles); s.fail_api.clear();
  }
  { Dev b(ON, 4); IpSolve<Backend> T(b.be, 50); one(T, c); const i64 had = b.be.gs.replays, k0 = b.be.tr.kernels; T.~IpSolve<Backend>(); new (&T) IpSolve<Backend>(b.be, 50);      // a later capture fails
    s.fail_api = "cudaGraphInstantiateWithFlags"; s.fail_nth = 1; ck("a later capture fails: same bits", eq(one(T, c), ref)); s.fail_api.clear(); ck("a later capture fails: replays and fallback are both kept", had > 0 && b.be.gs.replays == had && !b.be.gs.fallback.empty() && b.be.tr.kernels == 2 * k0); }
  for (int nth : {1, 2}) for (const char* f : {"cudaGraphLaunch"}) {
    Dev b(ON, 4); IpSolve<Backend> T(b.be, 50); s.fail_api = f; s.fail_nth = nth; bool threw = false; const long r0 = s.ran;
    try { one(T, c); } catch (const std::runtime_error& e) { threw = std::strstr(e.what(), f); }
    cudaDeviceSynchronize(); (void) cudaGetLastError(); s.fail_api.clear();
    // setup: residual, copy, fold + final, zero x 2, init, fold + final; then nth - 1 whole chunks and the half chunk
    ck("cudaGraphLaunch fails: error, nothing of the chunk is launched again", threw && s.ran - r0 == 9 + (nth - 1) * b.be.exec_kernels + b.be.exec_kernels / 2 && b.be.gs.replays == nth - 1 && !b.be.gs.uncaptured_full_chunks && !b.be.stream, std::to_string(s.ran - r0));
  }
  ck("every stream and graph was destroyed", s.handles == 0, std::to_string(s.handles));
#endif
  std::printf("%d ok, %d failed (%s). %lld replays; systems with replays: restarts %d, finished at the start %d, limit %d, stop inside a chunk %d, tail %d, limit on a chunk boundary %d\n", n_ok, n_bad, Backend::kind(), (long long) replays, restarts, start, limit, mid, tails, full_end);
  return n_bad ? 1 : 0;
}
