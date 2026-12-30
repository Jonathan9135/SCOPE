// e8_initial.h -- quadratic initial placement, transcribed from gpl InitialPlace at OpenROAD b16bda7:
// all movable cells start at the core centre; up to 20 rounds of { bound-to-bound pin pairs -> float CSR systems
// for x and y -> BiCGSTAB without preconditioner, guess = current position, 100 iterations, tolerance FLT_EPSILON },
// stop when max residual <= 1e-5 after round 5; positions are truncated to integers (dbSetCenterLocation).
// The matrices are assembled on the host in BOTH arms (as the in-process integration does); only the solve differs.
#pragma once
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <vector>
#include "bicgstabDriver.h"
#include "e8_common.h"
#include "e8_fused.h"
#include "e8_netlist.h"

namespace e8 {

struct HostCsr { std::vector<int> ptr, idx; std::vector<float> val, rhs; };

// Eigen setFromTriplets: rows ordered by column, duplicates summed in insertion order
struct Triplets {
  std::vector<int> r, c; std::vector<float> v;
  void add(int a, int b, float w) { r.push_back(a); c.push_back(b); v.push_back(w); }
  void build(int n, HostCsr& A) const {
    const size_t m = r.size();
    std::vector<int> cp(n + 1, 0), ord(m), rp(n + 1, 0), ord2(m);
    for (int x : c) ++cp[x + 1];
    for (int i = 0; i < n; ++i) cp[i + 1] += cp[i];
    for (size_t k = 0; k < m; ++k) ord[cp[c[k]]++] = (int) k;             // stable by column
    for (int x : r) ++rp[x + 1];
    for (int i = 0; i < n; ++i) rp[i + 1] += rp[i];
    for (size_t k = 0; k < m; ++k) ord2[rp[r[ord[k]]]++] = ord[k];        // then stable by row
    A.ptr.assign(n + 1, 0); A.idx.clear(); A.val.clear();
    size_t k = 0;
    for (int i = 0; i < n; ++i) {
      const size_t row0 = A.idx.size();
      for (; k < m && r[ord2[k]] == i; ++k) {
        const int t = ord2[k];
        if (A.idx.size() > row0 && A.idx.back() == c[t]) A.val.back() += v[t];
        else { A.idx.push_back(c[t]); A.val.push_back(v[t]); }
      }
      A.ptr[i + 1] = (int) A.idx.size();
    }
  }
};

struct InitialOptions { int max_iter = 20, min_diff = 1500, max_solver = 100, max_fanout = 200; float net_weight = 800.0f; };
struct SolveRecord { int iter; char axis; int nnz; long iters; float error; double true_residual; int restarts; };
struct InitialResult { int iters = 0; bool converged = false; std::vector<SolveRecord> solves; std::vector<i64> hpwl; double assemble_ms = 0, solve_ms = 0; i64 final_hpwl = 0; int max_row = 0; };

struct PinView {                // integer pin coordinates from the integer instance centres
  const Netlist& d; const std::vector<int>&slot, &cx, &cy;       // slot[i]: movable index or -1
  int x(int k) const { const int i = d.pin_inst[k]; return i < 0 ? d.pin_dx[k] : pos(i, cx, d.x0, d.w) + d.pin_dx[k]; }
  int y(int k) const { const int i = d.pin_inst[k]; return i < 0 ? d.pin_dy[k] : pos(i, cy, d.y0, d.h) + d.pin_dy[k]; }
  int pos(int i, const std::vector<int>& c, const std::vector<int>& lo, const std::vector<int>& sz) const { return slot[i] >= 0 ? c[slot[i]] : lo[i] + sz[i] / 2; }
};
inline i64 hpwl_int(const Netlist& d, const PinView& P) {
  i64 s = 0;
  for (int e = 0; e < d.nets(); ++e) {
    if (d.net_ptr[e + 1] - d.net_ptr[e] < 2) continue;
    int lx = INT_MAX, ux = INT_MIN, ly = INT_MAX, uy = INT_MIN;
    for (int k = d.net_ptr[e]; k < d.net_ptr[e + 1]; ++k) { const int x = P.x(k), y = P.y(k); lx = std::min(lx, x); ux = std::max(ux, x); ly = std::min(ly, y); uy = std::max(uy, y); }
    s += (i64) ux - lx + uy - ly;
  }
  return s;
}

inline void assemble_axis(const Netlist& d, const std::vector<int>& slot, const std::vector<int>& cen, const std::vector<int>& pc, int n, const InitialOptions& o, HostCsr& A) {
  Triplets T; A.rhs.assign(n, 0.0f);
  for (int e = 0; e < d.nets(); ++e) {
    const int a = d.net_ptr[e], b = d.net_ptr[e + 1], np = b - a;
    if (np <= 1 || np >= o.max_fanout) continue;
    int lo = INT_MAX, hi = INT_MIN, mn = -1, mx = -1;                     // first strict extreme, as updatePinInfo
    for (int k = a; k < b; ++k) { if (lo > pc[k]) { lo = pc[k]; mn = k; } if (hi < pc[k]) { hi = pc[k]; mx = k; } }
    const float nw = o.net_weight / (float) (np - 1);
    for (int p = a + 1; p < b; ++p) for (int q = a; q < p; ++q) {
      if (d.pin_inst[p] == d.pin_inst[q] && d.pin_inst[p] >= 0) continue;
      if (!(p == mn || p == mx || q == mn || q == mx)) continue;
      const int diff = std::abs(pc[p] - pc[q]);
      const float w = diff > o.min_diff ? nw / (float) diff : nw / (float) o.min_diff;
      const int i = d.pin_inst[p] < 0 ? -1 : slot[d.pin_inst[p]], j = d.pin_inst[q] < 0 ? -1 : slot[d.pin_inst[q]];
      const int oi = i < 0 ? 0 : pc[p] - cen[i], oj = j < 0 ? 0 : pc[q] - cen[j];
      if (i >= 0 && j >= 0) {
        T.add(i, i, w); T.add(j, j, w); T.add(i, j, -w); T.add(j, i, -w);
        A.rhs[i] += -w * (float) (oi - oj); A.rhs[j] += -w * (float) (oj - oi);
      } else if (j >= 0) { T.add(j, j, w); A.rhs[j] += w * (float) (pc[p] - oj); }
      else if (i >= 0) { T.add(i, i, w); A.rhs[i] += w * (float) (pc[q] - oi); }
    }
  }
  T.build(n, A);
}

inline double true_residual(const HostCsr& A, const std::vector<float>& x) {
  double r2 = 0, b2 = 0;
  for (size_t i = 0; i + 1 < A.ptr.size(); ++i) {
    double s = 0; for (int k = A.ptr[i]; k < A.ptr[i + 1]; ++k) s += (double) A.val[k] * (double) x[A.idx[k]];
    const double t = (double) A.rhs[i] - s; r2 += t * t; b2 += (double) A.rhs[i] * (double) A.rhs[i];
  }
  return std::sqrt(r2) / (b2 > 0 ? std::sqrt(b2) : 1.0);
}

template <class B> struct SolverView {      // the backend interface of bicgstabDriver.h
  B& be; i64 n; Csr A; float *x, *b, *r, *r0, *p, *v, *s, *t;
  void resid(float* o, const float* rhs, const float* g) { be.parfor(n, OpResid{A, rhs, g, o}); }
  void spmv(float* y, const float* g) { be.parfor(n, OpSpmv{A, g, y}); }
  void copy(float* d, const float* q) { be.parfor(n, OpCopy{d, q}); }
  void zero(float* d) { be.parfor(n, OpFill{d, 0.0f}); }
  void dot2(const float* a, const float* c, const float* e, const float* f, float& o1, float& o2) { float o[2]; be.template reduce<float>(n, RedDot2{a, c, e, f}, o); o1 = o[0]; o2 = o[1]; }
  void updP(float beta, float w) { be.parfor(n, OpP{beta, w, r, v, p}); }
  void updS(float alpha) { be.parfor(n, OpS{alpha, r, v, s}); }
  void updXR(float alpha, float w) { be.parfor(n, OpXR{alpha, w, p, s, t, x, r}); }
};

// bicgstabEigenOrder with the scalars on the device: same steps, same arithmetic; the host reads the state every
// `poll` iterations. Needs Backend::reduce_dev (CUDA arm).
// With opt.graph every launch of the solve (setup, chunks, restart, tail) goes to the one stream that also replays the
// graphs, so stream order is the order written here; to_host drains the device before it reads. Only a chunk of exactly
// `poll` iterations is a graph. max_it, tolerance and all scalars live in *st, hence the same graph serves every solve.
template <class B> gpl::BicgstabResult bicgstab_device(SolverView<B>& S, IpCtl* st, float* dot, float tol, long max_it) {
  B& be = S.be; const i64 n = S.n; const bool fuse = be.opt.fuse; gpl::BicgstabResult res; const typename B::SolverStream on(be);
  S.resid(S.r, S.b, S.x); S.copy(S.r0, S.r);
  float r0_sq = 0, rhs_sq = 0; S.dot2(S.r0, S.r0, S.b, S.b, r0_sq, rhs_sq);
  if (rhs_sq == 0.0f) { S.zero(S.x); res.rhsZero = true; res.iterations = max_it; res.error = tol; return res; }
  S.zero(S.v); S.zero(S.p);
  const float eps = std::numeric_limits<float>::epsilon();
  be.parfor(1, OpIpInit{IpCtl{tol * tol * rhs_sq, eps * eps, r0_sq, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0, (int) max_it, 0, 0}, st});
  // dot products followed by the scalar step that needs them; fuse: in the same launch
  auto dots = [&](const auto& f, const auto& step) {
    if (fuse) be.template reduce_then<float>(n, f, dot, step); else { be.template reduce_dev<float>(n, f, dot); be.parfor(1, step); }
  };
  const RedDot2 top{S.r, S.r, S.r0, S.r}; const OpIpXR xr{st, S.p, S.s, S.t, S.x, S.r};
  auto body = [&]() {                                             // one iteration after beta is known, up to the next beta
    be.parfor(n, OpIpP{st, S.r, S.v, S.p}); be.parfor(n, OpIpSpmv{st, OpSpmv{S.A, S.p, S.v}}); dots(RedDot2{S.r0, S.v, nullptr, nullptr}, OpIpAlpha{st, dot});
    be.parfor(n, OpIpS{st, S.r, S.v, S.s}); be.parfor(n, OpIpSpmv{st, OpSpmv{S.A, S.s, S.t}}); dots(RedDot2{S.t, S.t, S.t, S.s}, OpIpOmega{st, dot});
    if (fuse) dots(RedIpXR{xr, S.r, S.r0}, OpIpTop{st, dot}); else { be.parfor(n, xr); dots(top, OpIpTop{st, dot}); }
  };
  dots(top, OpIpTop{st, dot});
  IpCtl c{}; c.max_it = (int) max_it;
  const int poll = std::max(be.opt.poll, 1);
  const typename B::ChunkKey key{{S.A.ptr, S.A.idx, S.A.val, S.x, S.b, S.r, S.r0, S.p, S.v, S.s, S.t, st, dot}, n, poll, fuse, be.opt.fold};
  for (;;) {
    const int seen = c.i, k = std::min(poll, c.max_it - c.i);
    const auto chunk = [&]() { for (int q = k; q > 0; --q) body(); };
    if (k == poll) be.full_chunk(key, chunk); else { chunk(); be.gs.tail_chunks += k > 0; }
    be.to_host(&c, st, 1);
    if (c.stop < 0 || c.stop > 2 || (c.stop == 0 && (k <= 0 || c.i != seen + k))) throw std::runtime_error("initial placement: inconsistent solver state on the device");
    if (c.stop == 1) break;
    if (c.stop == 2) {
      S.resid(S.r, S.b, S.x); S.copy(S.r0, S.r); if (c.restarts == 0) c.i = 0;
      dots(RedDot2{S.r, S.r, nullptr, nullptr}, OpIpRestart{st, dot}); body(); ++c.i; ++res.restarts;
    }
  }
  res.error = std::sqrt(c.rr / rhs_sq); res.iterations = c.i;
  return res;
}

template <class B> class IpSolve {
  B& be; i64 n, cap = 0; int *ptr, *idx = nullptr; float *val = nullptr, *vec; IpCtl* ctl = nullptr; float* dots = nullptr;
 public:
  IpSolve(B& b, i64 m) : be(b), n(m) { ptr = be.template alloc<int>(n + 1); vec = be.template alloc<float>(8 * n); if (be.opt.batch) { ctl = be.template alloc<IpCtl>(1); dots = be.template alloc<float>(2); } }
  ~IpSolve() { be.release(ptr); be.release(vec); if (ctl) { be.release(ctl); be.release(dots); } if (idx) { be.release(idx); be.release(val); } }
  gpl::BicgstabResult solve(const HostCsr& A, std::vector<float>& x, int max_it) {
    const i64 nnz = (i64) A.idx.size();
    if (nnz > cap) { if (idx) { be.release(idx); be.release(val); } cap = nnz + nnz / 4; idx = be.template alloc<int>(cap); val = be.template alloc<float>(cap); }
    be.to_dev(ptr, A.ptr.data(), n + 1); be.to_dev(idx, A.idx.data(), nnz); be.to_dev(val, A.val.data(), nnz);
    SolverView<B> S{be, n, Csr{ptr, idx, val}, vec, vec + n, vec + 2 * n, vec + 3 * n, vec + 4 * n, vec + 5 * n, vec + 6 * n, vec + 7 * n};
    be.to_dev(S.b, A.rhs.data(), n); be.to_dev(S.x, x.data(), n);
    const float tol = 1.1920928955078125e-07f; gpl::BicgstabResult r;
    if constexpr (B::is_cuda()) r = be.opt.batch ? bicgstab_device(S, ctl, dots, tol, (long) max_it) : gpl::bicgstabEigenOrder(S, tol, (long) max_it);
    else r = gpl::bicgstabEigenOrder(S, tol, (long) max_it);
    be.to_host(x.data(), S.x, n);
    for (float v : x) if (!std::isfinite(v)) r.finite = false;
    return r;
  }
};

template <class B> InitialResult initial_place(B& be, const Netlist& d, const std::vector<int>& slot, std::vector<int>& cx, std::vector<int>& cy, const InitialOptions& o) {
  InitialResult R; const int n = (int) cx.size(); const PinView P{d, slot, cx, cy};
  std::fill(cx.begin(), cx.end(), (d.lx + d.ux) / 2); std::fill(cy.begin(), cy.end(), (d.ly + d.uy) / 2);
  IpSolve<B> S(be, n); HostCsr A; std::vector<int> pc(d.pins()); std::vector<float> sol[2] = {std::vector<float>(n), std::vector<float>(n)};
  for (int it = 1; it <= o.max_iter; ++it) {
    float worst = 0; R.hpwl.push_back(hpwl_int(d, P));
    for (int ax = 0; ax < 2; ++ax) {
      double t = now_ms(); const std::vector<int>& cen = ax ? cy : cx;
      for (int k = 0; k < d.pins(); ++k) pc[k] = ax ? P.y(k) : P.x(k);
      assemble_axis(d, slot, cen, pc, n, o, A);
      for (int i = 0; i < n; ++i) R.max_row = std::max(R.max_row, A.ptr[i + 1] - A.ptr[i]);
      for (int i = 0; i < n; ++i) sol[ax][i] = (float) cen[i];
      R.assemble_ms += now_ms() - t; t = now_ms();
      const gpl::BicgstabResult r = S.solve(A, sol[ax], o.max_solver);
      be.sync(); R.solve_ms += now_ms() - t;
      if (!r.finite || !std::isfinite(r.error)) throw std::runtime_error("initial placement solve diverged (non-finite) at round " + std::to_string(it));
      R.solves.push_back({it, ax ? 'y' : 'x', (int) A.idx.size(), r.iterations, r.error, true_residual(A, sol[ax]), r.restarts});
      worst = std::max(worst, r.error);
    }
    for (int i = 0; i < n; ++i) { cx[i] = (int) sol[0][i]; cy[i] = (int) sol[1][i]; }
    R.iters = it;
    if (worst <= 1e-5f && it >= 5) { R.converged = true; break; }
  }
  R.final_hpwl = hpwl_int(d, P);
  return R;
}
}  // namespace e8
