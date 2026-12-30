// e8_nesterov.h -- electrostatic global placement in the form of gpl's Nesterov stage: weighted-average wirelength,
// bin density with fillers, Poisson field by cosine transforms, preconditioned Nesterov steps with backtracking,
// density penalty schedule, stop at target overflow. gpl defaults are used where they exist (README: differences).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "e8_common.h"
#include "e8_fused.h"
#include "e8_netlist.h"

namespace e8 {

struct GpOptions { int max_iter = 5000, min_iter = 0, bins = 0, max_backtrack = 10; double overflow = 0.1, init_lambda = 8e-5, init_wl = 0.25, max_phi = 1.05, min_phi = 0.95, ref_hpwl = 446000000.0; uint64_t seed = 1; };
struct IterRecord { int it; double hpwl, overflow; float step, lambda, gamma_inv; int backtracks; };
struct GpResult { int iters = 0; bool converged = false, diverged = false; double hpwl = 0, overflow = 0; int nx = 0, ny = 0, fillers = 0; std::vector<IterRecord> log; double setup_ms = 0, loop_ms = 0; };

struct Rng { uint64_t s; uint64_t next() { uint64_t z = (s += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); } double unit() { return (double) (next() >> 11) * 0x1.0p-53; } };

template <class B> class Nesterov {
 public:
  B& be; const Netlist& d; GpOptions o; int n_real = 0, n = 0, nx = 0, ny = 0, lgx = 0, lgy = 0; i64 nb = 0;
  int* long_ids = nullptr; int nlong = 0;
  Nets N{}; Cells C{}; Bins G{}; Clamp K{}; double movable_area = 0;
  NetBox* box; NetSum* sum; i64 *m_cell, *m_fill; float *fixed_map, *rho, *t0, *t1, *t2, *ex, *ey, *wxs, *wys; c2 *z0, *z1, *twx, *twy, *phx, *phy;
  float *wfx, *wfy, *dfx, *dfy, *npin, *area; double* red = nullptr;
  struct State { float *x, *y, *gx, *gy; };                       // SLP position and preconditioned gradient
  float *cur_x, *cur_y, *nxt_x, *nxt_y; State prev, cur, next;
  float g_inv = 0, g_base = 0, lambda = 0; double ovf = 1, hp = 0, wl_sum = 0, dens_sum = 0;
  std::vector<float> hx, hy;                                      // host start positions

  template <class T> T* up(const std::vector<T>& v) { T* p = be.template alloc<T>((i64) v.size()); be.to_dev(p, v.data(), (i64) v.size()); return p; }

  Nesterov(B& b, const Netlist& nl, const std::vector<int>& slot, const std::vector<int>& mov, const std::vector<int>& cx, const std::vector<int>& cy, const GpOptions& opt) : be(b), d(nl), o(opt) {
    n_real = (int) mov.size();
    const double W = (double) d.ux - d.lx, H = (double) d.uy - d.ly;
    std::vector<int> wl; for (int i : mov) { movable_area += (double) d.w[i] * d.h[i]; wl.push_back(d.w[i]); }
    // bins: the largest power of two whose square does not exceed the ideal count (average cell area / density)
    const double ideal = W * H / (movable_area / n_real / d.density);
    int k = 4; while (k < 1024 && 4.0 * k * k <= ideal) k *= 2;
    if (o.bins) k = o.bins;
    if (k < 4 || k > 4096 || (k & (k - 1))) throw std::runtime_error("bins must be a power of two in 4..4096");
    nx = ny = k; while ((1 << lgx) < nx) ++lgx; lgy = lgx; nb = (i64) nx * ny;
    G = Bins{nx, ny, (float) d.lx, (float) d.ly, (float) (W / nx), (float) (H / ny), (float) d.density};
    // fixed density (clipped to the core, scaled by the target density) and the free area left for fillers
    std::vector<double> fm((size_t) nb, 0.0);
    for (int i = 0; i < d.n(); ++i) if (d.fixed[i]) {
      const double x0 = std::max(0.0, (d.x0[i] - (double) d.lx) / (W / nx)), x1 = std::min((double) nx, (d.x0[i] + (double) d.w[i] - d.lx) / (W / nx));
      const double y0 = std::max(0.0, (d.y0[i] - (double) d.ly) / (H / ny)), y1 = std::min((double) ny, (d.y0[i] + (double) d.h[i] - d.ly) / (H / ny));
      for (int b2 = (int) y0; b2 < y1; ++b2) for (int a = (int) x0; a < x1; ++a)
        fm[(size_t) b2 * nx + a] += std::max(0.0, std::min(x1, a + 1.0) - std::max(x0, (double) a)) * std::max(0.0, std::min(y1, b2 + 1.0) - std::max(y0, (double) b2));
    }
    double fixed_area = 0; std::vector<float> ff((size_t) nb);
    for (i64 b2 = 0; b2 < nb; ++b2) { fm[b2] = std::min(1.0, fm[b2]); fixed_area += fm[b2] * (W / nx) * (H / ny); ff[b2] = (float) (fm[b2] * d.density); }
    const double room = (W * H - fixed_area) * d.density - movable_area;
    if (room < 0) throw std::runtime_error("target density " + std::to_string(d.density) + " is too low for the movable area");
    // fillers: average size of the middle 80 % of the cells (gpl), random uniform start from the seed
    std::sort(wl.begin(), wl.end()); double fw = 0; int c0 = (int) (wl.size() * 0.05), c1 = std::max(c0 + 1, (int) (wl.size() * 0.95));
    for (int i = c0; i < c1; ++i) fw += wl[i];
    fw /= c1 - c0; const double fh = movable_area / n_real / fw;
    const int nf = (int) (room / (fw * fh)); n = n_real + nf;
    std::vector<float> dw(n), dh(n), ds(n), ar(n), np(n, 0.0f); hx.resize(n); hy.resize(n);
    const double s2w = std::sqrt(2.0) * W / nx, s2h = std::sqrt(2.0) * H / ny;
    Rng rng{o.seed * 0x9e3779b97f4a7c15ull + 0x5851f42d4c957f2dull};
    for (int i = 0; i < n; ++i) {
      const double w = i < n_real ? d.w[mov[i]] : fw, h = i < n_real ? d.h[mov[i]] : fh;
      const double sx = w < s2w ? w / s2w : 1, sy = h < s2h ? h / s2h : 1;
      dw[i] = (float) (w / sx); dh[i] = (float) (h / sy); ds[i] = (float) (sx * sy); ar[i] = (float) (w * h / (W / nx * (H / ny)));
      if (i < n_real) { hx[i] = (float) cx[i]; hy[i] = (float) cy[i]; } else { hx[i] = (float) (d.lx + rng.unit() * W); hy[i] = (float) (d.ly + rng.unit() * H); }
    }
    // pins: fixed instances become absolute positions; pins per movable cell
    std::vector<int> pi(d.pins()), pn(d.pins()), cp(n_real + 1, 0), cq; std::vector<float> px(d.pins()), py(d.pins());
    for (int e = 0; e < d.nets(); ++e) for (int q = d.net_ptr[e]; q < d.net_ptr[e + 1]; ++q) {
      const int i = d.pin_inst[q]; pn[q] = e; pi[q] = i < 0 ? -1 : slot[i]; px[q] = (float) d.pin_dx[q]; py[q] = (float) d.pin_dy[q];
      if (i >= 0 && slot[i] < 0) { px[q] = (float) (d.x0[i] + d.w[i] / 2 + d.pin_dx[q]); py[q] = (float) (d.y0[i] + d.h[i] / 2 + d.pin_dy[q]); }
      if (pi[q] >= 0) { ++cp[pi[q] + 1]; np[pi[q]] += 1.0f; }
    }
    for (int i = 0; i < n_real; ++i) cp[i + 1] += cp[i];
    cq.resize(cp[n_real]); { std::vector<int> f(cp.begin(), cp.end() - 1); for (int q = 0; q < d.pins(); ++q) if (pi[q] >= 0) cq[f[pi[q]]++] = q; }
    if constexpr (B::is_cuda()) {
      if (be.opt.longnets) {
        std::vector<int> ids;
        for (int e=0;e<d.nets();++e)
          if (d.net_ptr[e+1]-d.net_ptr[e]>=LONG_PINS) ids.push_back(e);
        nlong=int(ids.size());
        if(nlong) long_ids=up(ids);
      }
    }
    N = Nets{d.nets(), n_real, up(d.net_ptr), up(pi), up(px), up(py), up(cp), up(cq), up(pn)};
    C = Cells{up(dw), up(dh), up(ds)}; K = Clamp{(float) d.lx, (float) d.ly, (float) d.ux, (float) d.uy, C.w, C.h};
    npin = up(np); area = up(ar); fixed_map = up(ff);
    auto tab = [&](int lg, c2*& tw, c2*& ph, float*& ws, double scale) {
      const int M = 1 << lg; std::vector<c2> a(M / 2), p(M); std::vector<float> w(M); const double pi_ = 3.14159265358979323846;
      for (int i = 0; i < M / 2; ++i) a[i] = c2{(float) std::cos(2 * pi_ * i / M), (float) std::sin(2 * pi_ * i / M)};
      for (int i = 0; i < M; ++i) { p[i] = c2{(float) std::cos(pi_ * i / (2 * M)), (float) std::sin(pi_ * i / (2 * M))}; w[i] = (float) (pi_ * i / M * scale); }
      tw = up(a); ph = up(p); ws = up(w);
    };
    tab(lgx, twx, phx, wxs, 1.0); tab(lgy, twy, phy, wys, (W / nx) / (H / ny));
    box = be.template alloc<NetBox>(d.nets()); sum = be.template alloc<NetSum>(d.nets());
    m_cell = be.template alloc<i64>(nb); m_fill = be.template alloc<i64>(nb);
    for (float** p : {&rho, &t0, &t1, &t2, &ex, &ey}) *p = be.template alloc<float>(nb);
    z0 = be.template alloc<c2>(nb / 2); z1 = be.template alloc<c2>(nb / 2);
    for (float** p : {&wfx, &wfy, &dfx, &dfy, &cur_x, &cur_y, &nxt_x, &nxt_y}) *p = be.template alloc<float>(n);
    for (State* s : {&prev, &cur, &next}) for (float** p : {&s->x, &s->y, &s->gx, &s->gy}) *p = be.template alloc<float>(n);
    if (be.opt.batch) red = be.template alloc<double>(6);
    g_base = (float) (o.init_wl / (0.5 * (W / nx + H / ny)));
  }

  c2* fft_end(int lg) { return lg & 1 ? z1 : z0; }
  void dct(const float* in, float* out, int lg, i64 rows, const c2* tw, const c2* ph) { be.transform(lg, rows, OpDctPack{lg, in, z0}, OpDctPost{lg, fft_end(lg), ph, out}, -1, tw, z0, z1); }
  void syn(const float* in, float* out, int lg, i64 rows, bool sine, const c2* tw, const c2* ph) { be.transform(lg, rows, OpSynPre{lg, sine, in, ph, z0}, OpSynPost{lg, sine, fft_end(lg), out}, +1, tw, z0, z1); }
  void coefficients() { dct(rho, t0, lgx, ny, twx, phx); be.transpose(ny, nx, t0, t1); dct(t1, t0, lgy, nx, twy, phy); }      // -> t0[u * ny + v]
  void synth(int mode, float* out) {                              // needs t0 from coefficients()
    be.parfor(nb, OpPoisson{nx, ny, mode, t0, wxs, wys, t1}); syn(t1, t2, lgy, nx, mode == 2, twy, phy);
    be.transpose(nx, ny, t2, t1); syn(t1, out, lgx, ny, mode == 1, twx, phx);
  }
  void density(const float* x, const float* y) {
    if (be.opt.fuse) be.parfor(nb, OpFillL2{m_cell, m_fill}); else { be.parfor(nb, OpFillL{m_cell, 0}); be.parfor(nb, OpFillL{m_fill, 0}); }
    be.parfor(n, OpScatter{G, C, x, y, m_cell, n_real, m_fill});
    be.parfor(nb, OpRho{m_cell, m_fill, fixed_map, G.td, rho});
  }
  double overflow() { double r[2]; be.template reduce<double>(nb, RedOverflow{m_cell, fixed_map, G.td}, r); return r[0] * G.bw * G.bh / movable_area; }
  double hpwl(const float* x, const float* y) { be.parfor(N.n_net, OpNetBox{N, x, y, box}); double r[2]; be.template reduce<double>(N.n_net, RedHpwl{box, N.net_ptr}, r); return r[0]; }
  void wirelength(const float* x, const float* y) {
    be.parfor(N.n_net, OpNetBox{N, x, y, box}); be.parfor(N.n_net, OpNetSum{N, x, y, box, sum, g_inv, g_inv});
    be.parfor(n, OpCellWl{N, x, y, box, sum, g_inv, g_inv, wfx, wfy});
  }
  void field(const float* x, const float* y) { density(x, y); coefficients(); synth(1, ex); synth(2, ey); be.parfor(n, OpGather{G, C, x, y, ex, ey, dfx, dfy}); }
  // the same transforms with fused stages; the second pass of every pair reads what the first one wrote transposed
  void field_fused(float* outx, float* outy) {
    if constexpr (B::is_cuda()) {
      c2* e = B::fused_out(lgx, z0, z1); be.transform_fused(lgx, ny, OpDctPack{lgx, rho, nullptr}, DstMem{e}, -1, twx, z0, z1); be.parfor(nb / 2, OpDctPostT{OpDctPost{lgx, e, phx, t1}, ny});
      e = B::fused_out(lgy, z0, z1); be.transform_fused(lgy, nx, OpDctPack{lgy, t1, nullptr}, DstMem{e}, -1, twy, z0, z1); be.parfor(nb / 2, OpDctPost{lgy, e, phy, t0});
      be.parfor(nb, OpPoisson2{OpPoisson{nx, ny, 1, t0, wxs, wys, t2}, OpPoisson{nx, ny, 2, t0, wxs, wys, outy}});
      float *in[2] = {t2, outy}, *out[2] = {outx, outy};
      for (int m = 0; m < 2; ++m) {
        be.transform_fused(lgy, nx, OpSynPre{lgy, m == 1, in[m], phy, nullptr}, DstSyn{lgy, m == 1, nx, t1}, +1, twy, z0, z1);
        be.transform_fused(lgx, ny, OpSynPre{lgx, m == 0, t1, phx, nullptr}, DstSyn{lgx, m == 0, 0, out[m]}, +1, twx, z0, z1);
      }
    } else { (void) outx; (void) outy; }
  }
  void gradient(State& s) {
    if (!be.opt.fuse) { gradient_base(s); return; }
    density(s.x, s.y); field_fused(ex, ey);
    OpNetBoxSum op{OpNetBox{N, s.x, s.y, box}, OpNetSum{N, s.x, s.y, box, sum, g_inv, g_inv}};
    if constexpr (B::is_cuda()) {
      if(nlong) be.net_pass(op,nlong,long_ids);
      else be.parfor(N.n_net,op);
    } else be.parfor(N.n_net,op);
    be.parfor(n, OpForces{OpCellWl{N, s.x, s.y, box, sum, g_inv, g_inv, wfx, wfy}, OpGather{G, C, s.x, s.y, ex, ey, dfx, dfy}, OpGrad{lambda, wfx, wfy, dfx, dfy, npin, area, s.gx, s.gy}});
  }
  // step length between two states, overflow of the current density map and HPWL of (x, y), read back in one copy
  float step_overflow_hpwl(const State& a, const State& b, const float* x, const float* y, double& ov, double& h) {
    double r[6] = {0, 0, 0, 0, 0, 0};
    if constexpr (B::is_cuda()) {
      be.template reduce_dev<double>(n, RedDist2{a.x, a.y, b.x, b.y, a.gx, a.gy, b.gx, b.gy}, red);
      be.template reduce_dev<double>(nb, RedOverflow{m_cell, fixed_map, G.td}, red + 2);
      be.parfor(N.n_net, OpNetBox{N, x, y, box}); be.template reduce_dev<double>(N.n_net, RedHpwl{box, N.net_ptr}, red + 4);
      be.to_host(r, red, 6);
    } else { (void) a; (void) b; (void) x; (void) y; }
    ov = r[2] * G.bw * G.bh / movable_area; h = r[4];
    return (float) std::sqrt(r[0] / r[1]);
  }
  void gradient_base(State& s) { field(s.x, s.y); wirelength(s.x, s.y); be.parfor(n, OpGrad{lambda, wfx, wfy, dfx, dfy, npin, area, s.gx, s.gy}); }
  float step_length(const State& a, const State& b) {
    double r[2]; be.template reduce<double>(n, RedDist2{a.x, a.y, b.x, b.y, a.gx, a.gy, b.gx, b.gy}, r); return (float) std::sqrt(r[0] / r[1]);
  }
  void gamma(double ov) { const double c = ov > 1 ? 0.1 : ov < 0.1 ? 10.0 : 1.0 / std::pow(10.0, (ov - 0.1) * 20 / 9 - 1.0); g_inv = (float) (g_base * c); }

  GpResult run() {
    GpResult R; R.nx = nx; R.ny = ny; R.fillers = n - n_real; double t = now_ms();
    be.to_dev(cur.x, hx.data(), n); be.to_dev(cur.y, hy.data(), n);
    be.parfor(n, OpStep{K, 0.0f, cur.x, cur.y, cur.gx, cur.gy, cur.x, cur.y});                       // clamp the start
    be.parfor(n, OpCopy{cur_x, cur.x}); be.parfor(n, OpCopy{cur_y, cur.y});
    density(cur.x, cur.y); ovf = overflow(); gamma(ovf); hp = hpwl(cur.x, cur.y); lambda = 0;
    gradient(cur);
    be.parfor(n, OpStep{K, -100.0f, cur.x, cur.y, cur.gx, cur.gy, prev.x, prev.y}); gradient(prev);
    double s[2]; be.template reduce<double>(n, RedAbs2{wfx, wfy, dfx, dfy}, s); wl_sum = s[0]; dens_sum = s[1];
    lambda = (float) (wl_sum / dens_sum * o.init_lambda);
    gradient(prev); gradient(cur);
    float step = step_length(prev, cur);
    if (!std::isfinite(step) || !(step > 0) || !std::isfinite(lambda)) throw std::runtime_error("Nesterov start: step length " + std::to_string(step) + ", density penalty " + std::to_string(lambda));
    be.sync(); R.setup_ms = now_ms() - t; t = now_ms();
    double a = 1, best = 1e30; float st = step;
    for (int it = 0; it < o.max_iter; ++it) {
      const double an = (1 + std::sqrt(4 * a * a + 1)) / 2; const float coef = (float) ((a - 1) / an); a = an;
      int bt = 0; double ovn = 0, hpn = 0;
      for (; bt < o.max_backtrack; ++bt) {
        be.parfor(n, OpMomentum{K, st, coef, cur.x, cur.y, cur.gx, cur.gy, cur_x, cur_y, nxt_x, nxt_y, next.x, next.y});
        gradient(next);
        const float ns = be.opt.batch ? step_overflow_hpwl(cur, next, nxt_x, nxt_y, ovn, hpn) : step_length(cur, next);
        if (!std::isfinite(ns)) { st = ns; break; }
        if (ns > st * 0.95f) { st = ns; break; }
        if (ns < 0.01f) { st = 0.01f; break; }
        st = ns;
      }
      if (!std::isfinite(st)) { R.diverged = true; break; }
      std::swap(cur_x, nxt_x); std::swap(cur_y, nxt_y);
      const State p = prev; prev = cur; cur = next; next = p;
      ovf = be.opt.batch ? ovn : overflow();                      // density maps belong to cur (the last gradient)
      const double h = be.opt.batch ? hpn : hpwl(cur_x, cur_y), diff = (h - hp) / o.ref_hpwl; hp = h;
      const double phi = std::max(o.min_phi, diff < 0 ? o.max_phi : o.max_phi * std::pow(o.max_phi, -diff));
      lambda = (float) (lambda * phi); gamma(ovf);
      R.log.push_back({it, h, ovf, st, lambda, g_inv, bt + 1}); R.iters = it + 1;
      if (!std::isfinite(h) || !std::isfinite(ovf) || (it > 100 && ovf > best + 0.6)) { R.diverged = true; break; }
      best = std::min(best, ovf);
      if (ovf <= o.overflow && it + 1 >= o.min_iter) {            // the solution itself must meet the target, not only the look-ahead point
        density(cur_x, cur_y); if (overflow() <= o.overflow) { R.converged = true; break; }
      }
    }
    density(cur_x, cur_y); R.overflow = overflow(); R.hpwl = hpwl(cur_x, cur_y);      // of the reported solution itself
    hx.resize(n); hy.resize(n); be.to_host(hx.data(), cur_x, n); be.to_host(hy.data(), cur_y, n);
    be.sync(); R.loop_ms = now_ms() - t;
    return R;
  }
};
}  // namespace e8
