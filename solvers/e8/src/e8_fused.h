// e8_fused.h -- functors of the optimised CUDA path (--gpu-opt). Each runs the operations of e8_ops.h with the same
// expressions in the same order per element; only the split into kernels differs. The baseline path does not use them.
#pragma once
#include "e8_ops.h"

namespace e8 {

// ---------------------------------------------------------------- one launch instead of two or three
struct OpFillL2 { i64 *a, *b; E8_HD void operator()(i64 i) const { a[i] = 0; b[i] = 0; } };
struct OpNetBoxSum { OpNetBox box; OpNetSum sum; E8_HD void operator()(i64 e) const { box(e); sum(e); } };
struct OpForces { OpCellWl wl; OpGather den; OpGrad grad; E8_HD void operator()(i64 i) const { wl(i); den(i); grad(i); } };
struct OpPoisson2 { OpPoisson x, y; E8_HD void operator()(i64 i) const { x(i); y(i); } };

// ---------------------------------------------------------------- M Stockham radix-2 stages in one launch
// Stage lp joins the butterflies J = j + t S (t = 0 .. L/2 - 1, S = N / L, L = 2^M). Its outputs split into two blocks
// that never meet again inside the launch, at j' = 2j - k + b p with stride 2S (k = j mod p, p = 2^lp). So one thread
// holds L values and does all M stages on them: the butterflies, twiddles and operation order are those of OpFft.
struct SrcMem { const c2* z; E8_HD c2 at(i64 i) const { return z[i]; } };
struct DstMem { c2* z; E8_HD void put(i64 i, c2 v) const { z[i] = v; } };
template <int M, class Src, class Dst> struct OpFftM { int lg, lp, sgn; const c2* tw; Src src; Dst dst;       // item = pair * N/L + j
  E8_HD void operator()(i64 i) const {
    const int L = 1 << M, ls = lg - M, j0 = (int) (i & (((i64) 1 << ls) - 1));
    const i64 base = (i >> ls) << lg;
    c2 v[1 << M], u[1 << M]; int jb[1 << M];
    for (int t = 0; t < L; ++t) v[t] = src.at(base + j0 + ((i64) t << ls));
    jb[0] = j0;
    for (int s = 0; s < M; ++s) {                                       // 2^s blocks of L >> s values
      const int p = 1 << (lp + s), n = L >> s, h = n / 2;
      for (int b = (1 << s) - 1; b >= 0; --b) {
        const int j = jb[b], k = j & (p - 1); const c2 w = tw[k << (lg - 1 - lp - s)]; const float wi = sgn < 0 ? -w.im : w.im;
        for (int t = 0; t < h; ++t) {
          const c2 a = v[b * n + t], b0 = v[b * n + t + h];
          const float br = b0.re * w.re - b0.im * wi, bi = b0.re * wi + b0.im * w.re;
          u[2 * b * h + t].re = a.re + br; u[2 * b * h + t].im = a.im + bi; u[(2 * b + 1) * h + t].re = a.re - br; u[(2 * b + 1) * h + t].im = a.im - bi;
        }
        jb[2 * b] = 2 * j - k; jb[2 * b + 1] = 2 * j - k + p;
      }
      for (int t = 0; t < L; ++t) v[t] = u[t];
    }
    for (int b = 0; b < L; ++b) dst.put(base + jb[b], v[b]);
  } };

// ends of the transforms; rows > 0 writes the transposed matrix (out[column * rows + row]), so no transpose pass follows
struct OpDctPostT { OpDctPost f; i64 rows;
  E8_HD void operator()(i64 i) const {
    const i64 k = i & (((i64) 1 << f.lg) - 1), r = (i >> f.lg) * 2; float v1, v2; f.calc(i, v1, v2);
    f.out[k * rows + r] = v1; f.out[k * rows + r + 1] = v2;
  } };
struct DstSyn { int lg; bool sine; i64 rows; float* out;                // OpSynPost, seen from the side of z
  E8_HD void put(i64 i, c2 v) const {
    const int N = 1 << lg, m = (int) (i & (N - 1)), n = m < N / 2 ? 2 * m : 2 * (N - 1 - m) + 1; const i64 r = (i >> lg) * 2;
    const bool neg = sine && (n & 1); const float a = neg ? -v.re : v.re, b = neg ? -v.im : v.im;
    if (rows) { out[(i64) n * rows + r] = a; out[(i64) n * rows + r + 1] = b; } else { out[r * N + n] = a; out[(r + 1) * N + n] = b; }
  } };

// ---------------------------------------------------------------- BiCGSTAB with its scalars on the device
// The steps are those of bicgstabDriver.h. stop: 0 running, 1 finished, 2 "rho too small" (the host takes the restart).
// Launches queued after a stop change nothing, so the host may look at the state only now and then.
struct IpCtl { float tol2, eps2, r0_sq, rho, rho_old, alpha, w, beta, rr; int i, max_it, stop, restarts; };
struct OpIpInit { IpCtl v; IpCtl* s; E8_HD void operator()(i64) const { *s = v; } };
struct OpIpTop { IpCtl* s; const float* d;                              // d = r.r, r0.r
  E8_HD void operator()(i64) const {
    if (s->stop) return;
    s->rr = d[0];
    if (!(d[0] > s->tol2 && s->i < s->max_it)) { s->stop = 1; return; }
    s->rho_old = s->rho; s->rho = d[1];
    if (fabs2(s->rho) < s->eps2 * s->r0_sq) { s->stop = 2; return; }
    s->beta = (s->rho / s->rho_old) * (s->alpha / s->w);
  } };
struct OpIpRestart { IpCtl* s; const float* d;                          // d = r.r after r = b - A x, r0 = r
  E8_HD void operator()(i64) const {
    s->r0_sq = d[0]; s->rho = d[0]; if (s->restarts++ == 0) s->i = 0;
    s->beta = (s->rho / s->rho_old) * (s->alpha / s->w); s->stop = 0;
  } };
struct OpIpAlpha { IpCtl* s; const float* d; E8_HD void operator()(i64) const { if (!s->stop) s->alpha = s->rho / d[0]; } };
struct OpIpOmega { IpCtl* s; const float* d; E8_HD void operator()(i64) const { if (s->stop) return; s->w = d[0] > 0.0f ? d[1] / d[0] : 0.0f; ++s->i; } };
struct OpIpP { const IpCtl* s; const float *r, *v; float* p; E8_HD void operator()(i64 i) const { if (!s->stop) OpP{s->beta, s->w, r, v, p}(i); } };
struct OpIpS { const IpCtl* s; const float *r, *v; float* o; E8_HD void operator()(i64 i) const { if (!s->stop) OpS{s->alpha, r, v, o}(i); } };
struct OpIpSpmv { const IpCtl* s; OpSpmv f; E8_HD void operator()(i64 i) const { if (!s->stop) f(i); } };
struct OpIpXR { const IpCtl* c; const float *p, *s, *t; float *x, *r; E8_HD void operator()(i64 i) const { if (!c->stop) OpXR{c->alpha, c->w, p, s, t, x, r}(i); } };
struct RedIpXR { OpIpXR up; const float *r, *r0;                        // update, then the two dot products of the next top
  E8_HD void operator()(i64 i, float* acc) const { up(i); RedDot2{r, r, r0, r}(i, acc); } };

}  // namespace e8
