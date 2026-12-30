// e8_ops.h -- per-element operations of the E8 placer, shared by the CPU and the CUDA backend.
//
// Every operation is a functor executed once per index by Backend::parfor (a loop on the CPU, one CUDA thread per
// index on the GPU). Both arms therefore run the same expressions in the same order per element. To make results
// comparable bit for bit the build disables FMA contraction on both sides (-ffp-contract=off, --fmad=false), exp()
// is the polynomial below (libm and CUDA differ), sines/cosines come from host tables, the density map is summed in
// 64-bit fixed point (order independent) and every floating-point sum uses fixed lanes (Backend::reduce).
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define E8_HD __host__ __device__ __forceinline__
#else
#define E8_HD inline
#endif

namespace e8 {

typedef long long i64;
struct c2 { float re, im; };

E8_HD float fmin2(float a, float b) { return a < b ? a : b; }
E8_HD float fmax2(float a, float b) { return a > b ? a : b; }
E8_HD int imin2(int a, int b) { return a < b ? a : b; }
E8_HD int imax2(int a, int b) { return a > b ? a : b; }
E8_HD float fabs2(float a) { return a < 0 ? -a : a; }

// Cephes-style expf, identical on host and device. Relative error about 1e-7; 0 below -87.
E8_HD float exp_det(float x)
{
  if (x < -87.0f) return 0.0f;
  if (x > 88.0f) x = 88.0f;
  const float fk = x * 1.44269504088896341f + (x < 0 ? -0.5f : 0.5f);
  const int k = (int) fk;
  const float kf = (float) k;
  const float r = (x - kf * 0.693359375f) - kf * -2.12194440e-4f;
  const float z = r * r;
  float y = 1.9875691500e-4f;
  y = y * r + 1.3981999507e-3f;
  y = y * r + 8.3334519073e-3f;
  y = y * r + 4.1665795894e-2f;
  y = y * r + 1.6666665459e-1f;
  y = y * r + 5.0000001201e-1f;
  y = y * z + r + 1.0f;
  union { int i; float f; } u;
  u.i = (k + 127) << 23;
  return y * u.f;
}

#ifndef __CUDA_ARCH__
extern bool g_parallel;   // CPU backend: inside a multi-threaded loop (the 1-thread arm pays no atomic)
#endif
E8_HD void add_fixed(i64* p, i64 v)
{
#ifdef __CUDA_ARCH__
  atomicAdd((unsigned long long*) p, (unsigned long long) v);
#else
  if (g_parallel) __atomic_fetch_add(p, v, __ATOMIC_RELAXED); else *p += v;
#endif
}

// ---------------------------------------------------------------- vectors and CSR (InitialPlace solver)
struct OpFill  { float* d; float v; E8_HD void operator()(i64 i) const { d[i] = v; } };
struct OpFillL { i64* d; i64 v; E8_HD void operator()(i64 i) const { d[i] = v; } };
struct OpCopy  { float* d; const float* s; E8_HD void operator()(i64 i) const { d[i] = s[i]; } };
struct Csr { const int *ptr, *idx; const float* val; };
E8_HD float row_dot(const Csr& A, const float* x, i64 i)
{
  float s = 0.0f;
  for (int k = A.ptr[i]; k < A.ptr[i + 1]; ++k) s += A.val[k] * x[A.idx[k]];
  return s;
}
struct OpSpmv  { Csr A; const float* x; float* y; E8_HD void operator()(i64 i) const { y[i] = row_dot(A, x, i); } };
struct OpResid { Csr A; const float *b, *x; float* r; E8_HD void operator()(i64 i) const { r[i] = b[i] - row_dot(A, x, i); } };
struct OpP  { float beta, w; const float *r, *v; float* p; E8_HD void operator()(i64 i) const { p[i] = r[i] + beta * (p[i] - w * v[i]); } };
struct OpS  { float alpha; const float *r, *v; float* s; E8_HD void operator()(i64 i) const { s[i] = r[i] - alpha * v[i]; } };
struct OpXR { float alpha, w; const float *p, *s, *t; float *x, *r;
  E8_HD void operator()(i64 i) const { x[i] = x[i] + (alpha * p[i] + w * s[i]); r[i] = s[i] - w * t[i]; } };
struct RedDot2 { const float *a, *b, *c, *d;
  E8_HD void operator()(i64 i, float* acc) const { acc[0] += a[i] * b[i]; if (c) acc[1] += c[i] * d[i]; } };

// ---------------------------------------------------------------- wirelength (weighted average, as gpl)
struct Nets {
  int n_net, n_cell;          // n_cell: placeable cells (movable + fixed with index < n_inst; fixed keep their x, y)
  const int *net_ptr;         // pins of net e: net_ptr[e] .. net_ptr[e+1]-1
  const int *pin_inst;        // owning instance or -1 (pin_dx / pin_dy are then absolute coordinates)
  const float *pin_dx, *pin_dy;
  const int *cell_ptr, *cell_pin;   // pins of every movable cell
  const int *pin_net;
};
struct NetBox { float lx, ux, ly, uy; };
struct NetSum { float emnx, xmnx, emxx, xmxx, emny, xmny, emxy, xmxy; };   // sums of exp and (c - bound) * exp

struct OpNetBox { Nets N; const float *x, *y; NetBox* box;
  E8_HD void operator()(i64 e) const {
    NetBox b = {1e30f, -1e30f, 1e30f, -1e30f};
    for (int k = N.net_ptr[e]; k < N.net_ptr[e + 1]; ++k) {
      const int i = N.pin_inst[k];
      const float px = i < 0 ? N.pin_dx[k] : x[i] + N.pin_dx[k], py = i < 0 ? N.pin_dy[k] : y[i] + N.pin_dy[k];
      b.lx = fmin2(b.lx, px); b.ux = fmax2(b.ux, px); b.ly = fmin2(b.ly, py); b.uy = fmax2(b.uy, py);
    }
    box[e] = b;
  } };
struct OpNetSum { Nets N; const float *x, *y; const NetBox* box; NetSum* sum; float gx, gy;   // g = 1 / gamma
  E8_HD void operator()(i64 e) const {
    NetSum s = {0, 0, 0, 0, 0, 0, 0, 0};
    const NetBox b = box[e];
    for (int k = N.net_ptr[e]; k < N.net_ptr[e + 1]; ++k) {
      const int i = N.pin_inst[k];
      const float px = i < 0 ? N.pin_dx[k] : x[i] + N.pin_dx[k], py = i < 0 ? N.pin_dy[k] : y[i] + N.pin_dy[k];
      float w = exp_det((b.lx - px) * gx); s.emnx += w; s.xmnx += (px - b.lx) * w;
      w = exp_det((px - b.ux) * gx);       s.emxx += w; s.xmxx += (px - b.ux) * w;
      w = exp_det((b.ly - py) * gy);       s.emny += w; s.xmny += (py - b.ly) * w;
      w = exp_det((py - b.uy) * gy);       s.emxy += w; s.xmxy += (py - b.uy) * w;
    }
    sum[e] = s;
  } };
// force (= - d WA / d pin) of one axis
E8_HD float wa_force(float c, float lo, float hi, float g, float emn, float xmn, float emx, float xmx)
{
  const float wn = exp_det((lo - c) * g), wx = exp_det((c - hi) * g);
  const float dn = (wn * (1.0f - g * (c - lo)) * emn + g * wn * xmn) / (emn * emn);
  const float dx = (wx * (1.0f + g * (c - hi)) * emx - g * wx * xmx) / (emx * emx);
  return dn - dx;
}
struct OpCellWl { Nets N; const float *x, *y; const NetBox* box; const NetSum* sum; float gx, gy; float *fx, *fy;
  E8_HD void operator()(i64 i) const {
    float sx = 0, sy = 0;
    if (i < N.n_cell)                                        // fillers have no pins
      for (int q = N.cell_ptr[i]; q < N.cell_ptr[i + 1]; ++q) {
        const int k = N.cell_pin[q], e = N.pin_net[k];
        if (N.net_ptr[e + 1] - N.net_ptr[e] < 2) continue;
        const NetBox b = box[e]; const NetSum s = sum[e];
        sx += wa_force(x[i] + N.pin_dx[k], b.lx, b.ux, gx, s.emnx, s.xmnx, s.emxx, s.xmxx);
        sy += wa_force(y[i] + N.pin_dy[k], b.ly, b.uy, gy, s.emny, s.xmny, s.emxy, s.xmxy);
      }
    fx[i] = sx; fy[i] = sy;
  } };
struct RedHpwl { const NetBox* box; const int* net_ptr;
  E8_HD void operator()(i64 e, double* acc) const {
    if (net_ptr[e + 1] - net_ptr[e] < 2) return;
    acc[0] += (double) (box[e].ux - box[e].lx); acc[0] += (double) (box[e].uy - box[e].ly);
  } };
struct RedAbs2 { const float *ax, *ay, *bx, *by;
  E8_HD void operator()(i64 i, double* acc) const {
    acc[0] += (double) fabs2(ax[i]) + (double) fabs2(ay[i]); acc[1] += (double) fabs2(bx[i]) + (double) fabs2(by[i]);
  } };

// ---------------------------------------------------------------- density (bins, fixed point)
#define E8_FIX 4294967296.0f   /* 2^32 per bin area */
struct Bins { int nx, ny; float lx, ly, bw, bh; float td; };   // td = target density
struct Cells { const float *w, *h, *scale; };                  // density size and scale (>= sqrt(2) bins, as gpl)
E8_HD int bin_lo(float v, int n) { const int k = (int) v; return v < 0 ? 0 : imin2(k, n - 1); }
E8_HD float bin_cover(float c, float half, int b)               // overlap of [c - half, c + half] with bin b, in bins
{
  return fmax2(0.0f, fmin2(c + half, (float) (b + 1)) - fmax2(c - half, (float) b));
}
struct OpScatter { Bins B; Cells C; const float *x, *y; i64* map; int n_real; i64* map_fill;
  E8_HD void operator()(i64 i) const {
    const float cx = (x[i] - B.lx) / B.bw, cy = (y[i] - B.ly) / B.bh;
    const float hw = C.w[i] / B.bw * 0.5f, hh = C.h[i] / B.bh * 0.5f;
    const int x0 = bin_lo(cx - hw, B.nx), x1 = bin_lo(cx + hw, B.nx), y0 = bin_lo(cy - hh, B.ny), y1 = bin_lo(cy + hh, B.ny);
    i64* m = i < n_real ? map : map_fill;
    for (int b = y0; b <= y1; ++b) {
      const float oy = bin_cover(cy, hh, b) * C.scale[i];
      for (int a = x0; a <= x1; ++a) {
        const i64 v = (i64) (bin_cover(cx, hw, a) * oy * E8_FIX + 0.5f);
        if (v) add_fixed(m + (i64) b * B.nx + a, v);
      }
    }
  } };
struct OpRho { const i64 *cell, *fill; const float* fixed; float td; float* rho;      // charge density / target density
  E8_HD void operator()(i64 b) const { rho[b] = ((float) (cell[b] + fill[b]) / E8_FIX + fixed[b]) / td; } };
struct RedOverflow { const i64* cell; const float* fixed; float td;
  E8_HD void operator()(i64 b, double* acc) const {
    const double o = (double) cell[b] / 4294967296.0 + (double) fixed[b] - (double) td;
    if (o > 0) acc[0] += o;
  } };
struct OpGather { Bins B; Cells C; const float *x, *y, *ex, *ey; float *fx, *fy;
  E8_HD void operator()(i64 i) const {
    const float cx = (x[i] - B.lx) / B.bw, cy = (y[i] - B.ly) / B.bh;
    const float hw = C.w[i] / B.bw * 0.5f, hh = C.h[i] / B.bh * 0.5f;
    const int x0 = bin_lo(cx - hw, B.nx), x1 = bin_lo(cx + hw, B.nx), y0 = bin_lo(cy - hh, B.ny), y1 = bin_lo(cy + hh, B.ny);
    float sx = 0, sy = 0;
    for (int b = y0; b <= y1; ++b) {
      const float oy = bin_cover(cy, hh, b) * C.scale[i];
      for (int a = x0; a <= x1; ++a) {
        const float q = bin_cover(cx, hw, a) * oy;
        const i64 k = (i64) b * B.nx + a;
        sx += q * ex[k]; sy += q * ey[k];
      }
    }
    fx[i] = sx; fy[i] = sy;
  } };

// ---------------------------------------------------------------- cosine / sine transforms (two rows per complex FFT)
// Forward: C[k] = sum_n x[n] cos(pi k (2n+1) / 2N). Synthesis: y[n] = sum_k b[k] cos(...) or sum_k b[k] sin(...).
struct OpDctPack { int lg; const float* in; c2* z;                       // item = pair * N + n
  E8_HD c2 at(i64 i) const {
    const int N = 1 << lg, n = (int) (i & (N - 1)); const i64 r = (i >> lg) * 2;
    const int s = n < N / 2 ? 2 * n : 2 * (N - 1 - n) + 1;
    return c2{in[r * N + s], in[(r + 1) * N + s]};
  }
  E8_HD void operator()(i64 i) const { z[i] = at(i); } };
struct OpFft { int lg, lp, sgn; const c2 *in, *tw; c2* out;              // Stockham radix 2; item = pair * N/2 + j
  E8_HD void operator()(i64 i) const {
    const int H = 1 << (lg - 1), j = (int) (i & (H - 1)), p = 1 << lp, k = j & (p - 1);
    const i64 base = (i >> (lg - 1)) << lg;
    const c2 a = in[base + j], b0 = in[base + j + H], w = tw[k << (lg - 1 - lp)];
    const float wi = sgn < 0 ? -w.im : w.im;
    const float br = b0.re * w.re - b0.im * wi, bi = b0.re * wi + b0.im * w.re;
    const i64 o = base + ((j - k) << 1) + k;
    out[o].re = a.re + br; out[o].im = a.im + bi; out[o + p].re = a.re - br; out[o + p].im = a.im - bi;
  } };
struct OpDctPost { int lg; const c2 *z, *ph; float* out;                 // ph[k] = (cos, sin)(pi k / 2N)
  E8_HD void calc(i64 i, float& v1, float& v2) const {
    const int N = 1 << lg, k = (int) (i & (N - 1)); const i64 base = i - k;
    const c2 a = z[i], b = z[base + ((N - k) & (N - 1))];
    const float r1 = 0.5f * (a.re + b.re), i1 = 0.5f * (a.im - b.im), r2 = 0.5f * (a.im + b.im), i2 = 0.5f * (b.re - a.re);
    v1 = ph[k].re * r1 + ph[k].im * i1; v2 = ph[k].re * r2 + ph[k].im * i2;
  }
  E8_HD void operator()(i64 i) const {
    const int N = 1 << lg, k = (int) (i & (N - 1)); const i64 r = (i >> lg) * 2; float v1, v2; calc(i, v1, v2);
    out[r * N + k] = v1; out[(r + 1) * N + k] = v2;
  } };
struct OpSynPre { int lg; bool sine; const float* in; const c2* ph; c2* z;
  E8_HD float coef(const float* b, int k, int N) const {                 // C[k]; C[N] = 0
    if (k == N) return 0.0f;
    if (sine) return k == 0 ? 0.0f : 0.5f * b[N - k];
    return k == 0 ? b[0] : 0.5f * b[k];
  }
  E8_HD c2 at(i64 i) const {
    const int N = 1 << lg, k = (int) (i & (N - 1)); const i64 r = (i >> lg) * 2;
    const float *b1 = in + r * N, *b2 = b1 + N;
    const float c = ph[k].re, s = ph[k].im;
    const float p1 = coef(b1, k, N), q1 = coef(b1, N - k, N), p2 = coef(b2, k, N), q2 = coef(b2, N - k, N);
    const float r1 = c * p1 + s * q1, i1 = s * p1 - c * q1, r2 = c * p2 + s * q2, i2 = s * p2 - c * q2;
    return c2{r1 - i2, i1 + r2};
  }
  E8_HD void operator()(i64 i) const { z[i] = at(i); } };
struct OpSynPost { int lg; bool sine; const c2* z; float* out;
  E8_HD void operator()(i64 i) const {
    const int N = 1 << lg, n = (int) (i & (N - 1)); const i64 base = i - n, r = (i >> lg) * 2;
    const c2 v = z[base + ((n & 1) ? N - 1 - (n >> 1) : (n >> 1))];
    const bool neg = sine && (n & 1);
    out[r * N + n] = neg ? -v.re : v.re; out[(r + 1) * N + n] = neg ? -v.im : v.im;
  } };
struct OpTranspose { int rows, cols; const float* in; float* out;        // in: rows x cols, out: cols x rows
  E8_HD void operator()(i64 i) const { const i64 c = i / rows, r = i % rows; out[i] = in[r * cols + c]; } };
// a[u * ny + v] = forward sums -> field coefficients. mode 0: potential, 1: E_x, 2: E_y
struct OpPoisson { int nx, ny, mode; const float *a, *wx, *wy; float* out;
  E8_HD void operator()(i64 i) const {
    const int u = (int) (i / ny), v = (int) (i % ny);
    if (u == 0 && v == 0) { out[i] = 0.0f; return; }
    const float c = a[i] * (u ? 2.0f : 1.0f) * (v ? 2.0f : 1.0f) / ((float) nx * (float) ny);
    const float phi = c / (wx[u] * wx[u] + wy[v] * wy[v]);
    out[i] = mode == 0 ? phi : mode == 1 ? phi * wx[u] : phi * wy[v];
  } };

// ---------------------------------------------------------------- Nesterov updates
struct Clamp { float lx, ly, ux, uy; const float *w, *h;                 // keep the density box inside the core
  E8_HD float cx(float v, i64 i) const { return fmax2(lx + 0.5f * w[i], fmin2(v, ux - 0.5f * w[i])); }
  E8_HD float cy(float v, i64 i) const { return fmax2(ly + 0.5f * h[i], fmin2(v, uy - 0.5f * h[i])); } };
struct OpGrad { float lambda; const float *wx, *wy, *dx, *dy, *npin, *area; float *gx, *gy;   // preconditioned
  E8_HD void operator()(i64 i) const {
    const float p = fmax2(1.0f, npin[i] + lambda * area[i]);
    gx[i] = (wx[i] + lambda * dx[i]) / p; gy[i] = (wy[i] + lambda * dy[i]) / p;
  } };
struct OpStep { Clamp C; float a; const float *x, *y, *gx, *gy; float *ox, *oy;                // o = x + a g, clamped
  E8_HD void operator()(i64 i) const { ox[i] = C.cx(x[i] + a * gx[i], i); oy[i] = C.cy(y[i] + a * gy[i], i); } };
struct OpMomentum { Clamp C; float a, coef; const float *sx, *sy, *gx, *gy, *cx, *cy; float *nx, *ny, *vx, *vy;
  E8_HD void operator()(i64 i) const {
    const float px = sx[i] + a * gx[i], py = sy[i] + a * gy[i];
    nx[i] = C.cx(px, i); ny[i] = C.cy(py, i);
    vx[i] = C.cx(px + coef * (px - cx[i]), i); vy[i] = C.cy(py + coef * (py - cy[i]), i);
  } };
struct RedDist2 { const float *ax, *ay, *bx, *by, *gx, *gy, *hx, *hy;
  E8_HD void operator()(i64 i, double* acc) const {
    double a = (double) ax[i] - bx[i], b = (double) ay[i] - by[i]; acc[0] += a * a + b * b;
    a = (double) gx[i] - hx[i]; b = (double) gy[i] - hy[i]; acc[1] += a * a + b * b;
  } };

}  // namespace e8
