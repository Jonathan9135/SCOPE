// solver_bench.cu -- tier E1 offline solver experiment: the SAME Jacobi-preconditioned CG
// on CPU and on GPU, on dumped InitialPlace-style systems, with matched residuals.
//
//   GPU build (H20):  nvcc -O3 -std=c++17 -arch=sm_90 solver_bench.cu -o solver_bench
//   CPU-only build :  g++  -O3 -std=c++17 -x c++ -DNO_CUDA solver_bench.cu -o solver_bench_cpu
//   run: solver_bench --tol 1e-6 --maxit 5000 --warmup 3 --repeats 20 [--match cpu] SYS.csr ...
//
// Matched residual: both devices iterate until the recursive relative residual <= tol;
// afterwards the TRUE residual ||b-Ax||/||b|| of each solution is recomputed on the CPU in
// double and printed.  With --match cpu the GPU tolerance is set to the CPU's achieved true
// residual.  A run is "matched" only if both true residuals are <= the target (x1.05).
// Timing: CPU = steady_clock around the solve.  GPU = (a) solve-only CUDA events,
// (b) per-call wall incl. H2D of b/x0 and D2H of x, (c) cold first call incl. allocation and
// matrix upload, (d) context creation (cudaFree(0)) reported separately.
// Output: one JSON object per system on stdout.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

struct Csr { int64_t n = 0, nnz = 0; std::vector<int64_t> ptr; std::vector<int32_t> idx;
             std::vector<double> val, b, x0; };

static bool read_csr(const char* path, Csr& m) {
  FILE* f = std::fopen(path, "rb"); if (!f) return false;
  char magic[4]; bool ok = std::fread(magic, 1, 4, f) == 4 && !std::memcmp(magic, "CSR1", 4);
  ok = ok && std::fread(&m.n, 8, 1, f) == 1 && std::fread(&m.nnz, 8, 1, f) == 1;
  if (ok) { m.ptr.resize(m.n + 1); m.idx.resize(m.nnz); m.val.resize(m.nnz); m.b.resize(m.n); m.x0.resize(m.n);
    ok = std::fread(m.ptr.data(), 8, m.n + 1, f) == (size_t)(m.n + 1) && std::fread(m.idx.data(), 4, m.nnz, f) == (size_t)m.nnz &&
         std::fread(m.val.data(), 8, m.nnz, f) == (size_t)m.nnz && std::fread(m.b.data(), 8, m.n, f) == (size_t)m.n &&
         std::fread(m.x0.data(), 8, m.n, f) == (size_t)m.n; }
  std::fclose(f); return ok;
}
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void spmv_cpu(const Csr& m, const double* x, double* y) {
  for (int64_t i = 0; i < m.n; ++i) { double s = 0; for (int64_t k = m.ptr[i]; k < m.ptr[i + 1]; ++k) s += m.val[k] * x[m.idx[k]]; y[i] = s; }
}
static double dot(const double* a, const double* b, int64_t n) { double s = 0; for (int64_t i = 0; i < n; ++i) s += a[i] * b[i]; return s; }
static std::vector<double> diag_of(const Csr& m) {
  std::vector<double> d(m.n, 0.0);
  for (int64_t i = 0; i < m.n; ++i) for (int64_t k = m.ptr[i]; k < m.ptr[i + 1]; ++k) if (m.idx[k] == i) d[i] += m.val[k];
  return d;
}
static double true_rel_residual(const Csr& m, const std::vector<double>& x) {
  std::vector<double> ax(m.n); spmv_cpu(m, x.data(), ax.data());
  double r = 0, nb = 0; for (int64_t i = 0; i < m.n; ++i) { double t = m.b[i] - ax[i]; r += t * t; nb += m.b[i] * m.b[i]; }
  return std::sqrt(r) / (nb > 0 ? std::sqrt(nb) : 1.0);
}

// Jacobi-PCG, identical arithmetic order on both devices except reductions.
static int pcg_cpu(const Csr& m, const std::vector<double>& dinv, double tol, int maxit, std::vector<double>& x) {
  int64_t n = m.n; x = m.x0; std::vector<double> r(n), z(n), p(n), ap(n);
  spmv_cpu(m, x.data(), ap.data());
  for (int64_t i = 0; i < n; ++i) { r[i] = m.b[i] - ap[i]; z[i] = r[i] * dinv[i]; p[i] = z[i]; }
  double rz = dot(r.data(), z.data(), n), nb = std::sqrt(dot(m.b.data(), m.b.data(), n)); if (nb == 0) nb = 1;
  for (int it = 0; it < maxit; ++it) {
    if (std::sqrt(dot(r.data(), r.data(), n)) / nb <= tol) return it;
    spmv_cpu(m, p.data(), ap.data()); double alpha = rz / dot(p.data(), ap.data(), n);
    for (int64_t i = 0; i < n; ++i) { x[i] += alpha * p[i]; r[i] -= alpha * ap[i]; z[i] = r[i] * dinv[i]; }
    double rz2 = dot(r.data(), z.data(), n), beta = rz2 / rz; rz = rz2;
    for (int64_t i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
  }
  return maxit;
}

#ifndef NO_CUDA
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(3); } } while (0)
__global__ void k_spmv(int64_t n, const int64_t* ptr, const int32_t* idx, const double* val, const double* x, double* y) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; if (i >= n) return;
  double s = 0; for (int64_t k = ptr[i]; k < ptr[i + 1]; ++k) s += val[k] * x[idx[k]]; y[i] = s;
}
__global__ void k_dot(int64_t n, const double* a, const double* b, double* out) {
  __shared__ double sh[256]; double s = 0;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) s += a[i] * b[i];
  sh[threadIdx.x] = s; __syncthreads();
  for (int w = blockDim.x / 2; w > 0; w >>= 1) { if (threadIdx.x < w) sh[threadIdx.x] += sh[threadIdx.x + w]; __syncthreads(); }
  if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}
__global__ void k_init(int64_t n, const double* b, const double* ap, const double* dinv, double* r, double* z, double* p) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; if (i >= n) return;
  r[i] = b[i] - ap[i]; z[i] = r[i] * dinv[i]; p[i] = z[i];
}
__global__ void k_update(int64_t n, double alpha, const double* p, const double* ap, const double* dinv, double* x, double* r, double* z) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; if (i >= n) return;
  x[i] += alpha * p[i]; r[i] -= alpha * ap[i]; z[i] = r[i] * dinv[i];
}
__global__ void k_pupd(int64_t n, double beta, const double* z, double* p) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; if (i >= n) return; p[i] = z[i] + beta * p[i];
}
struct Gpu { int64_t n; int64_t *ptr; int32_t *idx; double *val, *b, *x, *r, *z, *p, *ap, *dinv, *red; };
static double gdot(Gpu& g, const double* a, const double* b) {
  CK(cudaMemset(g.red, 0, sizeof(double))); k_dot<<<256, 256>>>(g.n, a, b, g.red);
  double h; CK(cudaMemcpy(&h, g.red, sizeof(double), cudaMemcpyDeviceToHost)); return h;
}
__device__ void reduceWarp(double v,double* out){
 for(int w=16;w;w>>=1)v+=__shfl_down_sync(0xffffffff,v,w);
 if((threadIdx.x&31)==0)atomicAdd(out,v);
}
__global__ void product(Gpu g){
 int i=blockIdx.x*blockDim.x+threadIdx.x;double sum=0;
 if(g.red[6])return;
 if(i<g.n){for(int64_t j=g.ptr[i];j<g.ptr[i+1];j++)sum+=g.val[j]*g.p[g.idx[j]];
 g.ap[i]=sum;sum*=g.p[i];}
 reduceWarp(sum,g.red+1);
}
__global__ void stepA(Gpu g){
 int i=blockIdx.x*blockDim.x+threadIdx.x;double *s=g.red;
 if(s[6])return;
 double r=0,z=0;
 if(i<g.n){double a=s[0]/s[1];g.x[i]+=a*g.p[i];r=g.r[i]-a*g.ap[i];z=r*g.dinv[i];g.r[i]=r;g.z[i]=z;}
 reduceWarp(r*z,s+2);reduceWarp(r*r,s+3);
}
__global__ void stepB(Gpu g){
 int i=blockIdx.x*blockDim.x+threadIdx.x;double *s=g.red;
 if(i>=g.n||s[6])return;
 g.p[i]=g.z[i]+(s[2]/s[0])*g.p[i];
}
__global__ void finishStep(double*s){
 if(s[6])return;
 s[0]=s[2];s[1]=0;s[2]=0;s[5]+=1;
 if(s[3]<=s[4])s[6]=1; s[3]=0;
}
static cudaGraphExec_t plan=nullptr;
static void graph_solve(Gpu& g,int maxit,double rz,double nb,double tol,int& it){
 double h[7]={rz,0,0,0,tol*tol*nb*nb,0,0};
 h[6]=(gdot(g,g.r,g.r)<=h[4]);
 CK(cudaMemcpy(g.red,h,sizeof h,cudaMemcpyHostToDevice));
 const int gs=(g.n+255)/256;
 if(!plan){
  cudaStream_t q;cudaGraph_t graph;CK(cudaStreamCreateWithFlags(&q,cudaStreamNonBlocking));
  CK(cudaStreamBeginCapture(q,cudaStreamCaptureModeGlobal));
  for(int j=0;j<8;j++){
   product<<<gs,256,0,q>>>(g);stepA<<<gs,256,0,q>>>(g);stepB<<<gs,256,0,q>>>(g);finishStep<<<1,1,0,q>>>(g.red);
  }
  CK(cudaStreamEndCapture(q,&graph));CK(cudaGraphInstantiate(&plan,graph,0));
  CK(cudaGraphDestroy(graph));CK(cudaStreamDestroy(q));
 }
 if(maxit%8!=0)std::exit(9);
 while(!h[6]&&h[5]<maxit){CK(cudaGraphLaunch(plan,0));CK(cudaMemcpy(h,g.red,sizeof h,cudaMemcpyDeviceToHost));}
 it=int(h[5]);
}
static void gpu_alloc(Gpu& g, const Csr& m, const std::vector<double>& dinv) {
  g.n = m.n;
  CK(cudaMalloc(&g.ptr, 8 * (m.n + 1))); CK(cudaMalloc(&g.idx, 4 * m.nnz)); CK(cudaMalloc(&g.val, 8 * m.nnz));
  for (double** q : {&g.b, &g.x, &g.r, &g.z, &g.p, &g.ap, &g.dinv}) CK(cudaMalloc(q, 8 * m.n));
  CK(cudaMalloc(&g.red, 7*sizeof(double)));
  CK(cudaMemcpy(g.ptr, m.ptr.data(), 8 * (m.n + 1), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(g.idx, m.idx.data(), 4 * m.nnz, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(g.val, m.val.data(), 8 * m.nnz, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(g.dinv, dinv.data(), 8 * m.n, cudaMemcpyHostToDevice));
}
static void gpu_free(Gpu& g) { for (void* q : {(void*)g.ptr, (void*)g.idx, (void*)g.val, (void*)g.b, (void*)g.x, (void*)g.r,
                                               (void*)g.z, (void*)g.p, (void*)g.ap, (void*)g.dinv, (void*)g.red}) cudaFree(q); }
// returns iterations; solve_ms = CUDA-event time of the iteration loop only
static int pcg_gpu(Gpu& g, const Csr& m, double tol, int maxit, std::vector<double>& x, float& solve_ms) {
  int64_t n = m.n; int bs = 256; int64_t gs = (n + bs - 1) / bs;
  CK(cudaMemcpy(g.b, m.b.data(), 8 * n, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(g.x, m.x0.data(), 8 * n, cudaMemcpyHostToDevice));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventRecord(e0));
  k_spmv<<<gs, bs>>>(n, g.ptr, g.idx, g.val, g.x, g.ap); k_init<<<gs, bs>>>(n, g.b, g.ap, g.dinv, g.r, g.z, g.p);
  double rz = gdot(g, g.r, g.z), nb = std::sqrt(gdot(g, g.b, g.b)); if (nb == 0) nb = 1;
  int it = 0;
  graph_solve(g,maxit,rz,nb,tol,it);
  CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&solve_ms, e0, e1));
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  x.resize(n); CK(cudaMemcpy(x.data(), g.x, 8 * n, cudaMemcpyDeviceToHost));
  return it;
}
#endif

static void stats(std::vector<double> v, double& med, double& mn, double& mx) {
  std::sort(v.begin(), v.end()); mn = v.front(); mx = v.back();
  med = v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

int main(int argc, char** argv) {
  double tol = 1e-6; int maxit = 5000, warmup = 3, repeats = 20; bool match_cpu = false; std::vector<const char*> files;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--tol") tol = std::atof(argv[++i]); else if (a == "--maxit") maxit = std::atoi(argv[++i]);
    else if (a == "--warmup") warmup = std::atoi(argv[++i]); else if (a == "--repeats") repeats = std::atoi(argv[++i]);
    else if (a == "--match") match_cpu = std::string(argv[++i]) == "cpu"; else files.push_back(argv[i]);
  }
  if (files.empty()) { std::fprintf(stderr, "usage: solver_bench [--tol T] [--maxit N] [--warmup W] [--repeats R] [--match cpu] SYS.csr...\n"); return 2; }
  double ctx_ms = -1;
#ifndef NO_CUDA
  { double t0 = now_s(); CK(cudaFree(0)); ctx_ms = 1e3 * (now_s() - t0); }
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("{\"device\":\"%s\",\"sm\":\"%d.%d\",\"context_create_ms\":%.3f}\n", prop.name, prop.major, prop.minor, ctx_ms);
#else
  std::printf("{\"device\":\"cpu-only build (NO_CUDA)\",\"context_create_ms\":null}\n");
#endif
  for (const char* path : files) {
    Csr m; if (!read_csr(path, m)) { std::printf("{\"file\":\"%s\",\"error\":\"unreadable\"}\n", path); continue; }
    std::vector<double> d = diag_of(m), dinv(m.n); bool spd_diag = true;
    for (int64_t i = 0; i < m.n; ++i) { if (!(d[i] > 0)) spd_diag = false; dinv[i] = d[i] > 0 ? 1.0 / d[i] : 1.0; }
    std::vector<double> xc; std::vector<double> tc; int itc = 0;
    for (int r = 0; r < warmup + repeats; ++r) { double t0 = now_s(); itc = pcg_cpu(m, dinv, tol, maxit, xc); double t = now_s() - t0; if (r >= warmup) tc.push_back(1e3 * t); }
    double res_c = true_rel_residual(m, xc), cmed, cmin, cmax; stats(tc, cmed, cmin, cmax);
    std::printf("{\"file\":\"%s\",\"n\":%lld,\"nnz\":%lld,\"positive_diag\":%s,\"target_tol\":%.3e,"
                "\"cpu\":{\"iters\":%d,\"true_rel_residual\":%.3e,\"ms_median\":%.4f,\"ms_min\":%.4f,\"ms_max\":%.4f,\"repeats\":%d}",
                path, (long long)m.n, (long long)m.nnz, spd_diag ? "true" : "false", tol, itc, res_c, cmed, cmin, cmax, repeats);
#ifndef NO_CUDA
    double gtol = match_cpu ? std::min(tol, res_c) : tol;
    Gpu g; double c0 = now_s(); gpu_alloc(g, m, dinv); std::vector<double> xg; float sms = 0;
    int itg = pcg_gpu(g, m, gtol, maxit, xg, sms); double cold_ms = 1e3 * (now_s() - c0);
    std::vector<double> tw, ts;
    for (int r = 0; r < warmup + repeats; ++r) { double t0 = now_s(); itg = pcg_gpu(g, m, gtol, maxit, xg, sms); double t = now_s() - t0;
      if (!(true_rel_residual(m,xg)<=tol)) std::exit(7); if (r >= warmup) { tw.push_back(1e3 * t); ts.push_back(sms); } }
    CK(cudaGraphExecDestroy(plan)); plan=nullptr; gpu_free(g);
    double res_g = true_rel_residual(m, xg), wmed, wmin, wmax, smed, smin, smax; stats(tw, wmed, wmin, wmax); stats(ts, smed, smin, smax);
    double target = match_cpu ? std::max(gtol, res_c) : tol;
    bool matched = res_c <= 1.05 * target && res_g <= 1.05 * target;
    double dx = 0, nx = 0; for (int64_t i = 0; i < m.n; ++i) { dx += (xc[i] - xg[i]) * (xc[i] - xg[i]); nx += xc[i] * xc[i]; }
    std::printf(",\"gpu\":{\"tol_used\":%.3e,\"iters\":%d,\"true_rel_residual\":%.3e,\"wall_ms_median\":%.4f,\"wall_ms_min\":%.4f,"
                "\"wall_ms_max\":%.4f,\"solve_event_ms_median\":%.4f,\"cold_first_call_ms\":%.4f,\"repeats\":%d},"
                "\"matched_residual\":%s,\"rel_l2_cpu_vs_gpu\":%.3e,\"speedup_wall_median\":%.4f,\"speedup_solve_event_median\":%.4f}\n",
                gtol, itg, res_g, wmed, wmin, wmax, smed, cold_ms, repeats, matched ? "true" : "false",
                std::sqrt(dx / (nx > 0 ? nx : 1)), cmed / wmed, cmed / smed);
#else
    std::printf(",\"gpu\":null,\"matched_residual\":%s}\n", res_c <= 1.05 * tol ? "\"cpu-only\"" : "false");
    (void)match_cpu; (void)ctx_ms;
#endif
    std::fflush(stdout);
  }
  return 0;
}
