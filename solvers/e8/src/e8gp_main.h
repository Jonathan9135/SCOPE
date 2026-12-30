// e8gp_main.h -- the E8 placement program; one source, compiled once per arm (e8gp_cpu.cpp, e8gp_cuda.cu).
// exit status: 0 done, 1 failed or diverged, 2 usage / input, 3 CUDA unavailable (never a silent fallback)
#pragma once
#include <cinttypes>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include "e8_initial.h"
#include "e8_legal.h"
#include "e8_nesterov.h"
#ifndef E8_FLAGS
#define E8_FLAGS "unknown"
#endif
namespace e8 {
struct Args { std::string in, out, dump, arm; GpuOpt gpu; int threads = 1, device = 0; bool skip_ip = false, skip_gp = false, legal = true; InitialOptions ip; GpOptions gp; };
inline int usage(const char* m) {
  std::fprintf(stderr, "e8gp: %s\nusage: e8gp_{cpu,cuda} --in X.e8n --out DIR --arm cpu|cuda [--seed N] [--threads N] [--device N] [--overflow F]\n"
               "  [--max-iter N] [--bins N] [--ip-iters N] [--no-ip] [--no-gp] [--no-legal] [--dump FILE]\n"
               "  CUDA arm only: [--gpu-opt none|all|all+long|all+long+fold|all+long+fold+graph|final[+batch][+fuse]] [--gpu-poll N] [--profile]   (profile: time per kernel, runs slower)\n", m);
  return 2;
}
inline void hexarr(std::ofstream& f, const char* name, const std::vector<float>& v) { f << name << " " << v.size() << "\n" << std::hexfloat; for (float x : v) f << x << "\n"; f << std::defaultfloat; }

inline int run(int argc, char** argv) {
  const double T0 = now_ms(); Args a; bool gpu_set = false;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto val = [&]() -> std::string { if (i + 1 >= argc) throw std::invalid_argument(k + " needs a value"); return argv[++i]; };
    try {
      if (k == "--in") a.in = val(); else if (k == "--out") a.out = val(); else if (k == "--arm") a.arm = val(); else if (k == "--dump") a.dump = val();
      else if (k == "--seed") a.gp.seed = std::stoull(val()); else if (k == "--threads") a.threads = std::stoi(val()); else if (k == "--device") a.device = std::stoi(val());
      else if (k == "--overflow") a.gp.overflow = std::stod(val()); else if (k == "--max-iter") a.gp.max_iter = std::stoi(val()); else if (k == "--bins") a.gp.bins = std::stoi(val());
      else if (k == "--gpu-opt") { const GpuOpt g = parse_gpu_opt(val()); a.gpu.graph = g.graph; a.gpu.fold = g.fold; a.gpu.longnets = g.longnets; a.gpu.fin = g.fin; a.gpu.batch = g.batch; a.gpu.fuse = g.fuse; gpu_set = true; }
      else if (k == "--gpu-poll") { a.gpu.poll = std::stoi(val()); gpu_set = true; if (a.gpu.poll < 1) throw std::invalid_argument("at least 1"); } else if (k == "--profile") { a.gpu.profile = true; gpu_set = true; }
      else if (k == "--ip-iters") a.ip.max_iter = std::stoi(val()); else if (k == "--no-ip") a.skip_ip = true; else if (k == "--no-gp") a.skip_gp = true; else if (k == "--no-legal") a.legal = false;
      else return usage(("unknown option " + k).c_str());
    } catch (const std::invalid_argument& e) { return usage((k + ": " + e.what()).c_str()); } catch (const std::out_of_range&) { return usage((k + ": out of range").c_str()); }
  }
  if (a.in.empty() || a.out.empty()) return usage("--in and --out are required");
  if (a.arm != "cpu" && a.arm != "cuda") return usage("--arm cpu or --arm cuda is required");
  if ((a.arm == "cuda") != Backend::is_cuda()) {
    if (a.arm == "cuda") { std::fprintf(stderr, "e8gp: CUDA UNAVAILABLE: this binary was built without CUDA; build with nvcc (build.sh cuda). Nothing was run.\n"); return 3; }
    return usage("--arm cpu needs the CPU binary");
  }
  if (gpu_set && a.arm != "cuda") return usage("--gpu-opt, --gpu-poll and --profile need --arm cuda");
  Netlist d; try { d = read_netlist(a.in); } catch (const std::exception& e) { std::fprintf(stderr, "e8gp: %s\n", e.what()); return 2; }
  const double T1 = now_ms();
  std::vector<int> slot(d.n(), -1), mov; for (int i = 0; i < d.n(); ++i) if (!d.fixed[i]) { slot[i] = (int) mov.size(); mov.push_back(i); }
  Backend be(a.threads, a.device); be.opt = a.gpu;
  int max_net = 0, max_cell = 0; { std::vector<int> pc(d.n(), 0); for (int e = 0; e < d.nets(); ++e) max_net = std::max(max_net, d.net_ptr[e + 1] - d.net_ptr[e]); for (int q = 0; q < d.pins(); ++q) if (d.pin_inst[q] >= 0 && !d.fixed[d.pin_inst[q]]) max_cell = std::max(max_cell, ++pc[d.pin_inst[q]]); }
  const double T2 = now_ms();
  std::vector<int> cx, cy; for (int i : mov) { cx.push_back(d.x0[i] + d.w[i] / 2); cy.push_back(d.y0[i] + d.h[i] / 2); }
  InitialResult ip; GpResult gp;
  if (!a.skip_ip) ip = initial_place(be, d, slot, cx, cy, a.ip);
  be.sync(); const double T3 = now_ms(); const Transfer trip = be.tr;
  std::vector<float> fx(cx.begin(), cx.end()), fy(cy.begin(), cy.end());
  std::string devinfo;
  {
    Nesterov<Backend> G(be, d, slot, mov, cx, cy, a.gp);
    if (!a.dump.empty()) {                                        // operator dump at the start point, for the checker
      std::ofstream f(a.dump); be.to_dev(G.cur.x, G.hx.data(), G.n); be.to_dev(G.cur.y, G.hy.data(), G.n);
      be.parfor(G.n, OpStep{G.K, 0.0f, G.cur.x, G.cur.y, G.cur.gx, G.cur.gy, G.cur.x, G.cur.y});
      G.density(G.cur.x, G.cur.y); const double ov = G.overflow(); G.gamma(ov); if (a.gpu.fuse) G.gradient(G.cur); else { G.field(G.cur.x, G.cur.y); G.wirelength(G.cur.x, G.cur.y); }
      const double h = G.hpwl(G.cur.x, G.cur.y);
      f << "n_real " << G.n_real << "\nn " << G.n << "\nnx " << G.nx << "\nny " << G.ny << "\n" << std::hexfloat << "overflow " << ov << "\nhpwl " << h << "\ngamma_inv " << G.g_inv << "\nmovable_area " << G.movable_area << "\n" << std::defaultfloat;
      auto put = [&](const char* nm, const float* p, i64 m) { std::vector<float> v((size_t) m); be.to_host(v.data(), p, m); hexarr(f, nm, v); };
      hexarr(f, "sx0", std::vector<float>(cx.begin(), cx.end())); hexarr(f, "sy0", std::vector<float>(cy.begin(), cy.end()));
      put("x", G.cur.x, G.n); put("y", G.cur.y, G.n); put("dw", G.C.w, G.n); put("dh", G.C.h, G.n); put("ds", G.C.scale, G.n); put("fixed", G.fixed_map, G.nb); put("rho", G.rho, G.nb);
      put("ex", G.ex, G.nb); put("ey", G.ey, G.nb); put("wfx", G.wfx, G.n); put("wfy", G.wfy, G.n); put("dfx", G.dfx, G.n); put("dfy", G.dfy, G.n);
      G.synth(0, G.t2); put("psi", G.t2, G.nb);
      // first quadratic system of the initial placement at the integer start positions
      std::vector<int> pc(d.pins()); const PinView P{d, slot, cx, cy}; HostCsr A;
      for (int ax = 0; ax < 2; ++ax) { for (int k = 0; k < d.pins(); ++k) pc[k] = ax ? P.y(k) : P.x(k); assemble_axis(d, slot, ax ? cy : cx, pc, (int) mov.size(), a.ip, A);
        f << (ax ? "Ay " : "Ax ") << A.idx.size() << "\n" << std::hexfloat; for (int i = 0; i + 1 < (int) A.ptr.size(); ++i) for (int k = A.ptr[i]; k < A.ptr[i + 1]; ++k) f << i << " " << A.idx[k] << " " << A.val[k] << "\n"; f << std::defaultfloat;
        hexarr(f, ax ? "by" : "bx", A.rhs); }
    }
    if (!a.skip_gp) { gp = G.run(); fx.assign(G.hx.begin(), G.hx.begin() + G.n_real); fy.assign(G.hy.begin(), G.hy.begin() + G.n_real); }
    be.sync(); devinfo = be.info();
  }
  const double T4 = now_ms(); Transfer tr = be.tr;
  std::vector<int> x(mov.size()), y(mov.size());
  bool finite = true; for (size_t i = 0; i < mov.size(); ++i) { if (!std::isfinite(fx[i]) || !std::isfinite(fy[i])) { finite = false; break; } cx[i] = (int) std::lround(fx[i]); cy[i] = (int) std::lround(fy[i]); x[i] = cx[i] - d.w[mov[i]] / 2; y[i] = cy[i] - d.h[mov[i]] / 2; }
  const i64 hg = finite ? hpwl_int(d, PinView{d, slot, cx, cy}) : -1; i64 hl = -1; LegalResult L;
  auto write_pl = [&](const std::string& f) { std::ofstream o(f); o << "E8PL 1\n" << mov.size() << "\n"; for (size_t i = 0; i < mov.size(); ++i) o << x[i] << " " << y[i] << " " << d.name[mov[i]] << "\n"; o.close(); if (!o) throw std::runtime_error("cannot write " + f); };
  if (finite) write_pl(a.out + "/global.e8pl");
  const double T5 = now_ms();
  if (finite && a.legal && !gp.diverged) { L = legalize(d, mov, x, y); if (L.ran && !L.failed) { for (size_t i = 0; i < mov.size(); ++i) { cx[i] = x[i] + d.w[mov[i]] / 2; cy[i] = y[i] + d.h[mov[i]] / 2; } hl = hpwl_int(d, PinView{d, slot, cx, cy}); } if (L.ran) write_pl(a.out + "/legal.e8pl"); }
  const double T6 = now_ms();
  { std::ofstream f(a.out + "/traj.csv"); f << "iter,hpwl,overflow,step,lambda,gamma_inv,backtracks\n" << std::hexfloat; for (auto& r : gp.log) f << r.it << "," << r.hpwl << "," << r.overflow << "," << r.step << "," << r.lambda << "," << r.gamma_inv << "," << r.backtracks << "\n";
    f << std::defaultfloat; if (!f) throw std::runtime_error("cannot write " + a.out); }
  { std::ofstream f(a.out + "/ip.csv"); f << "round,axis,nnz,solver_iters,error,true_residual,restarts\n"; for (auto& r : ip.solves) f << r.iter << "," << r.axis << "," << r.nnz << "," << r.iters << "," << std::hexfloat << r.error << "," << r.true_residual << std::defaultfloat << "," << r.restarts << "\n"; }
  const bool ok = finite && !gp.diverged && (a.skip_gp || gp.converged);
  double tr_max = 0; for (auto& r : ip.solves) tr_max = std::max(tr_max, r.true_residual);
  std::ostringstream j; j.precision(17);
  j << "{\"program\": \"e8gp\", \"arm\": \"" << a.arm << "\", \"backend\": \"" << Backend::kind() << "\", \"build_flags\": \"" << E8_FLAGS << "\", \"backend_info\": " << devinfo
    << ",\n \"seed\": " << a.gp.seed << ", \"target_overflow\": " << a.gp.overflow << ", \"target_density\": " << d.density << ", \"max_iter\": " << a.gp.max_iter << ", \"ip_rounds_max\": " << (a.skip_ip ? 0 : a.ip.max_iter)
    << ",\n \"instances\": " << d.n() << ", \"movable\": " << mov.size() << ", \"nets\": " << d.nets() << ", \"pins\": " << d.pins() << ", \"fillers\": " << gp.fillers << ", \"bins\": [" << gp.nx << ", " << gp.ny << "]"
    << ",\n \"status\": \"" << (ok ? "ok" : gp.diverged || !finite ? "diverged" : "max_iter") << "\""
    << ",\n \"ip\": {\"rounds\": " << ip.iters << ", \"converged\": " << (ip.converged ? "true" : "false") << ", \"hpwl\": " << ip.final_hpwl << ", \"max_true_residual\": " << tr_max << "}"
    << ",\n \"gp\": {\"iterations\": " << gp.iters << ", \"converged\": " << (gp.converged ? "true" : "false") << ", \"hpwl\": " << gp.hpwl << ", \"overflow\": " << gp.overflow << ", \"hpwl_int\": " << hg << "}"
    << ",\n \"legal\": {\"ran\": " << (L.ran ? "true" : "false") << ", \"why\": \"" << L.why << "\", \"failed_cells\": " << L.failed << ", \"hpwl\": " << hl << ", \"avg_disp\": " << L.avg_disp << ", \"max_disp\": " << L.max_disp << "}"
    << ",\n \"ms\": {\"read\": " << T1 - T0 << ", \"device_init\": " << T2 - T1 << ", \"ip\": " << T3 - T2 << ", \"ip_assemble_host\": " << ip.assemble_ms << ", \"ip_solve\": " << ip.solve_ms << ", \"gp\": " << T4 - T3 << ", \"gp_setup\": " << gp.setup_ms << ", \"gp_loop\": " << gp.loop_ms
    << ", \"write_global\": " << T5 - T4 << ", \"legalize\": " << T6 - T5 << ", \"total\": " << now_ms() - T0 << "}"
    << ",\n \"transfer\": {\"ip_h2d_ms\": " << trip.h2d_ms << ", \"ip_d2h_ms\": " << trip.d2h_ms << ", \"h2d_ms\": " << tr.h2d_ms << ", \"d2h_ms\": " << tr.d2h_ms << ", \"wait_ms\": " << tr.wait_ms << ", \"h2d_bytes\": " << tr.h2d_bytes << ", \"d2h_bytes\": " << tr.d2h_bytes
    << ", \"h2d_calls\": " << tr.h2d_calls << ", \"d2h_calls\": " << tr.d2h_calls
    << ", \"kernels\": " << tr.kernels << ", \"syncs\": " << tr.syncs << ", \"ip_d2h_calls\": " << trip.d2h_calls << ", \"ip_wait_ms\": " << trip.wait_ms << ", \"ip_kernels\": " << trip.kernels << ", \"ip_syncs\": " << trip.syncs << "}"
    << ",\n \"gpu_opt\": \"" << a.gpu.str() << "\", \"gpu_poll\": " << a.gpu.poll << ", \"profiled\": " << (a.gpu.profile ? "true" : "false") << be.graph_json()
    << ",\n \"longest\": {\"net_pins\": " << max_net << ", \"cell_pins\": " << max_cell << ", \"matrix_row\": " << ip.max_row << "}"
    << ",\n \"kernel_ms\": {" << be.profile() << "}}\n";
  std::ofstream f(a.out + "/result.json"); f << j.str(); f.close(); if (!f) throw std::runtime_error("cannot write " + a.out + "/result.json");
  std::printf("E8GP %s %s: ip %d rounds hpwl %lld; gp %d iterations hpwl %.0f overflow %.4f; legal hpwl %lld failed %d; %.1f ms\n", Backend::kind(), ok ? "ok" : "FAILED", ip.iters, (long long) ip.final_hpwl, gp.iters, gp.hpwl, gp.overflow, (long long) hl, L.failed, now_ms() - T0);
  return ok ? 0 : 1;
}
inline int main_guarded(int argc, char** argv) {
  try { return run(argc, argv); }
  catch (const CudaUnavailable& e) { std::fprintf(stderr, "e8gp: %s. Nothing was placed; there is no CPU fallback.\n", e.what()); return 3; }
  catch (const std::exception& e) { std::fprintf(stderr, "e8gp: FAILED: %s\n", e.what()); return 1; }
}
}  // namespace e8
