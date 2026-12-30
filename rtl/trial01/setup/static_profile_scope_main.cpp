// gridsim_main.cpp -- C++20 driver of the LOCAL multi-NSM grid harness (pace/gridsim). NOT atom13's grid.cpp.
//
// Runs a PLAN: a sequence of grids, each launching W <= NSM CTAs (one per NSM, CTA n on NSM n) of a
// synthetic program, on NSM copies of nsm_full that are reset ONCE at time 0 (so per-NSM controller state
// carries across grids, as on the real grid; --reset-each-grid is a negative test that breaks this).
//
// Global memory model (shared by all NSMs, 16 MiB, word i initialised to h(i) = i*0x9E3779B1+0x01234567):
//   * per-NSM latency sequence exactly like tb/tb_grid_async.sv's gmem_model_g: an LFSR restarted at
//     every grid with seed (plan seed, NSM index), so the k-th transaction of a CTA has the same latency
//     in every configuration (matched timing);
//   * shared bandwidth: at most bw acks per cycle over all NSMs (0 = unlimited), round-robin;
//   * protocol checks: request and sidebands stable until ack, aligned, in range, no local/atomic traffic.
//
// Plan file (text):   grid prog=<hex> nt=<threads> ncomp=<threads with a compute word> smem=<bytes>
//                          stride=<regs/thread> ctas=<W> ctaid0=<n> lat=<min>:<max> bw=<n> seed=<n>
//                          outs=<comp_base>,<sum_base> shape=<name>
// Output: out.bin = per CTA in launch order: ncomp words at comp_base+4*(ctaid*ncomp+t), then nt words at
// sum_base+4*(ctaid*nt+t). Before each grid those words are poisoned (0xDEADBEEF).
// stdout: the cores' BONUSSTAT / E5ADAPT / E5SEQ lines, then per grid (atom13 format, cycles counted ONCE
// per grid = from the start cycle to the cycle of the last done):
//   grid issued W peak W used MASK retired MASK cycles C instructions I        (I = sum of inst_count)
//   batch N cycles C inst I masks MASK                                         (one per CTA)
//   GRIDSIM grid=g shape=S lat=a:b bw=n seed=s start=<harness cycle> cycles=C
// Exit status: 0 ok, 2 usage / input error, 3 core error or timeout, 4 memory-protocol violation.
//
// atom13-compatible mode (used by pace/e5cnn/test_e5cnn.py as a stand-in for atom13's Vgpu_grid):
//   Vgpu_grid CASE OUT N EXPECTED     CASE holds one "kernel" line (keys of a grid line except ctas,
//   ctaid0 and seed); N batches run as ceil(N/NSM) grids (CTA n of grid g on NSM n, ctaid g*NSM+n,
//   seed g+1); batch masks follow atom13_pair.sh ("ffff"; the last batch of a partial run: mask of N % NSM).
//   Test-only fault injection via the environment: GRIDSIM_RESET_EACH_GRID=1, GRIDSIM_FLIP_BYTE=<offset>.
// Build with -DGRIDSIM_TOP_GPU_GRID when the top module is named gpu_grid (mock remote tree).
#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#ifdef GRIDSIM_TOP_GPU_GRID
#include "Vgpu_grid.h"
using Top = Vgpu_grid;
#else
#include "Vgridsim_top.h"
using Top = Vgridsim_top;
#endif
#include "verilated.h"

#include "Vgridsim_top___024root.h"
#include "verilated_save.h"
#include <cstring>
struct Bytes final : public VerilatedSerialize {
    std::vector<uint8_t> data;
    void flush() override {
        data.insert(data.end(),m_bufp,m_cp);
        m_cp=m_bufp;
    }
};


static_assert(__cplusplus >= 202002L, "gridsim_main.cpp must be built as C++20");

#ifndef NSM
#error "build with -DNSM=<n> equal to the gridsim_top NSM parameter"
#endif

namespace {

constexpr uint32_t MEM_WORDS = (16u << 20) / 4;
constexpr uint32_t POISON = 0xDEADBEEFu;

[[noreturn]] void die(int code, const char* fmt, const std::string& a = "") {
    std::fprintf(stderr, "gridsim: ");
    std::fprintf(stderr, fmt, a.c_str());
    std::fprintf(stderr, "\n");
    std::fflush(stdout);
    std::exit(code);
}

uint32_t h(uint32_t wi) { return wi * 0x9E3779B1u + 0x01234567u; }
uint32_t lstep(uint32_t x) { return (x << 1) | (((x >> 31) ^ (x >> 21) ^ (x >> 1) ^ x) & 1u); }

template <typename W> uint64_t getb(const W& w, int lo, int width) {
    uint64_t v = 0;
    for (int i = 0; i < width; ++i) {
        const int b = lo + i;
        v |= uint64_t((w[b >> 5] >> (b & 31)) & 1u) << i;
    }
    return v;
}
template <typename W> void setb(W& w, int lo, int width, uint64_t v) {
    for (int i = 0; i < width; ++i) {
        const int b = lo + i;
        if ((v >> i) & 1u) w[b >> 5] |= (1u << (b & 31));
        else w[b >> 5] &= ~(1u << (b & 31));
    }
}

struct GridSpec {
    std::string prog, shape;
    uint32_t nt = 0, ncomp = 0, smem = 0, stride = 0, ctas = 0, ctaid0 = 0, lat_min = 0, lat_max = 0, bw = 0, seed = 0;
    uint64_t comp_base = 0, sum_base = 0;
};

std::map<std::string, std::string> kv(const std::string& line) {
    std::map<std::string, std::string> m;
    std::istringstream is(line);
    std::string tok;
    is >> tok;
    while (is >> tok) {
        const auto e = tok.find('=');
        if (e == std::string::npos) die(2, "plan: token without '=': %s", tok);
        m[tok.substr(0, e)] = tok.substr(e + 1);
    }
    return m;
}

uint64_t num(const std::map<std::string, std::string>& m, const char* k) {
    const auto it = m.find(k);
    if (it == m.end()) die(2, "plan: missing key %s", k);
    return std::stoull(it->second, nullptr, 0);
}

std::vector<GridSpec> read_plan(const std::string& path, uint32_t atom13_batches = 0) {
    std::ifstream f(path);
    if (!f) die(2, "cannot read plan %s", path);
    std::vector<GridSpec> v;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        const bool kern = atom13_batches && line.rfind("kernel ", 0) == 0;
        if (!kern && line.rfind("grid ", 0) != 0) die(2, "plan: unknown line: %s", line);
        auto m = kv(line);
        if (kern) { m["ctas"] = "1"; m["ctaid0"] = "0"; m["seed"] = "0"; }
        GridSpec g;
        g.prog = m["prog"];
        g.shape = m.count("shape") ? m["shape"] : "-";
        g.nt = num(m, "nt"); g.ncomp = num(m, "ncomp"); g.smem = num(m, "smem"); g.stride = num(m, "stride");
        g.ctas = num(m, "ctas"); g.ctaid0 = num(m, "ctaid0"); g.bw = num(m, "bw"); g.seed = num(m, "seed");
        const auto lat = m["lat"]; const auto c = lat.find(':');
        if (c == std::string::npos) die(2, "plan: lat must be min:max: %s", lat);
        g.lat_min = std::stoul(lat.substr(0, c)); g.lat_max = std::stoul(lat.substr(c + 1));
        const auto outs = m["outs"]; const auto o = outs.find(',');
        if (o == std::string::npos) die(2, "plan: outs must be comp_base,sum_base: %s", outs);
        g.comp_base = std::stoull(outs.substr(0, o), nullptr, 0); g.sum_base = std::stoull(outs.substr(o + 1), nullptr, 0);
        if (g.ctas < 1 || g.ctas > NSM) die(2, "plan: ctas must be 1..NSM: %s", line);
        if (g.lat_max < g.lat_min || g.nt == 0 || g.nt > 2048 || g.ncomp > g.nt) die(2, "plan: bad grid line: %s", line);
        if (kern) {
            for (uint32_t b = 0, gi = 0; b < atom13_batches; b += NSM, ++gi) {
                GridSpec x = g;
                x.ctas = std::min<uint32_t>(NSM, atom13_batches - b); x.ctaid0 = b; x.seed = gi + 1;
                v.push_back(x);
            }
            break;
        }
        v.push_back(g);
    }
    if (v.empty()) die(2, "plan %s has no grids", path);
    return v;
}

std::vector<uint64_t> read_hex(const std::string& path) {
    std::ifstream f(path);
    if (!f) die(2, "cannot read program %s", path);
    std::vector<uint64_t> p;
    std::string line;
    while (std::getline(f, line))
        if (!line.empty()) p.push_back(std::stoull(line, nullptr, 16));
    if (p.empty() || p.size() > 2048) die(2, "program %s: empty or longer than IMEM (2048 words)", path);
    return p;
}

struct Port {               // one NSM's view of the memory model
    bool pend = false;
    uint32_t cnt = 0, lat = 0, lfsr = 0, lmin = 0, lmax = 0;
    uint64_t addr = 0; uint32_t wdata = 0, be = 0; bool we = false;
    void restart(uint32_t seed, uint32_t lo, uint32_t hi) {
        lmin = lo; lmax = hi;
        const uint32_t s0 = seed * 0x9E3779B9u + 1u;
        lfsr = lstep(s0); lat = next(s0); cnt = 0; pend = false;
    }
    uint32_t next(uint32_t r) const { return lmin + r % (lmax - lmin + 1); }
};

// Independent grids in one host process. No data-dependent RTL changes.
static unsigned char tag_value, profile_value;
static std::vector<uint32_t> scratch;
static std::ifstream requests_stream;
static std::ofstream result_stream;
static const std::vector<unsigned> protocols[15] = {{16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,49,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,40,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,49,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,51,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,49,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,62,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,49,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,73,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,49,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,73,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,45,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,73,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,73,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,56,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,73,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,73,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,73,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,67,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,73,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,73,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,78,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16},{80,80,80,80,73,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,80,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16}};
class Harness {
public:
    Harness(std::unique_ptr<VerilatedContext>& ctx, bool reset_each, bool atom13)
        : top_(new Top{ctx.get()}), reset_each_(reset_each), atom13_(atom13), mem_(scratch) {
        if (scratch.empty()) { scratch.resize(MEM_WORDS); for (uint32_t i=0;i<MEM_WORDS;++i) scratch[i]=h(i); }
        top_->clk = 0; top_->rst_n = 0; top_->imem_we = 0;
        top_->launch_hint=tag_value; std::printf("LAUNCH_HINT %u\n",unsigned(tag_value));
        top_->param_we=0; reset(5);
    }
    ~Harness() { top_->final(); }

    void reset(int n) {
        top_->rst_n = 0;
        for (int i = 0; i < n; ++i) tick();
        top_->rst_n = 1;
        tick();
        loaded_.clear();
    }

    void run(const std::vector<GridSpec>& plan, const std::string& out_path) {
        auto& out=result_stream;
        if (!out) die(2, "cannot write %s", out_path);
        uint32_t batch = 0, nbatches = 0;
        for (const auto& g : plan) nbatches += g.ctas;
        for (size_t gi = 0; gi < plan.size(); ++gi) {
            const GridSpec& g = plan[gi];
            if (reset_each_ && gi > 0) reset(3);
            if (g.prog != loaded_) load(g.prog);
            const uint32_t per=g.shape=="DOT"?3u:g.shape=="PACK"?8u:g.shape=="SPMV"?1u:g.shape=="STAT"?3u:g.shape=="HOPS"?1u:g.shape=="CTRL"?8u:g.shape=="HIST"?10u:g.shape=="THE"?1u:g.shape=="WALSH"?16u:g.shape=="SOBEL"?4u:g.shape=="MOM"?3u:g.shape=="WIDTH"?16u:g.shape=="SURGE"?3u:g.shape=="GINI"?1u:0u;
            if(!per) die(2,"bad scale program");
            const uint32_t output_words=per*(g.nt/32);
            if(g.nt<96 || g.nt>320 || g.nt%32) die(2,"width");
            int w=g.nt/32;
            int lim=w==3 ? 4 : w==4 ? 8 : w==6 ? 11 : w==8 ? 128 : w==10 ? 256 : 0;
            if(int(top_->launch_hint)>=lim) die(2,"launch width");
            if(plan.size()!=1 || g.nt<64 || g.nt>320 || g.nt%32 || g.ncomp!=0 || g.ctas!=1 || g.ctaid0!=0 ||
                g.stride!=64 || g.smem!=256 || g.comp_base!=8388608 || g.sum_base!=12582912 ||
                g.bw!=1) die(2,"invalid tile plan");
            {
                if(g.shape!="DOT" || g.nt!=192 || !requests_stream.read(reinterpret_cast<char*>(&mem_[65536/4]),768))
                    die(2,"bad tile input");
            }
            top_->param_we=1; top_->param_wdata=0;
            for(int i=0;i<256;i++){ top_->param_waddr=i; tick(); }
            top_->param_we=0;
            const bool cnn = g.shape.rfind("CNN",0)==0;
            if (cnn) {
                if(plan.size()!=1 || g.nt!=320 || g.ncomp!=4 || g.ctas!=1 || g.ctaid0!=0 || g.stride!=204 || g.smem!=13632 || g.comp_base!=83072 || g.sum_base!=83200) die(2,"invalid CNN plan");
                std::ifstream f(g.prog+".in",std::ios::binary);
                unsigned char params[256]={};
                if(!f.read((char*)params,32) || !f.read((char*)&mem_[65536/4],17536) || f.peek()!=EOF) die(2,"invalid CNN inputs");
                top_->param_we=1;
                for(int i=0;i<256;i++){ top_->param_waddr=i; top_->param_wdata=params[i]; tick(); }
                top_->param_we=0;
            }
            for (uint32_t c = 0; c < g.ctas; ++c) {                 // poison this grid's outputs
                const uint64_t id = g.ctaid0 + c;
                for (uint32_t t = 0; t < g.ncomp; ++t) poke(g.comp_base + 4 * (id * g.ncomp + t), POISON);
                for (uint32_t t = 0; t < output_words; ++t) poke(g.sum_base + 4 * (id * g.nt + t), POISON);
            }
            {
                static_assert(NSM==1);
                envelope_latency_=protocols[profile_value];
                }
            for (int n = 0; n < NSM; ++n) port_[n].restart(g.seed * 131u + uint32_t(n) + 1u, g.lat_min, g.lat_max);
            bw_ = g.bw;
            // launch fields first (enqueue derives the CTA's warp count from ntid_x), then enqueue
            // (sid 0, warp base 0, one CTA per NSM), then start all W NSMs in the same cycle
            top_->stride = g.stride; top_->ntid_x = g.nt; top_->nctaid_x = g.ctaid0 + g.ctas; top_->smem_bytes = g.smem;
            top_->code_words = code_words_;
            for (uint32_t c = 0; c < g.ctas; ++c) { setb(top_->ctl, int(c) * 32 + 1, 1, 1); setb(top_->ctaid_x, int(c) * 32, 32, g.ctaid0 + c); }
            tick();
            for (uint32_t c = 0; c < g.ctas; ++c) setb(top_->ctl, int(c) * 32 + 1, 1, 0);
            for (uint32_t c = 0; c < g.ctas; ++c) setb(top_->ctl, int(c) * 32, 1, 1);
            const uint64_t start = cyc_;
            if(capture_ && (plan.size()!=1 || g.ctas!=1 || atom13_ || gi || batch)) die(4,"invalid capture scope");
            spec_=&g; launch_=start;
            std::vector<bool> done(g.ctas, false);
            uint32_t ndone = 0;
            uint64_t last = start;
            bool first = true;
            while (ndone < g.ctas) {
                tick();
                if (first) { for (uint32_t c = 0; c < g.ctas; ++c) setb(top_->ctl, int(c) * 32, 1, 0); top_->launch_hint^=255; std::printf("PIN_CHANGED %d\n",int(top_->launch_hint)); first = false; }
                for (uint32_t c = 0; c < g.ctas; ++c)
                    if (!done[c] && getb(top_->stat, int(c) * 32 + 1, 1)) { done[c] = true; ++ndone; last = cyc_; }
                if (!first && !ndone && !done[0] && last==start && capture_ && !pre_ && !captured_) state_probe(false);
                if (cyc_ - start > max_grid_cycles_) die(3, "grid %s: timeout", std::to_string(gi));
            }
            if(envelope_ordinal_!=envelope_latency_.size())die(4,"profile too long");
            if(audit_req_!=210 || seen_reads_!=63 || seen_stores_!=262143)die(4,"incomplete grid");
            const uint64_t cycles = last - start;
            uint64_t inst = 0;
            for (uint32_t c = 0; c < g.ctas; ++c) {
                const uint32_t e = uint32_t(getb(top_->stat, int(c) * 32 + 16, 8));
                if (e) {
                    std::fprintf(stdout, "GRIDSIM_ERROR grid=%zu nsm=%u err=%u err_pc=0x%08" PRIx64 "\n", gi, c, e,
                                 getb(top_->err_pc, int(c) * 32, 32));
                    die(3, "core error in grid %s", std::to_string(gi));
                }
                inst += getb(top_->inst_count, int(c) * 32, 32);
            }
            for (int q = 0; q < 4; ++q) tick();                          // quiet bus after done
            for (int n = 0; n < NSM; ++n)
                if (getb(top_->stat, n * 32 + 2, 1) || getb(top_->stat, n * 32, 1)) die(3, "grid %s: NSM busy after done", std::to_string(gi));
            const uint32_t mask = (g.ctas >= 32) ? 0xFFFFFFFFu : ((1u << g.ctas) - 1u);
            std::printf("grid issued %u peak %u used %04x retired %04x cycles %" PRIu64 " instructions %" PRIu64 "\n",
                        g.ctas, g.ctas, mask, mask, cycles, inst);
            for (uint32_t c = 0; c < g.ctas; ++c) {
                ++batch;
                uint32_t bm = mask;
                if (atom13_) bm = (batch < nbatches || nbatches % NSM == 0) ? 0xFFFFu : ((1u << (nbatches % NSM)) - 1u);
                std::printf("batch %u cycles %" PRIu64 " inst %" PRIu64 " masks %x\n", batch, cycles, inst, bm);
            }
            std::printf("GRIDSIM grid=%zu shape=%s lat=%u:%u bw=%u seed=%u start=%" PRIu64 " cycles=%" PRIu64 "\n",
                        gi, g.shape.c_str(), g.lat_min, g.lat_max, g.bw, g.seed, start, cycles);
            for (uint32_t c = 0; c < g.ctas; ++c) {
                const uint64_t id = g.ctaid0 + c;
                for (uint32_t t = 0; t < g.ncomp; ++t) put(out, peek(g.comp_base + 4 * (id * g.ncomp + t)));
                for (uint32_t t = 0; t < output_words; ++t) put(out, peek(g.sum_base + 4 * (id * g.nt + t)));
            }
            std::fflush(stdout);
        }
        if (!out) die(2, "write error on %s", out_path);
    }

    uint64_t max_grid_cycles_ = 20000000;

private:
    std::unique_ptr<Top> top_;
    bool reset_each_, atom13_;
    std::vector<uint32_t>& mem_;
    Port port_[NSM];
    uint32_t envelope_ordinal_ = 0,seen_reads_=0,seen_stores_=0;
    uint64_t first_tick_=0,prev_tick_=0;
    unsigned owner_=0,audit_req_=0;
    std::vector<unsigned> envelope_latency_;
    uint32_t bw_ = 0, rr_ = 0, code_words_ = 0;
    uint64_t cyc_ = 0;
    std::string loaded_;

    const char* capture_ = std::getenv("SCOPE_CAPTURE");
    unsigned target_ = capture_ ? unsigned(std::strtoul(capture_,nullptr,10)) : 0;
    bool pre_ = capture_ && !std::strcmp(capture_,"pre"), captured_ = false;
    const GridSpec* spec_ = nullptr;
    uint64_t launch_ = 0;
    std::vector<uint8_t> serialize_model() {
        Bytes stream;
        stream << *top_;
        stream.flush();
        return std::move(stream.data);
    }
    void state_probe(bool) {die(4,"disabled snapshot");}
    static void put(std::ofstream& o, uint32_t w) { char b[4] = {char(w), char(w >> 8), char(w >> 16), char(w >> 24)}; o.write(b, 4); }
    void check_addr(uint64_t a) const { if ((a & 3u) || (a >> 2) >= MEM_WORDS) die(4, "address out of range or unaligned: %s", std::to_string(a)); }
    uint32_t peek(uint64_t a) const { check_addr(a); return mem_[a >> 2]; }
    void poke(uint64_t a, uint32_t v) { check_addr(a); mem_[a >> 2] = v; }

    void load(const std::string& path) {
        const auto p = read_hex(path);
        for (size_t i = 0; i < p.size(); ++i) { top_->imem_we = 1; top_->imem_waddr = uint32_t(i); top_->imem_wdata = p[i]; tick(); }
        top_->imem_we = 0;
        code_words_ = uint32_t(p.size());
        loaded_ = path;
    }

    // one clock cycle: settle, memory model decides acks, settle, rising edge, apply writes
    void tick() {
        top_->clk = 0;
        top_->eval();
        bool ready[NSM] = {}, grant[NSM] = {};
        for (int n = 0; n < NSM; ++n) {
            const uint64_t st = getb(top_->stat, n * 32, 32);
            const bool req = (st >> 2) & 1u;
            setb(top_->ctl, n * 32 + 2, 1, 0);
            if (!req) { if (port_[n].pend) die(4, "NSM %s dropped a request before ack", std::to_string(n)); continue; }
            if ((st >> 4) & 3u) die(4, "NSM %s: local/atomic traffic is not modelled by gridsim", std::to_string(n));
            Port& p = port_[n];
            const uint64_t a = getb(top_->gmem_addr, n * 64, 64);
            const uint32_t wd = uint32_t(getb(top_->gmem_wdata, n * 32, 32)), be = uint32_t((st >> 8) & 15u);
            const bool we = (st >> 3) & 1u;
            if (!p.pend) {
                if(envelope_ordinal_>=envelope_latency_.size())die(4,"profile exhausted");
                const uint32_t requested=envelope_latency_[envelope_ordinal_];
                if(audit_req_!=envelope_ordinal_) die(4,"overlapping service");
                first_tick_=cyc_; p.lat=requested;
                ++envelope_ordinal_;
                p.pend = true; p.cnt = 0; p.addr = a; p.wdata = wd; p.be = be; p.we = we; }
            else if (p.addr != a || p.we != we || p.be != be || (we && p.wdata != wd))
                die(4, "NSM %s changed a request before ack", std::to_string(n));
            check_addr(a);
            setb(top_->gmem_rdata, n * 32, 32, mem_[a >> 2]);
            ready[n] = p.cnt >= p.lat;
        }
        uint32_t granted = 0;
        for (int i = 0; i < NSM; ++i) {
            const int n = int((rr_ + uint32_t(i)) % NSM);
            if (ready[n] && (bw_ == 0 || granted < bw_)) { grant[n] = true; ++granted; setb(top_->ctl, n * 32 + 2, 1, 1); }
        }
        if (granted) rr_ = (rr_ + 1) % NSM;
        top_->eval();
        for (int n = 0; n < NSM; ++n)          // ack must not change the request combinationally
            if (port_[n].pend && (!getb(top_->stat, n * 32 + 2, 1) || getb(top_->gmem_addr, n * 64, 64) != port_[n].addr))
                die(4, "NSM %s: request changed combinationally with ack", std::to_string(n));
        if(pre_ && !captured_) state_probe(true);
        top_->clk = 1;
        top_->eval();
        ++cyc_;
        for (int n = 0; n < NSM; ++n) {
            Port& p = port_[n];
            if (!p.pend) continue;
            if (grant[n]) {
                // Counting from the first asserted request through the acknowledging edge.
                const auto q=audit_req_++;
                const auto expected=envelope_latency_.at(q)+1;
                if(cyc_!=first_tick_+expected)die(4,"latency mismatch");
                if(q<192){
                    if(p.we || p.addr<65536 || p.addr>=65536+768 || (p.addr&3))die(4,"input address");
                    unsigned wid=unsigned((p.addr-65536)/128);
                    if(q%32==0){
                        if((seen_reads_>>wid)&1u)die(4,"duplicate burst");
                        seen_reads_|=1u<<wid; owner_=wid;
                        std::printf("READ_AT %u %u %llu\n",q/32,wid,(unsigned long long)cyc_);
                    }else if(cyc_!=prev_tick_+expected)die(4,"gap within read burst");
                    if(p.addr!=65536+128*owner_+4*(q%32))die(4,"incorrect lane");
                }else{
                    if(!p.we || p.be!=15 || p.addr<12582912 || p.addr>=12582912+72 || (p.addr&3))die(4,"output address");
                    const auto pos=unsigned((p.addr-12582912)/4);
                    if((seen_stores_>>pos)&1u)die(4,"duplicate store");
                    seen_stores_|=1u<<pos;
                }
                prev_tick_=cyc_;
                if (p.we) {
                    uint32_t& w = mem_[p.addr >> 2];
                    for (int b = 0; b < 4; ++b)
                        if ((p.be >> b) & 1u) w = (w & ~(0xFFu << (8 * b))) | (p.wdata & (0xFFu << (8 * b)));
                }
                p.lat = p.next(p.lfsr); p.lfsr = lstep(p.lfsr); p.cnt = 0; p.pend = false;
            } else {
                ++p.cnt;
            }
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    auto ctx = std::make_unique<VerilatedContext>();
    ctx->threads(1); ctx->commandArgs(argc, argv);                    // +BONUS_B=.. etc. for a +define+BONUS_RUNTIME build
    std::string plan, out;
    bool reset_each = false;
    uint64_t maxc = 0;
    uint32_t atom13_n = 0;
    if (argc >= 5 && argv[1][0] != '-' && argv[1][0] != '+') {        // atom13 CLI: CASE OUT N EXPECTED
        plan = argv[1]; out = argv[2]; atom13_n = uint32_t(std::stoul(argv[3]));
        if (!atom13_n) die(2, "N must be > 0%s");
        if (const char* e = std::getenv("GRIDSIM_RESET_EACH_GRID")) reset_each = std::string(e) == "1";
    }
    for (int i = atom13_n ? 5 : 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--plan" && i + 1 < argc) plan = argv[++i];
        else if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--reset-each-grid") reset_each = true;
        else if (a == "--max-grid-cycles" && i + 1 < argc) maxc = std::stoull(argv[++i]);
        else if (a.rfind("+", 0) == 0) continue;     // plusargs
        else die(2, "usage: Vgridsim --plan PLAN --out OUT.bin [--reset-each-grid] [--max-grid-cycles N] [+plusargs]; bad argument %s", a);
    }
    if (plan.empty() || out.empty()) die(2, "usage: Vgridsim --plan PLAN --out OUT.bin [--reset-each-grid] [+plusargs]%s");
    const auto spec = read_plan(plan, atom13_n);
    if(atom13_n || spec.size()!=1 || std::getenv("SCOPE_CAPTURE"))die(4,"batch only");
    requests_stream.open("stream.bin",std::ios::binary);
    result_stream.open(out,std::ios::binary);
    if(!requests_stream || !result_stream)die(4,"stream I/O");
    unsigned run=0;
    while(requests_stream.read(reinterpret_cast<char*>(&tag_value),1)){
        if(!requests_stream.read(reinterpret_cast<char*>(&profile_value),1) || profile_value>=15 || tag_value>=11) die(4,"invalid tag");
        std::printf("FRAME %u %u %u\n",run,unsigned(tag_value),unsigned(profile_value));
        {
            Harness hs(ctx,reset_each,false);
            if(maxc)hs.max_grid_cycles_=maxc;
            hs.run(spec,out);
        }
        ++run;
    }
    if(!requests_stream.eof() || !run)die(4,"incomplete stream");
    result_stream.close();
    if(!result_stream)die(4,"write failed");
    std::printf("BATCH_PASS %u\n",run);
    std::printf("GRIDSIM_DONE grids=%zu nsm=%d\n", spec.size(), NSM);
    return 0;
}
