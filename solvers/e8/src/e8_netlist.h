// e8_netlist.h -- the matched input: one text file (.e8n) that both arms, the checker and the OpenROAD scripts share.
//   E8N 1
//   core LX LY UX UY        (DBU, integers)
//   row SITE_W ROW_H
//   density TARGET
//   insts N      then N lines:  W H FIXED LX LY NAME        (lower-left corner; ignored for movable cells)
//   nets M       then per net:  NPIN NAME   and NPIN lines:  INST DX DY
//                INST = index and (DX, DY) from the instance centre (LX + W/2, LY + H/2, integer division), or
//                INST = -1 and (DX, DY) an absolute position (IO pin)
#pragma once
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
namespace e8 {
struct Netlist {
  int lx = 0, ly = 0, ux = 0, uy = 0, site = 1, row = 1;
  double density = 0.7;
  std::vector<int> w, h, fixed, x0, y0;               // instances
  std::vector<std::string> name;
  std::vector<int> net_ptr{0}, pin_inst, pin_dx, pin_dy;
  int n() const { return (int) w.size(); }
  int nets() const { return (int) net_ptr.size() - 1; }
  int pins() const { return (int) pin_inst.size(); }
};
class Scan {
  std::string s; size_t p = 0; std::string file;
 public:
  explicit Scan(const std::string& f) : file(f) {
    FILE* h = std::fopen(f.c_str(), "rb"); if (!h) throw std::runtime_error("cannot read " + f);
    std::fseek(h, 0, SEEK_END); const long n = std::ftell(h); std::fseek(h, 0, SEEK_SET);
    s.resize((size_t) (n < 0 ? 0 : n)); if (n > 0 && std::fread(&s[0], 1, (size_t) n, h) != (size_t) n) { std::fclose(h); throw std::runtime_error("short read " + f); }
    std::fclose(h);
  }
  std::string word() {
    while (p < s.size() && std::isspace((unsigned char) s[p])) ++p;
    const size_t a = p; while (p < s.size() && !std::isspace((unsigned char) s[p])) ++p;
    if (a == p) throw std::runtime_error(file + ": truncated");
    return s.substr(a, p - a);
  }
  int num() {
    const std::string w = word(); char* e = nullptr; const long v = std::strtol(w.c_str(), &e, 10);
    if (*e || v < -2000000000L || v > 2000000000L) throw std::runtime_error(file + ": bad integer '" + w + "'");
    return (int) v;
  }
  double real() { const std::string w = word(); char* e = nullptr; const double v = std::strtod(w.c_str(), &e); if (*e) throw std::runtime_error(file + ": bad number '" + w + "'"); return v; }
  void expect(const char* k) { const std::string w = word(); if (w != k) throw std::runtime_error(file + ": expected '" + k + "', got '" + w + "'"); }
  bool end() { while (p < s.size() && std::isspace((unsigned char) s[p])) ++p; return p == s.size(); }
};
inline Netlist read_netlist(const std::string& f) {
  Scan s(f); Netlist d;
  s.expect("E8N"); if (s.num() != 1) throw std::runtime_error(f + ": unknown version");
  s.expect("core"); d.lx = s.num(); d.ly = s.num(); d.ux = s.num(); d.uy = s.num();
  s.expect("row"); d.site = s.num(); d.row = s.num();
  s.expect("density"); d.density = s.real();
  if (d.ux <= d.lx || d.uy <= d.ly || d.site <= 0 || d.row <= 0 || !(d.density > 0 && d.density <= 1)) throw std::runtime_error(f + ": bad core, row or density");
  s.expect("insts"); const int n = s.num(); int mov = 0;
  for (int i = 0; i < n; ++i) {
    d.w.push_back(s.num()); d.h.push_back(s.num()); d.fixed.push_back(s.num()); d.x0.push_back(s.num()); d.y0.push_back(s.num()); d.name.push_back(s.word());
    if (d.w[i] <= 0 || d.h[i] <= 0 || (d.fixed[i] != 0 && d.fixed[i] != 1)) throw std::runtime_error(f + ": bad instance " + d.name[i]);
    mov += !d.fixed[i];
  }
  if (!mov) throw std::runtime_error(f + ": no movable instance");
  s.expect("nets"); const int m = s.num();
  for (int e = 0; e < m; ++e) {
    const int k = s.num(); s.word(); if (k < 0) throw std::runtime_error(f + ": negative pin count");
    for (int j = 0; j < k; ++j) {
      d.pin_inst.push_back(s.num()); d.pin_dx.push_back(s.num()); d.pin_dy.push_back(s.num());
      if (d.pin_inst.back() < -1 || d.pin_inst.back() >= n) throw std::runtime_error(f + ": pin of unknown instance");
    }
    d.net_ptr.push_back((int) d.pin_inst.size());
  }
  if (!s.end()) throw std::runtime_error(f + ": trailing text");
  return d;
}
}  // namespace e8
