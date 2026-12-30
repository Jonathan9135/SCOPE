// e8_legal.h -- host row legalizer for the STANDALONE tests (both arms use it unchanged). Widest cells first, each to
// the nearest free gap on the site/row grid. It is not OpenROAD's detailed placer: integrated runs use
// detailed_placement + check_placement instead. Only single-row-height cells are supported.
#pragma once
#include <algorithm>
#include <map>
#include <numeric>
#include <vector>
#include "e8_netlist.h"
namespace e8 {
struct LegalResult { bool ran = false; std::string why; int placed = 0, failed = 0; double avg_disp = 0, max_disp = 0; };
inline LegalResult legalize(const Netlist& d, const std::vector<int>& mov, std::vector<int>& x, std::vector<int>& y) {   // lower-left corners
  LegalResult R; const int rows = (d.uy - d.ly) / d.row, sites = (d.ux - d.lx) / d.site;
  for (int i : mov) if (d.h[i] != d.row) { R.why = "cell " + d.name[i] + " is not one row high"; return R; }
  if (rows < 1 || sites < 1) { R.why = "no rows"; return R; }
  R.ran = true;
  std::vector<std::map<int, int>> gap(rows);                                     // start site -> end site
  for (int r = 0; r < rows; ++r) {
    std::vector<std::pair<int, int>> b;
    for (int i = 0; i < d.n(); ++i) if (d.fixed[i] && d.y0[i] < d.ly + (r + 1) * d.row && d.y0[i] + d.h[i] > d.ly + r * d.row) {
      const double a0 = (double) (d.x0[i] - d.lx) / d.site, a1 = (double) (d.x0[i] + d.w[i] - d.lx) / d.site;
      const int s0 = std::max(0, (int) std::floor(a0)), s1 = std::min(sites, (int) std::ceil(a1)); if (s0 < s1) b.push_back({s0, s1});
    }
    std::sort(b.begin(), b.end()); int p = 0;
    for (auto& q : b) { if (q.first > p) gap[r][p] = q.first; p = std::max(p, q.second); }
    if (p < sites) gap[r][p] = sites;
  }
  std::vector<int> ord(mov.size()); std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return d.w[mov[a]] > d.w[mov[b]]; });
  double tot = 0;
  for (int c : ord) {
    const int w = (d.w[mov[c]] + d.site - 1) / d.site; const double tx = (double) (x[c] - d.lx) / d.site, ty = (double) (y[c] - d.ly) / d.row;
    double best = 1e30; int br = -1, bs = 0, bg = 0;
    const int r0 = std::min(rows - 1, std::max(0, (int) std::lround(ty)));
    for (int k = 0; k < 2 * rows; ++k) {
      const int r = k & 1 ? r0 + (k + 1) / 2 : r0 - k / 2; const double dy = std::fabs(r - ty) * d.row;
      if (k / 2 > std::max(r0, rows - 1 - r0) + 1) break;
      if (dy >= best && k / 2 * (double) d.row > best + d.row) break;
      if (r < 0 || r >= rows || dy >= best) continue;
      auto& g = gap[r]; auto it = g.upper_bound((int) std::max(0.0, tx));
      auto consider = [&](std::map<int, int>::iterator q) -> bool {               // false: this direction cannot improve
        const double near = std::max({0.0, (double) q->first - tx, tx - q->second}) * d.site;
        if (near + dy >= best) return false;
        if (q->second - q->first >= w) { const int s = (int) std::lround(std::min(std::max(tx, (double) q->first), (double) (q->second - w))); const double v = std::fabs(s - tx) * d.site + dy; if (v < best) { best = v; br = r; bs = s; bg = q->first; } }
        return true;
      };
      for (auto q = it; q != g.end(); ++q) if (!consider(q)) break;
      for (auto q = it; q != g.begin();) { --q; if (!consider(q)) break; }
    }
    if (br < 0) { ++R.failed; continue; }
    const int ge = gap[br][bg]; gap[br].erase(bg); if (bs > bg) gap[br][bg] = bs; if (bs + w < ge) gap[br][bs + w] = ge;
    x[c] = d.lx + bs * d.site; y[c] = d.ly + br * d.row; ++R.placed; tot += best; R.max_disp = std::max(R.max_disp, best);
  }
  R.avg_disp = R.placed ? tot / R.placed : 0;
  return R;
}
}  // namespace e8
