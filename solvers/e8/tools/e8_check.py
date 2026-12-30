#!/usr/bin/env python3
"""Independent checks of E8 results. Shares no code with src/: everything is recomputed from its definition in double
precision (NumPy), so a mistake common to both arms is visible.

  operators DUMP NETLIST      (from e8gp --dump) density map, Poisson field by direct cosine sums, field = -grad of the
                              potential, density force, weighted-average force against finite differences, HPWL,
                              overflow, and the first bound-to-bound systems against a dense reference
  placement NETLIST PL [--legal]   HPWL, overflow on real cell sizes, outside-core count; with --legal also grid
                              alignment, overlaps with cells and fixed instances. Exit 1 if an illegal placement.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


class Design:
    def __init__(self, f):
        t = Path(f).read_text().split()
        self.i = 0

        def w():
            self.i += 1
            return t[self.i - 1]

        def key(k):
            if w() != k:
                raise SystemExit(f'{f}: expected {k}')
        key('E8N'); w(); key('core')
        self.lx, self.ly, self.ux, self.uy = (int(w()) for _ in range(4))
        key('row'); self.site, self.row = int(w()), int(w())
        key('density'); self.td = float(w())
        key('insts'); n = int(w())
        rows = [[w() for _ in range(6)] for _ in range(n)]
        self.w, self.h, self.fixed, self.x0, self.y0 = (np.array([int(r[c]) for r in rows]) for c in range(5))
        self.name = [r[5] for r in rows]
        key('nets'); m = int(w())
        self.nets = []
        for _ in range(m):
            k = int(w()); w()
            self.nets.append([(int(w()), int(w()), int(w())) for _ in range(k)])
        if self.i != len(t):
            raise SystemExit(f'{f}: trailing text')
        self.mov = np.flatnonzero(self.fixed == 0)

    def pins(self, cx, cy):
        """absolute pin positions per net from the centres of ALL instances"""
        for net in self.nets:
            yield (np.array([dx if i < 0 else cx[i] + dx for i, dx, _ in net], float),
                   np.array([dy if i < 0 else cy[i] + dy for i, _, dy in net], float))

    def hpwl(self, cx, cy):
        return sum((px.max() - px.min()) + (py.max() - py.min()) for px, py in self.pins(cx, cy) if len(px) > 1)


def read_dump(f):
    lines = Path(f).read_text().split('\n')
    out, i = {}, 0
    while i < len(lines) and lines[i]:
        k, v = lines[i].split()
        if k in ('n_real', 'n', 'nx', 'ny'):
            out[k] = int(v)
        elif k in ('overflow', 'hpwl', 'gamma_inv', 'movable_area'):
            out[k] = float.fromhex(v)
        elif k in ('Ax', 'Ay'):
            n = int(v)
            out[k] = [(int(a), int(b), float.fromhex(c)) for a, b, c in (x.split() for x in lines[i + 1:i + 1 + n])]
            i += n
        else:
            n = int(v)
            out[k] = np.array([float.fromhex(x) for x in lines[i + 1:i + 1 + n]])
            i += n
        i += 1
    return out


def cover(c, half, n):
    """overlap of [c - half, c + half] (bin units) with bins 0..n-1"""
    b = np.arange(n)
    return np.clip(np.minimum(c + half, b + 1) - np.maximum(c - half, b), 0, None)


def density_map(d, x, y, w, h, scale, nx, ny):
    bw, bh = (d.ux - d.lx) / nx, (d.uy - d.ly) / ny
    m = np.zeros((ny, nx))
    for i in range(len(x)):
        ox = cover((x[i] - d.lx) / bw, w[i] / bw / 2, nx)
        oy = cover((y[i] - d.ly) / bh, h[i] / bh / 2, ny)
        a, b = np.flatnonzero(ox), np.flatnonzero(oy)
        if len(a) and len(b):
            m[b[0]:b[-1] + 1, a[0]:a[-1] + 1] += scale[i] * np.outer(oy[b[0]:b[-1] + 1], ox[a[0]:a[-1] + 1])
    return m


def fixed_map(d, nx, ny):
    f = np.flatnonzero(d.fixed)
    return np.minimum(1.0, density_map(d, d.x0[f] + d.w[f] / 2, d.y0[f] + d.h[f] / 2, d.w[f], d.h[f], np.ones(len(f)), nx, ny))


def relerr(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / max(np.abs(np.asarray(b)).max(), 1e-300))


def wa(p, g):
    a, b = np.exp((p - p.max()) * g), np.exp((p.min() - p) * g)
    return (p * a).sum() / a.sum() - (p * b).sum() / b.sum()


def b2b(d, slot, cen, axis, n, min_diff=1500, fanout=200, scale=800.0):
    """dense reference of one bound-to-bound system (x: axis 0)"""
    A, b = np.zeros((n, n)), np.zeros(n)
    for net in d.nets:
        if len(net) <= 1 or len(net) >= fanout:
            continue
        pos = [p[1 + axis] if p[0] < 0 else cen[p[0]] + p[1 + axis] for p in net]
        lo, hi = pos.index(min(pos)), pos.index(max(pos))
        nw = scale / (len(net) - 1)
        for p in range(1, len(net)):
            for q in range(p):
                ip, iq = net[p][0], net[q][0]
                if (ip == iq and ip >= 0) or not {p, q} & {lo, hi}:
                    continue
                wt = nw / max(abs(pos[p] - pos[q]), min_diff)
                # the spring pulls the two pins together: each movable end gets a diagonal term
                for me, other in ((p, q), (q, p)):
                    i, j = net[me][0], net[other][0]
                    if i < 0 or slot[i] < 0:
                        continue
                    s = slot[i]
                    off = net[me][1 + axis]
                    A[s, s] += wt
                    if j >= 0 and slot[j] >= 0:
                        A[s, slot[j]] -= wt
                        b[s] += wt * (net[other][1 + axis] - off)
                    else:
                        b[s] += wt * (pos[other] - off)
    return A, b


def operators(dump, netlist, fd_cells=40, matrix=True):
    d, z = Design(netlist), read_dump(dump)
    nx, ny, nr, n = z['nx'], z['ny'], z['n_real'], z['n']
    bw, bh = (d.ux - d.lx) / nx, (d.uy - d.ly) / ny
    r = {}
    fm = fixed_map(d, nx, ny) * d.td
    r['fixed_map'] = relerr(z['fixed'], fm.ravel()) if fm.any() else float(np.abs(z['fixed']).max())
    cell = density_map(d, z['x'][:nr], z['y'][:nr], z['dw'], z['dh'], z['ds'], nx, ny)
    fill = density_map(d, z['x'][nr:], z['y'][nr:], z['dw'][nr:], z['dh'][nr:], z['ds'][nr:], nx, ny)
    rho = (cell + fill + fm) / d.td
    r['density'] = relerr(z['rho'], rho.ravel())
    area = float((d.w[d.mov].astype(float) * d.h[d.mov]).sum())
    r['overflow'] = abs(np.clip(cell + fm - d.td, 0, None).sum() * bw * bh / area - z['overflow'])
    # density charge keeps the real area
    r['charge'] = abs(cell.sum() * bw * bh / area - 1)
    # Poisson by direct sums
    u, v = np.arange(nx), np.arange(ny)
    Cx = np.cos(np.pi * np.outer(u, np.arange(nx) + .5) / nx); Sx = np.sin(np.pi * np.outer(u, np.arange(nx) + .5) / nx)
    Cy = np.cos(np.pi * np.outer(v, np.arange(ny) + .5) / ny); Sy = np.sin(np.pi * np.outer(v, np.arange(ny) + .5) / ny)
    a = Cy @ rho @ Cx.T / (nx * ny) * np.where(u, 2, 1)[None, :] * np.where(v, 2, 1)[:, None]
    wu, wv = np.pi * u / nx, np.pi * v / ny * (bw / bh)
    k2 = wu[None, :] ** 2 + wv[:, None] ** 2
    k2[0, 0] = 1
    phi = a / k2
    phi[0, 0] = 0
    psi, ex, ey = Cy.T @ phi @ Cx, Cy.T @ (phi * wu[None, :]) @ Sx, Sy.T @ (phi * wv[:, None]) @ Cx
    r['potential'], r['field_x'], r['field_y'] = relerr(z['psi'], psi.ravel()), relerr(z['ex'], ex.ravel()), relerr(z['ey'], ey.ravel())
    # field = -grad psi, at bin edges by the analytic series (independent of the sine transform)
    gx = -np.diff(psi, axis=1)
    mid = (ex[:, 1:] + ex[:, :-1]) / 2
    r['field_is_minus_gradient'] = float(np.corrcoef(gx.ravel(), mid.ravel())[0, 1])
    # density force on cells
    fx, fy = np.zeros(n), np.zeros(n)
    for i in range(n):
        ox = cover((z['x'][i] - d.lx) / bw, z['dw'][i] / bw / 2, nx); oy = cover((z['y'][i] - d.ly) / bh, z['dh'][i] / bh / 2, ny)
        fx[i], fy[i] = z['ds'][i] * (oy @ ex @ ox), z['ds'][i] * (oy @ ey @ ox)
    r['density_force_x'], r['density_force_y'] = relerr(z['dfx'], fx), relerr(z['dfy'], fy)
    # wirelength
    cx, cy = d.x0 + d.w // 2, d.y0 + d.h // 2
    cx, cy = cx.astype(float), cy.astype(float)
    cx[d.mov], cy[d.mov] = z['x'][:nr], z['y'][:nr]
    r['hpwl'] = abs(d.hpwl(cx, cy) / z['hpwl'] - 1)
    of = {}
    for e, net in enumerate(d.nets):
        for i, _, _ in net:
            if i >= 0:
                of.setdefault(i, set()).add(e)
    g, worst = z['gamma_inv'], 0.0
    ref = max(np.abs(z['wfx'][:nr]).max(), np.abs(z['wfy'][:nr]).max())
    pick = np.random.default_rng(0).choice(nr, size=min(fd_cells, nr), replace=False)
    for s in pick:
        i = int(d.mov[s])
        for ax, (c, f) in enumerate(((cx, z['wfx']), (cy, z['wfy']))):
            def tot(v):
                t = 0.0
                for e in of.get(i, ()):
                    if len(d.nets[e]) > 1:
                        t += wa(np.array([p[1 + ax] if p[0] < 0 else (v if p[0] == i else c[p[0]]) + p[1 + ax] for p in d.nets[e]], float), g)
                return t
            step = 1e-3 / g
            worst = max(worst, abs(-(tot(c[i] + step) - tot(c[i] - step)) / (2 * step) - f[s]) / ref)
    r['wirelength_force_vs_finite_difference'] = float(worst)
    if matrix:
        slot = np.full(len(d.w), -1)
        slot[d.mov] = np.arange(nr)
        ccx, ccy = d.x0 + d.w // 2, d.y0 + d.h // 2
        ccx, ccy = ccx.copy(), ccy.copy()
        ccx[d.mov], ccy[d.mov] = np.rint(z['sx0']) if 'sx0' in z else z['x'][:nr], np.rint(z['sy0']) if 'sy0' in z else z['y'][:nr]
        for ax, (cen, nm) in enumerate(((ccx, 'x'), (ccy, 'y'))):
            A, b = b2b(d, slot, cen.astype(float), ax, nr)
            M = np.zeros((nr, nr))
            for i, j, v_ in z['A' + nm]:
                M[i, j] = v_
            r[f'b2b_matrix_{nm}'], r[f'b2b_rhs_{nm}'] = relerr(M, A), relerr(z['b' + nm], b)
            r[f'b2b_symmetric_{nm}'] = relerr(M, M.T)
    return r


LIMITS = dict(fixed_map=1e-6, density=2e-5, overflow=1e-5, charge=1e-5, potential=2e-5, field_x=2e-5, field_y=2e-5,
              density_force_x=1e-4, density_force_y=1e-4, hpwl=1e-6, wirelength_force_vs_finite_difference=1e-3,
              b2b_matrix_x=1e-5, b2b_matrix_y=1e-5, b2b_rhs_x=1e-5, b2b_rhs_y=1e-5, b2b_symmetric_x=0, b2b_symmetric_y=0)


def judge(r):
    bad = [k for k, v in r.items() if k in LIMITS and not v <= LIMITS[k]]
    if not r['field_is_minus_gradient'] > 0.99:
        bad.append('field_is_minus_gradient')
    return bad


def read_pl(f, d):
    t = Path(f).read_text().split('\n')
    if t[0] != 'E8PL 1':
        raise SystemExit(f'{f}: not an E8PL file')
    n = int(t[1])
    rows = [x.split() for x in t[2:2 + n]]
    if len(rows) != n or [r[2] for r in rows] != [d.name[i] for i in d.mov]:
        raise SystemExit(f'{f}: instances differ from the netlist')
    return np.array([int(r[0]) for r in rows]), np.array([int(r[1]) for r in rows])


def placement(netlist, pl, legal=False, bins=None):
    d = Design(netlist)
    x, y = read_pl(pl, d)
    ax, ay = d.x0.copy(), d.y0.copy()
    ax[d.mov], ay[d.mov] = x, y
    w, h = d.w[d.mov], d.h[d.mov]
    r = dict(hpwl=d.hpwl((ax + d.w // 2).astype(float), (ay + d.h // 2).astype(float)),
             outside_core=int(((x < d.lx) | (y < d.ly) | (x + w > d.ux) | (y + h > d.uy)).sum()))
    if bins is None:
        bins, ideal = 4, (d.ux - d.lx) * (d.uy - d.ly) / ((w.astype(float) * h).sum() / len(w) / d.td)
        while bins < 1024 and 4 * bins * bins <= ideal:
            bins *= 2
    bw, bh = (d.ux - d.lx) / bins, (d.uy - d.ly) / bins
    m = density_map(d, x + w / 2, y + h / 2, w, h, np.ones(len(w)), bins, bins)
    r['overflow_real_sizes'] = float(np.clip(m - d.td * (1 - fixed_map(d, bins, bins)), 0, None).sum() * bw * bh / (w.astype(float) * h).sum())
    r['bins'] = bins
    if legal:
        r['off_site'] = int(((x - d.lx) % d.site != 0).sum())
        r['off_row'] = int(((y - d.ly) % d.row != 0).sum())
        # sweep per row over every instance touching it: overlap of neighbours in x order (running maximum end)
        by = {}
        for i in range(len(d.w)):
            for k in range((ay[i] - d.ly) // d.row, -(-(ay[i] + d.h[i] - d.ly) // d.row)):
                by.setdefault(int(k), []).append((int(ax[i]), int(ax[i] + d.w[i]), int(d.fixed[i]), i))
        bad = set()
        for v in by.values():
            v.sort()
            end, who, fx = -10 ** 18, -1, 1
            for a, b, f, i in v:
                if a < end and not (f and fx):
                    bad.add((min(who, i), max(who, i)))
                if b > end:
                    end, who, fx = b, i, f
        r['overlaps'] = len(bad)
        r['legal'] = not (r['outside_core'] or r['off_site'] or r['off_row'] or r['overlaps'])
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('operators'); p.add_argument('dump'); p.add_argument('netlist')
    p = sp.add_parser('placement'); p.add_argument('netlist'); p.add_argument('pl'); p.add_argument('--legal', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'operators':
        res = operators(a.dump, a.netlist)
        bad = judge(res)
        print(json.dumps(res, indent=1), '\nFAILED: ' + ', '.join(bad) if bad else '\nOPERATORS OK')
        sys.exit(1 if bad else 0)
    res = placement(a.netlist, a.pl, a.legal)
    print(json.dumps(res, indent=1))
    sys.exit(0 if not a.legal or res['legal'] else 1)
