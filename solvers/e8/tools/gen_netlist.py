#!/usr/bin/env python3
"""Seeded synthetic netlist (.e8n) for the standalone E8 tests. NOT a real design: cells have a hidden 2-D position
and nets join nearby cells (2-5 pins mostly, a few high-fanout nets), so a good placement exists.
usage: gen_netlist.py --cells N --seed S --out F [--util 0.6] [--density 0.75] [--macros M]"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

SITE, ROW = 460, 2720       # SKY130-like site and row, DBU = 1 nm


def generate(cells, seed, util=0.6, density=0.75, macros=0):
    r = np.random.default_rng(seed)
    w = r.choice([2, 3, 4, 5, 6, 8, 12, 20], p=[.1, .25, .2, .15, .12, .1, .05, .03], size=cells) * SITE
    area = float(w.sum()) * ROW
    mac_side = math.sqrt(area / util * 0.03) if macros else 0
    side = math.sqrt(area / util + macros * mac_side ** 2)
    rows, sites = max(4, round(side / ROW)), max(16, round(side / SITE))
    W, H = sites * SITE, rows * ROW
    out = ['E8N 1', f'core 0 0 {W} {H}', f'row {SITE} {ROW}', f'density {density}']
    ins = [f'{w[i]} {ROW} 0 0 0 c{i}' for i in range(cells)]
    mh = max(1, round(mac_side / ROW)) * ROW
    mw = max(1, round(mac_side / SITE)) * SITE
    for m in range(macros):                      # macros along the left and right edges, not overlapping
        col, k = m % 2, m // 2
        y = k * (mh + 4 * ROW)
        if y + mh > H or 2 * mw > W:
            raise SystemExit('gen_netlist: too many macros for this core')
        ins.append(f'{mw} {mh} 1 {0 if col == 0 else W - mw} {y} m{m}')
    out += [f'insts {len(ins)}'] + ins
    pos = r.random((cells, 2))                   # hidden positions
    g = max(1, int(math.sqrt(cells / 8)))
    cellbin = (pos * g).astype(int).clip(0, g - 1)
    key = cellbin[:, 1] * g + cellbin[:, 0]
    order = np.argsort(key, kind='stable')
    start = np.searchsorted(key[order], np.arange(g * g + 1))
    nets = []

    def pin(i):
        return f'{i} {int(r.integers(-w[i] // 2 + 1, w[i] // 2))} {int(r.integers(-ROW // 2 + 1, ROW // 2))}'
    nn = int(cells * 1.1)
    for e in range(nn):
        src = int(r.integers(cells)) if e >= cells else e
        deg = int(r.choice([2, 3, 4, 5, 8, 16], p=[.55, .2, .1, .08, .05, .02]))
        reach = int(min(g, r.geometric(0.6)))    # mostly local, sometimes far
        p = [src]
        for _ in range(deg - 1):
            bx = int(np.clip(cellbin[src, 0] + r.integers(-reach, reach + 1), 0, g - 1))
            by = int(np.clip(cellbin[src, 1] + r.integers(-reach, reach + 1), 0, g - 1))
            a, b = start[by * g + bx], start[by * g + bx + 1]
            p.append(int(order[r.integers(a, b)]) if b > a else int(r.integers(cells)))
        nets.append([pin(i) for i in p])
    for _ in range(2 if cells >= 1000 else 0):   # clock / reset like: above and below the fanout limit of 200
        nets.append([pin(int(i)) for i in r.choice(cells, size=int(r.choice([150, 400])), replace=False)])
    nio = max(8, int(2 * math.sqrt(cells)))      # IO pins on the boundary, each tied to a cell near it
    for k in range(nio):
        t = (k + 0.5) / nio * 4
        s, f = int(t), t - int(t)
        x, y = [(f, 0), (1, f), (1 - f, 1), (0, 1 - f)][s]
        c = int(np.argmin((pos[:, 0] - x) ** 2 + (pos[:, 1] - y) ** 2 + 0.01 * r.random(cells)))
        nets.append([f'-1 {int(x * W)} {int(y * H)}', pin(c)])
    for m in range(macros):
        for _ in range(8):
            nets.append([f'{cells + m} {int(r.integers(-mw // 2, mw // 2))} {int(r.integers(-mh // 2, mh // 2))}', pin(int(r.integers(cells)))])
    out.append(f'nets {len(nets)}')
    for e, p in enumerate(nets):
        out.append(f'{len(p)} n{e}')
        out += p
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--util', type=float, default=0.6)
    ap.add_argument('--density', type=float, default=0.75)
    ap.add_argument('--macros', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f'{a.out} exists: refusing to overwrite')
    a.out.write_text(generate(a.cells, a.seed, a.util, a.density, a.macros))
