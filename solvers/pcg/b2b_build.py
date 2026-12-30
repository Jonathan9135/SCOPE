#!/usr/bin/env python3
"""Build InitialPlace-style linear systems from an ip_dump (tier E1, offline).

This is a RECONSTRUCTION of quadratic initial placement with the Bound2Bound (B2B)
net model (Spindler et al., Kraftwerk2, TCAD 2008), not OpenROAD gpl's own matrices:
  * pins sit at instance centres (pin offsets ignored)
  * movable cells start at the core centre
  * B2B weight w_ij = 2 / ((P-1) * max(|x_i - x_j|, min_dist))
  * a small diagonal regulariser (reg * mean diagonal) keeps components without a fixed
    pin non-singular; positions are clamped to the core after each solve
Every assumption is written into systems/meta.json.  Results from these systems are
"offline kernel" evidence and must never be reported as integrated gpl results.

Output per iteration k and axis a: systems/k{k:02d}_{a}.csr  (format: see write_csr)
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

MAGIC = b"CSR1"


def write_csr(path, indptr, indices, data, b, x0):
    n = len(indptr) - 1
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<qq", n, len(indices)))
        f.write(np.asarray(indptr, dtype="<i8").tobytes())
        f.write(np.asarray(indices, dtype="<i4").tobytes())
        f.write(np.asarray(data, dtype="<f8").tobytes())
        f.write(np.asarray(b, dtype="<f8").tobytes())
        f.write(np.asarray(x0, dtype="<f8").tobytes())


def read_csr(path):
    raw = Path(path).read_bytes()
    assert raw[:4] == MAGIC, "bad magic"
    n, nnz = struct.unpack("<qq", raw[4:20])
    o = 20
    def take(dt, cnt):
        nonlocal o
        a = np.frombuffer(raw, dtype=dt, count=cnt, offset=o)
        o += a.nbytes
        return a
    indptr = take("<i8", n + 1); indices = take("<i4", nnz); data = take("<f8", nnz)
    b = take("<f8", n); x0 = take("<f8", n)
    return indptr, indices, data, b, x0


def load_dump(d: Path):
    ins = []
    with open(d / "ip_insts.tsv") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            ins.append((int(p[0]), int(p[2]), float(p[3]), float(p[4])))
    ids = np.array([i[0] for i in ins]); assert (ids == np.arange(len(ins))).all(), "ids not dense"
    movable = np.array([i[1] for i in ins], dtype=bool)
    cx = np.array([i[2] for i in ins]); cy = np.array([i[3] for i in ins])
    nets = []
    cur = None
    with open(d / "ip_nets.txt") as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == "N":
                cur = []
                nets.append(cur)
            elif t[0] == "P":
                cur.append(("P", int(t[1])))
            elif t[0] == "F":
                cur.append(("F", float(t[1]), float(t[2])))
    core = {}
    for line in open(d / "ip_core.tsv"):
        p = line.split()
        core[p[0]] = [float(v) for v in p[1:]]
    return movable, cx, cy, nets, core


def assemble(nets_idx, pos_m, fixed_pos, n, min_dist, reg):
    """nets_idx: list of (mov_idx array (-1 = fixed), fixed coord array) per net, for one axis."""
    rows, cols, vals = [], [], []
    b = np.zeros(n)
    diag = np.zeros(n)
    for mi, fc in nets_idx:
        P = len(mi)
        x = np.where(mi >= 0, pos_m[np.maximum(mi, 0)], fc)
        lo, hi = int(np.argmin(x)), int(np.argmax(x))
        if lo == hi:
            hi = (lo + 1) % P
        pairs = [(lo, hi)] + [(p, e) for p in range(P) if p not in (lo, hi) for e in (lo, hi)]
        for i, j in pairs:
            w = 2.0 / ((P - 1) * max(abs(x[i] - x[j]), min_dist))
            a, c = mi[i], mi[j]
            if a >= 0 and c >= 0:
                if a == c:
                    continue
                diag[a] += w; diag[c] += w
                rows += [a, c]; cols += [c, a]; vals += [-w, -w]
            elif a >= 0:
                diag[a] += w; b[a] += w * x[j]
            elif c >= 0:
                diag[c] += w; b[c] += w * x[i]
    md = diag[diag > 0].mean() if (diag > 0).any() else 1.0
    d_reg = reg * md
    diag = diag + d_reg
    b = b + d_reg * pos_m  # regulariser anchors to current position (keeps SPD, tiny pull)
    rows = np.concatenate([np.array(rows, dtype=np.int64), np.arange(n)])
    cols = np.concatenate([np.array(cols, dtype=np.int64), np.arange(n)])
    vals = np.concatenate([np.array(vals, dtype=float), diag])
    order = np.lexsort((cols, rows))
    rows, cols, vals = rows[order], cols[order], vals[order]
    keep = np.ones(len(rows), dtype=bool)
    keep[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
    grp = np.cumsum(keep) - 1
    v = np.zeros(keep.sum()); np.add.at(v, grp, vals)
    r, c = rows[keep], cols[keep]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, r + 1, 1)
    indptr = np.cumsum(indptr)
    return indptr, c.astype(np.int32), v, b, d_reg


def spmv(indptr, indices, data, x):
    # every row has a diagonal entry (assemble adds one), so no empty segments
    return np.add.reduceat(data * x[indices], indptr[:-1])


def csr_diag(indptr, indices, data):
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    m = indices == rows
    return np.bincount(rows[m], weights=data[m], minlength=len(indptr) - 1)


def pcg(indptr, indices, data, b, x0, tol, maxit):
    diag = csr_diag(indptr, indices, data)
    x = x0.copy(); r = b - spmv(indptr, indices, data, x); z = r / diag; p = z.copy()
    rz = r @ z; nb = np.linalg.norm(b) or 1.0
    for k in range(maxit):
        if np.linalg.norm(r) / nb <= tol:
            return x, k
        Ap = spmv(indptr, indices, data, p); alpha = rz / (p @ Ap)
        x += alpha * p; r -= alpha * Ap; z = r / diag
        rz2 = r @ z; p = z + (rz2 / rz) * p; rz = rz2
    return x, maxit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, required=True, help="eda-ipdump run dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--min-dist-um", type=float, default=1.0)
    ap.add_argument("--reg", type=float, default=1e-6)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--maxit", type=int, default=1000)
    a = ap.parse_args()
    movable, cx, cy, nets, core = load_dump(a.dump)
    dbu = core.get("dbu_per_um", [1000.0])[0]
    mov_ids = np.nonzero(movable)[0]
    mindex = -np.ones(len(movable), dtype=np.int64); mindex[mov_ids] = np.arange(len(mov_ids))
    n = len(mov_ids)
    nets_xy = []
    for net in nets:
        mi, fx, fy = [], [], []
        for p in net:
            if p[0] == "P":
                k = mindex[p[1]]
                mi.append(k); fx.append(cx[p[1]]); fy.append(cy[p[1]])
            else:
                mi.append(-1); fx.append(p[1]); fy.append(p[2])
        nets_xy.append((np.array(mi), np.array(fx), np.array(fy)))
    c = core["core"]
    px = np.full(n, (c[0] + c[2]) / 2.0); py = np.full(n, (c[1] + c[3]) / 2.0)
    a.out.mkdir(parents=True, exist_ok=False)
    sysdir = a.out / "systems"; sysdir.mkdir()
    log = []
    def hp():
        tot = 0.0
        for m, fx, fy in nets_xy:
            x = np.where(m >= 0, px[np.maximum(m, 0)], fx)
            y = np.where(m >= 0, py[np.maximum(m, 0)], fy)
            tot += np.ptp(x) + np.ptp(y)
        return tot / dbu
    log.append({"iter": 0, "hpwl_um": hp()})
    for k in range(1, a.iters + 1):
        t0 = time.perf_counter()
        for axis in ("x", "y"):
            cur = px if axis == "x" else py
            nidx = [(m, fx if axis == "x" else fy) for m, fx, fy in nets_xy]
            indptr, indices, data, b, d_reg = assemble(nidx, cur, None, n, a.min_dist_um * dbu, a.reg)
            write_csr(sysdir / f"k{k:02d}_{axis}.csr", indptr, indices, data, b, cur)
            sol, its = pcg(indptr, indices, data, b, cur, a.tol, a.maxit)
            lo, hi = (c[0], c[2]) if axis == "x" else (c[1], c[3])
            sol = np.clip(sol, lo, hi)
            if axis == "x":
                px = sol
            else:
                py = sol
        log.append({"iter": k, "hpwl_um": hp(), "build_solve_seconds": time.perf_counter() - t0,
                    "n": n, "nnz": int(len(indices)), "builder_pcg_iters_last_axis": its})
        print(json.dumps(log[-1]), flush=True)
    meta = {"source_dump": str(a.dump), "movable": n, "nets": len(nets), "iters": a.iters,
            "min_dist_um": a.min_dist_um, "reg_relative": a.reg, "builder_tol": a.tol,
            "assumptions": ["pins at instance centres", "movable start at core centre", "B2B weights (Spindler 2008)",
                            "diagonal regulariser anchored to current position", "clamp to core after solve",
                            "NOT OpenROAD gpl's own matrices"], "progress": log}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"systems: {sysdir}")


if __name__ == "__main__":
    sys.exit(main())
