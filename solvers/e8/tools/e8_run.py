#!/usr/bin/env python3
"""Matched STANDALONE runs of the E8 placer and their comparison (synthetic or exported netlists; OpenROAD itself is
not involved here: see integrated/).

  run      --bin-dir B --out NEW_DIR --netlist F [...] --seeds 1,2 --arms cpu,cuda [--repeats R] [--threads N]
           Every arm gets the same netlist file, constraints (inside the file), seed and options; arms alternate in
           order. Per run: result.json of the program plus the wall time of the whole process (end to end: start-up,
           reading, CUDA context, transfers, placement, legalization, writing).
  compare  --dir DIR     numerical comparison and QoR / time tables -> DIR/compare.json, compare.md
  costs    --dir DIR --out F    cost table {stage: {backend: {t_ok, t_fail, p_fail, n}}} in the form E9 reads

Arms: cpu (1 thread), cpuN (--threads N), cuda (real CUDA only), shim (host emulation of the CUDA source: numerical
comparison only, never a timing and never a CUDA result). cuda@OPT and shim@OPT (OPT: final, fuse, final+batch,
final+fuse, all, all+long, all+long+fold, all+long+fold+graph) are the same binary with --gpu-opt OPT; plain cuda / shim is the baseline path. Requesting cuda without a CUDA binary or device ends with
exit 3 before anything is compared. Exit: 0 ok, 1 a run or a check failed, 2 usage, 3 CUDA unavailable."""
import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e8_check as K  # noqa: E402

BIN = dict(cpu='e8gp_cpu', cpuN='e8gp_cpu', cuda='e8gp_cuda', shim='e8gp_cudashim')
BACKEND = dict(cpu='cpu', cpuN='cpu', cuda='cuda', shim='cuda-shim')
OPTS = ('final', 'fuse', 'final+batch', 'final+fuse', 'all', 'all+long', 'all+long+fold', 'all+long+fold+graph')      # --gpu-opt settings an arm may name after '@'
# Tolerances used only when the arms are not bit-identical; fixed before any CUDA run
TOL = dict(ip_hpwl=1e-3, gp_hpwl=5e-3, legal_hpwl=1e-2, overflow=5e-3, true_residual=1e-3)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def arm_base(arm):
    return arm.split('@')[0]


def known(arm, names, gpu):
    b, at, o = arm.partition('@')
    return b in names and (not at or (b in gpu and o in OPTS))


def opt_reported(arm):
    """what result.json must say in gpu_opt"""
    o = arm.partition('@')[2]
    return 'final+batch+fuse+long+fold+graph' if o == 'all+long+fold+graph' else 'final+batch+fuse+long+fold' if o == 'all+long+fold' else 'final+batch+fuse+long' if o == 'all+long' else 'final+batch+fuse' if o == 'all' else o or 'none'


def check_opt(arm, res):
    if res.get('gpu_opt', 'none') != opt_reported(arm):
        raise ValueError(f'{arm}: the result is from --gpu-opt {res.get("gpu_opt")}')
    if res.get('profiled'):
        raise ValueError(f'{arm}: a profiled run (every kernel is waited for) is not a result')


def environment():
    def out(c):
        try:
            return subprocess.run(c, capture_output=True, text=True, timeout=20).stdout.strip() or None
        except (OSError, subprocess.TimeoutExpired):
            return None
    cpu = next((l.split(':')[1].strip() for l in (out(['lscpu']) or '').split('\n') if l.startswith('Model name')), platform.machine())
    return dict(cpu=cpu, cores=os.cpu_count(), load=os.getloadavg(), machine=platform.machine(), kernel=platform.release(),
                gpu=out(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader']))


def run(a):
    if a.out.exists():
        print(f'{a.out} exists: refusing to overwrite', file=sys.stderr)
        return 2
    arms = a.arms.split(',')
    bad = [x for x in arms if not known(x, BIN, ('cuda', 'shim'))]
    if bad or len(set(arms)) != len(arms):
        print(f'unknown or repeated arms {bad or arms}', file=sys.stderr)
        return 2
    if any(arm_base(x) == 'cuda' for x in arms) and not (a.bin_dir / BIN['cuda']).is_file():
        print('CUDA UNAVAILABLE: no e8gp_cuda binary (build.sh cuda). Nothing was run.', file=sys.stderr)
        return 3
    for x in arms:
        if not (a.bin_dir / BIN[arm_base(x)]).is_file():
            print(f'missing binary {BIN[arm_base(x)]}', file=sys.stderr)
            return 2
    seeds = [int(x) for x in a.seeds.split(',')]
    if a.repeats < 1 or len(set(seeds)) != len(seeds) or len({f.name for f in a.netlist}) != len(a.netlist):
        print('need at least one repeat, distinct seeds and distinct netlist names', file=sys.stderr)
        return 2
    a.out.mkdir(parents=True)
    (a.out / 'netlists').mkdir()
    man = dict(tier='standalone', arms=arms, seeds=seeds, repeats=a.repeats, threads=a.threads, options=a.options.split(),
               environment=environment(), binaries={x: sha(a.bin_dir / BIN[arm_base(x)]) for x in arms},
               builds={p.name: json.loads(p.read_text()) for p in sorted(a.bin_dir.glob('build_*.json'))}, netlists={}, runs=[])
    for f in a.netlist:
        shutil.copy(f, a.out / 'netlists' / f.name)
        man['netlists'][f.name] = sha(a.out / 'netlists' / f.name)
    rc = 0
    for f in a.netlist:
        for s in seeds:
            for rep in range(a.repeats):
                for x in (arms if (s + rep) % 2 else arms[::-1]):
                    d = a.out / 'runs' / f'{f.stem}_s{s}_{x}_r{rep}'
                    d.mkdir(parents=True)
                    cmd = [str(a.bin_dir / BIN[arm_base(x)]), '--arm', 'cuda' if arm_base(x) in ('cuda', 'shim') else 'cpu', '--in', str(a.out / 'netlists' / f.name),
                           '--out', str(d), '--seed', str(s), '--threads', str(a.threads if x == 'cpuN' else 1)] + (['--gpu-opt', x.split('@')[1]] if '@' in x else []) + man['options']
                    t = time.monotonic()
                    p = subprocess.run(cmd, capture_output=True, text=True)
                    w = time.monotonic() - t
                    (d / 'log').write_text(p.stdout + p.stderr)
                    man['runs'].append(dict(netlist=f.name, seed=s, arm=x, repeat=rep, exit=p.returncode, wall_s=w, dir=str(d.relative_to(a.out))))
                    if p.returncode:
                        print(f'{d.name}: exit {p.returncode}: {p.stderr.strip()}', file=sys.stderr)
                        rc = 3 if p.returncode == 3 else rc or 1
                    if rc == 3:
                        (a.out / 'manifest.json').write_text(json.dumps(man, indent=1) + '\n')
                        return 3
    (a.out / 'manifest.json').write_text(json.dumps(man, indent=1) + '\n')
    print(f'{len(man["runs"])} runs, {sum(r["exit"] != 0 for r in man["runs"])} failed -> {a.out}')
    return rc


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def load(d):
    man = json.loads((d / 'manifest.json').read_text())
    for n, h in man['netlists'].items():
        if sha(d / 'netlists' / n) != h:
            raise SystemExit(f'{n} changed since the runs')
    for r in man['runs']:
        if r['exit'] == 0:
            r['res'] = json.loads((d / r['dir'] / 'result.json').read_text())
            if r['res']['backend'] != BACKEND[arm_base(r['arm'])] or r['res']['seed'] != r['seed']:
                raise SystemExit(f'{r["dir"]}: result is from another backend or seed')
            try:
                check_opt(r['arm'], r['res'])
            except ValueError as e:
                raise SystemExit(f'{r["dir"]}: {e}') from None
    return man


SAME = ('seed', 'target_overflow', 'target_density', 'max_iter', 'ip_rounds_max', 'instances', 'movable', 'nets', 'pins', 'fillers', 'bins')


def compare(d):
    man = load(d)
    checks, pairs, qor = [], [], {}

    def ck(name, ok, detail=''):
        checks.append(dict(check=name, ok=bool(ok), detail=detail))
    # every (netlist, seed, arm, repeat) that was requested, exactly once
    want = [(n, s, x, r) for n in man['netlists'] for s in man['seeds'] for x in man['arms'] for r in range(man['repeats'])]
    by = {}
    for r in man['runs']:
        by.setdefault((r['netlist'], r['seed'], r['arm'], r['repeat']), []).append(r)
    for k in want:
        ck(f'{k[0]} seed {k[1]} {k[2]} repeat {k[3]}: recorded exactly once', len(by.get(k, [])) == 1, f'{len(by.get(k, []))} records')
    extra = sorted(map(str, set(by) - set(want)))
    ck('no run outside the requested netlists, seeds, arms and repeats', want and not extra, ', '.join(extra))
    dirs = [r['dir'] for r in man['runs']]
    ck('every run has its own directory, named after its identity', len(set(dirs)) == len(dirs) and all(Path(r['dir']).name == f'{Path(r["netlist"]).stem}_s{r["seed"]}_{r["arm"]}_r{r["repeat"]}' for r in man['runs']))
    files = ('ip.csv', 'traj.csv', 'global.e8pl', 'legal.e8pl')
    groups, hashes = {}, {}
    for n, s, x, r in want:
        z = by.get((n, s, x, r), [])
        if len(z) != 1:
            continue
        z = z[0]
        ck(f'{z["dir"]}: completed', z['exit'] == 0, f'exit {z["exit"]}')
        if z['exit'] == 0:
            hashes[(n, s, x, r)] = {f: sha(d / z['dir'] / f) for f in files if (d / z['dir'] / f).is_file()}
            groups.setdefault((n, s), {}).setdefault(x, []).append(z)
    first, legal_wanted = man['arms'][0], '--no-legal' not in man['options']
    for n, s, arm, rep in want:
        key, nm = (n, s, arm, rep), f'{n} seed {s} {arm} repeat {rep}'
        if key in hashes:
            z = by[key][0]
            q, h = z['res'], hashes[key]
            base = next(hashes[(n, s, arm, r)] for r in range(man['repeats']) if (n, s, arm, r) in hashes)
            if rep:
                ck(f'{nm}: repeats are identical', h == base)
            num = [q['ip']['hpwl'], q['gp']['hpwl'], q['gp']['overflow'], q['ip']['max_true_residual'], z['wall_s'], *q['ms'].values(), *q['transfer'].values()]
            ck(f'{nm}: every reported value is finite', all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in num) and q['gp']['hpwl'] > 0)
            pl = K.placement(d / 'netlists' / n, d / z['dir'] / 'global.e8pl', bins=q['bins'][0] or None)
            ck(f'{nm}: global HPWL equals the independent value', pl['hpwl'] == q['gp']['hpwl_int'], f'{pl["hpwl"]:.0f}')
            ck(f'{nm}: no cell outside the core', pl['outside_core'] == 0)
            ck(f'{nm}: target overflow reached', q['gp']['overflow'] <= q['target_overflow'], f'{q["gp"]["overflow"]:.4f}')
            ck(f'{nm}: true residual of every initial solve', q['ip']['max_true_residual'] <= TOL['true_residual'], f'{q["ip"]["max_true_residual"]:.2e}')
            if arm.endswith('+graph'):
                g = q.get('graph', {})
                ck(f'{nm}: CUDA graphs were replayed, without a fallback', g.get('requested') and g.get('ran') and g.get('replays', 0) > 0 and g.get('captures', 0) > 0 and g.get('uncaptured_full_chunks') == 0 and not g.get('fallback'), json.dumps(g))
            lg = None
            if q['legal']['ran']:
                lg = K.placement(d / 'netlists' / n, d / z['dir'] / 'legal.e8pl', legal=True, bins=q['bins'][0] or None)
                ck(f'{nm}: legal (independent checker)', lg['legal'] and lg['hpwl'] == q['legal']['hpwl'], f'overlaps {lg["overlaps"]}')
            elif legal_wanted:
                ck(f'{nm}: legal (independent checker)', False, f'the legalizer did not run: {q["legal"]["why"]}')
            qor[f'{n}|{s}|{arm}|{rep}'] = dict(ip_hpwl=q['ip']['hpwl'], gp_hpwl=q['gp']['hpwl'], overflow=q['gp']['overflow'], overflow_real_sizes=pl['overflow_real_sizes'],
                                               iterations=q['gp']['iterations'], legal=lg and lg['legal'], legal_hpwl=q['legal']['hpwl'], max_disp=q['legal']['max_disp'])
        # A graph arm may be listed first. Always check its own uncaptured reference.
        if arm.endswith('+graph') and arm[:-6] in man['arms']:
            other = hashes.get((n, s, arm[:-6], rep))
            ck(f'{nm} vs {arm[:-6]}: graphs change no bit', key in hashes and
               {'ip.csv','traj.csv','global.e8pl'} <= hashes[key].keys() and hashes[key] == other)
        if arm == first:
            continue
        ref = (n, s, first, rep)                  # the same repeat of the first arm, never another one
        if key not in hashes or ref not in hashes:
            ck(f'{nm} vs {first}: numerically equal', False, 'one of the two results is missing')
            continue
        a, b = by[key][0]['res'], by[ref][0]['res']
        ck(f'{nm} vs {first}: same problem and options', all(a[k] == b[k] for k in SAME))
        bit = hashes[key] == hashes[ref]
        e = dict(ip_hpwl=rel(a['ip']['hpwl'], b['ip']['hpwl']), gp_hpwl=rel(a['gp']['hpwl'], b['gp']['hpwl']),
                 legal_hpwl=rel(a['legal']['hpwl'], b['legal']['hpwl']), overflow=abs(a['gp']['overflow'] - b['gp']['overflow']))
        pairs.append(dict(netlist=n, seed=s, arm=arm, repeat=rep, reference=first, bit_identical=bit, errors=e))
        ck(f'{nm} vs {first}: numerically equal', all(e[k] <= TOL[k] for k in e), ('bit-identical files; ' if bit else '') + json.dumps(e))
        if '@' in arm and arm_base(arm) in man['arms']:
            ck(f'{nm} vs {arm_base(arm)}: the switches change no bit', hashes[key] == hashes.get((n, s, arm_base(arm), rep)))
    times = {}
    for (n, s), g in groups.items():
        for arm, rs in g.items():
            if arm_base(arm) == 'shim':
                continue                          # emulation times mean nothing
            t = times.setdefault(n, {}).setdefault(arm, dict(wall=[], ip=[], gp=[], h2d=[], d2h=[], init=[], wait=[], syncs=[], d2h_calls=[], kernels=[]))
            for r in rs:
                m, x = r['res']['ms'], r['res']['transfer']
                for k, v in (('wall', r['wall_s'] * 1e3), ('ip', m['ip']), ('gp', m['gp']), ('h2d', x['h2d_ms']), ('d2h', x['d2h_ms']), ('init', m['device_init']),
                             *((k, x.get(j, 0)) for k, j in (('wait', 'wait_ms'), ('syncs', 'syncs'), ('d2h_calls', 'd2h_calls'), ('kernels', 'kernels')))):
                    t[k].append(v)
    tab = {n: {arm: {k: statistics.median(v) for k, v in t.items()} | dict(n=len(t['wall'])) for arm, t in g.items()} for n, g in times.items()}
    real = any(arm_base(r['arm']) == 'cuda' and r['exit'] == 0 for r in man['runs'])
    ok = all(c['ok'] for c in checks) and bool(groups)
    res = dict(tier='standalone', passed=ok, cuda_measured=real, tolerances=TOL, environment=man['environment'], pairs=pairs, qor=qor, median_ms=tab, checks=checks)
    (d / 'compare.json').write_text(json.dumps(res, indent=1) + '\n')
    L = ['# E8 standalone comparison', '', f'Result: **{"PASSED" if ok else "FAILED"}**, {sum(c["ok"] for c in checks)} of {len(checks)} checks. '
         + ('CUDA was measured on a real device.' if real else '**No CUDA result here**: ' + ('the `shim` arm is a host emulation of the CUDA source (logic only).' if any(arm_base(x) == 'shim' for x in man['arms']) else 'CPU arms only.')), '',
         f'Environment: {man["environment"]["cpu"]}, {man["environment"]["cores"]} cores, load {man["environment"]["load"][0]:.1f} at start, GPU {man["environment"]["gpu"] or "none"}.', '',
         '| netlist | seed | arm | repeats | IP HPWL | GP HPWL | overflow | overflow, real sizes | iterations | legal | legal HPWL |', '|---|---|---|---|---|---|---|---|---|---|---|']
    same = {}
    for k, q in qor.items():                      # one row per distinct result of an arm
        n, s, arm, r = k.split('|')
        same.setdefault((n, s, arm, json.dumps(q)), (q, []))[1].append(r)
    for (n, s, arm, _), (q, rs) in same.items():
        L.append(f'| {n} | {s} | {arm} | {", ".join(rs)} | {q["ip_hpwl"]:,} | {q["gp_hpwl"]:,.0f} | {q["overflow"]:.4f} | {q["overflow_real_sizes"]:.4f} | {q["iterations"]} | {q["legal"]} | {q["legal_hpwl"]:,} |')
    L += ['', '| netlist | seed | repeat | arm vs reference | bit-identical | largest relative error |', '|---|---|---|---|---|---|']
    L += [f'| {p["netlist"]} | {p["seed"]} | {p["repeat"]} | {p["arm"]} vs {p["reference"]} | {p["bit_identical"]} | {max(p["errors"].values()):.2e} |' for p in pairs]
    L += ['', 'Median times in ms (end to end = whole process):', '', '| netlist | arm | runs | end to end | device init | initial placement | global placement | copies to device | copies to host | copies to host, number | host syncs | kernels | wait for kernels |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    L += [f'| {n} | {arm} | {t["n"]} | {t["wall"]:.1f} | {t["init"]:.1f} | {t["ip"]:.1f} | {t["gp"]:.1f} | {t["h2d"]:.2f} | {t["d2h"]:.2f} | {t["d2h_calls"]:.0f} | {t["syncs"]:.0f} | {t["kernels"]:.0f} | {t["wait"]:.1f} |' for n, g in tab.items() for arm, t in g.items()]
    bad = [c for c in checks if not c['ok']]
    L += ['', 'Failed checks:'] + [f'- {c["check"]}: {c["detail"]}' for c in bad] if bad else []
    (d / 'compare.md').write_text('\n'.join(L) + '\n')
    print(f'E8 STANDALONE COMPARE {"PASSED" if ok else "FAILED"}: {sum(c["ok"] for c in checks)}/{len(checks)} checks, '
          f'{sum(p["bit_identical"] for p in pairs)}/{len(pairs)} pairs bit-identical, CUDA measured: {real}')
    for c in bad:
        print('  FAIL', c['check'], c['detail'])
    return 0 if ok else 1


def costs(d, out, cuda='cuda'):
    if out.exists():
        print(f'{out} exists: refusing to overwrite', file=sys.stderr)
        return 2
    man, tab = load(d), {}
    for arm, be in (('cpu', 'cpu'), (cuda, 'cuda')):          # shim is never a cost
        rs = [r for r in man['runs'] if r['arm'] == arm]
        ok, bad = [r for r in rs if r['exit'] == 0], [r for r in rs if r['exit']]
        if not ok:
            continue
        tf = sum(r['wall_s'] for r in bad) / len(bad) if bad else 0.0
        for st, f in (('e8_initial_place', lambda r: r['res']['ms']['ip'] / 1e3), ('e8_global_place', lambda r: r['res']['ms']['gp'] / 1e3), ('e8_end_to_end', lambda r: r['wall_s'])):
            v = [f(r) for r in ok]
            tab.setdefault(st, {})[be] = dict(t_ok=sum(v) / len(v), t_fail=tf, p_fail=len(bad) / len(rs), n=len(rs))
    if not tab:
        print('no completed cpu or cuda run: no cost table', file=sys.stderr)
        return 1
    missing = [b for b in ('cpu', 'cuda') if b not in tab['e8_end_to_end']]
    out.write_text(json.dumps(tab, indent=1, sort_keys=True) + '\n')
    print(f'costs: {sorted(tab)} for {sorted(tab["e8_end_to_end"])}; missing backends: {missing or "none"} (standalone placement stages; no simulation stage)')
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('run')
    p.add_argument('--bin-dir', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--netlist', type=Path, nargs='+', required=True); p.add_argument('--seeds', default='1'); p.add_argument('--arms', required=True)
    p.add_argument('--repeats', type=int, default=1); p.add_argument('--threads', type=int, default=4); p.add_argument('--options', default='')
    p = sp.add_parser('compare'); p.add_argument('--dir', type=Path, required=True)
    p = sp.add_parser('costs'); p.add_argument('--dir', type=Path, required=True); p.add_argument('--out', type=Path, required=True); p.add_argument('--cuda-arm', default='cuda', help='cuda or cuda@OPT')
    a = ap.parse_args()
    sys.exit(run(a) if a.cmd == 'run' else compare(a.dir) if a.cmd == 'compare' else costs(a.dir, a.out, a.cuda_arm) if known(a.cuda_arm, ('cuda',), ('cuda',)) else 2)
