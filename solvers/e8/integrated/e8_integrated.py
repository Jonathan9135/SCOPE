#!/usr/bin/env python3
"""Matched INTEGRATED runs: the same OpenROAD binary, design, constraints and seed for every arm.

  e8_integrated.py run --openroad BIN --design X.odb|X.def [--lef F ...] --density D --overflow O --seeds 1,2
                       --arms native,ext-cpu,ext-cuda[,ip-cpu,ip-cuda] --bin-dir B --out NEW_DIR [--repeats R] [--threads N]
  e8_integrated.py compare --dir DIR

Arms: native = stock global_placement; ip-* = the same with the in-process initial placement solver (needs an
OpenROAD built with ../inproc_ip); ext-* = e8gp on the exported problem, result imported. Only the arms ext-cpu /
ext-cuda and ip-cpu / ip-cuda are matched pairs (same algorithm, other backend); native is the reference flow and
uses another placer implementation. All arms then run the same detailed_placement and check_placement, and one
independent evaluator (tools/e8_check.py) measures HPWL, overflow and legality from the dumped positions.
ext-cuda@OPT (final, fuse, final+batch, final+fuse, all) is ext-cuda with e8gp --gpu-opt OPT: matched with ext-cpu in
the same way, and its positions must be those of ext-cuda byte for byte when that arm is in the batch.
OpenROAD's placer has no seed option: the seed only drives the e8gp fillers, and native / ip repeats show noise.

Exit: 0 ok, 1 an arm or a check failed, 2 usage or an unusable flow script, 3 CUDA unavailable, 4 OpenROAD (or the patched build) unavailable.
Unavailable tools stop the run before any arm starts; no arm is replaced by another."""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
import e8_check as K  # noqa: E402
import e8_run as R  # noqa: E402

ARMS = ('native', 'ip-cpu', 'ip-cuda', 'ext-cpu', 'ext-cuda')
TOL = dict(ext=dict(global_hpwl=5e-3, legal_hpwl=1e-2), ip=dict(global_hpwl=2e-2, legal_hpwl=2e-2))      # fixed before any CUDA run


def known(arm):
    return R.known(arm, ARMS, ('ext-cuda',))


def pairs(arms):
    return [(x, 'ext-cpu') for x in arms if R.arm_base(x) == 'ext-cuda'] + [('ip-cuda', 'ip-cpu')]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def preflight(a, arms):
    exe = shutil.which(str(a.openroad)) if a.openroad else None
    if not exe:
        return 4, f'OPENROAD UNAVAILABLE: {a.openroad or "no --openroad given"} is not an executable'
    v = subprocess.run([exe, '-version'], capture_output=True, text=True)
    if v.returncode:
        return 4, f'OPENROAD UNAVAILABLE: {exe} -version exits {v.returncode}: {v.stderr.strip()[:200]}'
    exe = os.path.abspath(exe)                # every arm runs in its own directory
    real = Path(exe).resolve()
    if any(x.startswith('ip-') for x in arms):
        cand = [real] + [p for p in (real.with_name('.' + real.name + '-wrapped'),) if p.is_file()]
        if not any(b'GPL_IP_SOLVER' in p.read_bytes() for p in cand):
            return 4, f'PATCHED OPENROAD UNAVAILABLE: {real} does not contain GPL_IP_SOLVER (build it with inproc_ip)'
    bases = {R.arm_base(x) for x in arms}
    for arm, b in (('ext-cpu', 'e8gp_cpu'), ('ext-cuda', 'e8gp_cuda')):
        if arm in bases and not (a.bin_dir and (a.bin_dir / b).is_file()):
            return (3, f'CUDA UNAVAILABLE: no {b} in {a.bin_dir}') if 'cuda' in arm else (2, f'missing {b} in {a.bin_dir}')
    if bases & {'ip-cuda', 'ext-cuda'}:
        try:
            n = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=30)
            good = n.returncode == 0 and 'GPU' in n.stdout
        except (OSError, subprocess.TimeoutExpired):
            good = False
        if not good:
            return 3, 'CUDA UNAVAILABLE: nvidia-smi -L lists no device'
    return 0, (exe, (v.stdout + v.stderr).strip())


def ip_evidence(log, arm):
    """the in-process arm must prove from its own log which backend solved every system"""
    s = [dict(re.findall(r'(\w+) ("[^"]*"|\S+)', l.split('summary', 1)[1])) for l in log.split('\n') if '[InitialPlace-solver] summary' in l]
    want = 'gpu' if arm == 'ip-cuda' else 'cpu'
    ok = bool(s) and all(x.get('backend') == want and x.get('fallback') == 'no' and int(x.get('solves', 0)) > 0 for x in s)
    return ok, s


def import_evidence(log, d):
    """the log must report one import of exactly the movable instances of the exported problem"""
    got = re.findall(r'^E8 import: (\d+) instances$', log, re.M)
    want = len(K.Design(d / 'problem.e8n').mov)
    return got == [str(want)], f'imported {got}, movable {want}'


def run(a):
    arms = a.arms.split(',')
    if not all(map(known, arms)) or len(set(arms)) != len(arms):
        print(f'unknown or repeated arms: {a.arms}', file=sys.stderr)
        return 2
    if a.repeats < 1 or len(set(a.seeds.split(','))) != len(a.seeds.split(',')):
        print('need at least one repeat and distinct seeds', file=sys.stderr)
        return 2
    helper = HERE / 'e8_odb.tcl'               # absolute: openroad -exit gives the flow script no usable `info script`
    for f, end in ((HERE / 'e8_flow.tcl', 'puts "E8_FLOW_DONE $arm"'), (helper, 'proc e8_odb_complete {} { return 1 }')):
        try:
            whole = f.is_absolute() and f.read_text().endswith(end + '\n')
        except (OSError, UnicodeDecodeError):
            whole = False
        if not whole:
            print(f'E8 SCRIPT UNUSABLE: {f} is missing, unreadable or truncated. Nothing was run.', file=sys.stderr)
            return 2
    if a.out.exists():
        print(f'{a.out} exists: refusing to overwrite', file=sys.stderr)
        return 2
    rc, info = preflight(a, arms)
    if rc:
        print(info + '. Nothing was run.', file=sys.stderr)
        return rc
    exe, ver = info
    a.out.mkdir(parents=True)
    out = a.out.resolve()
    man = dict(tier='integrated', mock='MOCK' in ver, openroad=exe, openroad_version=ver, openroad_sha256=sha(Path(exe).resolve()), arms=arms,
               design=str(a.design), design_sha256=sha(a.design), lefs={str(f): sha(f) for f in a.lef}, density=a.density, overflow=a.overflow,
               seeds=[int(x) for x in a.seeds.split(',')], repeats=a.repeats, threads=a.threads, environment=R.environment(),
               flow_sha256={f: sha(HERE / f) for f in ('e8_flow.tcl', 'e8_odb.tcl')}, binaries={}, runs=[])
    for arm, b in (('ext-cpu', 'e8gp_cpu'), ('ext-cuda', 'e8gp_cuda')):
        if any(R.arm_base(x) == arm for x in arms):
            man['binaries'][b] = sha(a.bin_dir / b)
    bad = 0
    for s in man['seeds']:
        for rep in range(a.repeats):
            for arm in (arms if (s + rep) % 2 else arms[::-1]):
                d = out / f's{s}_{arm}_r{rep}'
                d.mkdir()
                env = {k: v for k, v in os.environ.items() if not k.startswith(('E8_', 'GPL_IP_')) or k.startswith('E8_MOCK')}
                env.update(E8_ODB_TCL=str(helper), E8_ARM=arm, E8_DESIGN=str(a.design.resolve()), E8_LEF=' '.join('{%s}' % f.resolve() for f in a.lef), E8_OUT=str(d), E8_DENSITY=str(a.density),
                           E8_OVERFLOW=str(a.overflow), E8_SEED=str(s), E8_THREADS=str(a.threads))
                if arm.startswith('ext-'):
                    be, _, opt = arm[4:].partition('@')
                    env.update(E8_GP=str((a.bin_dir / f'e8gp_{be}').resolve()), E8_GP_ARM=be, E8_GP_OPT=opt)
                if arm.startswith('ip-'):
                    env['GPL_IP_SOLVER'] = 'gpu' if arm == 'ip-cuda' else 'cpu'
                t = time.monotonic()
                p = subprocess.run([exe, '-exit', str(HERE / 'e8_flow.tcl')], capture_output=True, text=True, env=env, cwd=d)
                w = time.monotonic() - t
                log = p.stdout + p.stderr
                (d / 'log').write_text(log)
                r = dict(arm=arm, seed=s, repeat=rep, exit=p.returncode, wall_s=w, dir=d.name,
                         done=p.returncode == 0 and f'E8_FLOW_DONE {arm}' in log and (d / 'flow.json').is_file())
                if arm.startswith('ip-') and r['done']:
                    r['done'], r['ip_summary'] = ip_evidence(log, arm)
                if arm.startswith('ext-') and r['done']:
                    g = json.loads((d / 'result.json').read_text())
                    r['import_complete'], r['import_detail'] = import_evidence(log, d)
                    r['done'] = g['backend'] == be and g.get('gpu_opt', 'none') == R.opt_reported(arm) and not g.get('profiled') and g['status'] == 'ok' and r['import_complete']
                bad += not r['done']
                man['runs'].append(r)
                print(f'{d.name}: {"ok" if r["done"] else "FAILED"} {w:.1f} s', flush=True)
    (out / 'manifest.json').write_text(json.dumps(man, indent=1) + '\n')
    return 1 if bad else 0


def identity_checks(man, ck):
    """every (arm, seed, repeat) the manifest promises, exactly once -> {(arm, seed, repeat): run}"""
    arms, seeds, reps = man['arms'], man['seeds'], man['repeats']
    ck('the manifest names distinct known arms, distinct seeds and at least one repeat',
       arms and len(set(arms)) == len(arms) and all(map(known, arms)) and seeds and len(set(seeds)) == len(seeds) and type(reps) is int and reps >= 1, f'{arms} {seeds} {reps}')
    want = [(x, s, r) for x in arms for s in seeds for r in range(reps if type(reps) is int else 0)]
    by = {}
    for r in man['runs']:
        by.setdefault((r['arm'], r['seed'], r['repeat']), []).append(r)
    for k in want:
        ck(f's{k[1]}_{k[0]}_r{k[2]}: recorded exactly once', len(by.get(k, [])) == 1, f'{len(by.get(k, []))} records')
    extra = sorted(map(str, set(by) - set(want)))
    ck('no run outside the requested arms, seeds and repeats', not extra, ', '.join(extra))
    dirs = [r['dir'] for r in man['runs']]
    ck('every run has its own directory, named after its identity', len(set(dirs)) == len(dirs) and all(r['dir'] == f's{r["seed"]}_{r["arm"]}_r{r["repeat"]}' for r in man['runs']))
    return {k: by[k][0] for k in want if len(by.get(k, [])) == 1}


def positive(*v):
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in v)


def load_run(p, r, ck):
    """fills r from the files of this one run; raises on an unreadable or foreign file"""
    f = json.loads((p / 'flow.json').read_text())
    if f['arm'] != r['arm']:
        raise ValueError(f'flow.json is from arm {f["arm"]}')
    g, l = K.placement(p / 'problem.e8n', p / 'placed_global.e8pl'), K.placement(p / 'problem.e8n', p / 'placed_legal.e8pl', legal=True)
    r.update(global_hpwl=g['hpwl'], overflow=g['overflow_real_sizes'], outside=g['outside_core'], legal_hpwl=l['hpwl'], legal=l['legal'], overlaps=l['overlaps'], openroad_legal=f['check_placement'], ms=f['ms'])
    ck(f'{r["dir"]}: check_placement and the independent checker both legal', l['legal'] is True and f['check_placement'] is True, f'overlaps {l["overlaps"]}, OpenROAD {f["check_placement"]}')
    num = [r['global_hpwl'], r['legal_hpwl'], r['wall_s'], f['ms']['global_placement']]
    ck(f'{r["dir"]}: HPWL, overflow and times are finite', positive(*num) and math.isfinite(r['overflow']) and r['overflow'] >= 0, f'{num} {r["overflow"]}')
    if r['arm'].startswith('ext-'):
        e = json.loads((p / 'result.json').read_text())
        R.check_opt(r['arm'], e)
        if e['backend'] != R.arm_base(r['arm'])[4:] or e['seed'] != r['seed']:
            raise ValueError(f'result.json is from backend {e["backend"]}, seed {e["seed"]}')
        r['transfer_ms'] = e['transfer']['h2d_ms'] + e['transfer']['d2h_ms']
        r['gpu'] = {k: e['transfer'].get(k, 0) for k in ('d2h_calls', 'syncs', 'kernels', 'wait_ms')}
        own = [e['gp']['hpwl'], e['gp']['overflow'], e['ip']['hpwl']]
        ck(f'{r["dir"]}: the placer reports finite values', positive(*own) and math.isfinite(r['transfer_ms']) and r['transfer_ms'] >= 0, f'{own} {r["transfer_ms"]}')
        ck(f'{r["dir"]}: every movable instance was imported', *import_evidence((p / 'log').read_text(), p))
        ck(f'{r["dir"]}: imported positions are the placer\'s', (p / 'placed_global.e8pl').read_bytes() == (p / 'global.e8pl').read_bytes())


def compare(d):
    man, checks, rows = json.loads((d / 'manifest.json').read_text()), [], []

    def ck(n, ok, det=''):
        checks.append(dict(check=n, ok=bool(ok), detail=det))
    runs, good, probs = identity_checks(man, ck), {}, {}
    for k, r in runs.items():
        ck(f'{r["dir"]}: completed', r['done'] is True and r['exit'] == 0, f'exit {r["exit"]}')
        if r['done'] is not True or r['exit'] != 0:
            continue
        try:
            probs[k] = sha(d / r['dir'] / 'problem.e8n')
            load_run(d / r['dir'], r, ck)
            good[k] = r
        except (OSError, ValueError, KeyError, TypeError, SystemExit) as e:
            ck(f'{r["dir"]}: results readable', False, f'{type(e).__name__}: {e}')
    ck('every arm saw the same exported problem', len(set(probs.values())) == 1, f'{len(set(probs.values()))} different files')
    matched = 0
    reps = range(man['repeats']) if type(man['repeats']) is int else ()
    for x, y in pairs(man['arms']):
        if x in man['arms'] and y not in man['arms']:
            ck(f'{x} has its matched arm {y}', False, f'{y} was not requested, so {x} cannot be compared')
        if not (x in man['arms'] and y in man['arms']):
            continue
        for s in man['seeds']:
            for rep in reps:
                a, b = good.get((x, s, rep)), good.get((y, s, rep))
                if not (a and b):
                    ck(f'seed {s} repeat {rep}: {x} vs {y}', False, 'one of the two results is missing or unusable')
                    continue
                matched += 1
                if '@' in x and R.arm_base(x) in man['arms']:
                    z = good.get((R.arm_base(x), s, rep))
                    ck(f'seed {s} repeat {rep}: {x} places exactly as {R.arm_base(x)}', z and (d / a['dir'] / 'global.e8pl').read_bytes() == (d / z['dir'] / 'global.e8pl').read_bytes())
                for k, t in TOL[x.split('-')[0]].items():
                    e = R.rel(a[k], b[k]) if positive(a[k], b[k]) else math.inf
                    ck(f'seed {s} repeat {rep}: {x} vs {y}: {k}', e <= t, f'{a[k]} vs {b[k]}, relative difference {e:.2e}, limit {t}')
    ok = all(c['ok'] for c in checks) and bool(good)
    L = ['# E8 integrated comparison', '', ('**MOCK OpenROAD: this only tests the scripts and is not a result.**' if man['mock'] else f'OpenROAD {man["openroad_version"]}') + '', '',
         f'Result: **{"PASSED" if ok else "FAILED"}**, {sum(c["ok"] for c in checks)} of {len(checks)} checks. CPU / CUDA results compared: {matched}, each repeat with the same repeat of the other arm.', '',
         'A range is the smallest and largest value over the repeats.', '',
         '| arm | seed | usable runs | global HPWL | overflow, real sizes | legal HPWL | legal | median end to end s | global placement s | e8gp copies ms | copies to host | kernels | wait ms |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']

    def span(v, f):
        return f.format(min(v)) if min(v) == max(v) else f.format(min(v)) + ' to ' + f.format(max(v))
    for arm in man['arms']:
        for s in man['seeds']:
            g = [good[(arm, s, r)] for r in reps if (arm, s, r) in good]
            if g:
                md = lambda f: statistics.median(f(r) for r in g)  # noqa: E731
                q = dict(arm=arm, seed=s, runs=len(g), requested=len(reps), **{k: [r[k] for r in g] for k in ('global_hpwl', 'legal_hpwl', 'overflow')}, legal=all(r['legal'] and r['openroad_legal'] for r in g),
                         wall_s=md(lambda r: r['wall_s']), gp_s=md(lambda r: r['ms']['global_placement'] / 1e3))
                rows.append(q)
                copies = f'{md(lambda r: r["transfer_ms"]):.2f} | ' + ' | '.join(f'{md(lambda r: r["gpu"][k]):.0f}' for k in ('d2h_calls', 'kernels', 'wait_ms')) if arm.startswith('ext-') else ' |  |  | '
                if arm.startswith('ext-'):
                    q['gpu'] = {k: md(lambda r: r['gpu'][k]) for k in g[0]['gpu']}
                L.append(f'| {arm} | {s} | {q["runs"]} of {len(reps)} | {span(q["global_hpwl"], "{:,.0f}")} | {span(q["overflow"], "{:.4f}")} | {span(q["legal_hpwl"], "{:,.0f}")} | {q["legal"]} | {q["wall_s"]:.2f} | {q["gp_s"]:.2f} | {copies} |')
    bad = [c for c in checks if not c['ok']]
    L += ['', 'Failed checks:'] + [f'- {c["check"]}: {c["detail"]}' for c in bad] if bad else []
    (d / 'compare.json').write_text(json.dumps(dict(tier='integrated', mock=man['mock'], passed=ok, matched_results=matched, rows=rows, checks=checks, tolerances=TOL), indent=1) + '\n')
    (d / 'compare.md').write_text('\n'.join(L) + '\n')
    print(f'E8 INTEGRATED COMPARE {"PASSED" if ok else "FAILED"}{" (MOCK OpenROAD, scripts only)" if man["mock"] else ""}: {sum(c["ok"] for c in checks)}/{len(checks)} checks, {matched} CPU / CUDA results matched')
    for c in bad:
        print('  FAIL', c['check'], c['detail'])
    return 0 if ok else 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('run')
    p.add_argument('--openroad', default=os.environ.get('OPENROAD')); p.add_argument('--design', type=Path, required=True); p.add_argument('--lef', type=Path, nargs='*', default=[])
    p.add_argument('--density', type=float, required=True); p.add_argument('--overflow', type=float, default=0.1); p.add_argument('--seeds', default='1'); p.add_argument('--arms', required=True)
    p.add_argument('--bin-dir', type=Path); p.add_argument('--repeats', type=int, default=1); p.add_argument('--threads', type=int, default=1); p.add_argument('--out', type=Path, required=True)
    p = sp.add_parser('compare'); p.add_argument('--dir', type=Path, required=True)
    a = ap.parse_args()
    sys.exit(run(a) if a.cmd == 'run' else compare(a.dir))
