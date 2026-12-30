#!/usr/bin/env python3
"""test_e8.py WORKDIR [PART ...] -- local tests of the E8 framework. WORKDIR must not exist. Exit 0 only if all pass.
Parts (default all): operators mutants arms gpuopt gpumut graph graphmut errors legal compare bundle integrated patch inproc
bundle, integrated, patch and inproc are skipped, and said to be, where integrated/ or inproc_ip/ is missing (solver-only copy).
"cuda-shim" is a host emulation: these tests show the logic of the CUDA source, never that it runs on a GPU."""
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H / 'tools'))
import e8_check as K  # noqa: E402

PARTS = ('operators', 'mutants', 'arms', 'gpuopt', 'gpumut', 'graph', 'graphmut', 'errors', 'legal', 'compare', 'bundle', 'integrated', 'patch', 'inproc')
if len(sys.argv) < 2 or set(sys.argv[2:]) - set(PARTS):
    sys.exit(__doc__)
W = Path(sys.argv[1])
W.mkdir(parents=True)
W = W.resolve()
todo = list(sys.argv[2:] or PARTS)
for part, need in (('bundle', ('integrated', 'run_integrated.sh')), ('integrated', ('integrated',)), ('patch', ('inproc_ip',)), ('inproc', ('inproc_ip',))):
    if part in todo and not all((H / x).exists() for x in need):
        todo.remove(part)
        print(f'SKIP {part}: {" and ".join(need)} not in this copy')
n_ok, bad = 0, []
JOBS = 2


def ck(name, ok, detail=''):
    global n_ok
    n_ok += bool(ok)
    if not ok:
        bad.append(name)
    print(('ok   ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail or not ok else ''), flush=True)


def sh(*c, env=None, cwd=None):
    return subprocess.run([str(x) for x in c], capture_output=True, text=True, env=os.environ | (env or {}), cwd=cwd)


def gen(name, *o):
    f = W / name
    p = sh(sys.executable, H / 'tools/gen_netlist.py', '--out', f, *o)
    assert p.returncode == 0, p.stderr
    return f


def gp(binary, netlist, out, *o, arm=None, env=None):
    d = W / out
    d.mkdir(parents=True, exist_ok=True)
    return sh(B / binary, '--arm', arm or ('cpu' if binary == 'e8gp_cpu' else 'cuda'), '--in', netlist, '--out', d, *o, env=env), d


B = W / 'bin'
with ThreadPoolExecutor(JOBS) as ex:
    for p in ex.map(lambda a: sh('bash', H / 'build.sh', a, B), ('cpu', 'shim')):
        if p.returncode or 'warning' in p.stderr:
            sys.exit('build failed or warned:\n' + p.stderr)
A = gen('a.e8n', '--cells', 600, '--seed', 5, '--macros', 2)
C = gen('c.e8n', '--cells', 1500, '--seed', 9, '--util', 0.5, '--density', 0.65)
FILES = ('ip.csv', 'traj.csv', 'global.e8pl', 'legal.e8pl')

if 'operators' in todo:
    for nm, f in (('600 cells, 2 macros', A), ('1500 cells, no macros, high-fanout nets', C)):
        p, d = gp('e8gp_cpu', f, 'ops_' + f.stem, '--dump', W / f'{f.stem}.ops', '--no-gp')
        r = K.operators(W / f'{f.stem}.ops', f)
        ck(f'operators against the independent checker: {nm}', p.returncode == 0 and not K.judge(r), f'failed {K.judge(r)}; worst force error {r["wirelength_force_vs_finite_difference"]:.1e}')
    # first solve against a dense direct solution; 4000 iterations allowed so the iterative solve itself converges
    d = K.Design(A)
    nr = len(d.mov)
    slot = np.full(len(d.w), -1); slot[d.mov] = np.arange(nr)
    cx, cy = (d.x0 + d.w // 2).astype(float), (d.y0 + d.h // 2).astype(float)
    cx[d.mov], cy[d.mov] = (d.lx + d.ux) // 2, (d.ly + d.uy) // 2
    p, o = gp('e8gp_cpu', A, 'one', '--ip-iters', 1, '--no-gp', '--no-legal')
    x, y = K.read_pl(o / 'global.e8pl', d)
    for ax, (v, c, s) in enumerate(((x, cx, d.w), (y, cy, d.h))):
        M, b = K.b2b(d, slot, c, ax, nr)
        z = np.linalg.solve(M, b)
        got = v + s[d.mov] // 2
        e = np.linalg.norm(got - z) / np.linalg.norm(z)
        ck(f'first initial placement solve, {"xy"[ax]}: equals the dense direct solution', e < 2e-3, f'relative error {e:.1e}')

if 'mutants' in todo:                              # a wrong operator must be caught by the checker
    MUT = [('e8_ops.h', 'return dn - dx;', 'return dn - 0.9f * dx;', 'wirelength_force_vs_finite_difference'),
           ('e8_ops.h', 'mode == 1 ? phi * wx[u]', 'mode == 1 ? phi * wx[u] * 1.001f', 'field_x'),
           ('e8_ops.h', 'const float oy = bin_cover(cy, hh, b) * C.scale[i];\n      for (int a = x0; a <= x1; ++a) {\n        const i64 v', 'const float oy = bin_cover(cy, hh, b);\n      for (int a = x0; a <= x1; ++a) {\n        const i64 v', 'density'),
           ('e8_initial.h', 'A.rhs[j] += -w * (float) (oj - oi);', 'A.rhs[j] += -w * (float) (oi - oj);', 'b2b_rhs_x')]

    def one(k):
        fn, a, b, want = MUT[k]
        m = W / f'mut{k}'
        shutil.copytree(H / 'src', m / 'src')
        shutil.copy(H / 'build.sh', m)
        t = (m / 'src' / fn).read_text()
        assert t.count(a) == 1, (fn, a, t.count(a))
        (m / 'src' / fn).write_text(t.replace(a, b))
        p = sh('bash', m / 'build.sh', 'cpu', m / 'bin', env=dict(CXXEXTRA='-O1'))
        assert p.returncode == 0, p.stderr
        (m / 'o').mkdir()
        sh(m / 'bin/e8gp_cpu', '--arm', 'cpu', '--in', A, '--out', m / 'o', '--dump', m / 'ops', '--no-gp', '--no-legal')
        return want, K.judge(K.operators(m / 'ops', A))
    with ThreadPoolExecutor(JOBS) as ex:
        for k, (want, j) in enumerate(ex.map(one, range(len(MUT)))):
            ck(f'mutant {k} is caught: {want}', want in j, ', '.join(j))

if 'arms' in todo:
    for f in (A, C):
        _, r = gp('e8gp_cpu', f, f'arm_{f.stem}_cpu')
        ref = [(r / x).read_bytes() for x in FILES]
        for nm, b, o, env in (('3 threads', 'e8gp_cpu', ('--threads', 3), {}), ('cuda-shim', 'e8gp_cudashim', (), {}),
                              ('cuda-shim, device memory blocked for the host', 'e8gp_cudashim', (), dict(E8_SHIM_STRICT='1')),
                              ('cuda-shim, reversed threads', 'e8gp_cudashim', (), dict(E8_SHIM_ORDER='reverse')), ('cuda-shim, shuffled threads', 'e8gp_cudashim', (), dict(E8_SHIM_ORDER='shuffle'))):
            p, d = gp(b, f, f'arm_{f.stem}_{nm.replace(" ", "_").replace(",", "")}', *o, env=env)
            ck(f'{f.stem}: {nm} is bit-identical to 1 CPU thread', p.returncode == 0 and [(d / x).read_bytes() for x in FILES] == ref)
        q = json.loads((r / 'result.json').read_text())
        ck(f'{f.stem}: converged and legal', q['status'] == 'ok' and K.placement(f, r / 'legal.e8pl', legal=True)['legal'], f'overflow {q["gp"]["overflow"]:.4f}')

SWITCHES = ('none', 'final', 'fuse', 'final+batch', 'final+fuse', 'all')
if 'gpuopt' in todo:
    # every switch setting against the CPU arm, bit for bit; transform sizes 4 .. 512 cover every split into fused passes
    cases = [(A, ()), (C, ()), *((A, ('--bins', b, '--max-iter', 12)) for b in (4, 8, 16, 32, 64, 128, 256, 512))]

    def one(q):
        (f, o), sw, env = q
        nm = f'go_{f.stem}{"".join(map(str, o))}_{sw}_{"".join(env)}{"".join(env.values())}'.replace('--', '_')
        r = gp('e8gp_cpu' if sw == 'cpu' else 'e8gp_cudashim', f, nm, *o, *(() if sw == 'cpu' else ('--gpu-opt', sw)), env=env)
        return (q[0], sw), r[0].returncode, [(r[1] / x).read_bytes() if (r[1] / x).exists() else None for x in FILES], r[1]
    with ThreadPoolExecutor(JOBS) as ex:
        ref = {k[0]: (rc, b) for k, rc, b, _ in ex.map(one, [(c, 'cpu', {}) for c in cases])}
        got = {k: (rc, b, d) for k, rc, b, d in ex.map(one, [(c, sw, {}) for c in cases for sw in SWITCHES])}
        for c in cases:
            w = [sw for sw in SWITCHES if got[(c, sw)][:2] != ref[c]]
            ck(f'{c[0].stem} {" ".join(map(str, c[1]))}: all {len(SWITCHES)} switch settings give the bits of the CPU arm', not w and ref[c][1][2] is not None, ', '.join(w))
        for env in (dict(E8_SHIM_STRICT='1'), dict(E8_SHIM_GUARD='1'), dict(E8_SHIM_ORDER='reverse'), dict(E8_SHIM_ORDER='shuffle')):
            w = [sw for (c, sw), rc, b, _ in ex.map(one, [(c, sw, env) for c in cases[:2] for sw in ('final+batch', 'all')]) if (rc, b) != ref[c]]
            ck(f'{" ".join(f"{k}={v}" for k, v in env.items())}: same bits', not w, ', '.join(w))
    for c in cases[:2]:
        t = {sw: json.loads((got[(c, sw)][2] / 'result.json').read_text()) for sw in SWITCHES}
        x = {sw: t[sw]['transfer'] for sw in SWITCHES}
        ck(f'{c[0].stem}: batch cuts the copies to the host to less than a quarter', x['all']['d2h_calls'] * 4 < x['none']['d2h_calls'] and x['final']['d2h_calls'] == x['none']['d2h_calls'], f'{x["none"]["d2h_calls"]} -> {x["all"]["d2h_calls"]}')
        ck(f'{c[0].stem}: fuse cuts the kernel launches', x['fuse']['kernels'] * 3 < x['none']['kernels'] * 2 and x['all']['kernels'] < x['none']['kernels'], f'{x["none"]["kernels"]} -> {x["fuse"]["kernels"]} (fuse), {x["all"]["kernels"]} (all)')
        ck(f'{c[0].stem}: the result names its switches', [t[sw]['gpu_opt'] for sw in SWITCHES] == ['none', 'final', 'fuse', 'final+batch', 'final+fuse', 'final+batch+fuse'])
    for n in (1, 3, 100):
        p, d = gp('e8gp_cudashim', A, f'go_poll{n}', '--gpu-opt', 'all', '--gpu-poll', n)
        ck(f'host looks every {n} solver iterations: same bits', [(d / x).read_bytes() for x in FILES] == ref[cases[0]][1])
    p, d = gp('e8gp_cudashim', A, 'go_ops', '--gpu-opt', 'all', '--dump', W / 'go.ops', '--no-gp')
    ck('fused operators against the independent checker', p.returncode == 0 and not K.judge(K.operators(W / 'go.ops', A)))
    p, d = gp('e8gp_cudashim', A, 'go_prof', '--gpu-opt', 'all', '--profile')
    q = json.loads((d / 'result.json').read_text())
    ck('profile: every launch is counted once, the result is marked and has the same bits', q['profiled'] and sum(v[0] for v in q['kernel_ms'].values()) >= q['transfer']['kernels'] > 0 and [(d / x).read_bytes() for x in FILES] == ref[cases[0]][1], f'{len(q["kernel_ms"])} kernels')
    for o in (('--gpu-opt', ''), ('--gpu-opt', 'batch'), ('--gpu-opt', 'batch+fuse'), ('--gpu-opt', 'final+final'), ('--gpu-opt', 'all+fuse'), ('--gpu-opt', 'fast'), ('--gpu-opt', 'final+'), ('--gpu-poll', 0), ('--gpu-poll', 'x'), ('--gpu-opt',)):
        p, d = gp('e8gp_cudashim', A, 'go_bad', *o)
        ck(f'refused: {" ".join(map(str, o))!r}', p.returncode == 2 and not list(d.iterdir()), p.stderr.split('\n')[0][:90])
    for o in (('--gpu-opt', 'all'), ('--gpu-opt', 'none'), ('--profile',), ('--gpu-poll', 4)):
        p, d = gp('e8gp_cpu', A, 'go_bad', *o)
        ck(f'CPU arm refuses {" ".join(map(str, o))}', p.returncode == 2 and 'need --arm cuda' in p.stderr and not list(d.iterdir()))
    for at in (3, 60, 500, 3000, 9000):
        p, d = gp('e8gp_cudashim', A, f'go_fail{at}', '--gpu-opt', 'all', env=dict(E8_SHIM_FAIL_AT=str(at)))
        ck(f'switches on, CUDA call {at} fails: non-zero exit, no result', p.returncode in (1, 3) and not (d / 'result.json').exists(), p.stderr.strip()[:90])
    p = sh('g++', '-std=c++17', '-O2', '-ffp-contract=off', '-x', 'c++', f'-I{H}/shim', f'-I{H}/src', H / 'tests/ipdev_test.cu', '-o', W / 'ipdev')
    q = sh(W / 'ipdev') if p.returncode == 0 else p
    ck('solver with device scalars equals the host one on 160 systems', q.returncode == 0 and ' 0 failed' in q.stdout, (q.stdout or q.stderr).strip()[-230:])

if 'gpumut' in todo:
    # deliberately wrong versions of the new code: the tests above must notice each
    MG = [('e8_nesterov.h', 'be.parfor(nb / 2, OpDctPostT{', 'be.parfor(nb, OpDctPostT{', 'post pass over twice its range (guard page)', 'guard'),
          ('e8_backend_cuda.h', 'for (int k = 0; k < LANES / GROUP; ++k) { a += grp', 'for (int k = LANES / GROUP - 1; k >= 0; --k) { a += grp', 'device fold in another order', ''),
          ('e8_fused.h', 'if (!c->stop) OpXR', 'OpXR', 'solver updates after the stop', ''),
          ('e8_fused.h', 'tw[k << (lg - 1 - lp - s)]', 'tw[k << (lg - 1 - lp)]', 'twiddle of the wrong stage', ''),
          ('e8_nesterov.h', 'h = r[4];', 'h = r[2];', 'HPWL read from the overflow slot', ''),
          ('e8_fused.h', 's->rr = d[0];\n    if (!(d[0] > s->tol2 && s->i < s->max_it))', 's->rr = d[0];\n    if (!(d[0] > s->tol2 && s->i <= s->max_it))', 'one solver iteration too many', 'ipdev'),
          ('e8_fused.h', 'if (s->restarts++ == 0) s->i = 0;', 's->restarts++;', 'iteration count kept after the first restart', 'ipdev')]

    def onem(k):
        fn, x, y, _, mode = MG[k]
        m = W / f'gmut{k}'
        shutil.copytree(H / 'src', m / 'src')
        shutil.copytree(H / 'shim', m / 'shim')
        shutil.copy(H / 'build.sh', m)
        t = (m / 'src' / fn).read_text()
        assert t.count(x) == 1, (fn, x, t.count(x))
        (m / 'src' / fn).write_text(t.replace(x, y))
        if mode == 'ipdev':                       # needs the iteration limit or a restart: only the solver test has them
            p = sh('g++', '-std=c++17', '-O1', '-ffp-contract=off', '-x', 'c++', f'-I{m}/shim', f'-I{m}/src', H / 'tests/ipdev_test.cu', '-o', m / 'ipdev')
            assert p.returncode == 0, p.stderr
            return sh(m / 'ipdev').returncode, None
        p = sh('bash', m / 'build.sh', 'shim', m / 'bin', env=dict(CXXEXTRA='-O1'))
        assert p.returncode == 0, p.stderr
        (m / 'o').mkdir()
        p = sh(m / 'bin/e8gp_cudashim', '--arm', 'cuda', '--in', A, '--out', m / 'o', '--gpu-opt', 'all', '--max-iter', 600, env=dict(E8_SHIM_GUARD='1') if mode else {})
        return p.returncode, [(m / 'o' / x).read_bytes() if (m / 'o' / x).exists() else None for x in FILES]
    _, r = gp('e8gp_cpu', A, 'gmut_ref')
    ref = [(r / x).read_bytes() for x in FILES]
    with ThreadPoolExecutor(JOBS) as ex:
        for k, (rc, b) in enumerate(ex.map(onem, range(len(MG)))):
            ck(f'GPU mutant is caught: {MG[k][3]}', rc < 0 if MG[k][4] == 'guard' else rc != 0 if MG[k][4] == 'ipdev' else (rc, b) != (0, ref), f'exit {rc}')

GON, GOFF = 'all+long+fold+graph', 'all+long+fold'


def graph_test(root, out, *flags):
    return sh('g++', '-std=c++17', '-ffp-contract=off', '-Wall', *flags, '-x', 'c++', f'-I{root}/shim', f'-I{root}/src', H / 'tests/graph_test.cu', '-o', out)


if 'graph' in todo:
    p = graph_test(H, W / 'graph_test', '-O2')
    ck('graph solver test compiles without a warning', p.returncode == 0 and not p.stderr, p.stderr[:300])
    modes = [({}, 1), (dict(E8_SHIM_ASYNC='1', E8_SHIM_GUARD='1', E8_SHIM_ORDER='reverse'), 1), (dict(E8_SHIM_ORDER='shuffle'), 1), (dict(E8_SHIM_STRICT='1'), 25)]
    with ThreadPoolExecutor(JOBS) as ex:
        for (env, n), q in zip(modes, ex.map(lambda m: sh(W / 'graph_test', m[1], env=m[0]), modes)):
            ck(f'graph solver test {" ".join(f"{k}={v}" for k, v in env.items()) or "plain"}', q.returncode == 0 and ' 0 failed' in q.stdout, (q.stdout + q.stderr).strip()[-250:])
    for f in (A, C):
        _, r = gp('e8gp_cpu', f, f'gr_{f.stem}_cpu')
        ref = [(r / x).read_bytes() for x in FILES]
        for env in ({}, dict(E8_SHIM_ASYNC='1'), dict(E8_SHIM_GUARD='1')):
            p, d = gp('e8gp_cudashim', f, f'gr_{f.stem}_{"".join(env)}', '--gpu-opt', GON, env=env)
            q = json.loads((d / 'result.json').read_text()) if p.returncode == 0 else {}
            g = q.get('graph', {})
            ck(f'{f.stem} {"".join(env)}: whole program with graphs has the bits of the CPU arm', p.returncode == 0 and [(d / x).read_bytes() for x in FILES] == ref and g['ran'] and g['fallback'] is None and q['gpu_opt'] == 'final+batch+fuse+long+fold+graph', json.dumps(g))
        ck(f'{f.stem}: the CPU result has no graph entry', 'graph' not in json.loads((r / 'result.json').read_text()))
        p = sh(sys.executable, H / 'tools/graph_check.py', '--arm', 'shim', '--bin-dir', B, '--netlist', f, '--out', W / f'gc_{f.stem}')
        ck(f'{f.stem}: graph_check.py on the emulation, polls 1, 8, 32', p.returncode == 0 and 'NOT a CUDA result' in p.stdout, p.stdout.strip()[-200:])
    ref = [(W / 'gr_a_cpu' / x).read_bytes() for x in FILES]
    for nm, o, want in (('poll longer than every solve', ('--gpu-poll', 500), 'no full poll chunk'), ('no initial placement', ('--no-ip', '--max-iter', 5), 'no full poll chunk'), ('profile', ('--profile',), '--profile')):
        p, d = gp('e8gp_cudashim', A, 'gr_' + nm.replace(' ', '_'), '--gpu-opt', GON, *o)
        q = json.loads((d / 'result.json').read_text())
        g = q['graph']
        ck(f'{nm}: no graph ran and the result says why', g['requested'] and not g['ran'] and not g['replays'] and want in g['fallback'] and (nm == 'no initial placement' or [(d / x).read_bytes() for x in FILES] == ref), g['fallback'])
        if nm == 'profile':
            ck('profile: the timed launches are the kernels, none is hidden in a graph', sum(v[0] for v in q['kernel_ms'].values()) >= q['transfer']['kernels'] > 0)
    p, d = gp('e8gp_cudashim', A, 'gr_off', '--gpu-opt', GOFF)
    g = json.loads((d / 'result.json').read_text())['graph']
    ck('graphs stay off unless asked for', not g['requested'] and not g['ran'] and g['captures'] == 0 and g['fallback'] is None)
    for api in ('cudaStreamCreate', 'cudaStreamBeginCapture', 'cudaStreamEndCapture', 'cudaGraphGetNodes', 'cudaGraphInstantiateWithFlags'):
        p, d = gp('e8gp_cudashim', A, 'gr_' + api, '--gpu-opt', GON, env=dict(E8_SHIM_FAIL_API=api))
        g = json.loads((d / 'result.json').read_text())['graph'] if p.returncode == 0 else {}
        ck(f'{api} fails: same bits, fallback in result.json', g and not g['ran'] and api in g['fallback'] and g['uncaptured_full_chunks'] > 0 and [(d / x).read_bytes() for x in FILES] == ref, p.stderr.strip()[:90])
    for k in (1, 5):
        p, d = gp('e8gp_cudashim', A, f'gr_launch{k}', '--gpu-opt', GON, env=dict(E8_SHIM_FAIL_API=f'cudaGraphLaunch:{k}'))
        ck(f'cudaGraphLaunch {k} fails half way: exit 1, no result', p.returncode == 1 and 'cudaGraphLaunch' in p.stderr and not list(d.iterdir()), p.stderr.strip()[:90])
    for o in ('graph', 'all+graph', 'all+long+graph', 'all+long+fold+graph+graph', 'final+batch+graph'):
        p, d = gp('e8gp_cudashim', A, 'gr_bad', '--gpu-opt', o)
        ck(f'refused: --gpu-opt {o}', p.returncode == 2 and not list(d.iterdir()))
    p, d = gp('e8gp_cpu', A, 'gr_bad', '--gpu-opt', GON)
    ck('CPU arm refuses the graph option', p.returncode == 2 and not list(d.iterdir()))
    run = [sys.executable, H / 'tools/e8_run.py']
    sh(*run, 'run', '--bin-dir', B, '--out', W / 'mg', '--netlist', A, '--arms', f'cpu,shim@{GOFF},shim@{GON}')
    p = sh(*run, 'compare', '--dir', W / 'mg')
    ck('e8_run.py: graph arm runs, equals the arm without graphs and is checked for replays', p.returncode == 0 and '2/2 pairs bit-identical' in p.stdout and all(t in (W / 'mg/compare.json').read_text() for t in ('graphs change no bit', 'CUDA graphs were replayed')), (p.stdout + p.stderr).strip()[-150:])
    p = sh(*run, 'run', '--bin-dir', B, '--out', W / 'mg2', '--netlist', A, '--arms', f'shim@{GOFF},shim@{GON}', '--options=--gpu-poll 500')
    q = sh(*run, 'compare', '--dir', W / 'mg2')
    ck('e8_run.py: a graph arm whose graphs never ran fails the comparison', p.returncode == 0 and q.returncode == 1 and 'CUDA graphs were replayed' in q.stdout, (q.stdout + q.stderr).strip()[-150:])

if 'graphmut' in todo:
    # deliberately wrong graph code: graph_test must notice each
    KEYEQ = 'return std::equal(p, p + 13, o.p) && n == o.n && poll == o.poll && fuse == o.fuse && fold == o.fold;'
    MQ = [('stale graph after the matrix buffers move (guard pages)', [('e8_backend_cuda.h', KEYEQ, 'return n == o.n && poll == o.poll;'), ('e8_backend_cuda.h', '    drop_graph();\n', ''), ('e8_backend_cuda.h', '{ drop_graph(); E8_CK(cudaFree(', '{ E8_CK(cudaFree(')], dict(E8_SHIM_GUARD='1')),
          ('allocations do not drop the graph', [('e8_backend_cuda.h', '    drop_graph();\n', '')], {}),
          ('poll length missing from the key', [('e8_backend_cuda.h', ' && poll == o.poll', '')], {}),
          ('tail replayed as a full chunk', [('e8_initial.h', 'if (k == poll) be.full_chunk', 'if (k > 0) be.full_chunk')], {}),
          ('chunk launched again after a failed graph launch', [('e8_backend_cuda.h', 'E8_CK(cudaGraphLaunch(exec.h, stream));', 'if (cudaGraphLaunch(exec.h, stream) != cudaSuccess) { (void) cudaGetLastError(); chunk(); return; }')], {}),
          ('graph not launched on its first use', [('e8_backend_cuda.h', '(!(exec.h && exec_key == key) && !capture(key, chunk))', '(!(exec.h && exec_key == key) && capture(key, chunk))')], {}),
          ('setup and restart on the default stream', [('e8_backend_cuda.h', 'E8_CK(cudaGraphLaunch(exec.h, stream));', 'E8_CK(cudaGraphLaunch(exec.h, stream)); const_cast<cudaStream_t&>(stream) = nullptr;'), ('e8_backend_cuda.h', '      b.stream = b.solver.h;\n', ''), ('e8_backend_cuda.h', 'if (!stream || ', 'if (opt.graph && !opt.profile && gs.fallback.empty()) stream = solver.h;\n    if (!stream || ')], dict(E8_SHIM_ASYNC='1')),
          ('replayed kernels not counted', [('e8_backend_cuda.h', ' tr.kernels += exec_kernels;', '')], {}),
          ('recorded launches counted as run', [('e8_backend_cuda.h', '{ ++recorded; return; }', '{ ++recorded; ++tr.kernels; return; }')], {})]

    def onq(k):
        _, eds, env = MQ[k]
        m = W / f'qmut{k}'
        shutil.copytree(H / 'src', m / 'src')
        shutil.copytree(H / 'shim', m / 'shim')
        for fn, x, y in eds:
            t = (m / 'src' / fn).read_text()
            assert t.count(x) == 1, (fn, x, t.count(x))
            (m / 'src' / fn).write_text(t.replace(x, y))
        p = graph_test(m, m / 'graph_test', '-O1')
        assert p.returncode == 0, p.stderr
        return sh(m / 'graph_test', env=env)
    with ThreadPoolExecutor(JOBS) as ex:
        for k, q in enumerate(ex.map(onq, range(len(MQ)))):
            ck(f'graph mutant is caught: {MQ[k][0]}', q.returncode != 0, f'exit {q.returncode}; {q.stdout.split(chr(10))[0][:110]}')

if 'errors' in todo:
    p = sh('bash', H / 'build.sh', 'cuda', W / 'bin_cuda', env=dict(NVCC='/nonexistent/nvcc'))
    ck('build.sh cuda without nvcc: exit 3, clear text, no binary', p.returncode == 3 and 'CUDA UNAVAILABLE' in p.stderr and not list((W / 'bin_cuda').glob('e8gp*')))
    p, d = gp('e8gp_cpu', A, 'e1', arm='cuda')
    ck('CPU binary asked for cuda: exit 3, nothing written', p.returncode == 3 and 'CUDA UNAVAILABLE' in p.stderr and not list(d.iterdir()))
    for nm, o, env in (('no device', (), dict(E8_SHIM_NDEV='0')), ('device 1 of 1', ('--device', 1), {})):
        p, d = gp('e8gp_cudashim', A, 'e2', *o, env=env)
        ck(f'CUDA binary, {nm}: exit 3, nothing written', p.returncode == 3 and 'CUDA UNAVAILABLE' in p.stderr and not list(d.iterdir()), p.stderr.strip()[:90])
    for at in (5, 40, 3000):
        p, d = gp('e8gp_cudashim', A, f'e3_{at}', env=dict(E8_SHIM_FAIL_AT=str(at)))
        ck(f'CUDA call {at} fails: non-zero exit, no result', p.returncode in (1, 3) and not (d / 'result.json').exists(), p.stderr.strip()[:90])
    p, d = gp('e8gp_cpu', A, 'e4', '--max-iter', 20)
    ck('iteration limit: exit 1 and status max_iter', p.returncode == 1 and json.loads((d / 'result.json').read_text())['status'] == 'max_iter')
    t = A.read_text()
    for nm, s in (('truncated', t[:len(t) // 2]), ('pin of an unknown instance', t.replace('\n2 n0\n', '\n2 n0\n99999 0 0\n', 1) if '\n2 n0\n' in t else re.sub(r'\n(\d) n0\n\d+', r'\n\1 n0\n99999', t, count=1))):
        (W / 'bad.e8n').write_text(s)
        p, _ = gp('e8gp_cpu', W / 'bad.e8n', 'e5')
        ck(f'{nm} netlist: exit 2', p.returncode == 2, p.stderr.strip()[:90])

if 'legal' in todo:
    p, d = gp('e8gp_cpu', A, 'leg')
    r = K.placement(A, d / 'legal.e8pl', legal=True)
    ck('legal placement accepted', r['legal'])
    L = (d / 'legal.e8pl').read_text().split('\n')
    D = K.Design(A)

    def edit(fn):
        m = [x.split() for x in L[2:-1]]
        fn(m)
        (W / 'x.e8pl').write_text('\n'.join(L[:2] + [' '.join(x) for x in m]) + '\n')
        return K.placement(A, W / 'x.e8pl', legal=True)
    ck('overlap found', edit(lambda m: m.__setitem__(0, m[1][:2] + m[0][2:]))['overlaps'] >= 1)
    ck('cell on a macro found', edit(lambda m: m.__setitem__(0, [str(D.x0[D.fixed == 1][0]), str(D.y0[D.fixed == 1][0]), m[0][2]]))['overlaps'] >= 1)
    ck('off-site found', edit(lambda m: m[0].__setitem__(0, str(int(m[0][0]) + 1)))['off_site'] == 1)
    ck('off-row found', edit(lambda m: m[0].__setitem__(1, str(int(m[0][1]) + 1)))['off_row'] == 1)
    ck('outside the core found', edit(lambda m: m[0].__setitem__(0, str(D.ux)))['outside_core'] == 1)

if 'compare' in todo:
    run = [sys.executable, H / 'tools/e8_run.py']
    p = sh(*run, 'run', '--bin-dir', B, '--out', W / 'm', '--netlist', A, '--seeds', '1,2', '--arms', 'cpu,shim', '--repeats', 2)
    q = sh(*run, 'compare', '--dir', W / 'm')
    j = json.loads((W / 'm/compare.json').read_text())
    ck('matched runs and comparison pass, and say that no CUDA was measured', p.returncode == q.returncode == 0 and j['passed'] and not j['cuda_measured'], q.stdout.strip())
    ck('emulation time is in no table', all('shim' not in v for v in j['median_ms'].values()))
    p = sh(*run, 'costs', '--dir', W / 'm', '--out', W / 'm/costs.json')
    c = json.loads((W / 'm/costs.json').read_text())
    ck('cost table has the cpu only and names cuda as missing', p.returncode == 0 and all(set(v) == {'cpu'} for v in c.values()) and "['cuda']" in p.stdout)
    p = sh(*run, 'run', '--bin-dir', B, '--out', W / 'm2', '--netlist', A, '--arms', 'cpu,cuda')
    ck('cuda arm without a CUDA binary: exit 3, nothing run', p.returncode == 3 and not (W / 'm2').exists())
    shutil.copytree(B, W / 'fake')
    shutil.copy(B / 'e8gp_cudashim', W / 'fake/e8gp_cuda')
    sh(*run, 'run', '--bin-dir', W / 'fake', '--out', W / 'm3', '--netlist', A, '--arms', 'cpu,cuda')
    p = sh(*run, 'compare', '--dir', W / 'm3')
    ck('emulation binary renamed to e8gp_cuda is refused', p.returncode not in (0, 2) and 'another backend' in p.stderr)
    # the second repeat alone is wrong, missing, double or not a number
    M0 = json.loads((W / 'm/manifest.json').read_text())

    def broken(nm, want, man=None, res=None):
        rf = W / 'm/runs/a_s1_shim_r1/result.json'
        keep = rf.read_text()
        m = json.loads(json.dumps(M0))
        if man:
            man(m)
        if res:
            z = json.loads(keep)
            res(z)
            rf.write_text(json.dumps(z))
        (W / 'm/manifest.json').write_text(json.dumps(m))
        p = sh(*run, 'compare', '--dir', W / 'm')
        rf.write_text(keep)
        (W / 'm/manifest.json').write_text(json.dumps(M0))
        ck(f'standalone, {nm}', p.returncode == 1 and 'COMPARE FAILED' in p.stdout and want in p.stdout, (p.stdout + p.stderr).strip()[-160:])
    two = next(i for i, r in enumerate(M0['runs']) if r['dir'].endswith('a_s1_shim_r1'))
    broken('HPWL of the second repeat doubled', 'repeat 1 vs cpu: numerically equal', res=lambda z: z['gp'].update(hpwl=2 * z['gp']['hpwl']))
    broken('second repeat reports NaN', 'every reported value is finite', res=lambda z: z['gp'].update(hpwl=math.nan))
    broken('second repeat missing', 'recorded exactly once', man=lambda m: m['runs'].pop(two))
    broken('second repeat recorded twice', 'recorded exactly once', man=lambda m: m['runs'].append(m['runs'][two]))
    broken('first repeat relabelled as the second', 'recorded exactly once', man=lambda m: next(r for r in m['runs'] if r['dir'].endswith('a_s1_shim_r0')).update(repeat=1))
    broken('an unrequested repeat', 'no run outside', man=lambda m: m['runs'].append(dict(m['runs'][two], repeat=7)))
    # arms with switches
    p = sh(*run, 'run', '--bin-dir', B, '--out', W / 'ms', '--netlist', A, '--arms', 'cpu,shim,shim@final,shim@final+batch,shim@all', '--repeats', 2)
    q = sh(*run, 'compare', '--dir', W / 'ms')
    ck('switch arms are matched with the CPU arm and equal the baseline GPU arm', p.returncode == q.returncode == 0 and '8/8 pairs bit-identical' in q.stdout and (W / 'ms/compare.json').read_text().count('the switches change no bit') == 6, (p.stderr + q.stdout).strip()[-120:])
    for nm, res, pl, want in (('a run from other switches', lambda z: z.update(gpu_opt='none'), None, 'is from --gpu-opt none'), ('a profiled run', lambda z: z.update(profiled=True), None, 'profiled run'),
                              ('one moved cell in a switch arm', None, 'E8PL 1', 'change no bit')):
        dd = W / 'ms/runs/a_s1_shim@all_r1'
        keep = {x: (dd / x).read_text() for x in ('result.json', 'global.e8pl')}
        if res:
            z = json.loads(keep['result.json'])
            res(z)
            (dd / 'result.json').write_text(json.dumps(z))
        if pl:
            L = keep['global.e8pl'].split('\n')
            (dd / 'global.e8pl').write_text('\n'.join(L[:2] + [str(int(L[2].split()[0]) + 1) + ' ' + L[2].split(' ', 1)[1]] + L[3:]))
        p = sh(*run, 'compare', '--dir', W / 'ms')
        ck(f'standalone, {nm} is refused', p.returncode == 1 and want in p.stdout + p.stderr, (p.stdout + p.stderr).strip()[-120:])
        for x, t_ in keep.items():
            (dd / x).write_text(t_)
    for arms in ('cpu,cpu@all', 'cpu,shim@', 'cpu,shim@none', 'cpu,shim@batch', 'cpu,shim@all,shim@all'):
        p = sh(*run, 'run', '--bin-dir', B, '--out', W / 'mx', '--netlist', A, '--arms', arms)
        ck(f'refused arms: {arms}', p.returncode == 2 and not (W / 'mx').exists())
    f = W / 'm/runs/a_s1_shim_r0/traj.csv'
    keep = f.read_text()
    f.write_text(keep + '\n')
    p = sh(*run, 'compare', '--dir', W / 'm')
    ck('a changed result file fails the repeat check', p.returncode == 1 and 'repeats are identical' in p.stdout)
    f.write_text(keep)
    (W / 'm/netlists/a.e8n').write_text(A.read_text() + ' ')
    p = sh(*run, 'compare', '--dir', W / 'm')
    ck('a changed netlist is refused', p.returncode == 1 and 'changed since the runs' in p.stderr)

if 'bundle' in todo:
    # the whole bundle in another place, used as on the GPU machine: run_integrated.sh, relative paths, a foreign working
    # directory with a decoy helper, blanks and Tcl specials in every path. OpenROAD, nvcc and nvidia-smi are stand-ins:
    # this tests the scripts. The "CUDA" arm is the host emulation relabelled by the stand-in; it is not a GPU result.
    Z = W / 'other place {x} $y [z]'
    shutil.copytree(H, Z / 'e8 bundle', ignore=shutil.ignore_patterns('__pycache__', 'results'))
    CW, T = Z / 'cwd', Z / 'tools'
    CW.mkdir(), T.mkdir()
    (CW / 'e8_odb.tcl').write_text('error "DECOY helper of the working directory was read"\n')
    (CW / 'e8_flow.tcl').write_text('error "DECOY flow of the working directory was read"\n')
    shutil.copy(gen('b.e8n', '--cells', 600, '--seed', 5, '--macros', 2, '--util', 0.4, '--density', 0.55), CW / 'chip one.odb')      # density .55 needs a utilization below it
    (T / 'openroad').symlink_to(H / 'tests/mock_openroad.py')
    for nm, t in (('nvidia-smi', '#!/bin/bash\necho "GPU 0: STAND-IN FOR A TEST"\n'),
                  ('nvcc', f"""#!/bin/bash
[[ $1 == --version ]] && {{ echo "stand-in, release 0.0"; exit 0; }}
while [[ $# -gt 0 ]]; do [[ $1 == -o ]] && o=$2; shift; done
cat > "$o" <<'X'
#!{sys.executable}
import subprocess, sys
from pathlib import Path
r = subprocess.run([{str(B / "e8gp_cudashim")!r}] + sys.argv[1:]).returncode
f = Path(sys.argv[sys.argv.index('--out') + 1], 'result.json')
if f.exists(): f.write_text(f.read_text().replace('cuda-shim', 'cuda'))
sys.exit(r)
X
chmod +x "$o"
""")):
        (T / nm).write_text(t)
        (T / nm).chmod(0o755)
    genv = dict(E8_MOCK_GP=str(B / 'e8gp_cpu'), PATH=f'{T}:{os.environ["PATH"]}', OPENROAD='../tools/openroad', NVCC=str(T / 'nvcc'), DESIGN='chip one.odb', DENSITY='0.55', OVERFLOW='0.1', THREADS='1',
                ARMS='native,ext-cpu,ext-cuda')

    def bundle(out, **e):
        p = sh('bash', '../e8 bundle/run_integrated.sh', out, env=genv | e, cwd=CW)
        return p, CW / out
    p, o = bundle('smoke 1', SEEDS='1', REPEATS='1')
    ck('smoke: one seed, one repeat, all three arms, from the relocated bundle', p.returncode == 0 and '1 CPU / CUDA results matched' in p.stdout and 'MOCK' in p.stdout, p.stdout.strip()[-170:])
    p, o = bundle('smoke 2', SEEDS='1', REPEATS='1', ARMS='native,ext-cpu,ext-cuda,ext-cuda@all')
    ck('smoke with the GPU switches: four arms, switched arm places as the baseline', p.returncode == 0 and '2 CPU / CUDA results matched' in p.stdout and 'ext-cuda@all places exactly as ext-cuda' in (o / 'runs/compare.json').read_text(), p.stdout.strip()[-170:])
    rj = o / 'runs/s1_ext-cuda@all_r0/result.json'
    keep = rj.read_text()
    ck('the switches reached the placer', json.loads(keep)['gpu_opt'] == 'final+batch+fuse')
    for nm, kw, want in (('from other switches', dict(gpu_opt='none'), 'gpu-opt none'), ('from a profiled run', dict(profiled=True), 'profiled run')):
        rj.write_text(json.dumps(json.loads(keep) | kw))
        p = sh(sys.executable, '../e8 bundle/integrated/e8_integrated.py', 'compare', '--dir', 'smoke 2/runs', cwd=CW)
        ck(f'integrated, a result {nm} fails', p.returncode == 1 and want in p.stdout, p.stdout.strip()[-140:])
    rj.write_text(keep)
    p, o = bundle('ablation 1', SEEDS='1', REPEATS='1', ARMS='native,ext-cpu,ext-cuda,ext-cuda@final,ext-cuda@final+batch,ext-cuda@final+fuse,ext-cuda@fuse,ext-cuda@all')
    ck('ablation batch: eight arms, six matched', p.returncode == 0 and '6 CPU / CUDA results matched' in p.stdout, p.stdout.strip()[-170:])
    p, o = bundle('only switched', SEEDS='1', REPEATS='1', ARMS='native,ext-cpu,ext-cuda@all')
    ck('a switched arm without the baseline arm builds and runs', p.returncode == 0 and '1 CPU / CUDA results matched' in p.stdout, p.stdout.strip()[-170:])
    p, o = bundle('batch 1', SEEDS='1,2,3', REPEATS='2')
    r = json.loads((o / 'runs/manifest.json').read_text()) if (o / 'runs/manifest.json').exists() else dict(runs=[])
    ck('batch: 3 arms x 3 seeds x 2 repeats, 18 runs, 6 matched pairs', p.returncode == 0 and len(r['runs']) == 18 and all(x['done'] for x in r['runs']) and '6 CPU / CUDA results matched' in p.stdout, p.stdout.strip()[-170:])
    ck('the decoy files were never read', not any('DECOY' in f.read_text() for f in o.rglob('log')))
    hs = {f: hashlib.sha256((Z / 'e8 bundle/integrated' / f).read_bytes()).hexdigest() for f in ('e8_flow.tcl', 'e8_odb.tcl')}
    ck('the manifest records the hashes of the relocated flow files', r.get('flow_sha256') == hs)
    ck('SHA256SUMS of the batch verifies', sh('sha256sum', '-c', '--quiet', 'SHA256SUMS', cwd=o).returncode == 0)
    p, o2 = bundle('batch 1', SEEDS='1')
    ck('an existing output directory is refused', p.returncode == 2 and 'refusing to overwrite' in p.stderr)
    # duplicates and failures on the batch result
    cmpz = [sys.executable, '../e8 bundle/integrated/e8_integrated.py', 'compare', '--dir', 'batch 1/runs']
    mf = o / 'runs/manifest.json'
    keep = mf.read_text()
    for nm, ed, want in (('a run recorded twice', lambda m: m['runs'].append(dict(m['runs'][0])), 'recorded exactly once'), ('a run lost', lambda m: m['runs'].pop(), 'recorded exactly once'),
                         ('one arm relabelled', lambda m: m['runs'][0].update(seed=2), 'recorded exactly once'), ('one arm failed', lambda m: m['runs'][4].update(done=False, exit=1), 'completed')):
        m = json.loads(keep)
        ed(m)
        mf.write_text(json.dumps(m))
        p = sh(*cmpz, cwd=CW)
        ck(f'batch comparison: {nm} fails', p.returncode == 1 and want in p.stdout)
    mf.write_text(keep)
    for a_ in (['--arms', 'native,ext-cpu,ext-cpu'], ['--arms', 'native', '--seeds', '1,1'], ['--arms', 'native', '--repeats', '0'], ['--arms', 'native,gpu'], ['--arms', 'native,ext-cpu@all'], ['--arms', 'ext-cpu,ext-cuda@batch'], ['--arms', 'ext-cpu,ext-cuda@all,ext-cuda@all']):
        p = sh(sys.executable, '../e8 bundle/integrated/e8_integrated.py', 'run', '--openroad', '../tools/openroad', '--design', 'chip one.odb', '--density', '.55', *a_, '--out', 'dup', env=genv, cwd=CW)
        ck(f'refused before anything runs: {" ".join(a_)}', p.returncode == 2 and not (CW / 'dup').exists())
    (T / 'bad_or').write_text(f'#!/bin/bash\n[[ $1 == -exit && $E8_ARM == ext-cpu ]] && {{ echo "Error: STA-0340 stand-in"; exit 1; }}\nexec "$(dirname "$0")/openroad" "$@"\n')
    (T / 'bad_or').chmod(0o755)
    p, o = bundle('fail 1', SEEDS='1', REPEATS='1', OPENROAD='../tools/bad_or')
    ck('one failing arm: exit 1, the others finish, the report names it', p.returncode == 1 and 's1_ext-cpu_r0: FAILED' in p.stdout and 's1_native_r0: ok' in p.stdout and 'FAIL s1_ext-cpu_r0: completed' in p.stdout, p.stdout.strip()[-120:])
    # helper missing or cut off: the driver stops before OpenROAD starts; the flow script itself stops before read_db
    hp, whole = Z / 'e8 bundle/integrated/e8_odb.tcl', (H / 'integrated/e8_odb.tcl').read_bytes()
    one = [sys.executable, '../e8 bundle/integrated/e8_integrated.py', 'run', '--openroad', '../tools/openroad', '--design', 'chip one.odb', '--density', '.55', '--bin-dir', 'batch 1/bin', '--arms', 'ext-cpu', '--out', 'cut']
    flow_env = genv | dict(E8_ODB_TCL=str(hp), E8_ARM='ext-cpu', E8_DESIGN=str(CW / 'chip one.odb'), E8_OUT=str(CW), E8_DENSITY='0.55', E8_OVERFLOW='0.1', E8_SEED='1', E8_GP=str(B / 'e8gp_cpu'), E8_GP_ARM='cpu', E8_THREADS='1')
    cuts = [0, 1] + [len(whole) * k // 12 for k in range(1, 12)] + [len(whole) - 3, len(whole) - 1]
    res, direct, seen = [], [], False
    for c in [None] + cuts:
        hp.unlink(missing_ok=True)
        if c is not None:
            hp.write_bytes(whole[:c])
        p = sh(*one, env=genv, cwd=CW)
        res.append(p.returncode == 2 and 'E8 SCRIPT UNUSABLE' in p.stderr and not (CW / 'cut').exists())
        if c != len(whole) - 1:                   # only the last line end is missing: complete for Tcl, refused by the driver
            p = sh(T / 'openroad', '-exit', Z / 'e8 bundle/integrated/e8_flow.tcl', env=flow_env, cwd=CW)
            direct.append(p.returncode != 0 and 'read_db' not in p.stdout)
    hp.write_bytes(whole)
    ck(f'driver: helper missing or cut at {len(cuts)} places: exit 2, OpenROAD not started', all(res), str(res))
    ck('flow script on its own: helper missing or cut: stops before read_db', all(direct), str(direct))
    p = sh(T / 'openroad', '-exit', Z / 'e8 bundle/integrated/e8_flow.tcl', env=flow_env, cwd=CW)
    ck('with the whole helper the same command does reach read_db and finishes', p.returncode == 0 and 'read_db' in p.stdout, p.stderr[-100:])
    fl = Z / 'e8 bundle/integrated/e8_flow.tcl'
    w2 = fl.read_bytes()
    fl.write_bytes(w2[:len(w2) // 2])
    p = sh(*one, env=genv, cwd=CW)
    fl.write_bytes(w2)
    ck('driver: a cut-off flow script is refused too', p.returncode == 2 and 'E8 SCRIPT UNUSABLE' in p.stderr and not (CW / 'cut').exists())

if 'integrated' in todo:
    mock, drv = H / 'tests/mock_openroad.py', [sys.executable, H / 'integrated/e8_integrated.py']
    shutil.copy(A, W / 'a.odb')
    base = ['--design', W / 'a.odb', '--density', 0.75, '--bin-dir', B]
    env = dict(E8_MOCK_GP=str(B / 'e8gp_cpu'))
    p = sh(*drv, 'run', '--openroad', mock, *base, '--arms', 'native,ip-cpu,ext-cpu', '--seeds', '1,2', '--out', W / 'i1', env=env)
    q = sh(*drv, 'compare', '--dir', W / 'i1')
    ck('flow scripts on the mock: pass, labelled MOCK', p.returncode == q.returncode == 0 and 'MOCK' in q.stdout and 'not a result' in (W / 'i1/compare.md').read_text(), q.stdout.strip())
    # the exported problem has the same geometry as the source
    a, b = K.Design(A), K.Design(W / 'i1/s1_ext-cpu_r0/problem.e8n')
    gx, gy = np.random.default_rng(1).integers(0, 10 ** 5, (2, len(a.w)))
    gx[a.fixed == 1], gy[a.fixed == 1] = (a.x0 + a.w // 2)[a.fixed == 1], (a.y0 + a.h // 2)[a.fixed == 1]
    ck('export keeps sizes, fixed instances and every pin position', (a.w == b.w).all() and (a.x0 == b.x0).all() and len(a.nets) == len(b.nets)
       and all(sorted(u[0]) == sorted(v[0]) and sorted(u[1]) == sorted(v[1]) for u, v in zip(a.pins(gx, gy), b.pins(gx, gy))))
    # instance names as the key (the Tcl dbInst of b16bda7 has no getId)
    (W / 'id.tcl').write_text(f'read_db {{{W}/a.odb}}\nputs "id [[lindex [[ord::get_db_block] getInsts] 0] getId]"\n')
    p = sh(mock, '-exit', W / 'id.tcl')
    ck('the mock has no getId, like the real dbInst', p.returncode != 0 and 'getId' in p.stderr)
    tcl = (H / 'integrated/e8_odb.tcl').read_text()
    ck('the Tcl code calls no getId', not re.search(r'\$\w+\s+getId', tcl))

    def flow(name, design, script=None, **e):
        """ext-cpu through the flow script directly; script: edited e8_odb.tcl"""
        d = W / f'nm_{name}'
        (d / 'tcl').mkdir(parents=True)
        shutil.copy(H / 'integrated/e8_flow.tcl', d / 'tcl')
        (d / 'tcl/e8_odb.tcl').write_text(script or tcl)
        return sh(mock, '-exit', d / 'tcl/e8_flow.tcl', cwd=d, env=env | dict(E8_ODB_TCL=str(d / 'tcl/e8_odb.tcl'), E8_ARM='ext-cpu', E8_DESIGN=str(design), E8_OUT=str(d), E8_DENSITY='0.75', E8_OVERFLOW='0.1', E8_SEED='1', E8_GP=str(B / 'e8gp_cpu'),
                                                                           E8_GP_ARM='cpu', E8_THREADS='1') | e), d
    for nm, old, new in (('index', 'set name [$inst getName]\n    if {![info exists state($name)] || ', 'set name [$inst getId]\n    if {![info exists state($name)] || '),
                         ('lookup', 'set name [$inst getName]\n      if {![info exists state($name)]}', 'set name [$inst getId]\n      if {![info exists state($name)]}')):
        assert tcl.count(old) == 1, nm
        p, d = flow(f'getid_{nm}', W / 'a.odb', tcl.replace(old, new))
        ck(f'getId at the {nm} makes the flow fail', p.returncode != 0 and 'getId' in p.stderr and not (d / 'flow.json').exists())
    ck('export keeps the instance order', b.name == a.name and [x.split()[2] for x in (W / 'i1/s1_ext-cpu_r0/placed_global.e8pl').read_text().split('\n')[2:-1]] == [a.name[i] for i in a.mov])
    src = A.read_text()
    for nm, x, y in (('two movable cells', 'c1', 'c0'), ('a macro and a cell', 'm0', 'c0'), ('two macros', 'm1', 'm0')):
        t2 = re.sub(rf'(?m)^((?:\d+ ){{5}}){x}$', rf'\g<1>{y}', src)
        assert t2 != src
        (W / 'dup.odb').write_text(t2)
        p, d = flow('dup_' + x, W / 'dup.odb')
        ck(f'duplicate name of {nm} is refused before anything is written', p.returncode != 0 and f"duplicate instance name '{y}'" in p.stderr and not (d / 'problem.e8n').exists() and not (d / 'flow.json').exists(), p.stderr.strip()[:100])
    p, d = flow('space', W / 'a.odb', E8_MOCK_SPACE='1')
    ck('a name with white space is refused', p.returncode != 0 and 'white space' in p.stderr and not (d / 'problem.e8n').exists())
    p, d = flow('ghost', W / 'a.odb', E8_MOCK_GHOST='1')
    ck('a pin on an instance that is not in the index is an error', p.returncode != 0 and 'unknown instance' in p.stderr and not (d / 'flow.json').exists(), p.stderr.strip()[:100])
    # names as in a real netlist: escaped brackets, hierarchy, Tcl specials
    (W / 'esc.odb').write_text(re.sub(r'(?m)^((?:\d+ ){5})c(\d+)$', lambda m: m[1] + ('u_top/reg\\[%s\\]$x{' if int(m[2]) % 2 else 'u.q[%s]"_') % m[2], src))
    p, d = flow('esc', W / 'esc.odb')
    ck('escaped and Tcl-special names survive export, placement and import', p.returncode == 0 and (d / 'placed_global.e8pl').read_bytes() == (d / 'global.e8pl').read_bytes()
       and K.Design(d / 'problem.e8n').name == K.Design(W / 'esc.odb').name, p.stderr.strip()[:150])
    ck('names do not change the placement', [x.split()[:2] for x in (d / 'global.e8pl').read_text().split('\n')[2:-1]] == [x.split()[:2] for x in (W / 'i1/s1_ext-cpu_r0/global.e8pl').read_text().split('\n')[2:-1]])
    pl = (d / 'global.e8pl').read_text().split('\n')
    for nm, ed, want in (('a name twice', [pl[0], pl[1], pl[2], pl[2]] + pl[4:], 'appears twice'), ('an unknown name', [pl[0], pl[1], '0 0 nobody'] + pl[3:], 'no instance'), ('a short line', [pl[0], pl[1], '0 0'] + pl[3:], 'bad line'),
                         ('a file that lacks one instance', [pl[0], str(int(pl[1]) - 1), *pl[3:]], 'incomplete import'), ('a count above the lines', [pl[0], str(int(pl[1]) + 1), *pl[2:]], 'is truncated'),
                         ('a file cut off in the middle', pl[:100], 'is truncated'), ('a file without its last line end', pl[:-1], 'is truncated'), ('lines after the last instance', pl[:-1] + pl[2:3] + [''], 'more lines'),
                         ('an empty placement', [pl[0], '0', ''], 'incomplete import'), ('no count', [pl[0], ''], 'bad instance count'), ('an empty file', [''], 'not an E8PL'),
                         ('a position that is not a number', [pl[0], pl[1], 'nan 0 ' + pl[2].split(' ')[2]] + pl[3:], 'bad position')):
        (W / 'bad.e8pl').write_text('\n'.join(ed))
        (W / 'imp.tcl').write_text(f'source {{{H}/integrated/e8_odb.tcl}}\nread_db {{{W}/esc.odb}}\ne8_write_pl {{{W}/pos0}}\nset rc [catch {{e8_import {{{W}/bad.e8pl}}}} msg]\ne8_write_pl {{{W}/pos1}}\nif {{$rc}} {{error $msg}}\n')
        p = sh(mock, '-exit', W / 'imp.tcl')
        ck(f'import refuses {nm} and moves nothing', p.returncode != 0 and want in p.stderr and (W / 'pos0').read_bytes() == (W / 'pos1').read_bytes(), p.stderr.strip()[:100])
    # the helper path: the driver gives it, whatever the working directory, the program's directory or `info script`
    (W / 'is.tcl').write_text('puts "script=<[info script]>"\n')
    ck('the mock gives a flow script no `info script`, like openroad -exit', 'script=<>' in sh(mock, '-exit', W / 'is.tcl').stdout)
    far = W / 'far away {1} $x'                   # blanks and Tcl specials in every path
    shutil.copytree(H / 'integrated', far / 'e8 copy/integrated', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(H / 'tools', far / 'e8 copy/tools', ignore=shutil.ignore_patterns('__pycache__'))
    (far / 'cwd').mkdir()
    (far / 'cwd/e8_odb.tcl').write_text('error "wrong helper: the one in the working directory"\n')
    shutil.copy(W / 'a.odb', far / 'cwd/a b.odb')
    for nm, cwd, d0, des, o in (('/', '/', drv, W / 'a.odb', W / 'cw0'), ('another directory, relative paths', far / 'cwd', drv, 'a b.odb', 'out 1'),
                                ('a copy of the scripts under a path with blanks', far / 'cwd', [sys.executable, '../e8 copy/integrated/e8_integrated.py'], 'a b.odb', 'out 2')):
        p = sh(*d0, 'run', '--openroad', mock, '--design', des, '--density', 0.75, '--bin-dir', B, '--arms', 'native,ext-cpu', '--out', o, env=env, cwd=cwd)
        o = Path(cwd, o)
        q = sh(*d0, 'compare', '--dir', o, cwd=cwd)
        ck(f'the driver works from {nm}', p.returncode == 0 and q.returncode == 0 and all((o / x / 'global.e8pl').read_bytes() == (W / 'i1/s1_ext-cpu_r0/global.e8pl').read_bytes() for x in ['s1_ext-cpu_r0']), (p.stderr + p.stdout + q.stdout).strip()[-160:])
    (far / 'cwd/mock_or').symlink_to(mock)
    p = sh(*drv, 'run', '--openroad', './mock_or', '--design', 'a b.odb', '--density', 0.75, '--bin-dir', B, '--arms', 'ext-cpu', '--out', 'out 3', env=env, cwd=far / 'cwd')
    ck('a relative --openroad works although each arm has its own working directory', p.returncode == 0, (p.stderr + p.stdout).strip()[-160:])
    for nm, v, want in (('missing', '', 'E8_ODB_TCL is not set'), ('relative', './e8_odb.tcl', 'absolute path'), ('a directory', str(H), 'absolute path'), ('absent', '/nonexistent/e8_odb.tcl', 'absolute path')):
        p, d = flow('helper_' + nm.replace(' ', '_'), W / 'a.odb', E8_ODB_TCL=v)
        ck(f'helper path {nm}: refused before the design is read', p.returncode != 0 and want in p.stderr and not (d / 'problem.e8n').exists(), p.stderr.strip()[:110])
    p, d = flow('helper_cut', W / 'a.odb', tcl[:tcl.index('# last definition of this file')])
    ck('a cut-off helper file is refused', p.returncode != 0 and 'is incomplete' in p.stderr and not (d / 'problem.e8n').exists(), p.stderr.strip()[:110])
    # an import that places only a part: refused by the Tcl code, and by the driver and the comparison if the Tcl code let it pass
    hole = tcl.replace('  if {$n != $want}', '  if {0}')
    assert hole != tcl
    gpx = W / 'short_bin'
    gpx.mkdir()
    (gpx / 'e8gp_cpu').write_text(f'#!{sys.executable}\nimport subprocess, sys\nfrom pathlib import Path\nr = subprocess.run([{str(B / "e8gp_cpu")!r}] + sys.argv[1:]).returncode\n'
                                  'f = Path(sys.argv[sys.argv.index("--out") + 1], "global.e8pl")\nl = f.read_text().split("\\n")\nl[1] = str(int(l[1]) - 1)\ndel l[-2]\nf.write_text("\\n".join(l))\nsys.exit(r)\n')
    (gpx / 'e8gp_cpu').chmod(0o755)
    sb = ['--design', W / 'a.odb', '--density', 0.75, '--bin-dir', gpx, '--arms', 'ext-cpu']
    p = sh(*drv, 'run', '--openroad', mock, *sb, '--out', W / 'part1', env=env)
    l = (W / 'part1/s1_ext-cpu_r0/log').read_text()
    ck('a placer result that lacks one instance fails the arm', p.returncode == 1 and 'incomplete import' in l and not (W / 'part1/s1_ext-cpu_r0/flow.json').exists(), l.strip().split('\n')[-1][:130])
    shutil.copytree(H / 'integrated', W / 'hole/integrated')
    shutil.copytree(H / 'tools', W / 'hole/tools')
    (W / 'hole/integrated/e8_odb.tcl').write_text(hole)
    p = sh(sys.executable, W / 'hole/integrated/e8_integrated.py', 'run', '--openroad', mock, *sb, '--out', W / 'part2', env=env)
    q = sh(*drv, 'compare', '--dir', W / 'part2')
    ck('the driver counts the imported instances itself', p.returncode == 1 and 'FAILED' in p.stdout and q.returncode == 1 and json.loads((W / 'part2/manifest.json').read_text())['runs'][0]['import_complete'] is False, q.stdout.strip()[-160:])
    p = sh(*drv, 'run', '--openroad', mock, *base, '--arms', 'ip-cpu', '--out', W / 'i2', env=env | dict(E8_MOCK_LIE='1'))
    ck('a solver log that shows a fallback fails the arm', p.returncode == 1 and 'FAILED' in p.stdout)
    for nm, o, rc, t in (('no OpenROAD', ['--openroad', '/nonexistent', '--arms', 'native'], 4, 'OPENROAD UNAVAILABLE'), ('unpatched OpenROAD for ip-cpu', ['--openroad', shutil.which('true'), '--arms', 'ip-cpu'], 4, 'PATCHED'),
                         ('ext-cuda without a CUDA binary', ['--openroad', mock, '--arms', 'ext-cpu,ext-cuda'], 3, 'CUDA UNAVAILABLE'), ('ip-cuda without a GPU', ['--openroad', mock, '--arms', 'ip-cuda'], 3, 'CUDA UNAVAILABLE')):
        p = sh(*drv, 'run', *o, *base, '--out', W / 'i3', env=env)
        ck(f'{nm}: exit {rc}, nothing run', p.returncode == rc and t in p.stderr and not (W / 'i3').exists(), p.stderr.strip()[:100])
    # compare on the case from the review: one seed, two repeats, ip-cpu against ip-cuda. The directory is a copy of
    # mock runs under other arm names (there is no CUDA here); only the numbers the comparator reads are changed.
    p = sh(*drv, 'run', '--openroad', mock, *base, '--arms', 'ip-cpu,ext-cpu', '--seeds', '1', '--repeats', 2, '--out', W / 'i4', env=env)
    ck('two repeats on the mock', p.returncode == 0)
    M1 = json.loads((W / 'i4/manifest.json').read_text())
    for x, y in (('ip-cpu', 'ip-cuda'), ('ext-cpu', 'ext-cuda')):
        M1['arms'].append(y)
        for r in [r for r in M1['runs'] if r['arm'] == x]:
            e = W / 'i4' / r['dir'].replace(x, y)
            shutil.copytree(W / 'i4' / r['dir'], e)
            M1['runs'].append(dict(r, arm=y, dir=e.name))
            (e / 'flow.json').write_text((e / 'flow.json').read_text().replace(x, y))
            if x == 'ext-cpu':
                (e / 'result.json').write_text((e / 'result.json').read_text().replace('"backend": "cpu"', '"backend": "cuda"'))
    import contextlib
    import io
    sys.path.insert(0, str(H / 'integrated'))
    import e8_integrated as EI
    real = K.placement

    def cmp(scale=None, man=None, file=None):
        """scale: {directory: factor on the HPWL}; man: edit of the manifest; file: (path, edit of its JSON)"""
        m = json.loads(json.dumps(M1))
        if man:
            man(m)
        (W / 'i4/manifest.json').write_text(json.dumps(m))
        if file:
            f = W / 'i4' / file[0]
            keep = f.read_text()
            z = json.loads(keep)
            file[1](z)
            f.write_text(json.dumps(z))

        def placement(nl, pl, **kw):
            q = real(nl, pl, **kw)
            return dict(q, hpwl=q['hpwl'] * (scale or {}).get(Path(pl).parent.name, 1))
        o = io.StringIO()
        EI.K.placement = placement
        with contextlib.redirect_stdout(o):
            rc = EI.compare(W / 'i4')
        EI.K.placement = real
        if file:
            f.write_text(keep)
        return rc, o.getvalue(), json.loads((W / 'i4/compare.json').read_text())

    def of(m, name):
        return next(i for i, r in enumerate(m['runs']) if r['dir'] == name)
    rc, t, j = cmp()
    ck('equal repeats pass, all four CPU / CUDA results are matched', rc == 0 and j['matched_results'] == 4, t.strip())
    rc, t, j = cmp({'s1_ip-cuda_r1': 2})
    ck('the second ip-cuda repeat at twice the HPWL fails (it passed before)', rc == 1 and 'seed 1 repeat 1: ip-cuda vs ip-cpu: global_hpwl' in t and 'repeat 0: ip-cuda vs ip-cpu' not in t, t.strip()[-200:])
    ck('its table row shows the range over the repeats', ' to ' in next(x for x in (W / 'i4/compare.md').read_text().split('\n') if x.startswith('| ip-cuda')))
    ck('only the first repeat wrong fails', cmp({'s1_ip-cuda_r0': 2})[0] == 1)
    ck('repeats are matched by identity, not by order', cmp({'s1_ip-cuda_r1': 2, 's1_ip-cpu_r1': 2}, lambda m: m['runs'].reverse())[0] == 0 and cmp({'s1_ip-cuda_r1': 2, 's1_ip-cpu_r0': 2})[0] == 1)
    for k, lim in EI.TOL['ip'].items():
        ck(f'ip limit on {k} is unchanged and applied to repeat 1', lim == 2e-2 and cmp({'s1_ip-cuda_r1': 1.019})[0] == 0 and cmp({'s1_ip-cuda_r1': 1.021})[0] == 1)
    ck('ext limits are unchanged and applied to repeat 1', EI.TOL['ext'] == dict(global_hpwl=5e-3, legal_hpwl=1e-2) and cmp({'s1_ext-cuda_r1': 1.0049})[0] == 0 and cmp({'s1_ext-cuda_r1': 1.0051})[0] == 1)
    for v in (math.nan, math.inf, -1, 0):
        rc, t, _ = cmp({'s1_ip-cuda_r1': v, 's1_ip-cpu_r1': v})
        ck(f'HPWL times {v} in both arms of repeat 1 fails', rc == 1 and 'finite' in t)
    for nm, want, kw in (('missing second repeat', 's1_ip-cuda_r1: recorded exactly once', dict(man=lambda m: m['runs'].pop(of(m, 's1_ip-cuda_r1')))),
                         ('a whole missing arm', 'recorded exactly once', dict(man=lambda m: m.update(runs=[r for r in m['runs'] if r['arm'] != 'ip-cuda']))),
                         ('duplicate second repeat', 's1_ip-cuda_r1: recorded exactly once', dict(man=lambda m: m['runs'].append(m['runs'][of(m, 's1_ip-cuda_r1')]))),
                         ('first repeat counted twice', 'recorded exactly once', dict(man=lambda m: m['runs'][of(m, 's1_ip-cuda_r1')].update(repeat=0))),
                         ('both repeats in one directory', 'own directory', dict(man=lambda m: m['runs'][of(m, 's1_ip-cuda_r1')].update(dir='s1_ip-cuda_r0'))),
                         ('unrequested repeat', 'no run outside', dict(man=lambda m: m.update(repeats=1))),
                         ('failed second repeat', 'completed', dict(man=lambda m: m['runs'][of(m, 's1_ip-cuda_r1')].update(done=False, exit=1))),
                         ('a cuda arm without its cpu arm', 'has its matched arm', dict(man=lambda m: m.update(arms=['ip-cuda', 'ext-cpu', 'ext-cuda'], runs=[r for r in m['runs'] if r['arm'] != 'ip-cpu']))),
                         ('NaN time in the second repeat', 'finite', dict(file=('s1_ip-cuda_r1/flow.json', lambda z: z['ms'].update(global_placement=math.nan)))),
                         ('second repeat with the files of another arm', 'results readable', dict(file=('s1_ip-cuda_r1/flow.json', lambda z: z.update(arm='ip-cpu')))),
                         ('second repeat from another backend', 'results readable', dict(file=('s1_ext-cuda_r1/result.json', lambda z: z.update(backend='cpu')))),
                         ('placer overflow not a number', 'finite', dict(file=('s1_ext-cuda_r1/result.json', lambda z: z['gp'].update(overflow=math.nan))))):
        rc, t, _ = cmp(**kw)
        ck(f'{nm} fails', rc == 1 and 'COMPARE FAILED' in t and want in t, t.strip()[-150:])
    (W / 'i4/s1_ip-cuda_r1/placed_legal.e8pl').rename(W / 'i4/hidden')
    rc, t, _ = cmp()
    ck('a missing placement file of the second repeat fails', rc == 1 and 'results readable' in t)
    f = W / 'i1/s1_ext-cpu_r0/placed_legal.e8pl'
    t = f.read_text().split('\n')
    t[2] = ' '.join(t[3].split()[:2] + t[2].split()[2:])
    f.write_text('\n'.join(t))
    p = sh(*drv, 'compare', '--dir', W / 'i1')
    ck('an overlap that the flow reports as legal fails the comparison', p.returncode == 1 and 'independent checker' in p.stdout)

if 'patch' in todo:
    g = W / 'or/src/gpl'
    (g / 'src').mkdir(parents=True)
    ref = (H / 'inproc_ip/reference/initialPlace.b16bda7.cpp').read_bytes()
    (g / 'src/initialPlace.cpp').write_bytes(ref)
    stub = 'add_library(gpl\n    src/solver.cpp\n    src/mbff.cpp\n)\n\nif (Python3_FOUND AND BUILD_PYTHON)\nendif()\n'   # anchors only, not the real file
    (g / 'CMakeLists.txt').write_text(stub)
    ap = [sys.executable, H / 'inproc_ip/apply_patch.py', W / 'or']
    p = sh(*ap, '--check')
    ck('patch applies to the b16bda7 initialPlace.cpp (git blob checked); --check writes nothing', p.returncode == 0 and (g / 'src/initialPlace.cpp').read_bytes() == ref and not (g / 'src/ipSolver.h').exists(), p.stderr.strip())
    p = sh(*ap)
    t = (g / 'src/initialPlace.cpp').read_text()
    ck('patched: solver used, original path kept, braces balanced', p.returncode == 0 and 'ipSolver->solve(' in t and 'cpuSparseSolve' in t and t.count('{') == t.count('}'))
    ck('second apply is refused', sh(*ap).returncode != 0)
    (g / 'src/initialPlace.cpp').write_bytes(ref + b'\n')
    ck('another version is refused', sh(*ap).returncode != 0)

if 'inproc' in todo:
    p, _ = gp('e8gp_cpu', A, 'ipo', '--dump', W / 'ip.ops', '--no-gp', '--no-legal')
    z = K.read_dump(W / 'ip.ops')
    sysf = W / 'system.txt'
    sysf.write_text(f'{z["n_real"]} {len(z["Ax"])}\n' + ''.join(f'{i} {j} {v.hex()}\n' for i, j, v in z['Ax']) + ''.join(float(v).hex() + '\n' for v in z['bx']))
    s = (H / 'inproc_ip/cudaBicgstab.cu').read_text()
    s, n = re.subn(r'(\bk\w+)<<<([^,]+), (\w+)>>>\(', r'E8_FIB(\1, \2, \3, ', s)
    s, m = re.subn(r'constexpr int (R[BG]) = 256;', r'constexpr int \1 = 16;', s)
    assert n == 9 and m == 2, (n, m)
    (W / 'cudaBicgstab_shim.cu').write_text(s)
    p = sh('g++', '-std=c++17', '-O2', '-ffp-contract=off', '-I', W, '-I', H / 'shim', '-I', H / 'inproc_ip', '-o', W / 'inproc', H / 'tests/inproc_shim_test.cpp')
    ck('in-process CUDA solver compiles on the emulation', p.returncode == 0, p.stderr[:400])
    if p.returncode == 0:
        p = sh(W / 'inproc', sysf, 8)
        ck('in-process CUDA solver (emulation) agrees with a serial reference over 8 iterations', p.returncode == 0, (p.stdout + p.stderr).strip())

print(f'\nE8 TESTS {"PASSED" if not bad else "FAILED"}: {n_ok} of {n_ok + len(bad)} ({" ".join(todo)})' + (': ' + '; '.join(bad) if bad else ''))
sys.exit(1 if bad else 0)
