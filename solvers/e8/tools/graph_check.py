#!/usr/bin/env python3
"""Initial placement with CUDA graphs off (all+long+fold) and on (all+long+fold+graph): ip.csv, traj.csv and global.e8pl must
be the same bytes, the kernel / sync / copy counts the same numbers, and the graphs must really have been replayed.

  graph_check.py --bin-dir B --netlist F [...] --out NEW_DIR [--polls 1,8,32] [--seed N] [--arm cuda|shim]

--arm cuda (default) needs e8gp_cuda and a device. --arm shim runs the host emulation: a logic test, never a CUDA result.
Writes NEW_DIR/graph_check.json. Exit: 0 all equal, 1 a run failed or differs, 2 usage, 3 CUDA unavailable."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

FILES = ('ip.csv', 'traj.csv', 'global.e8pl')
COUNTS = ('kernels', 'syncs', 'h2d_calls', 'd2h_calls', 'ip_kernels', 'ip_syncs', 'ip_d2h_calls')
ARMS = dict(cuda=('e8gp_cuda', 'cuda'), shim=('e8gp_cudashim', 'cuda-shim'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bin-dir', type=Path, required=True)
    ap.add_argument('--netlist', type=Path, nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--polls', default='1,8,32')
    ap.add_argument('--seed', default='1')
    ap.add_argument('--arm', choices=ARMS, default='cuda')
    a = ap.parse_args()
    binary, kind = ARMS[a.arm]
    if a.out.exists():
        print(f'{a.out} exists: refusing to overwrite', file=sys.stderr)
        return 2
    if not (a.bin_dir / binary).is_file():
        print(f'missing {a.bin_dir / binary} (build.sh {a.arm}). Nothing was run.', file=sys.stderr)
        return 3 if a.arm == 'cuda' else 2
    rows = []
    for f in a.netlist:
        for poll in a.polls.split(','):
            res, bad = {}, []
            for opt in ('all+long+fold', 'all+long+fold+graph'):
                d = a.out / f'{f.stem}_poll{poll}_{"on" if opt.endswith("graph") else "off"}'
                d.mkdir(parents=True)
                p = subprocess.run([str(a.bin_dir / binary), '--arm', 'cuda', '--in', str(f), '--out', str(d), '--seed', a.seed, '--gpu-opt', opt, '--gpu-poll', poll], capture_output=True, text=True)
                (d / 'log').write_text(p.stdout + p.stderr)
                if p.returncode == 3:
                    print(p.stderr.strip(), file=sys.stderr)
                    return 3
                if p.returncode:
                    bad.append(f'{opt}: exit {p.returncode}: {p.stderr.strip()}')
                    continue
                res[opt[14:] or 'off'] = d, json.loads((d / 'result.json').read_text())
            if not bad:
                (d0, off), (d1, on) = res['off'], res['graph']
                g = on['graph']
                bad += [f'{x} differs' for x in FILES if (d0 / x).read_bytes() != (d1 / x).read_bytes()]
                bad += [f'{k}: {off["transfer"][k]} off, {on["transfer"][k]} on' for k in COUNTS if off['transfer'][k] != on['transfer'][k]]
                bad += [f'backend {r["backend"]}, not {kind}' for r in (off, on) if r['backend'] != kind]
                if not g['ran'] or g['fallback'] or g['uncaptured_full_chunks'] or off['graph']['ran']:
                    bad.append(f'graphs off: {off["graph"]}; on: {g}')
                if g['replays'] != off['graph']['uncaptured_full_chunks']:
                    bad.append('the replays are not the full chunks of the run without graphs')
                info = dict(graph=g, ip_solve_ms=dict(off=off['ms']['ip_solve'], on=on['ms']['ip_solve']) if kind == 'cuda' else None)
            rows.append(dict(netlist=f.name, poll=int(poll), ok=not bad, problems=bad, **(info if res.keys() == {'off', 'graph'} else {})))
            print(f'{"ok  " if not bad else "FAIL"} {f.name} poll {poll}: ' + ('; '.join(bad) or f'{len(FILES)} files identical, {g["captures"]} captures, {g["replays"]} replays, {g["replayed_kernels"]} of {on["transfer"]["ip_kernels"]} IP kernels replayed'))
    ok = all(r['ok'] for r in rows)
    (a.out / 'graph_check.json').write_text(json.dumps(dict(passed=ok, backend=kind, cuda_measured=kind == 'cuda', seed=a.seed, rows=rows), indent=1) + '\n')
    print(f'GRAPH CHECK {"PASSED" if ok else "FAILED"} on {kind}' + ('' if kind == 'cuda' else ' (host emulation, NOT a CUDA result)'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
