"""E3 final verification (called by pair4.sh; can be rerun on a finished job dir).

Checks, for {serial, overlap} x ASYNC_GLD {0,1}:
  * exit status 0 recorded for every smoke and full run;
  * every full output byte-identical to the reference (all predictions and FP32 logits of all
    625 batches) and therefore to each other; smoke outputs equal the reference prefix;
  * every log parses strictly (40 grids, 16 NSMs per full grid, 625 batch lines in order);
  * ASYNC_GLD=0 with the reference kernel reproduces the reference log grid for grid
    (cycles and instructions: the async core with ASYNC_GLD=0 is cycle-identical to core_grid);
  * ASYNC_GLD 0/1 execute identical instruction counts per kernel, grid by grid;
  * stamps (sha256 of outputs) still valid.
Writes summary.json (hashes, cycles, speedups) and prints a table.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
import gridverify as GV  # noqa: E402

KERNELS = ['serial', 'overlap']


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', type=Path, required=True)
    ap.add_argument('--batches', type=int, required=True)
    ap.add_argument('--ref-bin', type=Path, required=True)
    ap.add_argument('--ref-log', type=Path, required=True)
    ap.add_argument('--ref-kernel', choices=KERNELS, required=True)
    a = ap.parse_args(argv)
    J, n = a.job, a.batches
    res, bins = {}, []
    for kern in KERNELS:
        for m in (0, 1):
            r = J / f'{kern}_m{m}'
            for tag in ('smoke', 'full'):
                ex = (r / f'{tag}.exit').read_text().strip()
                if ex != '0':
                    raise GV.VerifyError(f'{kern} m{m} {tag}: exit status {ex}')
                ok = subprocess.run(['sha256sum', '--quiet', '-c', str(r / f'{tag}.ok')], cwd='/', capture_output=True)
                if ok.returncode:
                    raise GV.VerifyError(f'{kern} m{m} {tag}: outputs changed after their stamp')
            GV.compare_bins(r / 'smoke.bin', a.ref_bin, min(n, 16))
            h = GV.compare_bins(r / 'full.bin', a.ref_bin, n)
            lg = GV.parse_log(r / 'full.log', n)
            res[(kern, m)] = dict(sha256=h, cycles=lg['cycles'], inst=lg['inst'], grids=lg['grids'])
            bins.append(r / 'full.bin')
    GV.same_bins(bins)
    ref = GV.parse_log(a.ref_log, n)
    if res[(a.ref_kernel, 0)]['grids'] != ref['grids']:
        diff = [i for i, (x, y) in enumerate(zip(res[(a.ref_kernel, 0)]['grids'], ref['grids'])) if x != y]
        raise GV.VerifyError(f'{a.ref_kernel} ASYNC_GLD=0 differs from the reference log in grids {diff[:5]} '
                             '(expected cycle-identical to core_grid)')
    for kern in KERNELS:
        i0 = [i for _, i in res[(kern, 0)]['grids']]
        i1 = [i for _, i in res[(kern, 1)]['grids']]
        if i0 != i1:
            raise GV.VerifyError(f'{kern}: instruction counts differ between ASYNC_GLD 0 and 1')
    c = {f'{k}_m{m}': res[(k, m)]['cycles'] for k in KERNELS for m in (0, 1)}
    summary = dict(
        batches=n, images=16 * n, output_sha256=res[('serial', 0)]['sha256'],
        reference_sha256=hashlib.sha256(a.ref_bin.read_bytes()[:GV.RECORD * n]).hexdigest(),
        cycles=c, inst={f'{k}_m{m}': res[(k, m)]['inst'] for k in KERNELS for m in (0, 1)},
        speedup_async={k: c[f'{k}_m0'] / c[f'{k}_m1'] for k in KERNELS},
        speedup_overlap_vs_serial={f'm{m}': c[f'serial_m{m}'] / c[f'overlap_m{m}'] for m in (0, 1)},
        best=min(c, key=c.get), speedup_best_vs_serial_m0=c['serial_m0'] / min(c.values()),
        per_grid_cycles={f'{k}_m{m}': [x for x, _ in res[(k, m)]['grids']] for k in KERNELS for m in (0, 1)},
        checks=['exit 0', 'byte-identical outputs (all predictions + FP32 logits)', 'strict log parse',
                f'{a.ref_kernel} m0 == reference log', 'inst equal across ASYNC_GLD', 'stamps valid'])
    (J / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(f'PASS outputs identical ({n} batches, sha256 {summary["output_sha256"][:16]}...)')
    for k in c:
        print(f'  {k:10s} cycles {c[k]:>14d}  inst {summary["inst"][k]}')
    for k, v in summary['speedup_async'].items():
        print(f'  {k}: ASYNC_GLD speedup {v:.4f}  (reduction {100 * (1 - 1 / v):.2f}%)')
    for m, v in summary['speedup_overlap_vs_serial'].items():
        print(f'  {m}: overlap vs serial {v:.4f}')
    print(f'  best {summary["best"]}: {summary["speedup_best_vs_serial_m0"]:.4f}x vs serial m0')


if __name__ == '__main__':
    try:
        main()
    except (GV.VerifyError, FileNotFoundError) as e:
        sys.exit(f'FAIL: {e}')
