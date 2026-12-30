"""Shared verification for the remote grid runs (E3, E4, E5).

Output record layout used by atom13_pair.sh: one record per batch of 16 images,
RECORD = 656 bytes = 16 uint8 predictions + 160 FP32 logits (10496 = 16 records).
The order inside a record is not documented here, so the gate is layout-free:
every byte of every record must equal the reference (this covers every prediction
and every logit bit, NaN payloads included). decode() is diagnostic only.

Log format (Vgpu_grid, as parsed by atom13_pair.sh):
  grid issued W peak W used MASK retired MASK cycles C instructions I
  batch N cycles C inst I masks M
  BONUSSTAT k=v ...            (core_grid_bonus.sv with BONUS_STATS=1, one per NSM per grid)
"""
import hashlib
import struct
import sys
from pathlib import Path

RECORD = 656
IMAGES = 16


class VerifyError(Exception):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def compare_bins(got_path, ref_path, batches, record=RECORD):
    """Byte-exact compare of the first `batches` records. Returns sha256 of got."""
    n = batches * record
    got = Path(got_path).read_bytes()
    ref = Path(ref_path).read_bytes()
    if len(ref) < n:
        raise VerifyError(f'reference {ref_path} has {len(ref)} bytes, need {n}')
    if len(got) != n:
        raise VerifyError(f'{got_path}: {len(got)} bytes, expected {n} ({batches} records of {record})')
    if got != ref[:n]:
        bad = [i for i in range(n) if got[i] != ref[i]]
        recs = sorted({i // record for i in bad})
        raise VerifyError(f'{got_path}: {len(bad)} bytes differ from the reference in {len(recs)} records '
                          f'(first byte {bad[0]}: record {bad[0] // record} offset {bad[0] % record})')
    return hashlib.sha256(got).hexdigest()


def same_bins(paths):
    hs = {p: sha256(p) for p in paths}
    if len(set(hs.values())) != 1:
        raise VerifyError('outputs differ between configurations: ' +
                          ', '.join(f'{Path(p).parent.name}={h[:12]}' for p, h in hs.items()))
    return next(iter(hs.values()))


def decode(rec, layout):
    """Diagnostic decode of one record: layout 'preds-first' or 'logits-first'."""
    if layout == 'preds-first':
        preds, lg = rec[:IMAGES], rec[IMAGES:]
    elif layout == 'logits-first':
        lg, preds = rec[:IMAGES * 40], rec[IMAGES * 40:]
    else:
        raise ValueError(layout)
    logits = struct.unpack('<160f', lg)
    return list(preds), [logits[10 * i:10 * i + 10] for i in range(IMAGES)]


def argmax_consistent(path, batches, layout, valid_last=IMAGES):
    """Every prediction equals argmax(strict >, first index wins) of its logits."""
    data = Path(path).read_bytes()
    bad = 0
    for b in range(batches):
        preds, logits = decode(data[b * RECORD:(b + 1) * RECORD], layout)
        n = valid_last if b == batches - 1 else IMAGES
        for i in range(n):
            best, idx = logits[i][0], 0
            for c in range(1, 10):
                if logits[i][c] > best:
                    best, idx = logits[i][c], c
            bad += preds[i] != idx
    return bad


def parse_log(path, n_batches, full_width=16):
    """Grid/batch lines -> dict(grids=[(cycles, inst)], batches=n, bonus=[{..}]). Strict."""
    grids, batches, bonus = [], 0, []
    for row in Path(path).read_text().splitlines():
        t = row.split()
        if row.startswith('grid '):
            if len(t) != 13 or t[0:2] != ['grid', 'issued'] or t[3] != 'peak' or t[5] != 'used' \
                    or t[7] != 'retired' or t[9] != 'cycles' or t[11] != 'instructions':
                raise VerifyError(f'{path}: malformed grid line: {row}')
            w = int(t[2])
            remaining = n_batches - len(grids) * full_width
            want = min(full_width, remaining)
            mask = f'{(1 << want) - 1:04x}'
            if w != want or t[4] != str(want) or t[6] != mask or t[8] != mask:
                raise VerifyError(f'{path}: grid {len(grids)} width/mask {t[2]}/{t[6]}/{t[8]}, expected {want}/{mask}')
            grids.append((int(t[10]), int(t[12])))
        elif row.startswith('batch '):
            if not grids or len(t) != 8 or t[1] != str(batches + 1):
                raise VerifyError(f'{path}: malformed/out-of-order batch line: {row}')
            cy, ins = grids[-1]
            want_mask = 'ffff' if batches < n_batches - 1 or n_batches % 16 == 0 else f'{(1 << (n_batches % 16)) - 1:x}'
            if t[2:7] != ['cycles', str(cy), 'inst', str(ins), 'masks'] or t[7] != want_mask:
                raise VerifyError(f'{path}: batch {batches + 1} line does not match its grid: {row}')
            batches += 1
        elif row.startswith('BONUSSTAT '):
            bonus.append({k: int(v) for k, v in (x.split('=') for x in t[1:])})
    want_grids = -(-n_batches // full_width)
    if len(grids) != want_grids or batches != n_batches:
        raise VerifyError(f'{path}: {len(grids)} grids / {batches} batches, expected {want_grids} / {n_batches}')
    return dict(grids=grids, batches=batches, bonus=bonus,
                cycles=sum(c for c, _ in grids), inst=sum(i for _, i in grids))


if __name__ == '__main__':
    # CLI: gridverify.py bin GOT REF BATCHES | same A B ... | log LOG BATCHES
    cmd = sys.argv[1]
    try:
        if cmd == 'bin':
            print(compare_bins(sys.argv[2], sys.argv[3], int(sys.argv[4])))
        elif cmd == 'same':
            print(same_bins(sys.argv[2:]))
        elif cmd == 'log':
            r = parse_log(sys.argv[2], int(sys.argv[3]))
            print(r['cycles'], r['inst'], len(r['grids']))
        else:
            sys.exit(f'unknown command {cmd}')
    except VerifyError as e:
        sys.exit(f'FAIL: {e}')
