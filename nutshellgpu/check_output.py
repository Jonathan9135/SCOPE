"""Check the archived 16-NSM output stream, MNIST labels and the four E3 timing rows."""
from pathlib import Path
import csv
import hashlib
import json
import math
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nutshellgpu/pace/common"))
import gridverify as grid


def verify():
    assert __debug__
    application = ROOT / "analysis/data/application"
    binary = application / "e3-output.bin"
    blob = binary.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    records = json.loads((application / "e3-comparison.json").read_bytes())
    assert digest == records["reference_cohort_sha256"]
    assert len(blob) == 625 * grid.RECORD == 410000
    assert grid.argmax_consistent(binary, 625, "preds-first") == 0
    with (application/"images.csv").open(encoding="utf8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["image"]) for row in rows] == list(range(10000))
    raw = struct.pack(">II",2049,10000) + bytes(int(row["label"]) for row in rows)
    assert hashlib.sha256(raw).hexdigest() == json.loads((application/"history.json").read_bytes())[0]["labels_sha256"]
    assert struct.unpack(">II", raw[:8]) == (2049, 10000) and len(raw) == 10008
    predictions = []
    for offset in range(0, len(blob), grid.RECORD):
        preds, scores = grid.decode(blob[offset:offset + grid.RECORD], "preds-first")
        assert all(math.isfinite(v) for row in scores for v in row)
        predictions.extend(preds)
    correct = sum(a == b for a, b in zip(predictions, raw[8:]))
    assert len(predictions) == 10000 and correct == 9630
    assert set(records["arms"]) == {"fixed", "muted", "static"}
    for arm in records["arms"].values():
        assert arm["repacked_sha256"] == digest and arm["correct"] == correct
        assert arm["equal_bytes"] == len(blob) and arm["mismatched_bytes"] == 0
    ticks, inst = [], []
    for row in (application / "rtl.txt").read_text().splitlines():
        key, mode, async_load, cycles, instructions = row.strip("|").split("|")
        assert (key, mode, async_load) == [("A","serial","0"), ("B","overlap","0"),
                                          ("C","serial","1"), ("D","overlap","1")][len(ticks)]
        ticks.append(int(cycles))
        inst.append(int(instructions))
    a,b,c,d = ticks
    assert inst[0]-inst[1] == inst[2]-inst[3] == 19375
    assert (a-b,c-d,(c-d)-(a-b)) == (17647,757337,739690)
    assert [round(n,3) for n in [a/c,c/d,a/d]] == [1.096,1.035,1.134]
    return dict(source="Archived 16-NSM output and cycle totals", predictions=len(predictions),
                finite_logits=10*len(predictions), correct=correct, reference_sha256=digest,
                ticks=ticks, async_vs_blocking_serial=a/c, overlap_vs_serial_async=c/d, joint=a/d,
                saved_blocking=a-b, saved_async=c-d, reduction_percent=100*(a-d)/a)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
