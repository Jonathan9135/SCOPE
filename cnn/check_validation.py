"""Audit the supplemental same-binary validation. This script needs only Python."""
import gzip
import csv
import hashlib
import json
from pathlib import Path
import struct

BASE = Path(__file__).resolve().parent
V = BASE / "validation"
INPUT = BASE.parent / "rtl/trial01/setup"


def audit():
    def digest(b):
        return hashlib.sha256(b).hexdigest()
    def load(name):
        return gzip.decompress((INPUT / (name + ".gz")).read_bytes())
    def read(path):
        return json.loads(path.read_bytes())
    names = {"model": "model.bin", "reference": "reference-logits.bin",
             "images": "t10k-images-idx3-ubyte", "labels": "t10k-labels-idx1-ubyte"}
    archive = BASE.parent / "analysis/data/application"
    # Quick mode validates the recorded image identity without distributing the test images.
    # A new simulation additionally checks the actual IDX byte streams.
    history = read(archive / "history.json")
    with (archive / "images.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["image"]) for r in rows] == list(range(10000))
    truth = bytes(int(r["label"]) for r in rows)
    key = {k+"_sha256":digest(load(v)) for k,v in names.items() if k in ("model","reference")}
    key["labels_sha256"] = digest(struct.pack(">II",2049,10000)+truth)
    key["images_sha256"] = history[0]["images_sha256"]
    for canary in history:
        assert canary["labels_sha256"]==key["labels_sha256"]
        assert canary["images_sha256"]==key["images_sha256"]
    for label in ("images","labels"):
        if (INPUT / (names[label] + ".gz")).is_file():
            assert digest(load(names[label])) == key[label+"_sha256"]
    reference = load(names["reference"])
    raw_preds = load("basic-predictions.txt")
    preds = list(map(int, raw_preds.split()))
    labels = truth
    assert len(reference) == 400000 and len(preds) == len(labels) == 10000
    assert preds == [max(range(10),key=result.__getitem__) for result in struct.iter_unpack("<10f",reference)]
    correct = sum(a==b for a,b in zip(preds,labels))
    assert correct == 9630
    totals = {}
    report = read(V / "summary.json")
    for mode in ["tile_native","serial","overlap","serial_logits","overlap_logits"]:
        folder = V / mode
        result = read(folder / "results.json")
        assert result["ntsim_sha256"] == report["simulator_sha256"]
        for k,v in key.items():
            assert result[k] == v
        for name, sha in result["source_sha256"].items():
            path = BASE / name
            if name.endswith("/kernel.py"):
                path = BASE/"kernels"/(mode.split("_")[0]+".py")
            assert digest(path.read_bytes()) == sha, name
        if mode == "tile_native":
            total = 0
            with gzip.open(folder / "layers.jsonl.gz","rt",encoding="ascii") as inp:
                for i,line in enumerate(inp):
                    row = json.loads(line)
                    assert row["sample"] == i and row["prediction"] == preds[i]
                    assert [x["layer"] for x in row["layers"]] == ["features","dense","argmax"]
                    for layer in row["layers"]:
                        assert layer["execution"]["ok"] and layer["cycles"] > 0
                        total += layer["cycles"]
                        assert layer["execution"]["cycles"] == total
            assert i+1 == 10000
        else:
            assert result["emit_logits"] == mode.endswith("_logits")
            assert gzip.decompress((folder/"predictions.txt.gz").read_bytes()) == raw_preds
            launches = read(folder / "launch-cycles.json")
            assert len(launches) == 625 and min(launches) > 0
            total = sum(launches)
        if mode == "tile_native" or mode.endswith("_logits"):
            assert result["bitwise_logits_equal_reference"]
        assert result["count"] == 10000 and result["accuracy"] == correct/10000
        assert total == result["total_cycles"] == report["cycles"][mode]
        totals[mode] = total
    for k,n,d in (("serial_over_overlap","serial","overlap"),
                  ("tile_native_over_overlap","tile_native","overlap"),
                  ("tile_native_over_overlap_with_logits","tile_native","overlap_logits")):
        assert report[k] == totals[n] / totals[d]
    assert report["reference_sha256"] == key["reference_sha256"]
    print("PASS 30,000 tiled layer records and 4 x 625 batched launches on one simulator binary.")
    return report


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    audit()
