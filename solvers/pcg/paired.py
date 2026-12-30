"""Recompute the ten paired PCG ratios or run a NEW CUDA experiment on supplied CSR1 inputs."""
from pathlib import Path
from statistics import median
import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess

P = Path(__file__).resolve().parent
BASE = P.parents[1] / "analysis/data/application/offline.csv"
NAMES = [f"k{k:02}_{a}" for k in range(1, 6) for a in "xy"]
MODES = ("original","graph","fused")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def measure(directory, out, arch):
    nvcc = shutil.which("nvcc")
    check(nvcc, "CUDA toolkit required. No CPU fallback.")
    for name in NAMES:
        inp = directory / (name+".csr")
        check(inp.is_file(), "Missing " + inp.name)
    hashes = {name:digest(directory/(name+".csr")) for name in NAMES}
    check(arch.isdigit(), "Pass a numeric architecture, for example 90.")
    version = subprocess.check_output([nvcc,"--version"], text=True)
    for mode in MODES:
        subprocess.run([nvcc, "-std=c++17", "-O3", "-arch=sm_"+arch, str(P/(mode+".cu")),
                        "-o", str(out/mode)], check=True)
    # New, transparent run order. The r10 timing records are immutable.
    order = [MODES[i:] + MODES[:i] for i in range(3)]
    records = {n:{"system":n} for n in NAMES}
    model = None
    for i,triplet in enumerate(order):
        for mode in triplet:
            raw = out / f"{i}-{mode}.jsonl"
            with raw.open("xb") as log:
                subprocess.run([str(out/mode),"--tol","1e-6","--maxit","5000","--warmup","3","--repeats","20",
                                *[n+".csr" for n in NAMES]], cwd=directory, check=True, stdout=log)
            header, *data = [json.loads(x) for x in raw.read_text().splitlines()]
            check("NO_CUDA" not in header["device"] and len(data)==10,"Missing GPU results")
            device = [header["device"],header["sm"]]
            if model is None:
                model = device
            check(model == device, "GPU identity changed")
            for name, r in zip(NAMES, data):
                check(r["file"] == name+".csr" and r["positive_diag"] and r["matched_residual"] is True,name)
                check(r["target_tol"]==1e-6, "Wrong requested tolerance")
                for k in ("cpu","gpu"):
                    check(0 <= r[k]["true_rel_residual"] <= 1e-6 and r[k]["repeats"] == 20,"Residual/repeats: "+name)
                records[name][mode+str(i)] = r["gpu"]["wall_ms_median"]
                records[name]["cpu_"+mode+str(i)] = r["cpu"]["ms_median"]
                check(hashes[name] == digest(directory/(name+".csr")), "Input changed: "+name)
    for record in records.values():
        record["cpu_fused"] = median(record["cpu_fused"+str(i)] for i in range(3))
    meta = dict(label="New timing run, not the archived r10 observations",gpu=model,order=order,
                nvcc=version,arch=arch,inputs=hashes,sources={m:digest(P/(m+".cu")) for m in MODES})
    (out/"new-run.json").write_text(json.dumps(meta,indent=2)+"\n")
    return list(records.values())


def summarize(records):
    check([r["system"] for r in records] == NAMES, "Expected ten distinct systems in input order")
    output = []
    for row in records:
        ms = {m:median(float(row[m+str(i)]) for i in range(3)) for m in MODES}
        cpu = float(row["cpu_fused"])
        check(all(math.isfinite(t) and t>0 for t in [*ms.values(),cpu]),"Invalid time")
        output.append(dict(system=row["system"],original_ms=ms["original"],graph_ms=ms["graph"],
                           fused_ms=ms["fused"],cpu_ms=cpu,original_over_graph=ms["original"]/ms["graph"],
                           original_over_fused=ms["original"]/ms["fused"],cpu_over_fused=cpu/ms["fused"]))
    result = {k:median(r[k] for r in output) for k in output[0] if k != "system"}
    result["wins_over_cpu"] = sum(r["cpu_over_fused"] > 1 for r in output)
    result["wins_over_original"] = sum(r["original_over_fused"] > 1 for r in output)
    return result,output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True,help="new output directory")
    p.add_argument("--systems",type=Path,help="only for fresh CUDA timing, provide k01_x.csr ... k05_y.csr")
    p.add_argument("--arch",default="90",help="nvcc SM suffix for a NEW run (90 on H20)")
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    if a.systems:
        records = measure(a.systems.resolve(), out, a.arch)
    else:
        with BASE.open(newline="",encoding="ascii") as f:
            records = list(csv.DictReader(f))
    totals, values = summarize(records)
    if not a.systems:
        check(round(totals["original_over_fused"],3) == 1.959,"Archive ratio mismatch")
        check(totals["wins_over_original"]==10 and totals["wins_over_cpu"]==3,"Win count mismatch")
    with (out/"paired.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(values[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(values)
    totals["source"] = "new CUDA measurements" if a.systems else "archived per-round medians"
    (out/"results.json").write_text(json.dumps(totals,indent=2)+"\n")
    print(json.dumps(totals,indent=2))


if __name__ == "__main__":
    main()
