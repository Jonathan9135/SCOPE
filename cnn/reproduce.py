"""Rebuild the CPU reference and NutShellGPU 1.4.0 simulator. No GPU is used."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SETUP = HERE.parent / 'rtl/trial01/setup'
if not __debug__:
    raise SystemExit("Run without -O or PYTHONOPTIMIZE.")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cxx", default="c++")
    options = parser.parse_args()
    tool = shutil.which(options.cxx)
    if not tool:
        parser.error("Provide a C++17 compiler with --cxx.")
    out = options.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    project = out / "source"
    for name in ("competition", "third_party"):
        shutil.copytree(HERE / name, project / name)
    course = project / "competition/course_c3"
    vendor = project / "third_party/nutshellgpu"
    sim = vendor / "NutShellGPU_sim"
    data = out / "inputs"
    data.mkdir()
    names = {"model": "model.bin", "reference": "reference-logits.bin",
             "images": "t10k-images-idx3-ubyte", "labels": "t10k-labels-idx1-ubyte"}
    hashes = json.loads((HERE.parent / "analysis/data/application/history.json").read_bytes())
    for key, name in names.items():
        target = data / name
        target.write_bytes(gzip.decompress((SETUP / (name + ".gz")).read_bytes()))
        assert all(sha(target) == item[key + "_sha256"] for item in hashes), name
    def call(*args):
        subprocess.run(list(map(str, args)), check=True, cwd=out)

    compiler = [tool, "-std=c++17", "-O2", "-ffp-contract=off"]
    print("Building the independent reference and simulator", flush=True)
    call(*compiler, course / "reference.cpp", "-o", out / "reference")
    logits = out / "reference.bin"
    call(out / "reference", data, data / names["images"], logits)
    assert logits.read_bytes() == (data / names["reference"]).read_bytes()
    exe = out / "ntsim"
    call(*compiler, "-frounding-math", "-fno-strict-aliasing", "-I", sim,
         vendor / "toolchain/native/ntsim.cpp", sim / "func/func_sim.cpp",
         sim / "timing/cycle_sim.cpp", "-o", exe)
    call(exe, "--version")
    options = ["--limit", "10000", "--backend", "cycle", "--exe", exe, "--data", data,
               "--model", data / "model.bin", "--reference", logits]
    totals = {}
    # Launches that also store logits are validation runs, excluded from timings.
    for mode in ("overlap", "serial", "tile_native"):
        batched = mode != "tile_native"
        if batched:
            shutil.copyfile(HERE / ("kernels/" + mode + ".py"), course / "batched/kernel.py")
            driver = [course / "batched/run_batched.py"]
        else:
            driver = [course / "run.py", "--variant", mode]
        for verify in ([False, True] if batched else [True]):
            label = mode + ("_logits" if batched and verify else "")
            dest = out / label
            print("Simulating", label, flush=True)
            call(sys.executable, "-B", *driver, *options, "--out", dest,
                 *(["--verify-logits"] if batched and verify else []))
            r = json.loads((dest / "results.json").read_bytes())
            assert r["count"] == 10000 and r["offset"] == 0 and r["parameters"] == 1168
            assert r["prediction_agreement"] == 1 and r["accuracy"] == 0.963
            assert all(r[key + "_sha256"] == hashes[0][key + "_sha256"] for key in names)
            if verify:
                assert r["bitwise_logits_equal_reference"] and (dest / "logits.bin").read_bytes() == logits.read_bytes()
            totals[label] = r["total_cycles"]
    summary = dict(cycles=totals, labels_correct=9630, verified_logits_per_kernel=100000,
                   reference_sha256=sha(logits), simulator_sha256=sha(exe),
                   serial_over_overlap=totals["serial"] / totals["overlap"],
                   tile_native_over_overlap=totals["tile_native"] / totals["overlap"],
                   tile_native_over_overlap_with_logits=totals["tile_native"] / totals["overlap_logits"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    expected = {"serial": 15164738, "overlap": 10552120, "tile_native": 251430001,
                "overlap_logits": 13527882}
    for case, cycles in expected.items():
        assert totals[case] == cycles, (case, totals[case], cycles)
    print("PASS 10000 images for each kernel. CNN simulated cycles:", totals, flush=True)
    print("The tiled kernel writes logits, timed batched variants write predictions only.")


if __name__ == "__main__":
    main()
