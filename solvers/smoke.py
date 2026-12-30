"""Host correctness smoke tests only. Never use this command for CUDA timings."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Assertions are required.")


def tiny_system(path):
    # Symmetric positive definite, solution [1, 2, 3].
    with path.open("wb") as w:
        w.write(struct.pack("<4sqq", b"CSR1", 3, 7))
        w.write(struct.pack("<4q", 0, 2, 5, 7))
        w.write(struct.pack("<7i", 0, 1, 0, 1, 2, 1, 2))
        w.write(struct.pack("<7d", 4, -1, -1, 4, -1, -1, 4))
        w.write(struct.pack("<6d", 2, 4, 10, 0, 0, 0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cxx", default="c++")
    a = p.parse_args()
    cc = shutil.which(a.cxx)
    if not cc:
        p.error("No C++17 compiler found.")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    def run(*args):
        subprocess.run(list(map(str, args)), cwd=out, check=True)
    for line in (HERE / "E8_SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest() == digest
    pcg = out / "pcg"
    shutil.copytree(HERE / "pcg", pcg)
    run(sys.executable, "-B", pcg / "generate.py", pcg / "original.cu")
    tiny_system(out / "tiny.csr")
    for mode in ("original", "graph", "fused"):
        source = pcg / (mode + ".cu")
        assert source.read_bytes() == (HERE / "pcg" / source.name).read_bytes()
        exe = out / mode
        run(cc, "-O2", "-std=c++17", "-x", "c++", "-DNO_CUDA", source, "-o", exe)
        result = subprocess.check_output([str(exe), "--warmup", "1", "--repeats", "2", "tiny.csr"], cwd=out)
        (out / (mode + ".jsonl")).write_bytes(result)
        r = json.loads(result.splitlines()[-1])
        assert r["matched_residual"] == "cpu-only" and r["gpu"] is None
        assert r["positive_diag"] and r["cpu"]["true_rel_residual"] <= 1e-6
        print("PASS", mode, "CPU path, true residual", r["cpu"]["true_rel_residual"])
    e8 = HERE / "e8"
    exe = out / "e8gp_cudashim"
    run(cc, "-std=c++17", "-O2", "-ffp-contract=off", "-x", "c++",
        "-I", e8 / "shim", e8 / "src/e8gp_cuda.cu", "-o", exe)
    run(sys.executable, "-B", e8 / "tools/gen_netlist.py", "--cells", "128",
        "--seed", "1", "--out", "synthetic.e8n")
    for mode in ("fold", "graph"):
        dest = out / mode.replace("graph", "replay")
        dest.mkdir()
        opt = "all+long+fold" + ("+graph" if mode == "graph" else "")
        run(exe, "--arm", "cuda", "--in", "synthetic.e8n", "--out", dest,
            "--seed", "1", "--overflow", "0.1", "--threads", "1",
            "--no-legal", "--gpu-opt", opt)
        info = json.loads((dest / "result.json").read_bytes())
        assert info["backend"] == "cuda-shim" and info["status"] == "ok", info["backend"]
    for name in ("ip.csv", "traj.csv", "global.e8pl"):
        assert (out/"fold"/name).read_bytes() == (out/"replay"/name).read_bytes() != b""
    print("PASS Synthetic placement trajectories agree. Host emulation only, no GPU timings.")


if __name__ == "__main__":
    main()
