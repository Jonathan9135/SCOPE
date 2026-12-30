"""Exercise both OpenROAD Tcl scripts against synthetic objects. No timing data."""
import argparse
import ctypes.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

E8 = Path(__file__).resolve().parent / 'e8'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cxx", default="c++")
    a = p.parse_args()
    if os.name != "posix":
        p.error("Use a POSIX host or WSL for the Tcl flow test")
    lib = ctypes.util.find_library("tcl8.6") or ctypes.util.find_library("tcl8.5")
    if sys.platform == "darwin" and not lib:
        lib = "/usr/lib/libtcl.dylib"
    if not lib:
        p.error("A Tcl 8.5 or 8.6 shared library is needed for the mock")
    work = a.out.resolve()
    work.mkdir(parents=True, exist_ok=False)
    v = work / "mock"
    (v / "tests").mkdir(parents=True)
    shutil.copytree(E8 / "tools", v / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    # Retain the historical Linux mock in the package. Adapt the library lookup only in a local copy.
    text = (E8 / "tests/mock_openroad.py").read_text()
    assert text.count("'libtcl8.6.so.0'") == 1
    mock = v / "tests/mock_openroad.py"
    mock.write_text(text.replace("'libtcl8.6.so.0'", repr(lib)))
    mock.chmod(0o755)
    bin_dir = work / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "e8gp_cpu"
    # The mock runs a single worker. Never expose this serial stub to production builds.
    (bin_dir / "omp.h").write_text(
        "#pragma once\n#include <cstdlib>\n"
        "inline void omp_set_num_threads(int n) { if (n != 1) std::abort(); }\n"
        "inline int omp_get_thread_num() { return 0; }\n"
        "inline int omp_get_num_threads() { return 1; }\n")
    env = dict(os.environ, PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"],
               E8_MOCK_GP=str(exe), PYTHONDONTWRITEBYTECODE="1")
    def run(*args):
        subprocess.run(list(map(str, args)), check=True, cwd=work, env=env)
    run(a.cxx, "-O2", "-std=c++17", "-ffp-contract=off", "-I", bin_dir,
        E8/"src/e8gp_cpu.cpp", "-o", exe)
    design = work / "synthetic.odb"
    run(sys.executable, "-B", E8/"tools/gen_netlist.py", "--cells", 600, "--seed", 5,
        "--macros", 2, "--out", design)
    sys.path.insert(0, str(E8 / "integrated"))
    import e8_integrated as flow
    for opt in ("all+long+fold", "all+long+fold+graph"):
        arm = "ext-cuda@"+opt
        assert flow.known(arm) and flow.R.opt_reported(arm) == opt.replace("all","final+batch+fuse")
    assert not flow.known("ext-cuda@bad")
    driver = E8 / "integrated/e8_integrated.py"
    records = work / "runs"
    run(sys.executable, "-B", driver, "run", "--openroad", mock, "--design", design,
        "--bin-dir", bin_dir, "--density", 0.75, "--threads", 1, "--seeds", "1,2",
        "--arms", "native,ext-cpu", "--out", records)
    run(sys.executable, "-B", driver, "compare", "--dir", records)
    manifest = json.loads((records/"manifest.json").read_bytes())
    assert manifest["mock"] and len(manifest["runs"]) == 4
    assert "not a result" in (records/"compare.md").read_text()
    assert all(r["done"] for r in manifest["runs"])
    print("PASS OpenROAD script test. Two seeds and two mock arms. No actual ODB or GPU timing.")


if __name__ == "__main__":
    main()
