#!/usr/bin/env python3
"""Reproduce SCOPE r11 results locally. No network access or installation is required by the launcher."""
import argparse
import concurrent.futures
import datetime
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "analysis/data"
RAW = ROOT / "evidence"
NAMES = {"mnist":"scope-h3", "mnasnet":"scopeX28", "theory":"artifact"}
MODES = {
    "quick":"verify the compact records, recompute the tables and write REPORT.md (default)",
    "verify":"check the package SHA-256 manifest only",
    "plots":"redraw the ten r11 vector figures",
    "cnn":"build the CNN reference + simulator and run all 10,000 images",
    "rtl":"compile three H3 designs and replay the first and last four images",
    "grid":"exercise the async-load unit and compare with the original blocking core",
    "openroad":"run the OpenROAD Tcl interface on a synthetic mock database (no GPU timings)",
    "solvers":"run PCG CPU checks and a host-only synthetic placement test",
    "full":"quick plus MNIST raw audit, MnasNet archive audit and 62 supplementary checks",
    "mnist":"independently reprocess 2,500 raw MNIST blocks from the full package",
    "transfer":"validate MnasNet releases, tensors and diagnostic records from the full package",
    "rebuild-transfer":"regenerate all 30 MnasNet record files and 45 results from stored runs",
    "slots":"rebuild the dual-slot RTL, run negative controls and replay all 128 diagnostic pairs",
    "theory":"execute the 62 supplementary checks from the full package",
    "extract":"unpack all three complete studies for detailed use",
}
FULL_ONLY = {"full","mnist","transfer","rebuild-transfer","slots","theory","extract"}
SETTINGS = None
OUT = None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for b in iter(lambda:stream.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def safe(name):
    p = PurePosixPath(name)
    require(name and not p.is_absolute() and ".." not in p.parts and "\\" not in name
            and ":" not in name and p.as_posix() == name, "Invalid relative path in manifest or ZIP")
    return p


def integrity():
    seen = set()
    for row in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = row.split("  ", 1)
        path = ROOT / safe(name)
        require(name.casefold() not in seen and path.resolve().is_relative_to(ROOT)
                and path.is_file() and not path.is_symlink() and sha(path) == digest,
                "Missing or altered file: " + name)
        seen.add(name.casefold())
    require("run.py" in seen and "analysis/report.py" in seen, "Incomplete package manifest")
    # A user may write new reports beneath results/. Reject unexpected imported code in the sources.
    for folder in ("analysis","cnn","rtl","transfer","solvers","controller","nutshellgpu","openroad"):
        for f in (ROOT / folder).rglob("*"):
            if f.suffix.lower() in {".py",".pyw",".pyd",".so",".dylib",".dll",".sv",".v",".cpp",".cu",".hpp",".h",".sh",".tcl",".ntcu",".cc",".c",".cuh",".svh",".sdc"}:
                require(f.relative_to(ROOT).as_posix().casefold() in seen, "Unexpected source file: " + f.name)
    print("PASS integrity:", len(seen), "code and reference files", flush=True)
    if SETTINGS.mode in FULL_ONLY:
        options = [SETTINGS.data] if SETTINGS.data else [
            ROOT.parent / "SCOPE-r11-Data.zip", ROOT / "SCOPE-r11-Data.zip",
            ROOT.parent / "SCOPE-r11-Data", ROOT / "SCOPE-r11-Data", RAW]
        for path in options:
            if path.is_file() and zipfile.is_zipfile(path):
                SETTINGS.data = path.resolve()
                break
            if path.is_dir():
                for leaf in (path/"evidence",path):
                    if all((leaf/(k+".zip")).is_file() for k in NAMES):
                        SETTINGS.data = leaf.resolve()
                        break
                else:
                    continue
                break
        else:
            raise ValueError("This mode needs SCOPE-r11-Data.zip. Place it beside SCOPE-r11/ or pass --data PATH. The quick check works with Code alone.")


def source_archive(key, entry, location):
    data = SETTINGS.data
    if data.is_dir():
        archive = data / (key+".zip")
    else:
        # Copy only the named member. Never unpack the outer archive wholesale.
        name = "SCOPE-r11-Data/" + entry["archive"]
        archive = location / (key+".zip")
        with zipfile.ZipFile(data) as outer:
            copies = [i for i in outer.infolist() if i.filename == name]
            require(len(copies)==1 and copies[0].file_size == entry["archive_bytes"],
                    "Missing, duplicate or truncated evidence: "+key)
            with outer.open(copies[0]) as source, archive.open("xb") as out:
                shutil.copyfileobj(source, out, 1 << 20)
    require(archive.is_file() and archive.stat().st_size == entry["archive_bytes"]
            and sha(archive) == entry["sha256"], "Archive identity mismatch: " + key)
    return archive


def unpack(key):
    location = OUT / "studies"
    location.mkdir(exist_ok=True)
    prefix = NAMES[key]
    dest = location / prefix
    require(not dest.exists(), "Refusing to replace a study directory")
    entry = json.loads((ROOT/"studies.json").read_bytes())[key]
    archive = source_archive(key, entry, location)
    with zipfile.ZipFile(archive) as z:
        names = set()
        total = 0
        for info in z.infolist():
            p = safe(info.filename.rstrip("/"))
            mode = (info.external_attr >> 16) & 0xffff
            require(p.parts[0] == prefix and stat.S_IFMT(mode) in (0,stat.S_IFREG,stat.S_IFDIR)
                    and info.filename.casefold() not in names, "Invalid ZIP entry: "+info.filename)
            names.add(info.filename.casefold())
            total += info.file_size
        require(len(names) == entry["entries"] and total == entry["uncompressed_bytes"], "Unexpected archive length")
        z.extractall(location)
    if SETTINGS.data.is_file():
        archive.unlink()  # temporary copy in this new result directory
    print("PASS extracted", key, len(names), "entries", flush=True)
    return dest


def execute(name, args, cwd=ROOT, env=None, capture=None):
    log = capture if capture else OUT / "logs" / (name + ".log")
    print("  checking", name, flush=True)
    start = time.monotonic()
    child_env = os.environ.copy()
    child_env.pop("PYTHONPATH", None)
    child_env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONUNBUFFERED="1",
                     OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    if env:
        child_env.update(env)
    with log.open("xb") as stream:
        result = subprocess.run(list(map(str,args)), cwd=cwd, env=child_env,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0,log.stat().st_size-1450))
            tail = stream.read().decode("utf8",errors="replace")
        raise RuntimeError(f"{name} failed ({result.returncode}). See {log}\n{tail}")
    print(f"  PASS {name} ({time.monotonic()-start:.1f} s)", flush=True)


def py(name, *args, **kwargs):
    execute(name, [sys.executable, "-B", *args], **kwargs)


def quick():
    # Mirror the original paths used by the archival comparison, without modifying the sources.
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        m = Path(td)
        for name, file in [("whole/singleton/lock.json","singleton-lock.json"),
                           ("whole/singleton/records.csv","records.csv"),
                           ("extended/read_trade/programs.json","application/programs.json"),
                           ("extended/read_trade/directions.csv","directions.csv")]:
            target = m / name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(DATA/file, target)
        for program in ["fixed","fixed_evidence"]:
            py(program, "analysis/"+program+".py", "--artifact", m)
    py("directed", "analysis/speedup.py", capture=OUT/"directed.json")
    py("primary-table", "analysis/transfer_data.py")
    py("diagnostic-traces", "analysis/extract_slots.py", ROOT/"transfer")
    py("application", "analysis/check_application.py", capture=OUT/"application.json")
    py("e3-output", "nutshellgpu/check_output.py", capture=OUT/"e3-output.json")
    py("bounds", "analysis/check_static.py")
    py("training-and-area", "analysis/check_r11.py", "--json", capture=OUT/"training-and-area.json")
    py("paired-pcg", "solvers/pcg/paired.py", "--out", OUT/"pcg")
    py("simulator-control", "cnn/check_validation.py")
    py("report", "analysis/report.py", OUT)
    print((OUT/"logs/report.log").read_text(encoding="utf-8").strip())
    print("Read", OUT / "REPORT.md", flush=True)


def archived(key):
    study = unpack(key)
    if key == "mnist":
        regenerated = OUT / "mnist-rebuilt"
        py("mnist-raw", "reproduce.py", 10000, "--out", regenerated, cwd=study)
        for f in regenerated.iterdir():
            if f.name.startswith("."):
                continue
            source = DATA / "application" / f.name
            require(source.is_file(), "Unmapped MNIST table: "+f.name)
            if f.name.endswith(".gz"):
                with gzip.open(f,"rb") as one, gzip.open(source,"rb") as two:
                    while True:
                        buf = one.read(1<<20)
                        require(buf == two.read(1<<20), "MNIST site table mismatch")
                        if not buf:
                            break
            elif f.name == "statistics.json":
                # gzip header time and implementation can change the transport digest.
                x,y = (json.loads(q.read_bytes()) for q in (f,source))
                for obj, folder in ((x,regenerated), (y,source.parent)):
                    for fn, digest in obj.pop("derived_files").items():
                        require(sha(folder/fn)==digest,"Mismatch in "+fn)
                require(x==y, "H3 statistics differ")
            else:
                require(sha(f)==sha(source),"H3 table mismatch: "+f.name)
        for ff,nm in (("output.bin","e3-output.bin"),("comparison.json","e3-comparison.json")):
            require(sha(study/"output/e3/10000"/ff)==sha(DATA/"application"/nm),"Full-network cross-check mismatch")
        for f in (ROOT/"rtl").rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts and not f.name.startswith("."):
                other = study / f.relative_to(ROOT/"rtl")
                if f.name in ("t10k-images-idx3-ubyte.gz","t10k-labels-idx1-ubyte.gz"):
                    require(gzip.decompress(f.read_bytes())==gzip.decompress(other.read_bytes()),"MNIST input mismatch")
                else:
                    require(sha(f)==sha(other),"RTL source or smoke record differs: "+f.name)
    elif key == "theory":
        py("supplement-62", "run_checks.py", cwd=study)
        for prog in ("fixed", "fixed_evidence"):
            py("link-"+prog, "analysis/"+prog+".py", "--artifact", study)
        for name in ("mapped.csv","proofs.csv","hardware.sha","manifest.json"):
            require(sha(ROOT/"controller"/name) == sha(study/"extended/branch"/name), "Controller evidence mismatch")
    else:
        transfer = study / "transfer28"
        if SETTINGS.mode == "slots":
            slots(transfer)
            return
        py("tensors", "scripts/check_tensors.py", "cases", "extra/synthetic", "extra/challenge", cwd=transfer)
        py("transfer-release", "scripts/verify_release.py", "--manifest", "..", cwd=transfer)
        py("transfer-link", "analysis/transfer_data.py", "--study", transfer)
        py("slots-link", "analysis/extract_slots.py", transfer)
        generated = json.loads((transfer/"work/design.json").read_bytes())["generated"]
        for name,digest in generated.items():
            require(sha(ROOT/"transfer/generated"/name)==digest, "MnasNet design mismatch: "+name)
        if SETTINGS.mode == "rebuild-transfer":
            py("transfer-regenerated", "scripts/reproduce.py", OUT/"transfer-rebuilt", cwd=transfer)
    print("PASS archived study",key,flush=True)


def plots():
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        scratch = Path(td) / "analysis"
        shutil.copytree(ROOT/"analysis", scratch, ignore=shutil.ignore_patterns("__pycache__",".DS_Store"))
        plots_out = scratch / "figures"
        plots_out.mkdir()
        for cmd in ("wide_figures","make_figures","service_figure","application_figures","placement_figure","plots"):
            py("draw-"+cmd, cmd+".py", cwd=scratch)
        checks = {}
        for line in (scratch/"figures.sha256").read_text().splitlines():
            expected,name = line.split("  ",1)
            measured = sha(plots_out/name)
            checks[name] = dict(r11=expected, generated=measured, identical=measured==expected)
        require(len(checks)==len(list(plots_out.glob("*.pdf")))==10,"Expected ten plots")
        shutil.copytree(plots_out,OUT/"figures")
    (OUT/"figures.json").write_text(json.dumps(checks,indent=2)+"\n")
    n = sum(v["identical"] for v in checks.values())
    print(f"Generated 10 figures. {n}/10 have identical r11 PDF bytes.")
    if n<10:
        print("PDF hashes differ. Check ReportLab and Arial font availability, then compare the files in figures/.")
    if SETTINGS.strict_plots:
        require(n==10,"Strict figure comparison failed")


def verilator():
    exe = shutil.which(SETTINGS.verilator)
    if not exe:
        raise ValueError("Install Verilator 5.054 or set --verilator /path/to/bin/verilator")
    exe = Path(exe).absolute()
    env = {"PATH": str(exe.parent)+os.pathsep+os.environ.get("PATH","")}
    args = ["--verilator", exe]
    if SETTINGS.root:
        folder = SETTINGS.root.resolve()
        require((folder/"include/verilated.h").is_file(),"--root must contain include/verilated.h")
        env["VERILATOR_ROOT"] = str(folder)
        args += ["--root",folder]
    version = subprocess.check_output([str(exe),"--version"],env={**os.environ,**env},text=True).strip()
    require(version.startswith("Verilator 5.054 "), "Expected Verilator 5.054, got "+version)
    print(version,flush=True)
    return env,args


def build_tmp():
    # Avoid spaces in make recipes even if the ZIP was extracted to a Unicode directory.
    parent = SETTINGS.scratch or (Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir()))
    parent = parent.resolve()
    require(re.fullmatch(r"[a-zA-Z0-9_./-]+",str(parent)),"Choose --scratch /path/without/spaces")
    return tempfile.TemporaryDirectory(prefix="scope-build-",dir=parent)


def replay():
    env,flags = verilator()
    with build_tmp() as td:
        obj = Path(td)/"obj"
        py("h3-compile","rerun_rtl.py","build",obj,*flags,"--cxx",SETTINGS.cxx,"-j",SETTINGS.jobs,
           cwd=ROOT/"rtl",env=env)
        for i in (0,9996):
            out = OUT / ("block-%05d"%i)
            py("h3-replay-%05d"%i,"rerun_rtl.py","replay",obj,"--first",i,"--count",4,
               "--out",out,cwd=ROOT/"rtl",env=env)
            meta = json.loads((out/"replayed.json").read_bytes())
            require(meta["images"]==4 and meta["first"]==i and meta["all_outputs_and_events_equal"],
                    "Replay incomplete")
            require(meta["primary"]==meta["reverse"]==288,"Incorrect launch count")
    print("PASS three designs, eight images, 576 primary + 576 reverse launches")


def grid():
    env,_ = verilator()
    with build_tmp() as td:
        copied = Path(td)/"grid"
        shutil.copytree(ROOT/"cnn/grid",copied)
        script = copied/"tb/run_grid_async.sh"
        # Bound make parallelism only. Verilog and the testbench are unchanged.
        script.write_text(script.read_text().replace("--timing -j 0", "--timing -j "+str(SETTINGS.jobs)))
        env.update(BUILD=str(Path(td)/"build"),LOCKSTEP="1")
        execute("grid-lockstep",["sh",script],env=env,cwd=copied)
        report = (Path(td)/"build/run.log").read_text()
        require("ALL TESTS PASSED" in report and "LOCKSTEP:" in report, "Grid tests missing")
        print(next(line for line in report.splitlines() if "LOCKSTEP:" in line))


def slots(study):
    env,flags = verilator()
    with build_tmp() as td:
        base = Path(td)/"original"
        py("slot-smoke","scripts/reproduce.py",base,"--smoke","--workers",SETTINGS.jobs,*flags,
           env=env,cwd=study)
        out = OUT / "aligned"
        py("slot-comparison","scripts/aligned_run.py",base/"build/obj_dir/scopeX28",
           Path(td)/"candidate",out,"--workers",SETTINGS.jobs,*flags,env=env,cwd=study)
        py("slot-certificate","scripts/alignment.py","--folder",out,"--write",cwd=study)
        require(sha(out/"certificate.json")==sha(study/"checks/alignment/certificate.json"),
                "Diagnostic certificate mismatch")
    print("PASS dual-slot directed controls and 12,288 fresh site traces across 128 paired signatures")


def main():
    global SETTINGS,OUT
    if sys.version_info < (3,9) or not __debug__:
        raise ValueError("Python 3.9 or newer with assertions enabled is required. Remove -O and PYTHONOPTIMIZE.")
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join("  %-19s%s"%(k,v) for k,v in MODES.items()))
    p.add_argument("mode",nargs="?",default="quick",choices=MODES,metavar="MODE")
    p.add_argument("--out",type=Path,help="new result directory, default results/<unique name> under the current directory")
    p.add_argument("--data",type=Path,help="path to SCOPE-r11-Data.zip or its extracted folder")
    p.add_argument("--serial",action="store_true",help="run the three full archive audits sequentially")
    p.add_argument("--strict-plots",action="store_true",help="require exact PDF bytes, including font data")
    p.add_argument("--verilator",default="verilator")
    p.add_argument("--root",type=Path,help="VERILATOR_ROOT directory")
    p.add_argument("--cxx",default=os.environ.get("CXX","c++"),help="compiler for CNN, H3 or solver smoke checks")
    p.add_argument("-j","--jobs",type=int,default=3,help="Verilator build jobs")
    p.add_argument("--scratch",type=Path,help="existing ASCII-only temporary build parent")
    SETTINGS = p.parse_args()
    mode = SETTINGS.mode
    require(1<=SETTINGS.jobs<=64,"Use 1 to 64 build jobs")
    integrity()
    if mode in ("cnn","rtl"):
        for idx in ("t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"):
            require((ROOT/"rtl/trial01/setup"/(idx+".gz")).is_file(),
                    "Run python3 -B prepare_mnist.py /path/to/MNIST/raw first. The quick audit does not require this input.")
    if mode=="verify":
        return
    modules = {"openroad":["numpy"],"cnn":["numpy"], "solvers":["numpy"], "rtl":["numpy"], "plots":["reportlab"],
               "slots":["numpy","pandas"], "mnist":["numpy"], "rebuild-transfer":["numpy","pandas"],
               "full":["numpy"],"theory":["numpy"]}
    if mode in FULL_ONLY - {"extract"} or mode == "rtl":
        require(sys.version_info >= (3,10),"Use Python 3.12 for the original archive scripts.")
    for dependency in modules.get(mode,[]):
        require(importlib.util.find_spec(dependency) is not None,
                "Missing "+dependency+". Use Python 3.12 and run python -m pip install -r requirements.txt in a virtual environment.")
    if SETTINGS.out:
        OUT = SETTINGS.out.resolve()
        OUT.mkdir(parents=True,exist_ok=False)
    else:
        parent = Path.cwd() / "results"
        parent.mkdir(exist_ok=True)
        OUT = Path(tempfile.mkdtemp(prefix=mode+"-",dir=parent)).resolve()
    (OUT/"logs").mkdir()
    print("Output:", OUT, flush=True)
    start = time.monotonic()
    if mode in {"quick","full"}:
        quick()
    if mode == "full":
        with concurrent.futures.ThreadPoolExecutor(max_workers=1 if SETTINGS.serial else 3) as pool:
            list(pool.map(archived, NAMES))
    elif mode == "extract":
        for key in NAMES:
            unpack(key)
    elif mode in ("mnist","theory"):
        archived(mode)
    elif mode in ("transfer","rebuild-transfer","slots"):
        archived("mnasnet")
    elif mode=="plots":
        plots()
    elif mode=="cnn":
        py("cnn","cnn/reproduce.py",OUT/"cnn","--cxx",SETTINGS.cxx)
        print((OUT/"cnn/summary.json").read_text())
    elif mode=="rtl":
        replay()
    elif mode=="grid":
        grid()
    elif mode=="openroad":
        py("openroad-flow","solvers/flow_smoke.py",OUT/"openroad","--cxx",SETTINGS.cxx)
        print("Mock database only. This verifies Tcl export, import and checking, without OpenROAD or CUDA timings.")
    elif mode=="solvers":
        py("solvers","solvers/smoke.py",OUT/"solvers","--cxx",SETTINGS.cxx)
        print("Host correctness only. This mode does not time a GPU.")
    finish = dict(mode=mode,passed=True,manifest=sha(ROOT/"SHA256SUMS"),
                  finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  seconds=round(time.monotonic()-start,3),python=sys.version.split()[0])
    (OUT/"PASS.json").write_text(json.dumps(finish,indent=2)+"\n")
    print("PASS",mode,"in",finish["seconds"],"s.",OUT,flush=True)


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as exc:
        sys.exit("ERROR: " + str(exc))
