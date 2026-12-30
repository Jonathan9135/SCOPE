# SCOPE

**English** · [简体中文](README.zh-CN.md)

**SCOPE: Identifying and Resolving GPU Warp Scheduling Conflicts through Minimal Hardware Observations**  
Release of 30 December 2026 · [Claim-to-code index](CLAIMS.md) · [Inputs and attribution](NOTICE.md)

## Start here

From the folder containing `run.py`, run

```sh
python3 -B run.py
```

On Windows use `py -3 -B run.py` in the extracted folder. The default check needs Python 3.9 or newer and the standard library only. It works offline and does not build a simulator. Leave assertions enabled. The command prints the output path and creates **REPORT.md**, **results.json**, **pcg/paired.csv**, **logs/** and, after all selected checks pass, **PASS.json**. The report contains both favorable results and controls. For a predictable output path, add `--out review` once. Choose a new path for each run.

**Quick reading.** Of 240,000 H3 convolution sites, 20,106 ran faster with the three-bit policy than with its feedback muted. Their pooled speedup was **1.1409×**. The remaining sites tied, bringing the all-site speedup to **1.0096×**. All 240,000 sites tied the four-bit static comparator. The 16-NSM full-network speedup and the offline CUDA solver timings are separate comparisons.

| Use case | Distribution | What runs |
|---|---|---|
| Check the paper figures and numerical claims | Code | Compact measurements, executable checks, simulator and RTL sources |
| Verify all recorded H3 events, the learned-layer data, proofs and controls | Code + Data | The code plus three unchanged evidence archives |
| Run a new hardware measurement | See [CLAIMS.md](CLAIMS.md) | Availability depends on the exact experiment and external tools |

The default check uses only the code package. Keep the optional SCOPE-r11-Data.zip beside the extracted code folder or supply its path using --data. No command downloads software, contacts a server or overwrites a previous result. The manifest detects accidental changes. Use a fixed Git commit to identify an exact revision.

## Find the implementation

- [CNN training and inference](cnn/cuda/README.md) and [NutShellGPU kernels](cnn/kernels/) implement the classifier and the serial and overlapped paths.
- [NutShellGPU](nutshellgpu/README.md) maps the simulator, grid core, controller and H3 replay. [OpenROAD](openroad/README.md) separates offline PCG from integrated placement.
- `python3 -B analysis/fixed.py` checks the finite theorem. `python3 -B analysis/check_r11.py` checks the training-only static control and queue-area comparisons.
- `python3 -B run.py openroad` uses a mock database with Tcl 8.5 or 8.6, a POSIX shell, C++17 and NumPy. The Tcl transfer protocol runs with synthetic cells. No CUDA device or real placement database is used.

## Public inputs and fresh simulations

The default check works from a fresh clone with no data download. It reads the archived timing tables, checks the 410,000-byte classifier stream and reconstructs the label digest from the per-image records. It cross-checks the recorded image digest. To verify the raw images or run `cnn` and `rtl`, supply the two original MNIST test files, `t10k-images-idx3-ubyte` and `t10k-labels-idx1-ubyte`, either raw or gzipped. A standard `torchvision.datasets.MNIST` installation stores them under `MNIST/raw/`.

    python3 -B prepare_mnist.py /path/to/MNIST/raw
    python3 -B run.py cnn
    python3 -B run.py rtl

The helper checks both uncompressed digests before staging them. The raw IDX files, full research archives, original CAD databases, course reports and manuscript are excluded from Git. Modes marked **Code + Data** require the separate original research archives. All remaining modes run with the dependencies indicated below. Full-chip retiming and real-GPU measurements have additional external requirements listed in [CLAIMS.md](CLAIMS.md).

## Commands


Run `python3 -B run.py --help` for options. Commands below start in the package root. The extra software is needed only for the rows that mention it.

| Command after `python3 -B run.py` | What it verifies | Additional requirements |
|---|---|---|
| `verify` | SHA-256 for the distribution | None |
| `quick` | Finite enumeration, timing inequalities, diagnostic triples, H3, transfer tables, controller records, PCG ratios and placement | None |
| `plots` | Generate the ten English vector figures and compare PDF hashes | ReportLab |
| `cnn` | Compile the C++ reference and simulator. Run three implementations and two extra logit-output configurations on 10,000 images | NumPy, C++17 |
| `rtl` | Rebuild three single-core H3 designs, run both orders on images 0–3 and 9996–9999, check logs and output bytes | NumPy, Verilator toolchain |
| `grid` | Exercise asynchronous memory operations and the original blocking core in lockstep | Verilator toolchain, POSIX shell |
| `solvers` | Regenerate graph and fusion sources, test PCG on a 3×3 system and test two placement modes on a synthetic 128-cell netlist | NumPy, C++17. CPU only |
| `full` | Run quick, mnist, transfer and theory together. Use `--serial` on a memory-constrained host | Code + Data, NumPy |
| `mnist` | Reconstruct all H3 tables from 2,500 blocks, including reverse order, independent CNN scores and E3 byte comparison | Code + Data, NumPy |
| `transfer` | Audit MnasNet input tensors, original reports, primary table and two-slot witnesses | Code + Data |
| `rebuild-transfer` | Run transfer, then regenerate all 30 record files and 45 analysis files | Code + Data, NumPy and pandas |
| `slots` | Rebuild both designs and execute fresh directed and negative checks plus 12,288 site traces | Code + Data, NumPy, pandas, Verilator toolchain |
| `theory` | Run all 62 supplementary checks and link back to the r11 codebook and cost tables | Code + Data, NumPy |
| `extract` | Expand the three original standalone studies with their own READMEs | Code + Data |

`full` is an audit of stored evidence. Fresh simulation is opt-in through `cnn`, `rtl`, `grid` and `slots`. Extra controller synthesis, full-RTL reruns, new GPU timing and their requirements are in [CLAIMS.md](CLAIMS.md). The full archive needs roughly 2 GB of free space for one extracted distribution and an audit. Set aside extra space for native builds or multiple runs.

## Optional environment

The reference environment used Python 3.12.14 on macOS arm64. The standard-library quick check was also tested with Python 3.9.6. For non-default modes, Python 3.12 in a separate environment is recommended.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B run.py plots
python -B run.py cnn --cxx clang++
```

The optional installation step uses a package index unless wheels are supplied locally. It is never invoked by the launcher. PDF byte equality depends on the font files as well as ReportLab. Figures 1 and 4 use Arial where available and Bitstream Vera otherwise. The other plots use ReportLab's Vera fonts. See `figures.json` in the output. Add `--strict-plots` to fail on any PDF hash difference.

For RTL use a POSIX environment with **Verilator 5.054**, make and a C++20 compiler. On Windows use a Linux environment such as WSL for native builds. The launcher creates a fresh ASCII build directory under `/tmp` by default. Use `--scratch` for a different existing path without spaces. Keep the Verilator installation path simple too. With a standard installation this is enough

```sh
python -B run.py rtl -j 3
python -B run.py grid -j 3
```

For a nonstandard installation, add `--verilator /opt/verilator/bin/verilator --root /opt/verilator/share/verilator`. The directory passed as `--root` must contain `include/verilated.h`. For `grid` the selected tool directory must contain the executable named `verilator`. A C++20 compiler must also be available to Verilator's makefiles.

## Reading the output

- Each requested mode ends with a **PASS** line and a `PASS.json` file, except the read-only `verify` command which only prints its result. An incomplete directory without the success file does not count as a passing run. The quick report may already exist while larger audits run.
- Negative controls intentionally cause a malformed input to fail. The enclosing check verifies the failure. Check the final status and named logs under `logs/`.
- Human-readable results use rounded ratios. The JSON and CSV files retain the original units and precision. Never add a speedup across the stress trace, full CNN, simulator and placement studies.
- The optional archives are identified by SHA-256 in `studies.json`. The archived studies retain their own historical file names.
