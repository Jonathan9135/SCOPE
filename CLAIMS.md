# Reproduction index for r11

The reference PDF is `SCOPE-GAPS26F-EN-r11.pdf`, SHA-256 `adc006c6fdba0bdaf4f2abca95a43798f9bfdf224ac2c5ccb2895f8f91c72ede`. This release contains experiments and figure generators. The manuscript and LaTeX submission archive remain separate.

## From each claim to a check

| Reference in r11 | Data and implementation | Verification and scope |
|---|---|---|
| §2, Fig. 2, Table 1 | `cnn/kernels/{serial,overlap}.py`, `cnn/competition/course_c3/`, `cnn/grid/`, `analysis/data/application/{simulator.csv,history.json,rtl.txt}` | `quick` recomputes the historical ratios. `cnn` runs all simulator cases. `grid` checks async memory and lockstep on a core. The four 16-NSM timings are archived. [NutShellGPU](nutshellgpu/README.md) maps them to the paired driver and the output checks. |
| §§3–5, Figs. 1, 3, 4 | `analysis/fixed.py`, `analysis/fixed_evidence.py`, `analysis/timing.tex`, `analysis/data/{directions.csv,fixed.csv}`, `rtl/trial01/setup/programs.json` | `quick` enumerates 32,768 occupancy patterns, 128 signatures, 37 supports, 70 fixed-weight minima, both eight-row orientations and five service witnesses. The theorem assumes one outstanding slot, the stated window geometry and service constraints. |
| §6, Figs. 5–7 | `analysis/check_application.py`, `check_static.py`, `h3_images.py`, `analysis/data/application/`, `rtl/` | `quick` audits 240,000 paired sites, image budgets and bounds. `mnist` rebuilds the tables from raw logs and conv bytes. `rtl` runs a fresh eight-image regression. |
| §6, four datasets | `analysis/data/records.csv`, `analysis/data/receivers.csv`, `analysis/speedup.py` | `quick` checks 3,068 matched triples. `theory` includes the population and transfer checks. The targeted 1,120 sites and their 426 muted misses are a selected panel, separate from the H3 population. |
| §7, Fig. 8 | `analysis/transfer_data.py`, `analysis/extract_slots.py`, `transfer/generated/`, `transfer/checks/alignment/` | `transfer` checks the archived primary and diagnostic data. `rebuild-transfer` reconstructs records from stored runs. `slots` performs fresh RTL simulation at the diagnostic coordinate. |
| §8, controller cost | `controller/mapped.csv`, `controller/proofs.csv`, `controller/m*.sv`, `controller/codes_sta.tcl` | `quick` compares the archived direct, static and one-location rows at 20 ns. `theory` checks the supporting study. No fresh synthesis or STA is part of these two commands. |
| §9, Fig. 9, solver and summary tables | `solvers/pcg/`, `solvers/e8/`, `analysis/data/application/{offline,placement}.csv` | `quick` recalculates all ten paired ratios and reads the separate integrated comparison. `solvers` checks implementation logic on CPU. See GPU requirements below. |
| Appendix, Fig. 10 | `analysis/data/{shift.json,figures.json}`, original `artifact/` in the optional Data archive | `theory` covers additional geometry, placement of tests, orders, stored timing controls and related proof checks. |

### Training-only control and physical cost

`python3 -B analysis/check_r11.py` enumerates 125,970 eight-entry tables using the training histogram. The unique optimum leaves 64 late training sites. Holding it fixed gives ten late test sites across nine images and 10,000 timely image bounds. These results are bounds. Append the raw or gzip-compressed MNIST training image IDX filename to independently regenerate the histogram. The script also checks Table 8 and five area differences against `analysis/data/bank.csv`.

### Computing the H3 speedup


In the source, **fixed** denotes the three-bit SCOPE policy with its chosen overlap detector. **muted** uses the corresponding receiver with the reply suppressed. **static** is the four-bit static baseline. These identifiers apply to the MNIST study. The transfer study calls its feedback arm **reply**.

1. Match each image and site across the three arms. Count primary grid ticks once. Reverse passes check determinism and do not contribute to the numerator or denominator.
2. Sum muted ticks and divide by summed fixed ticks. Filtering to sites with a positive difference yields 273,175,065 / 239,440,639 = 1.1409×. Over the full set, 3,547,310,908 / 3,513,576,482 = 1.0096×. The positive subset is identified after measurement.
3. The possible reordering saving is bounded above by 34,918,300 ticks. The observed saving is 33,734,426 ticks. The ratio certifies at least 96.60% of that potential. It is not the fraction of total latency removed.
4. H3 measures independent single-core convolution launches. A host reference finishes the classification path. The comparison distinguishes 1,626 confirmed image misses from the 52 unresolved images under muted feedback. The separately fitted eight-order bound in `check_static.py` is analytical.

### Simulator control added on 30 December

`cnn/validation/` contains per-layer or per-launch cycle logs and result metadata for five executions using one rebuilt simulator binary. `cnn/check_validation.py` sums those logs, compares input and source identities, and checks predictions against the reference. `cnn/reproduce.py` regenerates the logits from independent C++ math and compares the full binary outputs from all three score-producing runs. The simulator build uses C++17 with FP contraction off.

| Kernel | Writes logits | Simulated cycles |
|---|---|---:|
| Earlier tiled kernel | Yes | 251,430,001 |
| B16 serial | No | 15,164,738 |
| B16 overlap | No | 10,552,120 |
| B16 serial | Yes | 18,139,812 |
| B16 overlap | Yes | 13,527,882 |

The r11 historical comparison uses tiled / prediction-only overlap (23.83×). The original two archives had different simulator digests. The new same-binary run reproduces their totals. Comparing tiled with B16 overlap **when both write logits** yields 18.59×. This control was added after the manuscript. The matched serial / overlap comparison with prediction-only writes is 1.437×. All are simulated cycles.

The separate **16-NSM full-network RTL** result uses 24,888,336 / 21,949,233 = 1.134×. Its saved prediction and logit stream is 410,000 bytes. The H3 postprocessor is checked against that stream. The original multi-NSM harness, external memory subsystem and build environment are outside this release. A rerun of the small grid test does not recreate that four-arm timing.

### Two-slot counterexample and repair

The primary MnasNet study includes 10 Imagenette examples × 240 channels × 24 positions = 57,600 sites per configuration. With two uncached slots the original reply policy misses 52,868 site deadlines. The static comparator misses none. The post hoc comparison holds one coordinate fixed at channel 10, site 21 (position 261). Across 128 signatures, realigning three entries of the dispatch bank reduces the count from 76 to zero. There are 76 improvements and 52 ties. The measured reply leads the third grant by 396 ticks in the changed rows. This experiment does not establish zero misses throughout the primary study.

### Ten plot sources

`python3 -B run.py plots` writes only to a new destination. It reports per-file SHA-256 agreement in `figures.json`. The reference digests are those of the separate r11 LaTeX source package.

| Figures | Generator in `analysis/` | Output files |
|---|---|---|
| 1, 4 | `wide_figures.py` | `SCOPE-7.pdf`, `MNIST.pdf` |
| 2, 7 | `application_figures.py` | `schedule.pdf`, `slack.pdf` |
| 3, 10 | `make_figures.py` | `geometry.pdf`, `shift.pdf` |
| 5, 8 | `plots.py` | `application.pdf`, `slots.pdf` |
| 6 | `service_figure.py` | `service.pdf` |
| 9 | `placement_figure.py` | `placement.pdf` |

## Advanced reruns

**Stored evidence.** With the optional Data archive alongside the code, run `python -B run.py extract --out studies-copy`. Each of `studies-copy/studies/scope-h3/`, `studies-copy/studies/scopeX28/transfer28/` and `studies-copy/studies/artifact/` has its own protocol and README. The two distinct artifact trees must remain separate.

**All-image fresh H3 RTL.** This is an expensive optional run. From the package root after extraction, using Python 3.12 with NumPy, Verilator 5.054 and clang++

```sh
cd studies-copy/studies/scope-h3
python -B rerun_rtl.py build /tmp/scope-h3-build --cxx clang++ -j 3
python -B rerun_rtl.py replay /tmp/scope-h3-build --first 0 --count 10000 --out fresh-all -j 3
```

Use a new build and output path. `--first` and `--count` are multiples of four. The compact copy contains two reference blocks. Fresh simulation requires the MNIST test inputs described in the README. The complete reference block set is in the optional Data archive. The fresh full rerun is not required to check all archived events.

**Controller synthesis.** Work in a disposable copy of `controller/` on Linux. The original `bash run.sh /absolute/path/to/sky130.lib` expects GNU coreutils, Yosys 0.38, ABC, OpenSTA 2.5.0 and the matching SKY130 HD TT 1.80 V, 25 °C Liberty file. The script checks the Liberty SHA-256 before synthesis. The library is not redistributed. Reported slacks apply only to the reservation and grant slice with ideal clocks and no route parasitics. The full evidence tree in `artifact/extended/branch/` includes the original proof inputs and logs.

**CUDA PCG.** For a stand-alone calculation from the ten system rows, run `python3 -B solvers/pcg/paired.py --out paired`. With a trusted external CSR1 directory containing `k01_x.csr` through `k05_y.csr` and a CUDA toolkit, `python3 -B solvers/pcg/paired.py --systems /path/to/systems --out new-pcg --arch 90` compiles and times the three implementations. It stores input digests, GPU identity, the chosen rotation, all nine JSONL streams, residual checks and the ten paired ratios. The new rotation is documented in the output and can differ from the historical order. `b2b_build.py` can reconstruct similarly structured systems from a compatible placement dump. The original system dumps and historical per-run residual logs are not in this distribution. The stored table supports recomputation of reported timing ratios only.

**Placement.** The E8 driver and standalone CPU, CUDA and host-emulated sources are in `solvers/e8/`. On Linux, use `bash solvers/e8/build.sh cpu /tmp/e8-cpu` with an OpenMP toolchain or `bash solvers/e8/build.sh cuda /tmp/e8-gpu` with nvcc and a supported host compiler. A fresh driver accepts a trusted exported E8 netlist via `--in`. The portable [OpenROAD adapter](openroad/README.md) is included. The exact host wrapper, tool installation and design database remain external. The published integrated timing covers a different solver (BiCGSTAB) and one seed. The external CPU took 9.97 s, CUDA without graph replay 12.49 s, and CUDA with graph replay 12.90 s. All three legal placements have HPWL 618,480,104 DBU. No GPU speedup is claimed for this full placement.
