# NutShellGPU implementation map

| Component | Location from repository root | Check |
|---|---|---|
| Simulator and toolchain | `cnn/third_party/nutshellgpu/` | `python3 -B run.py cnn`, five configurations on 10,000 images |
| Async-load core | `cnn/grid/` | `python3 -B run.py grid`, Verilator unit tests and blocking-core lockstep |
| Single-core SCOPE | `rtl/reproduction/rtl/` and `rtl/trial01/setup/` | `python3 -B run.py rtl`, three designs on two four-image blocks |
| Full-network stream | `analysis/data/application/e3-output.bin` and `rtl.txt` | `python3 -B nutshellgpu/check_output.py` checks 625 records, class decisions, scores, labels and the timing breakdown |
| Isolated controller | `controller/` | `python3 -B run.py quick` checks the archived area and timing rows |
| Physical-design baseline | `openroad/course/` | NutShellGPUbackend front end and Tcl through placement |

## Full-network comparison

The rows A to D in `rtl.txt` are serial/blocking, overlapped/blocking, serial/asynchronous and overlapped/asynchronous. Compare A with C, C with D and A with D for the two steps and their combined effect. The full-network output is a distinct measurement from the H3 convolution grid.

The original E3 launch and verification scripts are in `pace/e3/` and `pace/common/`. `pair4.sh` requires Linux, Bash 4+, flock, sha256sum, a full 16-NSM grid harness, the atom13 build environment, memory model, cases, reference binaries, logs and input digests. Its header lists every argument. Those external inputs are required to retime the complete grid. `test_pair4.sh` uses synthetic fixtures only. Running `grid` or `rtl` does not reproduce the 16-NSM timing run.
