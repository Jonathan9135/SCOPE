# OpenROAD placement and solver experiments

The two solver studies answer different questions. To recompute the recorded ratios, run `python3 -B run.py quick` from the repository root. `python3 -B run.py solvers` compiles a CPU test for the PCG variants and a host emulation of the placement solver. `python3 -B run.py openroad` checks the Tcl scripts with synthetic objects, two seeds and a single-worker CPU test double. These tests never produce GPU timings.

## Offline PCG

`solvers/pcg/` contains the original CUDA source, CUDA Graph replay, kernel fusion, source generator, CSR builder and paired analysis. `analysis/data/application/offline.csv` has ten systems and three rotations. The median paired speedup of graph replay with fusion over the original CUDA code is 1.959×. Retime with a CUDA device, nvcc and the ten external CSR1 files as documented in [CLAIMS.md](../CLAIMS.md).

## Integrated placement

`solvers/e8/src/` contains the external placer and its BiCGSTAB backends. The Python driver and Tcl adapter in `solvers/e8/integrated/` export the shared placement problem, import cell positions, run detailed placement and check legality. The adapter is the recovered development version paired with the graph-capable solver. It is intended for rerunning this protocol. The exact wrapper used on the measurement host is unavailable.

For a new Linux experiment supply OpenROAD, GCC with OpenMP, CUDA and a floorplanned design after PDN construction. From the repository root, with a fresh output path, use

    export OPENROAD=/path/to/openroad
    export DESIGN=/path/to/floorplan-pdn.odb
    export DENSITY=0.55 OVERFLOW=0.1 SEEDS=1 REPEATS=1 THREADS=1
    export ARMS='native,ext-cpu,ext-cuda@all+long+fold,ext-cuda@all+long+fold+graph'
    bash solvers/e8/run_integrated.sh new-placement

The historical run used one pinned CPU. Check the CUDA arm's `result.json` for actual graph replay and absence of fallback. Compare `ip.csv`, `traj.csv` and `global.e8pl` byte for byte. In the archived single-seed run the external CPU, CUDA without graph replay and CUDA with replay took 9.97, 12.49 and 12.90 seconds. Each legal placement had HPWL 618,480,104 DBU. See `analysis/data/application/placement.csv`.

## Design sources

`course/` preserves the licensed NutShellGPUbackend RTL and front-end scripts for synthesis, floorplanning and placement. The baseline scripts use container paths and a different default placement density. They are provided for design context. Neither the original `floorplan-pdn.odb` nor a complete EDA installation, PDK, technology library or Docker image is included. Supply a compatible design to the driver above. The unmodified upstream notices and licenses apply to the included course files.
