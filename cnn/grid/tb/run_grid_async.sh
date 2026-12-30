#!/bin/sh
# run_grid_async.sh -- build and run tb_grid_async with Verilator (>= 5, --timing).
#   BUILD=<dir> (default: a fresh temp dir)   LOCKSTEP=0 to skip the pristine-core lockstep
# Lockstep: core_grid.sv is copied (module renamed nsm_full_ref) into $BUILD and
# compared cycle by cycle with the ASYNC_GLD=0 instance. Sources are never modified.
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
BUILD=${BUILD:-$(mktemp -d)}
LOCKSTEP=${LOCKSTEP:-1}
mkdir -p "$BUILD"
SRC="$HERE/mem_pkg.sv $HERE/core_grid_async.sv $HERE/lane_exec.sv $HERE/fp32_fma.sv $HERE/fp32_minmax.sv $HERE/sram_1rw.sv"
DEF=""
if [ "$LOCKSTEP" = 1 ]; then
    sed 's/^module nsm_full #(/module nsm_full_ref #(/' "$HERE/core_grid.sv" > "$BUILD/core_grid_ref.sv"
    grep -q '^module nsm_full_ref' "$BUILD/core_grid_ref.sv"
    SRC="$SRC $BUILD/core_grid_ref.sv"
    DEF="+define+LOCKSTEP_REF"
fi
verilator --binary --timing -j 0 -Wno-fatal -Wno-lint -Wno-style -Wno-MULTIDRIVEN $DEF \
    --top-module tb_grid_async -Mdir "$BUILD/obj" $SRC "$HERE/tb/tb_grid_async.sv" > "$BUILD/build.log" 2>&1 \
    || { tail -40 "$BUILD/build.log"; exit 1; }
"$BUILD/obj/Vtb_grid_async" | tee "$BUILD/run.log"
grep -q "ALL TESTS PASSED" "$BUILD/run.log"
