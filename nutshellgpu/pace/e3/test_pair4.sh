#!/bin/bash
# test_pair4.sh -- self-checking test of pair4.sh against a MOCK atom13 tree (fake build script,
# fake Vgpu_grid, fake check.py, synthetic reference bytes). Exercises argument checking, the
# build/run/verify flow on the real 625-batch / 40-grid log structure, fault detection
# (corrupted logit byte, nonzero simulator exit, timing mismatch vs reference log, changed inputs)
# and safe resume. The numbers are synthetic; nothing here is a result. ~20 s.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
P4=$HERE/pace/e3/pair4.sh
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cd "$T"
fails=0
ok(){ echo "ok   $*"; }
bad(){ echo "FAIL $*"; fails=$((fails+1)); }

mkdir -p par16 cases/batched_logits_0_625 rtl
python3 -c "import os,sys; sys.stdout.buffer.write(os.urandom(656*625))" > par16/625.bin   # synthetic reference
echo "SERIAL kernel case (mock)" > par16/case_serial.txt
echo "OVERLAP kernel case (mock)" > par16/case_overlap.txt
echo "labels (mock)" > cases/batched_logits_0_625/expected.txt
echo "// mock grid.cpp" > par16/grid.cpp
echo "module mock_mem; endmodule" > rtl/mem_grid.sv
printf 'module gpu_grid;\n  nsm_full core(.clk(clk));\nendmodule\n' > gpu_grid.sv
cp "$HERE/core_grid_async.sv" core_grid_async.sv
cat > env.sh <<EOF
export MOCK_REF=$T/par16/625.bin
EOF
cat > mock_sim_gen.py <<'EOF'
# writes a MOCK Vgpu_grid (python) for ASYNC_GLD = argv[2]
import sys, os, stat
sim, asy = sys.argv[1], int(sys.argv[2])
open(sim, 'w').write('''#!/usr/bin/env python3
# MOCK Vgpu_grid: synthetic timing, copies the reference bytes
import sys, os
case, out, n, exp = sys.argv[1:5]; n = int(n); asy = %d
kern = 'serial' if 'SERIAL' in open(case).read() else 'overlap'
f = os.environ.get('MOCK_FAULT', '')
if f == 'exit:%%s:%%d' %% (kern, asy): sys.exit(5)
d = open(os.environ['MOCK_REF'], 'rb').read()[:656 * n]
if f == 'flip:%%s:%%d' %% (kern, asy) and n > 300:
    d = d[:656 * 300 + 17] + bytes([d[656 * 300 + 17] ^ 0x80]) + d[656 * 300 + 18:]
open(out, 'wb').write(d)
ins = 50000 if kern == 'serial' else 49000
for g in range(-(-n // 16)):
    w = min(16, n - 16 * g); m = '%%04x' %% ((1 << w) - 1)
    cy = 900000 + 37 * g + (60000 if kern == 'serial' else 0) - (80000 if asy else 0)
    if f == 'timing:%%s:%%d' %% (kern, asy) and g == 7: cy += 1
    print('grid issued %%d peak %%d used %%s retired %%s cycles %%d instructions %%d' %% (w, w, m, m, cy, ins * w))
    for i in range(w):
        print('batch %%d cycles %%d inst %%d masks %%s' %% (16 * g + i + 1, cy, ins * w, 'ffff' if w == 16 else '%%x' %% ((1 << w) - 1)))
''' % asy)
os.chmod(sim, os.stat(sim).st_mode | stat.S_IEXEC)
EOF
cat > build_clean.sh <<EOF
#!/bin/bash
# MOCK atom13 build_clean.sh
set -e
FLAGS="--hierarchical"
mkdir -p cleanobj
test -f core_grid.sv && test -f gpu_grid.sv && test -f \$PWD/grid.cpp
A=\$(grep -o "ASYNC_GLD(32'd[01])" gpu_grid.sv | tr -dc '01' | tail -c 1)
python3 $T/mock_sim_gen.py cleanobj/Vgpu_grid "\$A"
EOF
cat > par16/check.py <<'EOF'
# MOCK check.py: reads par16/625.bin, checks its size
import sys, os
p = 'par16/625.bin'
n = int(sys.argv[2])
assert os.path.getsize(p) == 656 * n, p
print('mock check PASS', p)
EOF
sha256sum par16/case_serial.txt par16/case_overlap.txt par16/grid.cpp > par16/inputs.sha256
MOCK_REF=$T/par16/625.bin python3 mock_sim_gen.py ref_sim 0
MOCK_REF=$T/par16/625.bin ./ref_sim par16/case_serial.txt /dev/null 625 x > par16/625.log

ARGS=(--core core_grid_async.sv --env env.sh --build-script build_clean.sh --gpu-grid gpu_grid.sv
      --grid-cpp par16/grid.cpp --case-serial par16/case_serial.txt --case-overlap par16/case_overlap.txt
      --cases-dir cases/batched_logits_0_625 --ref-bin par16/625.bin --ref-log par16/625.log --ref-kernel serial
      --check-py par16/check.py --inputs-sha par16/inputs.sha256 --inputs-sha-root . --manifest-extra rtl/mem_grid.sv)

# 1 missing options
out=$(bash "$P4" --exp e1 --core core_grid_async.sv 2>&1); rc=$?
[[ $rc == 2 && "$out" == *"--case-serial"* && "$out" == *"--ref-log"* ]] && ok "missing options listed (exit 2)" || bad "missing options: rc=$rc $out"
# 2 missing file
out=$(bash "$P4" --exp e1 "${ARGS[@]/par16\/625.log/par16/nope.log}" 2>&1); rc=$?
[[ $rc == 2 && "$out" == *"missing input"*"nope.log"* ]] && ok "missing input file reported" || bad "missing file: rc=$rc $out"
# 3 full pass
out=$(bash "$P4" --exp e1 "${ARGS[@]}" 2>&1); rc=$?
if [[ $rc == 0 && -f e1/job/summary.json && "$(cat e1/job/exit)" == 0 ]]; then ok "full 4-way run passes"; else bad "full run rc=$rc"; echo "$out" | tail -20; fi
echo "$out" | grep -E "speedup|overlap vs" | sed 's/^/     /'
# 4 resume: nothing rebuilt or rerun
out=$(bash "$P4" --exp e1 "${ARGS[@]}" 2>&1); rc=$?
nskip=$(grep -c "skip " <<<"$out")
[[ $rc == 0 && $nskip == 6 && "$out" != *"] build m"* ]] && ok "resume skips 2 builds + 4 smoke runs, full runs stamped" || bad "resume rc=$rc skips=$nskip"
grep -q "skip serial m0 full" e1/job/serial_m0.full.out && ok "resume skips full runs" || bad "full run not skipped on resume"
# 5 changed input refuses resume
echo "// changed" >> rtl/mem_grid.sv
out=$(bash "$P4" --exp e1 "${ARGS[@]}" 2>&1); rc=$?
[[ $rc == 2 && "$out" == *"refusing to resume"* ]] && ok "changed input refuses resume" || bad "changed input rc=$rc"
sed -i '$d' rtl/mem_grid.sv
# 6 corrupted logit byte in one config, then resume after the fix redoes only that run
out=$(MOCK_FAULT=flip:overlap:1 bash "$P4" --exp e2 "${ARGS[@]}" 2>&1); rc=$?
[[ $rc != 0 && "$out" == *"overlap m1 failed"* && "$(cat e2/job/exit)" != 0 ]] && ok "corrupted output byte detected (record 300)" || bad "flip rc=$rc: $(echo "$out" | tail -3)"
grep -q "record 300" e2/job/overlap_m1.full.out && ok "mismatch located by record" || bad "no record location"
out=$(bash "$P4" --exp e2 "${ARGS[@]}" 2>&1); rc=$?
[[ $rc == 0 ]] && grep -q "run overlap m1 full" e2/job/overlap_m1.full.out && grep -q "skip serial m1 full" e2/job/serial_m1.full.out \
    && ok "resume reruns only the failed config" || bad "resume after flip rc=$rc"
# 7 nonzero simulator exit status
out=$(MOCK_FAULT=exit:serial:0 bash "$P4" --exp e3 "${ARGS[@]}" 2>&1); rc=$?
[[ $rc != 0 && "$out" == *"exited with 5"* && "$(cat e3/job/serial_m0/smoke.exit)" == 5 ]] && ok "simulator exit status recorded and fatal" || bad "exit rc=$rc"
# 8 timing differs from the reference log for the reference kernel at ASYNC_GLD=0
out=$(MOCK_FAULT=timing:serial:0 bash "$P4" --exp e4 "${ARGS[@]}" 2>&1); rc=$?
[[ $rc != 0 && "$out" == *"differs from the reference log in grids [7]"* ]] && ok "timing mismatch vs reference log detected" || bad "timing rc=$rc: $(echo "$out" | tail -2)"
# 9 tampered input caught by inputs.sha256
cp -r par16 par16.bak; echo x >> par16/case_overlap.txt
out=$(bash "$P4" --exp e5 "${ARGS[@]}" 2>&1); rc=$?
[[ $rc == 2 && "$out" == *"inputs.sha256 check failed"* ]] && ok "inputs.sha256 mismatch stops the run" || bad "sha check rc=$rc"
rm -rf par16; mv par16.bak par16
# 10 originals untouched
cmp -s core_grid_async.sv "$HERE/core_grid_async.sv" && ok "input core unchanged" || bad "input core modified"

[[ $fails == 0 ]] && echo "E3 TESTS PASSED" || { echo "E3 TESTS FAILED: $fails"; exit 1; }
