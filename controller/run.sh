#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
lib=$(realpath "$1")
export lib
echo "e66aab4e0a3eef8d0b13eb5b75aaadb725ba78b032203342eb1e419a2c111baf  $lib" | sha256sum -c -
sha256sum --quiet -c hardware.sha
yosys -V
for m in 6;do
 for k in 0 1 2 3 4 5 6 7 8 9;do
  d="c${m}_$k"
  mkdir "$d"
  (
   cd "$d"
   cat >run.ys <<EOF
read_verilog -sv ../m$k.sv
hierarchy -check -top slice
synth -top slice -flatten -noabc
dfflibmap -liberty $lib
abc -liberty $lib -constr ../abc.constraints -D 20000
clean
read_liberty -lib -ignore_miss_func $lib
check -assert
stat -liberty $lib
write_verilog -noattr -noexpr -nodec net.v
EOF
   yosys -l map.log run.ys >map.out 2>&1
   test -s net.v
   echo "$d"
   grep 'Chip area' map.log
   for period in 20 25;do
    export period
    sta -no_init -exit ../codes_sta.tcl >"$period.log" 2>&1
    grep -E 'worst slack|tns |COMPLETE' "$period.log"
   done
   sha256sum net.v map.log 20.log 25.log >sha
  )
 done
done
echo COST_PASS
