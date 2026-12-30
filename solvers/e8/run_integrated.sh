#!/bin/bash
# run_integrated.sh NEW_OUTDIR -- the INTEGRATED tier: one OpenROAD binary, one design, every arm through the same flow.
# env (required): OPENROAD=binary  DESIGN=floorplanned.odb (pins placed, tap/PDN done, cells unplaced)  DENSITY=0.xx
# env: ARMS (default native,ext-cpu,ext-cuda; ext-cuda@all = with the GPU switches, see README; add ip-cpu,ip-cuda for an OpenROAD built with inproc_ip),
#      OVERFLOW (0.1), SEEDS (1,2,3), REPEATS (2), THREADS (1), plus those of build.sh
# Exit: 0 passed, 1 failed, 2 usage, 3 CUDA unavailable, 4 OpenROAD unavailable. No arm is replaced by another one.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
[[ $# == 1 && -n "${DESIGN:-}" && -n "${DENSITY:-}" ]] || { sed -n 2,6p "$0" >&2; exit 2; }
[[ -n "${OPENROAD:-}" ]] && command -v "$OPENROAD" >/dev/null || { echo "OPENROAD UNAVAILABLE: set OPENROAD to the binary. Nothing was run." >&2; exit 4; }
[[ ! -e "$1" ]] || { echo "$1 exists: refusing to overwrite" >&2; exit 2; }
ARMS=${ARMS:-native,ext-cpu,ext-cuda}; mkdir -p "$1" || exit 2; O=$(cd "$1" && pwd)
exec > >(tee "$O/log") 2>&1
for b in cpu cuda; do [[ ",$ARMS," == *",ext-$b"[,@]* ]] || continue; bash "$HERE/build.sh" $b "$O/bin" || exit $?; done
python3 "$HERE/integrated/e8_integrated.py" run --openroad "$OPENROAD" --design "$DESIGN" --density "$DENSITY" --overflow "${OVERFLOW:-0.1}" \
  --seeds "${SEEDS:-1,2,3}" --repeats "${REPEATS:-2}" --threads "${THREADS:-1}" --arms "$ARMS" --bin-dir "$O/bin" --out "$O/runs"; rc=$?
[[ $rc == 0 || $rc == 1 ]] || exit $rc
[[ -f "$O/runs/manifest.json" ]] || exit 1
python3 "$HERE/integrated/e8_integrated.py" compare --dir "$O/runs"; rc=$?
(cd "$O" && find . -type f ! -name SHA256SUMS ! -name log | sort | xargs sha256sum > SHA256SUMS)
echo "E8 INTEGRATED exit $rc: $O/runs/compare.md"
exit $rc
