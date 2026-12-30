#!/bin/bash
# pair4.sh -- E3: atom13_pair.sh adapted to {serial, overlap} kernel x ASYNC_GLD {0,1}
# on the 16-NSM grid, 625 batches of 16 images, identical timing model and inputs.
#
# Every input is an explicit path (no globbing of RUN_ROOT); a missing one stops
# the run before anything is built. The original atom13 build and par16 results are
# only read. Resumable: rerunning with the same arguments continues where it stopped,
# after re-verifying the input manifest; completed steps are re-hashed, not redone.
#
# usage: pair4.sh --exp DIR --core core_grid_async.sv --env env.sh \
#          --build-script build_clean.sh --gpu-grid gpu_grid.sv --grid-cpp grid.cpp \
#          --case-serial S.txt --case-overlap O.txt --cases-dir batched_logits_0_625 \
#          --ref-bin 625.bin --ref-log 625.log --ref-kernel serial|overlap \
#          --check-py check.py --inputs-sha inputs.sha256 --inputs-sha-root ATOM13_DIR \
#          [--manifest-extra "f1 f2 ..."] \
#          [--check-prefix par16/] [--jobs 2] [--batches 625]
# Outputs in DIR/job: manifest, reference, m{0,1}/ (build), {serial,overlap}_m{0,1}/ (runs),
#   summary.json, exit (exit status of the last invocation), *.ok stamps.
set -eEo pipefail
ulimit -c 0
HERE=$(cd "$(dirname "$0")/../.." && pwd)
VERIFY="$HERE/pace/e3/e3_verify.py"
die(){ echo "pair4: $*" >&2; exit 2; }
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }

declare -A A=([jobs]=2 [batches]=625 [check-prefix]=par16/ [manifest-extra]="")
REQ=(exp core env build-script gpu-grid grid-cpp case-serial case-overlap cases-dir ref-bin ref-log ref-kernel check-py inputs-sha inputs-sha-root)
while [[ $# -gt 0 ]]; do
    [[ "$1" == --* && $# -ge 2 ]] || die "bad argument '$1' (every option takes a value)"
    A[${1#--}]=$2; shift 2
done
miss=(); for k in "${REQ[@]}"; do [[ -n "${A[$k]:-}" ]] || miss+=("--$k"); done
[[ ${#miss[@]} -eq 0 ]] || die "missing required options: ${miss[*]}"
[[ "${A[ref-kernel]}" == serial || "${A[ref-kernel]}" == overlap ]] || die "--ref-kernel must be serial or overlap"
[[ "${A[jobs]}" =~ ^[1-4]$ ]] || die "--jobs must be 1..4"
[[ "${A[batches]}" =~ ^[0-9]+$ ]] || die "--batches must be a number"
abs(){ local p=$1; [[ -e "$p" ]] || die "missing input: $p"; echo "$(cd "$(dirname "$p")" && pwd)/$(basename "$p")"; }
for k in core env build-script gpu-grid grid-cpp case-serial case-overlap cases-dir ref-bin ref-log check-py inputs-sha inputs-sha-root; do
    A[$k]=$(abs "${A[$k]}")
done
EXTRA=(); for f in ${A[manifest-extra]}; do EXTRA+=("$(abs "$f")"); done
[[ -f "${A[cases-dir]}/expected.txt" ]] || die "missing input: ${A[cases-dir]}/expected.txt"
grep -q 'nsm_full core(' "${A[gpu-grid]}" || die "${A[gpu-grid]}: no 'nsm_full core(' instance to parameterise"
grep -q -- '--hierarchical' "${A[build-script]}" || die "${A[build-script]}: no --hierarchical flag (not the atom13 build_clean.sh?)"
d=${A[exp]}; B=${A[batches]}
mkdir -p "$d/job"; d=$(cd "$d" && pwd); J=$d/job
exec 9>"$J/lock"; flock -n 9 || die "another pair4.sh holds $J/lock"
trap 'echo $? > "$J/exit"' EXIT

# ---------------------------------------------------------------- inputs / manifest
INPUTS=("${A[core]}" "${A[env]}" "${A[build-script]}" "${A[gpu-grid]}" "${A[grid-cpp]}" "${A[case-serial]}"
        "${A[case-overlap]}" "${A[cases-dir]}/expected.txt" "${A[ref-bin]}" "${A[ref-log]}" "${A[check-py]}"
        "${A[inputs-sha]}" "$VERIFY" "$HERE/pace/common/gridverify.py" "$0" "${EXTRA[@]}")
# entries of inputs.sha256 are relative to the atom13 directory (atom13_pair.sh ran it from there)
(cd "${A[inputs-sha-root]}" && sha256sum --quiet -c "${A[inputs-sha]}") || die "inputs.sha256 check failed"
printf '%s\n' "$(declare -p A)" > "$J/args.new"
sha256sum "${INPUTS[@]}" > "$J/manifest.new"
if [[ -f "$J/manifest" ]]; then
    cmp -s "$J/manifest" "$J/manifest.new" || { diff "$J/manifest" "$J/manifest.new" >&2 || true; die "inputs changed since the first run of $d: refusing to resume (use a new --exp)"; }
    cmp -s "$J/args" "$J/args.new" || die "arguments changed since the first run of $d: refusing to resume"
    log "resume: manifest and arguments unchanged"
else
    mv "$J/manifest.new" "$J/manifest"; mv "$J/args.new" "$J/args"
fi
rm -f "$J/manifest.new" "$J/args.new"
cp -n "${A[core]}" "$d/core_grid_async.sv"; cmp -s "${A[core]}" "$d/core_grid_async.sv" || die "$d/core_grid_async.sv differs from --core"

# stamp helpers: a stamp lists sha256 of the step's outputs; valid iff they still hash the same
stamp_ok(){ [[ -f "$1" ]] && sha256sum --quiet -c "$1" >/dev/null 2>&1; }
stamp(){ local s=$1; shift; sha256sum "$@" > "$s.tmp" && mv "$s.tmp" "$s"; }

if ! stamp_ok "$J/reference.ok"; then
    python3 "${A[check-py]}" "${A[cases-dir]}" "$B" > "$J/reference.tmp"; mv "$J/reference.tmp" "$J/reference"
    stamp "$J/reference.ok" "$J/reference"
fi

# ---------------------------------------------------------------- builds (one per ASYNC_GLD)
SMOKE=$(( B < 16 ? B : 16 ))
for m in 0 1; do
    p=$J/m$m
    if stamp_ok "$p/build.ok"; then log "skip build m$m (stamp valid)"; continue; fi
    rm -rf "$p"; mkdir "$p"
    sed "s/nsm_full core(/nsm_full #(.ASYNC_GLD(32'd$m)) core(/" "${A[gpu-grid]}" > "$p/gpu_grid.sv"
    grep -Fq "ASYNC_GLD(32'd$m)" "$p/gpu_grid.sv"
    sed -e "s@--hierarchical@--hierarchical -Wno-UNOPTFLAT@g" -e "s@cleanobj@$p/obj@g" \
        -e "s@core_grid.sv@$d/core_grid_async.sv@g" -e "s@gpu_grid.sv@$p/gpu_grid.sv@g" \
        -e "s@\\\$PWD/grid.cpp@${A[grid-cpp]}@g" "${A[build-script]}" > "$p/build.sh"
    grep -qF "${A[grid-cpp]}" "$p/build.sh" || die "build script: grid.cpp path not substituted"
    grep -qF "$p/gpu_grid.sv" "$p/build.sh" || die "build script: gpu_grid.sv path not substituted"
    log "build m$m"
    ( source "${A[env]}"; export VERILATOR_BIN=$(command -v verilator_bin || true); bash "$p/build.sh" ) > "$p/build.log" 2>&1 \
        || { tail -20 "$p/build.log"; die "build m$m failed"; }
    [[ -x "$p/obj/Vgpu_grid" ]] || die "build m$m produced no $p/obj/Vgpu_grid"
    stamp "$p/build.ok" "$p/obj/Vgpu_grid" "$p/build.sh" "$p/gpu_grid.sv"
done
# identical builds apart from ASYNC_GLD
diff <(sed "s/ASYNC_GLD(32'd[01])/ASYNC_GLD(X)/" "$J/m0/gpu_grid.sv") <(sed "s/ASYNC_GLD(32'd[01])/ASYNC_GLD(X)/" "$J/m1/gpu_grid.sv") >/dev/null \
    || die "m0/m1 gpu_grid.sv differ beyond ASYNC_GLD"
diff <(sed "s@/m[01]/@/mX/@g" "$J/m0/build.sh") <(sed "s@/m[01]/@/mX/@g" "$J/m1/build.sh") >/dev/null \
    || die "m0/m1 build scripts differ beyond their directories"

# ---------------------------------------------------------------- runs: kernel x ASYNC_GLD
run_one(){   # $1 kernel  $2 m  $3 batches  $4 tag(smoke|full)
    local kern=$1 m=$2 n=$3 tag=$4 case p r rc
    case=${A[case-$kern]}; p=$J/m$m; r=$J/${kern}_m$m
    mkdir -p "$r"
    if stamp_ok "$r/$tag.ok"; then log "skip $kern m$m $tag (stamp valid)"; return 0; fi
    rm -f "$r/$tag.bin" "$r/$tag.log" "$r/$tag.exit"
    log "run $kern m$m $tag ($n batches)"
    set +e
    ( source "${A[env]}"; exec "$p/obj/Vgpu_grid" "$case" "$r/$tag.bin.tmp" "$n" "${A[cases-dir]}/expected.txt" ) > "$r/$tag.log.tmp" 2>&1
    rc=$?
    set -e
    echo "$rc" > "$r/$tag.exit"
    [[ $rc == 0 ]] || { tail -5 "$r/$tag.log.tmp"; echo "pair4: $kern m$m $tag exited with $rc" >&2; return 1; }
    [[ -f "$r/$tag.bin.tmp" ]] || { echo "pair4: $kern m$m $tag wrote no output" >&2; return 1; }
    python3 "$HERE/pace/common/gridverify.py" bin "$r/$tag.bin.tmp" "${A[ref-bin]}" "$n" > /dev/null || return 1
    python3 "$HERE/pace/common/gridverify.py" log "$r/$tag.log.tmp" "$n" > /dev/null || return 1
    mv "$r/$tag.bin.tmp" "$r/$tag.bin"; mv "$r/$tag.log.tmp" "$r/$tag.log"
    stamp "$r/$tag.ok" "$r/$tag.bin" "$r/$tag.log" "$r/$tag.exit" "$p/obj/Vgpu_grid"
}
for kern in serial overlap; do for m in 0 1; do run_one $kern $m $SMOKE smoke; done; done
log "full runs (${A[jobs]} at a time)"
pids=(); names=(); rc=0
for kern in serial overlap; do for m in 0 1; do
    while [[ $(jobs -rp | wc -l) -ge ${A[jobs]} ]]; do wait -n || rc=1; done
    run_one $kern $m "$B" full > "$J/${kern}_m$m.full.out" 2>&1 & pids+=($!); names+=("$kern m$m")
done; done
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { rc=1; echo "pair4: ${names[$i]} failed:"; tail -3 "$J/$(echo "${names[$i]}" | tr ' ' _).full.out"; }; done
[[ $rc == 0 ]] || die "one or more full runs failed; fix and rerun the same command to resume"

# ---------------------------------------------------------------- remote check.py per config (as atom13_pair.sh)
for kern in serial overlap; do for m in 0 1; do
    r=$J/${kern}_m$m
    stamp_ok "$r/check.ok" && continue
    sed "s@${A[check-prefix]}@$r/@g" "${A[check-py]}" > "$r/check.py"
    # check.py reads <prefix>625.bin: give it this run's output under that name
    ln -sf full.bin "$r/$B.bin"
    python3 "$r/check.py" "${A[cases-dir]}" "$B" > "$r/check.log"
    tail -1 "$r/check.log"
    stamp "$r/check.ok" "$r/check.log"
done; done

python3 "$VERIFY" --job "$J" --batches "$B" --ref-bin "${A[ref-bin]}" --ref-log "${A[ref-log]}" --ref-kernel "${A[ref-kernel]}"
sha256sum --quiet -c "$J/manifest" || die "inputs changed during the run"
log "PASS"
