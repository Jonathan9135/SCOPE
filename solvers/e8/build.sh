#!/bin/bash
# build.sh cpu|cuda|shim OUTDIR -- build one arm of the E8 placer. Exit 0 ok, 1 compile error, 2 usage, 3 CUDA unavailable.
#   cpu   g++ (CXX): OUTDIR/e8gp_cpu
#   cuda  nvcc:      OUTDIR/e8gp_cuda. Needs nvcc (NVCC, or on PATH, or CUDA_HOME/bin). No nvcc = exit 3, no substitute.
#   shim  g++ + shim/cuda_runtime.h: OUTDIR/e8gp_cudashim. Logic test of the CUDA source, NOT a CUDA build.
# env: CXX, NVCC, CUDA_HOME, GPU_ARCH (default 90 = H20/H100), CCBIN (host compiler for nvcc; CUDA 12.4 needs gcc <= 13),
#      CXXEXTRA / NVCCEXTRA (recorded). Contraction stays off in every arm: it is what makes the arms comparable bit for bit.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
[[ $# == 2 && "$1" =~ ^(cpu|cuda|shim)$ ]] || { sed -n 2,8p "$0" >&2; exit 2; }
ARM=$1; mkdir -p "$2" && O=$(cd "$2" && pwd) || exit 2
CXX=${CXX:-g++}; S=$HERE/src; T=$O/.e8gp_$ARM.$$; trap 'rm -f "$T"' EXIT
CF="-std=c++17 -O3 -ffp-contract=off ${CXXEXTRA:-}"
case $ARM in
cpu) BIN=e8gp_cpu; FL="$CXX $CF -fopenmp"; V=$($CXX --version | head -1)
     $CXX $CF -fopenmp -Wall -Wextra -DE8_FLAGS="\"$FL\"" -o "$T" "$S/e8gp_cpu.cpp" || exit 1;;
shim) BIN=e8gp_cudashim; FL="$CXX $CF (HOST EMULATION of CUDA)"; V=$($CXX --version | head -1)
     $CXX $CF -x c++ -I"$HERE/shim" -Wall -Wextra -DE8_FLAGS="\"$FL\"" -o "$T" "$S/e8gp_cuda.cu" || exit 1;;
cuda) N=${NVCC:-$(command -v nvcc || true)}; [[ -n "$N" ]] || { [[ -n "${CUDA_HOME:-}" && -x "$CUDA_HOME/bin/nvcc" ]] && N=$CUDA_HOME/bin/nvcc; }
     [[ -n "$N" && -x "$N" ]] || { echo "build.sh: CUDA UNAVAILABLE: nvcc not found (NVCC, PATH, CUDA_HOME). No CUDA binary was built and nothing replaces it." >&2; exit 3; }
     V=$("$N" --version | grep -i release || true); A=${GPU_ARCH:-90}; CB=${CCBIN:-$CXX}
     NF="-std=c++17 -O3 --fmad=false -gencode arch=compute_$A,code=sm_$A ${NVCCEXTRA:-}"; BIN=e8gp_cuda; FL="nvcc $NF -Xcompiler -ffp-contract=off"; V="$V; host $($CB --version | head -1)"
     "$N" -ccbin "$CB" $NF -Xcompiler -ffp-contract=off "-DE8_FLAGS=\"$FL\"" -o "$T" "$S/e8gp_cuda.cu" || { echo "build.sh: nvcc failed" >&2; exit 1; };;
esac
mv "$T" "$O/$BIN"
python3 - "$HERE" "$O" "$ARM" "$BIN" "$V" "$FL" <<'PY'
import hashlib, json, pathlib, sys
h, o, arm, b, v, fl = sys.argv[1:]
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
fs = sorted(pathlib.Path(h, 'src').iterdir()) + ([pathlib.Path(h, 'shim/cuda_runtime.h')] if arm == 'shim' else [])
json.dump(dict(arm=arm, real_cuda=arm == 'cuda', binary=b, binary_sha256=sha(f'{o}/{b}'), compiler=v, flags=fl,
               sources={str(f.relative_to(h)): sha(f) for f in fs}), open(f'{o}/build_{arm}.json', 'w'), indent=1, sort_keys=True)
PY
echo "built $O/$BIN"
