#!/bin/bash
# Build q36_ops for sm_107a.
#
#   extensions/q36_ops/build.sh              # every area under csrc/ (keep going past a failing area)
#   extensions/q36_ops/build.sh gdn          # core + gdn only
#
# Output: extensions/q36_ops/lib/q36_ops_<area>.*.so (loaded by vllm.q36.load_ops()). Incremental (ninja).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
command -v nvcc >/dev/null || { echo "nvcc not on PATH (ensure CUDA toolkit is on PATH)" >&2; exit 1; }
arch=${Q36_OPS_ARCH:-107a}
# --list-gpu-arch lists base archs only (compute_107, not compute_107a).
nvcc --list-gpu-arch | grep -qx "compute_${arch%[af]}" \
  || { echo "$(command -v nvcc) cannot target sm_$arch; need CUDA >= 13.4" >&2; exit 1; }
if [ $# -gt 0 ]; then
  export Q36_OPS_ONLY="core,$(IFS=,; echo "$*")"
else
  export Q36_OPS_KEEP_GOING=${Q36_OPS_KEEP_GOING:-1}
fi
export MAX_JOBS=${MAX_JOBS:-64}
exec python3 setup.py build_ext --inplace
