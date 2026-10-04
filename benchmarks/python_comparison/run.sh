#!/usr/bin/env bash
# Full comparison: inputs -> matched-accuracy calibration -> alternating timed rounds -> RESULTS.md.
#   PY=<python with numpy, scipy, POT, GUDHI, persim[, torch]>  ROUNDS=3  NODE=node
#   ONLY=<case-id substring>  NO_GPU=1 (skip both GPU sides)  SKIP_CALIBRATION=1 (reuse out/params.json)
# Needs packages/ot-wasm/dist (scripts/build_wasm.sh, then npm run build:ts in packages/ot-wasm).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
NODE=${NODE:-node}
ROUNDS=${ROUNDS:-3}
only=()
if [ -n "${ONLY:-}" ]; then only=(--only "$ONLY"); fi
gpu=1
if [ "${NO_GPU:-0}" = 1 ]; then gpu=0; fi
test -f ../../packages/ot-wasm/dist/src/index.js || { echo "build packages/ot-wasm first (scripts/build_wasm.sh; npm run build:ts)" >&2; exit 1; }

"$PY" gen.py
if [ "${SKIP_CALIBRATION:-0}" != 1 ]; then
  "$NODE" js_bench.mjs --calibrate ${only[@]+"${only[@]}"}
  [ $gpu = 1 ] && "$NODE" gpu_bench.mjs --calibrate ${only[@]+"${only[@]}"}
  "$PY" py_bench.py --calibrate ${only[@]+"${only[@]}"}
  [ $gpu = 1 ] && "$PY" py_bench.py --calibrate --gpu ${only[@]+"${only[@]}"}
  "$PY" calibrate.py
fi
rm -f out/timings.jsonl
for r in $(seq 1 "$ROUNDS"); do
  save=()
  if [ "$r" = 1 ]; then save=(--save); fi
  echo "=== round $r"
  "$NODE" js_bench.mjs --round "$r" ${save[@]+"${save[@]}"} ${only[@]+"${only[@]}"}
  [ $gpu = 1 ] && "$NODE" gpu_bench.mjs --round "$r" ${save[@]+"${save[@]}"} ${only[@]+"${only[@]}"}
  "$PY" py_bench.py --round "$r" ${only[@]+"${only[@]}"}
  [ $gpu = 1 ] && "$PY" py_bench.py --round "$r" --gpu ${only[@]+"${only[@]}"}
done
"$PY" report.py
