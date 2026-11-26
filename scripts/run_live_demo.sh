#!/bin/bash
# Live client/server demo on one machine, in one command:
#   scripts/run_live_demo.sh            # all runs + demo videos (~1.5 h; realtime run is ~1 h)
#   REALTIME=0 scripts/run_live_demo.sh # skip the 20 Hz wall-clock run
#
# For each run, a policy server (seed 1 final, TensorRT FP16 by default) is started
# on $BIND, and the simulator client connects to $ADDR and flies the 500 held-out
# env_default seeds. To use a server on another host, start
#   python -m hil.server --bind 0.0.0.0:5555
# there and run the client with --server <host>:5555 (see README).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1
PY=${PY:-python}
BIND=${BIND:-127.0.0.1:5555}
ADDR=${ADDR:-$BIND}
BACKEND=${BACKEND:-trt_fp16}
OUT=${OUT:-results/hil}
REF=results/deploy/curriculum_s1/task_episodes.csv   # local (no socket) run of the same engines

start_server() {  # $1 = log file, rest = extra server args
  local log=$1; shift
  "$PY" -u -m hil.server --backend "$BACKEND" --bind "$BIND" "$@" > "$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 240); do grep -q "^listening on" "$log" 2>/dev/null && return 0; sleep 0.5; done
  echo "server did not start, see $log" >&2; kill $SERVER_PID 2>/dev/null; exit 1
}

run() {  # $1 = run name, rest = client args
  local name=$1; shift
  mkdir -p "$OUT/$name"
  echo "=== $(date +%T) $name"
  start_server "$OUT/$name/server.log" --once --power-out "$OUT/$name/server_power.json"
  "$PY" -u -m hil.client --server "$ADDR" --seeds heldout --out "$OUT/$name" \
      --reference "$REF" --reference-policy "$BACKEND" "$@" 2>&1 | grep -v "onnxruntime\|^pybullet" | tee "$OUT/$name/client.log"
  wait $SERVER_PID
}

run lockstep_fp16 --mode lockstep                                  # the main result: float32 depth on the wire
run lockstep_fp16_depth16 --mode lockstep --depth-dtype float16    # spec v0 check: float16 depth on the wire
if [ "${REALTIME:-1}" = "1" ]; then
  run realtime_fp16 --mode realtime --deadline-ms 40               # 20 Hz wall clock, 40 ms deadline
fi

echo "=== $(date +%T) demo videos"
start_server "$OUT/demo_server.log"
"$PY" -u scripts/render_demo.py --server "$ADDR" --hil-episodes "$OUT/lockstep_fp16/episodes.csv" 2>&1 \
    | grep -v "onnxruntime\|^pybullet"
kill $SERVER_PID; wait $SERVER_PID 2>/dev/null || true
echo "=== $(date +%T) done"
