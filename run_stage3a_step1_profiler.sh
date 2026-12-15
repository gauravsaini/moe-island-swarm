#!/usr/bin/env bash
# run_stage3a_step1_profiler.sh — One-command Adjudication 24 Step 1 Non-RTT Profiler + 3a-0 Isolated Codec Timer.
# Strictly SafeTensors + JSON only, zero pickle, zero draft/speculative tokens, zero cross-Mac network benchmark.
set -euo pipefail

REPO_DIR="/Users/ektasaini/Desktop/comm-first-moe"
cd "$REPO_DIR"

AIR_PY="/opt/homebrew/bin/python3.12"
PRO_HOST="admin@192.168.68.90"
PRO_REPO="~/comm-first-moe"
PRO_PY="/Users/admin/.swarm_venv/bin/python3"

SSH_OPTS=(
  -F /dev/null
  -o BatchMode=yes
  -o ConnectTimeout=10
  -o ServerAliveInterval=15
  -o ServerAliveCountMax=40
  -i "$HOME/.ssh/id_ed25519_pro"
  -o UserKnownHostsFile="$HOME/.ssh/known_hosts"
  -o StrictHostKeyChecking=no
)

echo "[1/6] Offline self-test & zero-pickle / weights_only=True AST verification..."
"$AIR_PY" run_stage3a_step1_profiler.py --self_test

echo "[2/6] Syncing run_stage3a_step1_profiler.py to Pro ($PRO_HOST) and verifying MD5..."
scp "${SSH_OPTS[@]}" run_stage3a_step1_profiler.py "$PRO_HOST:$PRO_REPO/run_stage3a_step1_profiler.py"
AIR_MD5=$(/sbin/md5 -q run_stage3a_step1_profiler.py)
PRO_MD5=$(ssh "${SSH_OPTS[@]}" "$PRO_HOST" "/sbin/md5 -q $PRO_REPO/run_stage3a_step1_profiler.py")
if [[ "$AIR_MD5" != "$PRO_MD5" ]]; then
  echo "ERROR: Profiler script MD5 mismatch ($AIR_MD5 != $PRO_MD5)" >&2
  exit 1
fi
echo "  Verified script MD5 on Air & Pro: $AIR_MD5"

echo "[3/6] Running 3a-0 Isolated Codec Timing + Step 1 Pro Trace & Coordinator/Worker Profile on pro-m5 (zero network benchmark)..."
ssh "${SSH_OPTS[@]}" "$PRO_HOST" "/usr/bin/caffeinate -i bash -lc '
  set -euo pipefail
  cd $PRO_REPO
  $PRO_PY run_stage3a_step1_profiler.py \
    --mode 3a0_codec \
    --host-tag pro-m5 \
    --codec-warmup 50 \
    --codec-trials 500 \
    --heartbeat results/stage3a0_codec_timing_pro_heartbeat.json \
    --out results/stage3a0_codec_timing_pro.json \
    2>&1 | tee results/stage3a0_codec_timing_pro.log

  $PRO_PY run_stage3a_step1_profiler.py \
    --mode step1_pro_trace_and_profile \
    --device mps \
    --n-prompts 8 \
    --decode-tokens-per-prompt 8 \
    --trace-safetensors results/stage3a_step1_routing_trace.safetensors \
    --heartbeat results/stage3a_step1_pro_profile_heartbeat.json \
    --out results/stage3a_step1_pro_profile.json \
    2>&1 | tee results/stage3a_step1_pro_profile.log
'"

echo "[4/6] Syncing Pro 3a-0 & Step 1 SafeTensors trace, JSONs, heartbeats, and logs to Air results/..."
for f in \
  results/stage3a0_codec_timing_pro.json \
  results/stage3a0_codec_timing_pro_heartbeat.json \
  results/stage3a0_codec_timing_pro.log \
  results/stage3a_step1_routing_trace.safetensors \
  results/stage3a_step1_pro_profile.json \
  results/stage3a_step1_pro_profile_heartbeat.json \
  results/stage3a_step1_pro_profile.log
do
  scp "${SSH_OPTS[@]}" "$PRO_HOST:$PRO_REPO/$f" "$REPO_DIR/$f"
done

echo "[5/6] Running 3a-0 Isolated Codec Timing + Step 1 Air INT4 Worker Profile & Unified Merge on air-m1..."
"$AIR_PY" run_stage3a_step1_profiler.py \
  --mode 3a0_codec \
  --host-tag air-m1 \
  --codec-warmup 50 \
  --codec-trials 500 \
  --heartbeat results/stage3a0_codec_timing_air_heartbeat.json \
  --out results/stage3a0_codec_timing_air.json \
  2>&1 | tee results/stage3a0_codec_timing_air.log

"$AIR_PY" run_stage3a_step1_profiler.py \
  --mode step1_air_profile_and_merge \
  --device cpu \
  --slots-file shards/olmoe_1b_7b_st/air_slots_0_15_int4.safetensors \
  --trace-safetensors results/stage3a_step1_routing_trace.safetensors \
  --pro-step1-json results/stage3a_step1_pro_profile.json \
  --pro-3a0-json results/stage3a0_codec_timing_pro.json \
  --air-3a0-json results/stage3a0_codec_timing_air.json \
  --combined-3a0-out results/stage3a0_codec_timing_results.json \
  --heartbeat results/stage3a_step1_profiler_heartbeat.json \
  --out results/stage3a_step1_profiler_results.json \
  2>&1 | tee results/stage3a_step1_profiler.log

echo "[6/6] Verifying zero leftover worker/coordinator processes on Pro and Air..."
ssh "${SSH_OPTS[@]}" "$PRO_HOST" "ps aux | grep -E 'run_stage3' | grep -v grep || echo 'PRO_ZERO_LEFTOVER_PROCESSES_OK'"
"$AIR_PY" - <<'PY'
import socket, subprocess
for host, port in [("127.0.0.1", 19600), ("192.168.68.56", 19600), ("192.168.68.90", 19601), ("192.168.68.90", 19699)]:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.8)
    rc = s.connect_ex((host, port))
    s.close()
    assert rc != 0, f"Unexpected open port {host}:{port}"
pg = subprocess.run(["/usr/bin/pgrep", "-fl", "run_stage3a_armA2_lan"], capture_output=True, text=True)
assert pg.returncode != 0, f"Unexpected Air worker process: {pg.stdout}"
print("AIR_AND_PRO_PORTS_CLOSED_AND_ZERO_WORKERS_OK")
PY

echo "STAGE3A_STEP1_PROFILER_AND_3A0_COMPLETE_OK"
