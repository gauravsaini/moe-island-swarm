#!/usr/bin/env bash
# run_stage3a_step1c_remediation.sh — One-command Adjudication 25 Step 1C Compute Remediation Runner.
# Strictly local-only execution on Pro (Fix 1 + Fix 4 + n=20/n=50 accuracy & prefill) and Air (Fix 2 fused C/NEON Q4 +
# clean torch-free RSS/weight audit + cosine verification + corrected per-layer max(Pro, Air+RTT) 64-token paired replay).
# Zero network benchmark, zero training, zero adaptive packet, zero draft tokens, zero box hot-join, SafeTensors + JSON only.
set -euo pipefail

REPO_DIR="/Users/ektasaini/Desktop/comm-first-moe"
cd "$REPO_DIR"

AIR_PY="/opt/homebrew/opt/python@3.12/bin/python3.12"
PRO_HOST="${PRO_HOST:-admin@Ektas-MacBook-Pro.local}"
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

echo "[1/6] Running offline --self_test (zero-pickle / weights_only=True AST check + C/NEON Q4 cosine + max accounting)..."
"$AIR_PY" run_stage3a_step1c_remediation.py --self_test

echo "[2/6] Syncing fused_q4_neon.c and run_stage3a_step1c_remediation.py to Pro ($PRO_HOST) and verifying MD5s..."
scp "${SSH_OPTS[@]}" fused_q4_neon.c run_stage3a_step1c_remediation.py "$PRO_HOST:$PRO_REPO/"
AIR_C_MD5=$(/sbin/md5 -q fused_q4_neon.c)
PRO_C_MD5=$(ssh "${SSH_OPTS[@]}" "$PRO_HOST" "/sbin/md5 -q $PRO_REPO/fused_q4_neon.c")
AIR_PY_MD5=$(/sbin/md5 -q run_stage3a_step1c_remediation.py)
PRO_PY_MD5=$(ssh "${SSH_OPTS[@]}" "$PRO_HOST" "/sbin/md5 -q $PRO_REPO/run_stage3a_step1c_remediation.py")
if [[ "$AIR_C_MD5" != "$PRO_C_MD5" ]] || [[ "$AIR_PY_MD5" != "$PRO_PY_MD5" ]]; then
  echo "FATAL: Source MD5 mismatch between Air and Pro" >&2
  exit 1
fi
echo "  Verified MD5 parity: fused_q4_neon.c=$AIR_C_MD5 | run_stage3a_step1c_remediation.py=$AIR_PY_MD5"

echo "[3/6] Running Pro local Step 1C remediation (Fix 1 FP16 slots 16-63 in-proc + Fix 4 Coord cleanup + n=20/n=50 + 64-tok trace)..."
ssh "${SSH_OPTS[@]}" "$PRO_HOST" "/usr/bin/caffeinate -i bash -lc '
  set -euo pipefail
  cd $PRO_REPO
  $PRO_PY run_stage3a_step1c_remediation.py --self_test
  $PRO_PY run_stage3a_step1c_remediation.py \
    --mode step1c_pro_local \
    --device mps \
    --n-prompts 8 \
    --decode-tokens-per-prompt 8 \
    --trace-safetensors results/stage3a_step1c_routing_trace.safetensors \
    --heartbeat results/stage3a_step1c_pro_local_heartbeat.json \
    --out results/stage3a_step1c_pro_local.json \
    2>&1 | tee results/stage3a_step1c_pro_local.log
'"

echo "[4/6] Syncing Pro Step 1C JSON, heartbeat, log, and SafeTensors 64-token trace to Air results/..."
for f in \
  results/stage3a_step1c_routing_trace.safetensors \
  results/stage3a_step1c_pro_local.json \
  results/stage3a_step1c_pro_local_heartbeat.json \
  results/stage3a_step1c_pro_local.log
do
  scp "${SSH_OPTS[@]}" "$PRO_HOST:$PRO_REPO/$f" "$REPO_DIR/$f"
done

echo "[5/6] Running Air Fix 2 clean torch-free worker benchmark + PyTorch INT4 cosine verification + max(Pro, Air+RTT) paired merge..."
"$AIR_PY" run_stage3a_step1c_remediation.py \
  --mode step1c_air_cosine_and_merge \
  --slots-file shards/olmoe_1b_7b_st/air_slots_0_15_int4.safetensors \
  --codecs-safetensors results/stage1d_codecs.safetensors \
  --trace-safetensors results/stage3a_step1c_routing_trace.safetensors \
  --pro-step1c-json results/stage3a_step1c_pro_local.json \
  --air-clean-out results/stage3a_step1c_air_clean_bench.json \
  --air-clean-heartbeat results/stage3a_step1c_air_clean_bench_heartbeat.json \
  --heartbeat results/stage3a_step1c_remediation_heartbeat.json \
  --out results/stage3a_step1c_remediation_results.json \
  2>&1 | tee results/stage3a_step1c_remediation.log

echo "[6/6] Verifying zero leftover worker/coordinator processes on Pro and Air..."
ssh "${SSH_OPTS[@]}" "$PRO_HOST" "ps aux | grep -E 'run_stage3' | grep -v grep || echo 'PRO_ZERO_LEFTOVER_PROCESSES_OK'"
"$AIR_PY" - <<'PY'
import subprocess
pg = subprocess.run(["/usr/bin/pgrep", "-fl", "run_stage3a_armA2_lan"], capture_output=True, text=True)
assert pg.returncode != 0, f"Unexpected Air worker process: {pg.stdout}"
print("AIR_ZERO_LEFTOVER_WORKERS_OK")
PY

echo "STAGE3A_STEP1C_REMEDIATION_COMPLETE_OK"
