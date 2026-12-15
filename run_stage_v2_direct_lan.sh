#!/usr/bin/env bash
# run_stage_v2_direct_lan.sh — Staged Direct-LAN Launcher for Stage v2 Step 2B Wi-Fi Trip Collapse (Arm A & Arm AB)
# STRICT POLICY: Execute ONLY when explicitly authorised by the user.
# Enforces Direct LAN IPs ONLY (Pro 192.168.68.90, Air 192.168.68.56, ZERO Tailscale), SafeTensors+JSON only,
# preserves initial Step 2 baseline JSON untouched, runs Step 2B in active foreground SSH session on Pro,
# syncs all artifacts with MD5 parity across Pro & Air, and verifies zero leftover processes on exit.

set -euo pipefail

cd /Users/ektasaini/Desktop/comm-first-moe
SSH_OPTS="-F /dev/null -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -o ServerAliveCountMax=60 -i $HOME/.ssh/id_ed25519_pro -o UserKnownHostsFile=$HOME/.ssh/known_hosts -o StrictHostKeyChecking=no"
PRO_IP="192.168.68.90"
AIR_IP="192.168.68.56"
ISLAND_PORT="19610"
AIR_PY="/opt/homebrew/opt/python@3.12/bin/python3.12"
PRO_PY="/Users/admin/.swarm_venv/bin/python3"

AIR_ISLAND_PID=""
cleanup_on_exit() {
  if [ -n "${AIR_ISLAND_PID}" ] && kill -0 "${AIR_ISLAND_PID}" 2>/dev/null; then
    kill "${AIR_ISLAND_PID}" 2>/dev/null || true
    wait "${AIR_ISLAND_PID}" 2>/dev/null || true
  fi
}
trap cleanup_on_exit EXIT

# Preserve initial Step 2 Direct-LAN baseline archive copy if not already archived
if [ -f results/stage_v2_direct_lan_results.json ] && [ ! -f results/stage_v2_step2_initial_direct_lan_results.json ]; then
  cp -p results/stage_v2_direct_lan_results.json results/stage_v2_step2_initial_direct_lan_results.json
fi

echo "[0/6] Verifying direct LAN interface IPs (Air=${AIR_IP}, Pro=${PRO_IP}, ZERO Tailscale)..."
LOCAL_EN0=$(/sbin/ifconfig en0 | awk '/inet /{print $2; exit}')
if [ "$LOCAL_EN0" != "$AIR_IP" ]; then
  echo "FATAL: Air en0 IP is '$LOCAL_EN0', expected '$AIR_IP'. Stopping without fallback." >&2
  exit 1
fi
REMOTE_EN0=$(ssh $SSH_OPTS admin@$PRO_IP "/sbin/ifconfig en0 | awk '/inet /{print \$2; exit}'")
if [ "$REMOTE_EN0" != "$PRO_IP" ]; then
  echo "FATAL: Pro en0 IP is '$REMOTE_EN0', expected '$PRO_IP'. Stopping without fallback." >&2
  exit 1
fi
echo "  Verified direct LAN interfaces: Air en0=${LOCAL_EN0}, Pro en0=${REMOTE_EN0}"

echo "[1/6] Syncing Stage v2 Step 2B zero-pickle driver + C/NEON kernel to Pro (${PRO_IP}) and verifying MD5 parity..."
scp $SSH_OPTS run_stage_v2_island_swarm.py run_stage3a_step1c_remediation.py run_stage3a_armA2_lan.py fused_q4_neon.c admin@$PRO_IP:~/comm-first-moe/
AIR_DRV_MD5=$(md5 -q run_stage_v2_island_swarm.py)
PRO_DRV_MD5=$(ssh $SSH_OPTS admin@$PRO_IP "md5 -q ~/comm-first-moe/run_stage_v2_island_swarm.py")
if [ "$AIR_DRV_MD5" != "$PRO_DRV_MD5" ]; then
  echo "FATAL: Driver MD5 mismatch (Air=$AIR_DRV_MD5 != Pro=$PRO_DRV_MD5)" >&2
  exit 1
fi
echo "  Stage v2 Step 2B driver MD5 verified on Air & Pro: ${AIR_DRV_MD5}"

echo "[2/6] Verifying SafeTensors L12..L15 Horizontal Island shard on Pro & Air..."
ssh $SSH_OPTS admin@$PRO_IP "
set -euo pipefail
cd ~/comm-first-moe
if [ ! -f shards/olmoe_1b_7b_v2/manifest_v2.json ]; then
  ${PRO_PY} run_stage_v2_island_swarm.py \
    --mode export_island_shards \
    --shards-dir shards/olmoe_1b_7b_st \
    --v2-shards-dir shards/olmoe_1b_7b_v2 \
    --codecs-safetensors results/stage1d_codecs.safetensors \
    --device mps
fi
"
mkdir -p shards/olmoe_1b_7b_v2
if [ ! -f shards/olmoe_1b_7b_v2/air_island_L12_L15.safetensors ]; then
  scp $SSH_OPTS \
    admin@$PRO_IP:~/comm-first-moe/shards/olmoe_1b_7b_v2/air_island_L12_L15.safetensors \
    admin@$PRO_IP:~/comm-first-moe/shards/olmoe_1b_7b_v2/island_boundary_codecs.safetensors \
    admin@$PRO_IP:~/comm-first-moe/shards/olmoe_1b_7b_v2/config.json \
    admin@$PRO_IP:~/comm-first-moe/shards/olmoe_1b_7b_v2/manifest_v2.json \
    shards/olmoe_1b_7b_v2/
fi

# Cleanly shut down any existing Air island worker on ISLAND_PORT and any stray worker on Pro
${AIR_PY} -c "
from run_stage3a_armA2_lan import PeerChannel
try:
    PeerChannel('${AIR_IP}', ${ISLAND_PORT}, timeout_sec=1.0).close(shutdown_remote=True)
except Exception:
    pass
" || true
ssh $SSH_OPTS admin@$PRO_IP "pkill -f 'run_stage_v2_island_swarm.py' 2>/dev/null || true"
sleep 1

echo "[3/6] Starting Air 4-Layer Island Worker (Step 2B QoS 0x21 + threads=1 + P-core warmer + C/NEON Q4) on ${AIR_IP}:${ISLAND_PORT}..."
rm -f results/stage_v2_step2b_direct_lan_air_island_worker.log
${AIR_PY} run_stage_v2_island_swarm.py \
  --mode island_worker \
  --forbid-tailscale \
  --node-id air-m1-island-L12-L15-step2b \
  --host "${AIR_IP}" \
  --port "${ISLAND_PORT}" \
  --device cpu \
  --trunk-dtype fp16 \
  --v2-shards-dir shards/olmoe_1b_7b_v2 \
  --codecs-safetensors results/stage1d_codecs.safetensors \
  > results/stage_v2_step2b_direct_lan_air_island_worker.log 2>&1 &
AIR_ISLAND_PID=$!

for _ in $(seq 1 45); do
  if grep -q "Listening on ${AIR_IP}:${ISLAND_PORT}" results/stage_v2_step2b_direct_lan_air_island_worker.log 2>/dev/null; then
    break
  fi
  sleep 1
done
if ! grep -q "Listening on ${AIR_IP}:${ISLAND_PORT}" results/stage_v2_step2b_direct_lan_air_island_worker.log 2>/dev/null; then
  echo "FATAL: Air island worker failed to bind ${AIR_IP}:${ISLAND_PORT}:" >&2
  cat results/stage_v2_step2b_direct_lan_air_island_worker.log >&2
  exit 1
fi
cat results/stage_v2_step2b_direct_lan_air_island_worker.log

echo "[4/6] Pre-benchmark Direct-LAN RTT verification (Pro <-> Air ICMP n=30 + TCP OP_PING n=50)..."
ICMP_AIR_TO_PRO_RAW=$(/sbin/ping -c 30 -i 0.05 "${PRO_IP}")
ICMP_PRO_TO_AIR_RAW=$(ssh $SSH_OPTS admin@$PRO_IP "/sbin/ping -c 30 -i 0.05 ${AIR_IP}")
TCP_PRO_TO_AIR_JSON=$(ssh $SSH_OPTS admin@$PRO_IP "
cd ~/comm-first-moe
${PRO_PY} -c '
import json
from run_stage3a_armA2_lan import PeerChannel
p = PeerChannel(\"${AIR_IP}\", ${ISLAND_PORT}, timeout_sec=10.0)
_ = p.measure_rtt_ms(3)
stats = p.measure_rtt_ms(50)
p.close(shutdown_remote=False)
print(json.dumps(stats))
'
")
echo "  TCP OP_PING Pro->Air (${AIR_IP}:${ISLAND_PORT}): ${TCP_PRO_TO_AIR_JSON}"

ICMP_AIR_TO_PRO_ENV="$ICMP_AIR_TO_PRO_RAW" \
ICMP_PRO_TO_AIR_ENV="$ICMP_PRO_TO_AIR_RAW" \
TCP_PRO_TO_AIR_ENV="$TCP_PRO_TO_AIR_JSON" \
${AIR_PY} -c '
import json, os, re
def parse_ping(raw):
    loss_m = re.search(r"([0-9.]+)% packet loss", raw)
    rtt_m = re.search(r"min/avg/max/stddev = ([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+)", raw)
    return {
        "packet_loss_pct": float(loss_m.group(1)) if loss_m else None,
        "min_ms": float(rtt_m.group(1)) if rtt_m else None,
        "avg_ms": float(rtt_m.group(2)) if rtt_m else None,
        "max_ms": float(rtt_m.group(3)) if rtt_m else None,
    }
out = {
    "direct_ips": {"pro": "192.168.68.90", "air": "192.168.68.56", "island_port": 19610},
    "icmp_pro_to_air": parse_ping(os.environ["ICMP_PRO_TO_AIR_ENV"]),
    "icmp_air_to_pro": parse_ping(os.environ["ICMP_AIR_TO_PRO_ENV"]),
    "tcp_op_ping_pro_to_air_n50": json.loads(os.environ["TCP_PRO_TO_AIR_ENV"]),
}
with open("results/stage_v2_step2b_direct_rtt_precheck.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
'
scp $SSH_OPTS results/stage_v2_step2b_direct_rtt_precheck.json admin@$PRO_IP:~/comm-first-moe/results/stage_v2_step2b_direct_rtt_precheck.json

echo "[5/6] Running Pro Stage v2 Step 2B Coordinator (Arm A + Arm AB gamma=6 + FP16 Ctrl + Solo Cap) in active foreground sshd session..."
ssh $SSH_OPTS admin@$PRO_IP "
set -euo pipefail
cd ~/comm-first-moe
${PRO_PY} run_stage_v2_island_swarm.py \
  --mode stage_v2_direct_lan \
  --forbid-tailscale \
  --island-worker ${AIR_IP}:${ISLAND_PORT} \
  --admin-host ${PRO_IP} \
  --device mps \
  --gamma 6 \
  --draft-proxy-mode lite_q4_topm \
  --draft-top-m 2 \
  --n-prompts 50 \
  --max-new-tokens 64 \
  --direct-rtt-json results/stage_v2_step2b_direct_rtt_precheck.json \
  --shutdown-workers \
  --heartbeat results/stage_v2_step2b_direct_lan_heartbeat.json \
  --out results/stage_v2_step2b_direct_lan_results.json \
  2>&1 | tee results/stage_v2_step2b_direct_lan_coord.log
"

wait "$AIR_ISLAND_PID" 2>/dev/null || true
AIR_ISLAND_PID=""

echo "[6/6] Syncing Stage v2 Step 2B Direct-LAN results, heartbeat, and logs across Pro & Air + verifying MD5s and zero leftover processes..."
scp $SSH_OPTS \
  admin@$PRO_IP:~/comm-first-moe/results/stage_v2_step2b_direct_lan_results.json \
  admin@$PRO_IP:~/comm-first-moe/results/stage_v2_step2b_direct_lan_heartbeat.json \
  admin@$PRO_IP:~/comm-first-moe/results/stage_v2_step2b_direct_lan_coord.log \
  results/

scp $SSH_OPTS \
  results/stage_v2_step2b_direct_lan_air_island_worker.log \
  results/stage_v2_step2b_local_verify.json \
  results/stage_v2_island_selftest.json \
  admin@$PRO_IP:~/comm-first-moe/results/

AIR_RES_MD5=$(md5 -q results/stage_v2_step2b_direct_lan_results.json)
PRO_RES_MD5=$(ssh $SSH_OPTS admin@$PRO_IP "md5 -q ~/comm-first-moe/results/stage_v2_step2b_direct_lan_results.json")
if [ "$AIR_RES_MD5" != "$PRO_RES_MD5" ]; then
  echo "FATAL: Results JSON MD5 mismatch (Air=$AIR_RES_MD5 != Pro=$PRO_RES_MD5)" >&2
  exit 1
fi
echo "  Verified results JSON MD5 parity on Air & Pro: ${AIR_RES_MD5}"

PRO_LEFTOVER=$(ssh $SSH_OPTS admin@$PRO_IP "ps -Ao pid,command | grep '[r]un_stage_v2_island_swarm.py' || true")
if [ -n "$PRO_LEFTOVER" ]; then
  echo "WARNING: Leftover Pro processes found, cleaning: $PRO_LEFTOVER"
  ssh $SSH_OPTS admin@$PRO_IP "pkill -f 'run_stage_v2_island_swarm.py' || true"
fi
echo "STAGE_V2_STEP2B_DIRECT_LAN_COMPLETE_OK"
