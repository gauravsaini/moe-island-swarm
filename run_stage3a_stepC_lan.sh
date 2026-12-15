#!/usr/bin/env bash
set -euo pipefail

cd /Users/ektasaini/Desktop/comm-first-moe
SSH_OPTS="-F /dev/null -o BatchMode=yes -o ConnectTimeout=8 -i $HOME/.ssh/id_ed25519_pro -o UserKnownHostsFile=$HOME/.ssh/known_hosts -o StrictHostKeyChecking=no"
PRO_HOST="192.168.68.90"
AIR_TS_IP="100.98.193.36"

# Cleanly shut down any existing Air worker on 19600 via OP_SHUTDOWN (zero kill/pkill needed)
/opt/homebrew/bin/python3.12 -c '
from run_stage3a_armA2_lan import PeerChannel
for h in ("127.0.0.1", "192.168.68.56", "100.98.193.36"):
    try:
        PeerChannel(h, 19600, timeout_sec=1.0).close(shutdown_remote=True)
    except Exception:
        pass
' || true
sleep 1

echo "[1/5] Starting Air INT4 worker (slots 0-15, port 19600, binding local + Tailscale)..."
/opt/homebrew/bin/python3.12 run_stage3a_armA2_lan.py \
  --mode worker \
  --node-id air-m1 \
  --port 19600 \
  --slots 0-15 \
  --expert-prec int4 \
  --device auto \
  --shards-dir shards/olmoe_1b_7b_st \
  --slots-file shards/olmoe_1b_7b_st/air_slots_0_15_int4.safetensors \
  --codecs-safetensors results/stage1d_codecs.safetensors \
  > results/stage3a_air_worker.log 2>&1 &
AIR_WORKER_PID=$!

for _ in $(seq 1 30); do
  if grep -q "Listening on" results/stage3a_air_worker.log 2>/dev/null; then
    break
  fi
  sleep 1
done
cat results/stage3a_air_worker.log

echo "[2/5] Selecting lowest-RTT live 2-Mac transport (Tailscale direct vs uncompressed LAN SSH forward)..."
TS_RTT_MS=$(ssh $SSH_OPTS admin@$PRO_HOST "
cd ~/comm-first-moe
/Users/admin/.swarm_venv/bin/python3 -c '
from run_stage3a_armA2_lan import PeerChannel
try:
    p = PeerChannel(\"${AIR_TS_IP}\", 19600, timeout_sec=3.0)
    r = p.measure_rtt_ms(4)
    p.close(shutdown_remote=False)
    print(r[\"median_ms\"])
except Exception:
    print(\"9999\")
'
")
echo "  Tailscale (${AIR_TS_IP}:19600) median RTT = ${TS_RTT_MS} ms"

TUNNEL_PID=""
USE_TUNNEL=$(/opt/homebrew/bin/python3.12 -c "print('1' if float('${TS_RTT_MS}') > 40.0 else '0')")
if [ "$USE_TUNNEL" = "1" ]; then
  echo "  Opening uncompressed LAN reverse port forward (192.168.68.90:19600 -> air-m1:19600)..."
  ssh $SSH_OPTS -o Compression=no -o ExitOnForwardFailure=yes -N -R 19600:127.0.0.1:19600 admin@$PRO_HOST &
  TUNNEL_PID=$!
  sleep 2
  AIR_ENDPOINT_FOR_PRO="127.0.0.1:19600"
else
  AIR_ENDPOINT_FOR_PRO="${AIR_TS_IP}:19600"
fi
echo "  Selected Air endpoint for Pro coordinator: ${AIR_ENDPOINT_FOR_PRO}"

echo "[3/5] Starting Pro INT4 worker (slots 16-63, port 19601) and Pro Coordinator (--mode stage3a_lan, admin-port 19699)..."
ssh $SSH_OPTS admin@$PRO_HOST "
set -e
cd ~/comm-first-moe
/Users/admin/.swarm_venv/bin/python3 -c '
from run_stage3a_armA2_lan import PeerChannel
try:
    PeerChannel(\"127.0.0.1\", 19601, timeout_sec=1.0).close(shutdown_remote=True)
except Exception:
    pass
' || true
sleep 1
rm -f results/stage3a_armA2_lan_results.json results/stage3a_armA2_lan_heartbeat.json

nohup /Users/admin/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
  --mode worker \
  --node-id pro-m5-w1 \
  --host 127.0.0.1 \
  --port 19601 \
  --slots 16-63 \
  --expert-prec int4 \
  --device mps \
  --shards-dir shards/olmoe_1b_7b_st \
  --codecs-safetensors results/stage1d_codecs.safetensors \
  > results/stage3a_pro_worker.log 2>&1 < /dev/null &

for _ in \$(seq 1 45); do
  if grep -q 'Listening on' results/stage3a_pro_worker.log 2>/dev/null; then
    break
  fi
  sleep 1
done
cat results/stage3a_pro_worker.log

nohup /Users/admin/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
  --mode stage3a_lan \
  --expert-prec int4 \
  --wire-framing unicast64 \
  --workers ${AIR_ENDPOINT_FOR_PRO},127.0.0.1:19601 \
  --admin-port 19699 \
  --multi-streams 4 \
  --bw-limit-mbps 100 \
  --shutdown-workers \
  --heartbeat results/stage3a_armA2_lan_heartbeat.json \
  --out results/stage3a_armA2_lan_results.json \
  > results/stage3a_lan_coord.log 2>&1 < /dev/null &
echo \$! > results/stage3a_lan_coord.pid
echo COORDINATOR_LAUNCHED=\$(cat results/stage3a_lan_coord.pid)
"

echo "[4/5] Monitoring Step C live 2-Mac LAN heartbeat every 20s..."
while true; do
  LINE=$(ssh $SSH_OPTS admin@$PRO_HOST '
    cd ~/comm-first-moe
    CPID=$(cat results/stage3a_lan_coord.pid 2>/dev/null || echo "")
    ALIVE=""
    if [ -n "$CPID" ]; then
      ALIVE=$(ps -p "$CPID" -o pid= 2>/dev/null | tr -d " " || true)
    fi
    if [ -f results/stage3a_armA2_lan_results.json ] && [ -z "$ALIVE" ]; then
      echo "STEP_C_DONE_OK"
    elif [ -z "$ALIVE" ]; then
      echo "STEP_C_EXITED_EARLY"
    elif [ -f results/stage3a_armA2_lan_heartbeat.json ]; then
      /Users/admin/.swarm_venv/bin/python3 -c "
import json
d=json.load(open(\"results/stage3a_armA2_lan_heartbeat.json\"))
print(f\"RUNNING | {d.get(\\\"step_label\\\")} | {d.get(\\\"stage\\\")} | {d.get(\\\"detail\\\")} | elapsed={d.get(\\\"elapsed_sec\\\")}s\")
" 2>/dev/null || tail -n 3 results/stage3a_lan_coord.log
    else
      tail -n 4 results/stage3a_lan_coord.log 2>/dev/null || echo "WAITING_LOG"
    fi
  ')
  echo "[$(date +%H:%M:%S)] $LINE"
  if [ "$LINE" = "STEP_C_DONE_OK" ] || [ "$LINE" = "STEP_C_EXITED_EARLY" ]; then
    break
  fi
  sleep 20
done

echo "[5/5] Syncing Step C results and heartbeat back to Air..."
scp $SSH_OPTS admin@$PRO_HOST:~/comm-first-moe/results/stage3a_armA2_lan_heartbeat.json results/stage3a_armA2_lan_heartbeat.json || true
scp $SSH_OPTS admin@$PRO_HOST:~/comm-first-moe/results/stage3a_armA2_lan_results.json results/stage3a_armA2_lan_results.json || true
scp $SSH_OPTS admin@$PRO_HOST:~/comm-first-moe/results/stage3a_lan_coord.log results/stage3a_lan_coord.log || true
scp $SSH_OPTS admin@$PRO_HOST:~/comm-first-moe/results/stage3a_pro_worker.log results/stage3a_pro_worker.log || true

# Ensure Air worker is shut down cleanly via OP_SHUTDOWN
/opt/homebrew/bin/python3.12 -c '
from run_stage3a_armA2_lan import PeerChannel
try:
    PeerChannel("127.0.0.1", 19600, timeout_sec=1.0).close(shutdown_remote=True)
except Exception:
    pass
' || true
if [ -n "$TUNNEL_PID" ]; then
  kill "$TUNNEL_PID" 2>/dev/null || true
fi
wait "$AIR_WORKER_PID" 2>/dev/null || true
tail -n 25 results/stage3a_lan_coord.log || true
