#!/usr/bin/env bash
set -euo pipefail

cd /Users/ektasaini/Desktop/comm-first-moe
SSH_OPTS="-F /dev/null -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -o ServerAliveCountMax=40 -i $HOME/.ssh/id_ed25519_pro -o UserKnownHostsFile=$HOME/.ssh/known_hosts -o StrictHostKeyChecking=no"
PRO_IP="192.168.68.90"
AIR_IP="192.168.68.56"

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

echo "[1/6] Syncing updated zero-pickle driver to Pro (${PRO_IP}) and verifying MD5 parity..."
scp $SSH_OPTS run_stage3a_armA2_lan.py admin@$PRO_IP:~/comm-first-moe/run_stage3a_armA2_lan.py
AIR_DRV_MD5=$(md5 -q run_stage3a_armA2_lan.py)
PRO_DRV_MD5=$(ssh $SSH_OPTS admin@$PRO_IP "md5 -q ~/comm-first-moe/run_stage3a_armA2_lan.py")
if [ "$AIR_DRV_MD5" != "$PRO_DRV_MD5" ]; then
  echo "FATAL: Driver MD5 mismatch (Air=$AIR_DRV_MD5 != Pro=$PRO_DRV_MD5)" >&2
  exit 1
fi
echo "  Driver MD5 verified on Air & Pro: ${AIR_DRV_MD5}"

# Cleanly shut down any existing Air worker on 19600 or Pro worker on 19601 via OP_SHUTDOWN
/opt/homebrew/bin/python3.12 -c '
from run_stage3a_armA2_lan import PeerChannel
try:
    PeerChannel("192.168.68.56", 19600, timeout_sec=1.0).close(shutdown_remote=True)
except Exception:
    pass
try:
    PeerChannel("127.0.0.1", 19600, timeout_sec=1.0).close(shutdown_remote=True)
except Exception:
    pass
' || true

ssh $SSH_OPTS admin@$PRO_IP '
cd ~/comm-first-moe
/Users/admin/.swarm_venv/bin/python3 -c "
from run_stage3a_armA2_lan import PeerChannel
try:
    PeerChannel(\"192.168.68.90\", 19601, timeout_sec=1.0).close(shutdown_remote=True)
except Exception:
    pass
try:
    PeerChannel(\"127.0.0.1\", 19601, timeout_sec=1.0).close(shutdown_remote=True)
except Exception:
    pass
" || true
'
sleep 1

echo "[2/6] Starting Air INT4 worker bound strictly to direct LAN ${AIR_IP}:19600 (--forbid-tailscale)..."
rm -f results/stage3a_direct_lan_air_worker.log
/opt/homebrew/bin/python3.12 run_stage3a_armA2_lan.py \
  --mode worker \
  --forbid-tailscale \
  --node-id air-m1 \
  --host "${AIR_IP}" \
  --port 19600 \
  --slots 0-15 \
  --expert-prec int4 \
  --device auto \
  --shards-dir shards/olmoe_1b_7b_st \
  --slots-file shards/olmoe_1b_7b_st/air_slots_0_15_int4.safetensors \
  --codecs-safetensors results/stage1d_codecs.safetensors \
  > results/stage3a_direct_lan_air_worker.log 2>&1 &
AIR_WORKER_PID=$!

for _ in $(seq 1 40); do
  if grep -q "Listening on ${AIR_IP}:19600" results/stage3a_direct_lan_air_worker.log 2>/dev/null; then
    break
  fi
  sleep 1
done
if ! grep -q "Listening on ${AIR_IP}:19600" results/stage3a_direct_lan_air_worker.log 2>/dev/null; then
  echo "FATAL: Air worker failed to bind ${AIR_IP}:19600:" >&2
  cat results/stage3a_direct_lan_air_worker.log >&2
  exit 1
fi
cat results/stage3a_direct_lan_air_worker.log

echo "[3/6] Starting Pro INT4 worker bound strictly to direct LAN ${PRO_IP}:19601 (--forbid-tailscale)..."
ssh $SSH_OPTS admin@$PRO_IP "
set -e
cd ~/comm-first-moe
rm -f results/stage3a_direct_lan_pro_worker.log results/stage3a_armA2_direct_lan_results.json results/stage3a_armA2_direct_lan_heartbeat.json results/stage3a_direct_lan_coord.log
nohup /Users/admin/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
  --mode worker \
  --forbid-tailscale \
  --node-id pro-m5-w1 \
  --host ${PRO_IP} \
  --port 19601 \
  --slots 16-63 \
  --expert-prec int4 \
  --device mps \
  --shards-dir shards/olmoe_1b_7b_st \
  --codecs-safetensors results/stage1d_codecs.safetensors \
  > results/stage3a_direct_lan_pro_worker.log 2>&1 < /dev/null &

for _ in \$(seq 1 45); do
  if grep -q 'Listening on ${PRO_IP}:19601' results/stage3a_direct_lan_pro_worker.log 2>/dev/null; then
    break
  fi
  sleep 1
done
if ! grep -q 'Listening on ${PRO_IP}:19601' results/stage3a_direct_lan_pro_worker.log 2>/dev/null; then
  echo 'FATAL: Pro worker failed to bind ${PRO_IP}:19601:' >&2
  cat results/stage3a_direct_lan_pro_worker.log >&2
  exit 1
fi
cat results/stage3a_direct_lan_pro_worker.log
"

echo "[4/6] Pre-benchmark bidirectional Direct-LAN RTT verification (Pro->Air & Air->Pro, ICMP n=30 + TCP OP_PING n=50)..."
ICMP_AIR_TO_PRO_RAW=$(/sbin/ping -c 30 -i 0.1 "${PRO_IP}")
ICMP_PRO_TO_AIR_RAW=$(ssh $SSH_OPTS admin@$PRO_IP "/sbin/ping -c 30 -i 0.1 ${AIR_IP}")

TCP_PRO_TO_AIR_JSON=$(ssh $SSH_OPTS admin@$PRO_IP "
cd ~/comm-first-moe
/Users/admin/.swarm_venv/bin/python3 -c '
import json
from run_stage3a_armA2_lan import PeerChannel
p = PeerChannel(\"${AIR_IP}\", 19600, timeout_sec=10.0)
_ = p.measure_rtt_ms(3)
stats = p.measure_rtt_ms(50)
p.close(shutdown_remote=False)
print(json.dumps(stats))
'
")

TCP_AIR_TO_PRO_JSON=$(/opt/homebrew/bin/python3.12 -c "
import json
from run_stage3a_armA2_lan import PeerChannel
p = PeerChannel('${PRO_IP}', 19601, timeout_sec=10.0)
_ = p.measure_rtt_ms(3)
stats = p.measure_rtt_ms(50)
p.close(shutdown_remote=False)
print(json.dumps(stats))
")

ICMP_AIR_TO_PRO_ENV="$ICMP_AIR_TO_PRO_RAW" \
ICMP_PRO_TO_AIR_ENV="$ICMP_PRO_TO_AIR_RAW" \
TCP_PRO_TO_AIR_ENV="$TCP_PRO_TO_AIR_JSON" \
TCP_AIR_TO_PRO_ENV="$TCP_AIR_TO_PRO_JSON" \
/opt/homebrew/bin/python3.12 format_direct_rtt_precheck.py

scp $SSH_OPTS results/stage3a_direct_rtt_precheck.json admin@$PRO_IP:~/comm-first-moe/results/stage3a_direct_rtt_precheck.json

echo "[5/6] Running Pro Coordinator in active sshd session (retains macOS Local Network TCC permission for ${AIR_IP}:19600)..."
# NOTE: On macOS Sequoia/Tahoe, detaching via 'nohup ... &' and closing SSH strips sshd's Local Network Privacy
# TCC session, causing kernel EHOSTUNREACH (Errno 65) on direct 192.168.x.x sockets. Keeping the SSH session open
# runs the Coordinator natively over direct LAN TCP (${PRO_IP} -> ${AIR_IP}:19600, zero tunnel, zero Tailscale).
ssh $SSH_OPTS admin@$PRO_IP "
set -euo pipefail
cd ~/comm-first-moe
/Users/admin/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
  --mode stage3a_lan \
  --forbid-tailscale \
  --skip-fault-injection-on-gate-fail \
  --direct-rtt-json results/stage3a_direct_rtt_precheck.json \
  --expert-prec int4 \
  --wire-framing unicast64 \
  --workers ${AIR_IP}:19600,${PRO_IP}:19601 \
  --admin-host ${PRO_IP} \
  --admin-port 19699 \
  --multi-streams 4 \
  --bw-limit-mbps 100 \
  --shutdown-workers \
  --heartbeat results/stage3a_armA2_direct_lan_heartbeat.json \
  --out results/stage3a_armA2_direct_lan_results.json \
  2>&1 | tee results/stage3a_direct_lan_coord.log
"

echo "[6/6] Syncing Direct-LAN results, heartbeat, and logs to Air and verifying clean worker shutdown..."
scp $SSH_OPTS admin@$PRO_IP:~/comm-first-moe/results/stage3a_armA2_direct_lan_results.json results/stage3a_armA2_direct_lan_results.json
scp $SSH_OPTS admin@$PRO_IP:~/comm-first-moe/results/stage3a_armA2_direct_lan_heartbeat.json results/stage3a_armA2_direct_lan_heartbeat.json
scp $SSH_OPTS admin@$PRO_IP:~/comm-first-moe/results/stage3a_direct_lan_coord.log results/stage3a_direct_lan_coord.log
scp $SSH_OPTS admin@$PRO_IP:~/comm-first-moe/results/stage3a_direct_lan_pro_worker.log results/stage3a_direct_lan_pro_worker.log

/opt/homebrew/bin/python3.12 -c '
from run_stage3a_armA2_lan import PeerChannel
try:
    PeerChannel("192.168.68.56", 19600, timeout_sec=1.0).close(shutdown_remote=True)
except Exception:
    pass
' || true
wait "$AIR_WORKER_PID" 2>/dev/null || true
echo "DIRECT_LAN_STEP_C_COMPLETE_OK"
