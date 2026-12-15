# Stage 3a Integration Prep Plan: `armA2` (`2,058 B` INT8+Gain, `514.5 KiB/tok`) on the 64-Slot TCP Split

## 1. Scope & Serialization Contract
- **Status:** Prep and offline self-test complete (`run_stage3a_armA2_lan.py --self_test` verified). **Live LAN swarm is NOT launched yet.**
- **Codec Locked from Modified Stage 1d (`anchor_armA2_int8_pktgain_2058B`):**
  - Per-packet wire layout: `8 B` `!HHBBH` routing header (`req_id:u16, tok_pos:u16, layer_dir:u8, expert_id:u8, dim:u16=2048`) + `2 B` IEEE-754 FP16 dynamic packet gain + `2,048 B` per-channel-RMS-whitened symmetric INT8 (`[-127..+127]`) = **`2,058 B` framed** (`2,050 B` payload) vs `4,104 B` framed FP16 (`1.9942x` framed compression, `1.9980x` payload).
  - Unicast64 per-token wire volume (`16` layers $\times$ `8` top-$k$ experts $\times$ `2` directions = `256` packets/token): **`526,848 B/token` = `514.500 KiB/token`** (vs `1,050,624 B/token` = `1,026.000 KiB/token` framed FP16).
  - Out-of-domain HotpotQA calibrated quality (`results/stage1d_dir_asym_results.json`): `102,200`-token WikiText-2 `PPL = 13.36639` (`+0.307%` vs `13.32548`), `ARC-Challenge = 60.0%` (`+0.00 pts [-1.00, +1.20]`), `BoolQ = 67.0%` (`+1.00 pts [+0.00, +2.00]`).
  - Measured `pro-m5` single-packet wire codec latency (`n=400`): encode **`0.2321 ms` median / `0.2584 ms` p95**, decode **`0.3963 ms` median / `0.4330 ms` p95**, batched top-8 on-device roundtrip **`0.2113 ms` median / `0.2493 ms` p95** (`~3.38 ms/token` across `16` layers).
- **Zero-Pickle Policy (Fixes Legacy `olmoe_swarm.py` `.pt` Violation):**
  - Legacy `olmoe_swarm.py` used `torch.save` / `torch.load(..., weights_only=False)` on `.pt` files and summed peer-local expert outputs before returning (`OP_MOE_FULL`), which alters per-expert combine quantization.
  - `run_stage3a_armA2_lan.py` enforces **100% `.safetensors` + `.json` + binary `struct` framing** (zero `pickle`, zero `torch.load`/`torch.save`, verified programmatically by `verify_zero_pickle_ast` on every run) and quantizes each active slot output individually into an exact `2,058 B` combine packet so distributed `OP_MOE_ARMA2` bit-matches Stage 1d `anchor_armA2_int8_pktgain_2058B`.
  - Calibrated `disp_rms_scale` and `comb_rms_scale` (`16 x 2048` FP16) are loaded strictly from `results/stage1d_codecs.safetensors` (`156,328 B`, `md5: cb7ddc05e4e907d24186c79c6ca745c4`) and verified by MD5 handshake (`OP_INFO`) whenever any worker connects or hot-joins.

## 2. Pre-Fixed Adjudication 20 Step 3a Gates (Enforced Automatically in `evaluate_step3a_gates`)

| Gate | Metric | Pre-Fixed Threshold | Reference Baseline |
| :--- | :--- | :--- | :--- |
| **Gate 1: Split Accuracy** | 50-prompt deterministic task accuracy (`20` math, `15` code, `15` factual, `64` max new tokens) | **`>= 73.0%`** (within `1.0 pt` of Stage 0 FP16) | Stage 0 `Split64_TCP_FP16`: **`74.0%`** |
| **Gate 2: Framed Wire Bytes** | Unicast64 framed KiB per routed token (`256` packets/token) | **`<= 515.0 KiB/token`** (exact spec match) | `armA2` spec: **`514.500 KiB/token`** (`526,848 B`) vs `1,026.000 KiB/tok` FP16 |
| **Gate 3: Single-Stream Latency** | Median single-stream end-to-end `ms/token` on 4-worker 64-slot TCP split | **`< +15.0%` overhead** (**`< 79.96 ms/token`**) | Stage 0 `Split64_TCP_FP16`: **`69.53 ms/token`** (+ paired same-session FP16 control) |
| **Gate 4: LAN Throughput Gain** | Multi-stream (`batch_streams=4`) **or** bandwidth-limited LAN (`100 Mbps` shaped / Wi-Fi LAN) `tok/s` | **`> 0.0%` net throughput gain** over `4,104 B` FP16 | Paired `OP_MOE_FP16` (`4,104 B` framed) under identical stream/link conditions |

Both `unicast64` (`8` dispatch + `8` combine packets/layer/token = `514.500 KiB/tok`) and `peer_dedup` (`1` dispatch packet per unique `(peer, token)` + `8` combine packets/layer/token, verified bit-identical to `unicast64`) are measured and reported separately alongside raw TCP socket `KiB/token`.

## 3. Device Roles & Memory Footprint Across the Swarm

| Device | Role | Shards & Files Required (`.safetensors` Only) | Expected RAM / RSS |
| :--- | :--- | :--- | :--- |
| **`pro-m5`** (`32 GB` Apple M5 Pro, `100.74.77.39`) | **Coordinator** (`953 MB` FP16 trunk + KV cache + admin port `19699`) **+ Primary Worker** (`slots 16-63` in 2-node run, or `slots 16-47` in 3-node run; FP16 or group-128 INT4) | `shards/olmoe_1b_7b_st/coordinator_trunk_fp16.safetensors`, `config.json`, `tokenizer/`, `slots_int4_g128.safetensors` (or HF snapshot for FP16 parity), `results/stage1d_codecs.safetensors` | Coordinator `~1.15 GB` + 48 INT4 slots `~2.49 GB` (`~10.8 GB` if FP16 slots) — zero swap |
| **`air-m1`** (`8 GB` MacBook Air, weak peer) | **Remote Slot Worker 0** (`slots 0-15`, `16` vertical slots $\times$ `51.92 MB` group-128 INT4 = `830.7 MB`) | `run_stage3a_armA2_lan.py`, `olmoe_swarm.py`, `results/stage1d_codecs.safetensors`, `shards/olmoe_1b_7b_st/manifest.json`, `shards/olmoe_1b_7b_st/air_slots_0_15_int4.safetensors` | **`~1.1–1.3 GB` RSS** (comfortably inside `8 GB` with zero swap) |
| **`box`** (Third node, hot-joined later) | **Dynamic Add-Device Slot Worker 2** (`slots 48-63`, `16` vertical INT4 slots = `830.7 MB`, hot-joined live via `OP_ADMIN_ADD_WORKER`) | `run_stage3a_armA2_lan.py`, `olmoe_swarm.py`, `results/stage1d_codecs.safetensors`, `shards/olmoe_1b_7b_st/manifest.json`, `shards/olmoe_1b_7b_st/box_slots_48_63_int4.safetensors` | **`~1.1–1.3 GB` RSS** |

## 4. Exact Execution Commands (When Approved to Launch)

### Step A — One-Time SafeTensors Shard Export on `pro-m5` (`Zero Pickle`)
```bash
# On pro-m5 (/Users/admin/comm-first-moe):
/Users/admin/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
  --mode export_shards \
  --model /Users/admin/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0125-Instruct/snapshots/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e \
  --shards-dir shards/olmoe_1b_7b_st

# Slice 16-slot INT4 subset (~831 MB) for 8 GB air-m1 and 16-slot subset for box:
/Users/admin/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
  --mode export_slot_subset --shards-dir shards/olmoe_1b_7b_st \
  --slots 0-15 --subset-out shards/olmoe_1b_7b_st/air_slots_0_15_int4.safetensors

/Users/admin/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
  --mode export_slot_subset --shards-dir shards/olmoe_1b_7b_st \
  --slots 48-63 --subset-out shards/olmoe_1b_7b_st/box_slots_48_63_int4.safetensors
```

### Step B — Stage 0 Parity 4-Worker 64-Slot Local TCP Gate Run on `pro-m5` (One-Command Rerun)
```bash
# Single command testing all 4 Step 3a gates + 1/8/16 live slot-kill on 4 TCP workers (FP16 slots for direct 69.53 ms/tok Stage 0 comparison):
/Users/admin/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
  --mode stage3a_local4 \
  --expert-prec fp16 \
  --wire-framing unicast64 \
  --shards-dir shards/olmoe_1b_7b_st \
  --codecs-safetensors results/stage1d_codecs.safetensors \
  --multi-streams 4 \
  --bw-limit-mbps 100 \
  --heartbeat results/stage3a_local4_heartbeat.json \
  --out results/stage3a_local4_results.json
```

### Step C — What Muse Must Run on `air-m1` (Weak Peer) & `pro-m5` (2-Mac Live LAN Run)
1. **Prerequisite Python venv on `air-m1` (if not yet created) + sync `air_slots_0_15_int4.safetensors` (`831 MB`) & `manifest.json` from `pro-m5`:**
   ```bash
   # On air-m1 (/Users/ektasaini/Desktop/comm-first-moe):
   python3 -m venv ~/.swarm_venv
   ~/.swarm_venv/bin/pip install torch safetensors numpy
   mkdir -p shards/olmoe_1b_7b_st
   scp admin@100.74.77.39:/Users/admin/comm-first-moe/shards/olmoe_1b_7b_st/manifest.json shards/olmoe_1b_7b_st/
   scp admin@100.74.77.39:/Users/admin/comm-first-moe/shards/olmoe_1b_7b_st/air_slots_0_15_int4.safetensors shards/olmoe_1b_7b_st/
   ```
2. **Start `air-m1` Slot Worker (`slots 0-15`, port `19600`):**
   ```bash
   # Muse runs on air-m1:
   ~/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
     --mode worker \
     --node-id air-m1 \
     --host 0.0.0.0 --port 19600 \
     --slots 0-15 \
     --expert-prec int4 \
     --shards-dir shards/olmoe_1b_7b_st \
     --slots-file shards/olmoe_1b_7b_st/air_slots_0_15_int4.safetensors \
     --codecs-safetensors results/stage1d_codecs.safetensors \
     --device auto
   ```
3. **Start `pro-m5` Primary Worker (`slots 16-63`, port `19601`) and Coordinator (`admin-port 19699`):**
   ```bash
   # On pro-m5 (background worker for slots 16-63):
   /Users/admin/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
     --mode worker --node-id pro-m5-w1 --host 0.0.0.0 --port 19601 \
     --slots 16-63 --expert-prec int4 --shards-dir shards/olmoe_1b_7b_st \
     --codecs-safetensors results/stage1d_codecs.safetensors --device cpu &

   # On pro-m5 (Coordinator across air-m1 + pro-m5-w1):
   /Users/admin/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
     --mode stage3a_lan \
     --workers <AIR_M1_LAN_OR_TAILSCALE_IP>:19600,127.0.0.1:19601 \
     --admin-port 19699 \
     --wire-framing unicast64 \
     --shards-dir shards/olmoe_1b_7b_st \
     --codecs-safetensors results/stage1d_codecs.safetensors \
     --multi-streams 4 \
     --bw-limit-mbps 100 \
     --heartbeat results/stage3a_armA2_lan_heartbeat.json \
     --out results/stage3a_armA2_lan_results.json
   ```

### Step D — Live Failure-Injection & Live Add-Device (`box`) Commands
- **Built-in Live Failure Injection (`1 / 8 / 16` of `64` Slots):** Runs automatically in Phase 7 of `stage3a_local4` and `stage3a_lan` with `preannounce_to_coordinator=False` (Coordinator discovers dead slots from live RPC replies, renormalizes surviving top-$k$ router weights, and retries in `1` RTT). To inject an unannounced full peer disconnect during a live LAN test, press `Ctrl-C` on `air-m1` (or `box`); Coordinator catches `ConnectionError`, fails over any replicated slots or renormalizes surviving top-$k$ slots, and increments `peer_drop_events` without crashing.
- **What Muse Runs on `box` (Third Node Live Hot-Join, Migrating Slots `48-63` Mid-Run):**
  ```bash
  # 1. On box (after copying run_stage3a_armA2_lan.py, olmoe_swarm.py, results/stage1d_codecs.safetensors, manifest.json, box_slots_48_63_int4.safetensors):
  ~/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
    --mode worker --node-id box-node3 --host 0.0.0.0 --port 19602 \
    --slots 48-63 --expert-prec int4 --shards-dir shards/olmoe_1b_7b_st \
    --slots-file shards/olmoe_1b_7b_st/box_slots_48_63_int4.safetensors \
    --codecs-safetensors results/stage1d_codecs.safetensors --device auto

  # 2. On pro-m5 (hot-join box into the running Coordinator without stopping generation):
  /Users/admin/.swarm_venv/bin/python3 run_stage3a_armA2_lan.py \
    --mode add_worker \
    --coordinator-admin 127.0.0.1:19699 \
    --new-worker <BOX_LAN_OR_TAILSCALE_IP>:19602 \
    --migrate-slots 48-63
  ```

### Step E — Live Status Monitoring (`<= 30 s` Heartbeat)
```bash
# Watch Coordinator progress, ms/token, active workers, mapped slots, and RSS every 15 s:
cat results/stage3a_armA2_lan_heartbeat.json
```
