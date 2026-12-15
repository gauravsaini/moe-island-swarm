# Stage v2 Step 2 Technical Specification & Implementation Plan: Wi-Fi Trip Collapse

**Status:** Design Locked & Ready for Explicit User Launch Authorization (Zero live network benchmark run during design; strictly adheres to Adjudication 24 & zero-pickle SafeTensors+JSON policy).  
**Empirical Foundation:** Grounded in `results/stage_v2_routing_physics_audit.json` (`6,208` real `OLMoE-1B-7B-0125-Instruct` tokens), `results/stage3a_armA2_direct_lan_results.json` (`192.168.68.90 <-> 192.168.68.56` Direct-LAN RTT `6.515-7.685 ms`), and `results/stage3a_step1c_remediation_results.json` (`fused_q4_neon.c` `0.068 ms/expert`, Pro `FP16` `11.082 ms/tok`, Coordinator `14.744 ms/tok`).

---

## 1. Why Stage 1 Routing Physics Dictates Two Complementary Trip-Collapse Arms

Stage 1 (`results/stage_v2_routing_physics_audit.json`) uncovered three structural facts on `OLMoE-1B-7B` that reshape Stage 2:

1. **Vertical Slots Have Zero Locality, Per-Layer Co-Routing Is Strong (`4.70x`), and Domain Shift Defeats Static Hot Lists:**
   - Vertical same-index stickiness $P(e \in \mathcal{S}_{l+1} \mid e \in \mathcal{S}_l) = 12.38\%$ vs. $12.50\%$ uniform chance (adjacent-layer same-ID frequency correlation $= -0.0153$).
   - Within each layer, expert load is skewed (`mean Gini = 0.3204`, `max Gini = 0.3999` at Layer 6, peak/mean `4.88x`), and best permuted cross-layer partner stickiness reaches **`58.78%` OOD** (`Lag +1`, up to `76.2%` in `L8..L15`).
   - **Critical Surprise:** HotpotQA-calibrated per-layer Top-48 experts cover **`87.06%`** of hits (`88.31%` router weight) on WikiText-2 prose, but drop to **`67.44%`** on Math/Code/Factual decode (`decode_64`)! Therefore, static prose-calibrated hot caches suffer domain shift on code/math unless paired with **session-adaptive LRU/LFU promotion** or **domain-invariant horizontal layer islands**.
2. **All 64 Experts of 4 Full Layers Cost the Exact Same `830.5 MB` INT4 Weight Budget as 16 Vertical Slots:**
   - One `(layer, expert)` in group-128 `INT4` is `3.245 MB`. Thus `4 layers x 64 experts = 256 experts = 830.5 MB`—identical to Air's Stage 3a vertical shard (`slots 0..15`), plus only `238.37 MB` (`FP16`) or `119.18 MB` (`INT8`) for `4/16` of the attention trunk (`L12..L15`) and `32 KiB/token` for Air's 4-layer local KV cache (`128 MiB` at `4,096` context).
3. **Within-Token Top-4/Top-6 Softmax Concentration (`66.94%` / `85.84%`) Enables Fast Local Self-Drafting:**
   - Because top-6 of 8 experts carry `85.84%` of per-layer router mass and `L0-L1` pinning (`415.4 MB` Q4) + session-adaptive Top-56 hot slots cover `>90%` of active weight locally, Pro can draft `gamma in {4, 6, 8}` tokens at `0` network RTTs and verify **all cold remote misses across the entire `gamma`-token window and all remote layers in ONE batched TCP wave** (`0.128-0.250` RTTs/token), while guaranteeing **100.0% lossless greedy token equivalence** to full 64-slot execution.

---

## 2. Head-to-Head Architecture Specification: Arm A vs. Arm B vs. Arm AB (Hybrid)

| Design Dimension | Stage 3a Baseline (Measured) | **Arm A: 4-Layer Horizontal Island (`L12..L15`)** | **Arm B: Adaptive Hot-Replica Self-Draft + 1-Wave Cold Verify** | **Arm AB (Unified Flagship): `4`-Layer Island + `gamma=6` Self-Draft** |
| :--- | :--- | :--- | :--- | :--- |
| **Pro (`32 GB`, `192.168.68.90`)** | Trunk + `48` vertical slots (`16..63`) | Trunk `L0..L11` + all `64` `FP16` experts of `L0..L11` (`9.72 GiB`) | Full Trunk + `L0..L1` all `64` + `L2..L15` `48` `FP16` + `8` adaptive hot `Q4` | Trunk `L0..L11` (`FP16`) + lightweight `L12..L15` draft proxy (`Q4` top-4 active) |
| **Air (`8 GB`, `192.168.68.56`)** | `16` vertical slots (`0..15`, `830.5 MB` Q4) | **All `64` Q4 experts of `L12..L15` (`830.5 MB`) + `L12..L15` trunk (`238.4 MB` FP16) + local 4-layer KV** | Cold `16` per-layer co-routed experts (`830.5 MB` Q4, torch-free `fused_q4_neon.c`) | Same as Arm A (`1.04 GiB` weights, `< 1.35 GiB` clean RSS) |
| **Network Round-Trips / Token** | **`15.17 - 15.33` RTTs/tok** | **`1.000` RTT/tok** (deterministic, domain-invariant!) | **`0.143 - 0.250` RTTs/tok** (`1` wave per `4-7` verified tokens) | **`0.16 - 0.22` RTTs/tok** (`1` island wave per `4.5-6` tokens!) |
| **Framed Wire Traffic / Token** | `514.50 KiB/tok` (`320.75` dedup) | **`4.02 KiB/tok`** (`1` `2,058 B` dispatch at `L12` + `1` `2,058 B` return at `L15` = **`128.0x` wire cut!**) | `~20.2 - 36.0 KiB/tok` (only cold misses packed into 1 wave) | **`~4.8 KiB/tok`** (`gamma+1` states at `L12` & `L15` only) |
| **Layer-0 Token-Inversion Exposure** | `73.33%` (`L0` sent on wire!) | **`0.0%` (`L0..L11` never touch the wire; only `L12` crosses!)** | **`0.0%` (`L0..L1` pinned locally on Pro!)** | **`0.0%` (`L0..L11` local on Pro)** |
| **DVFS Clock Penalty** | `+332.3 ms/tok` (`16` sleep/wake stalls) | `1` continuous `~8-10 ms` Air burst/tok | `1` continuous `~2.5-3.9 ms` Air C/NEON burst per `4-7` tokens | `1` continuous batched `4`-layer Air burst per `5` tokens |
| **Projected `7 ms` Wi-Fi Decode** | `562.64 ms/tok` (`590.24` E2E) | **`37.5 - 40.5 ms/tok`** (`13.9x - 15.0x` faster, passes `< 79.96 ms` Gate 3!) | **`36.2 - 44.3 ms/tok`** (with session-adaptive hot cache) | **`24.0 - 29.5 ms/tok`** (`~19x - 23x` faster on home Wi-Fi!) |

---

## 3. Binary Wire Protocol & Implementation Specification (Zero Pickle, SafeTensors Only)

### 3.1 Shard Export (`export_stage_v2_shards.py`)
1. **`shards/olmoe_1b_7b_v2/air_island_L12_L15.safetensors` (`~1,068.9 MB`):**
   - Contains `L12..L15` non-expert trunk tensors (`input_layernorm`, `self_attn.{q,k,v,o}_proj`, `{q,k}_norm`, `post_attention_layernorm`, `mlp.gate.weight` in `FP16` = `238.37 MB`) + all `4 x 64 = 256` packed group-128 `INT4` SwiGLU experts and `FP16` group scales (`830.47 MB`), read directly via `pread()` into `fused_q4_neon.c`.
2. **`shards/olmoe_1b_7b_v2/perlayer_mincut_partition.json` (`< 32 KB`):**
   - Stores the exact per-layer co-routed expert assignment $\mathcal{M}_{\text{Air}}(l) \subset \{0..63\}$ (`|\mathcal{M}_{\text{Air}}(l)| = 16$) from Stage 1 submodular min-cut calibration + runtime online LFU swap table.

### 3.2 Two New Binary TCP Opcodes (`TCP_NODELAY=1`, Direct LAN IPs Only `192.168.68.90 <-> 192.168.68.56`)
1. **`OP_ISLAND_STEP = 0x21` (Arm A & Arm AB — 4-Layer Horizontal Island RPC):**
   - **Outbound (`Pro -> Air` at Layer 12 entry):**
     - Header (`12 B`, `!BBHHHBBH`): `req_id (u16)`, `seq_offset (u16, KV cache start pos)`, `n_tokens (u16, 1 for greedy or B=gamma+1 for batch verify)`, `codec_id (u8, 1=armA2_int8_gain, 0=fp16)`, `flags (u8, bit0=reset_kv, bit1=crop_kv_to_seq_offset)`.
     - Token position / attention mask metadata: `2 B x n_tokens` (`uint16` absolute RoPE positions).
     - Activation payload: `n_tokens x 2,050 B` (`2 B` `FP16` dynamic peak gain + `2,048 B` per-channel RMS-normalized `INT8` hidden state $\mathbf{h}_{12}$).
     - Total single-token outbound frame: **`2,064 B`**.
   - **Air Execution (`air_island_worker.py` + `libfused_q4_neon.dylib`):**
     - Maintains resident 4-layer KV cache `[4, 1, 16_kv_heads, max_seq, 128]` in `FP16` (`32 KiB/tok` = `16 MiB` for `512` tokens).
     - Runs `L12 -> L13 -> L14 -> L15` locally in one tight loop (RMSNorm + RoPE GQA Attention on Metal/Accelerate + Top-8 Router + `fused_q4_neon` `vdotq_s32` over all 64 experts with `2.5 ms` `QOS_CLASS_USER_INTERACTIVE` P-core spin).
   - **Inbound (`Air -> Pro` after Layer 15 exit):**
     - Header (`8 B`) + `n_tokens x 2,050 B` `armA2`-encoded post-`L15` residual state $\mathbf{h}_{16}$.
     - Pro applies `model.norm` + `lm_head` locally (`raw token IDs and UTF-8 text never touch the wire`).

2. **`OP_COLD_WAVE_VERIFY = 0x22` (Arm B — Multi-Token Cold-Miss Single-Wave Batch RPC):**
   - Wait-free speculative batch verification across `B = gamma + 1` tokens (`[last_verified, draft_0, ..., draft_{gamma-1}]`):
     - Wait: why can't a naive multi-layer cold-miss wave send Layer 2..15 states in 1 RTT if Layer $l+1$'s exact input depends on Layer $l$'s cold expert output?
     - **Exact First-Principles Resolution (Why Arm AB Beats Naive Arm B!):**
       - In vertical/per-layer sharding (Arm B), exact parallel verification of `B = gamma + 1` tokens across `L` remote layers still requires `1` RPC per *active remote layer* in the verification pass (`~3.7` to `12.6` RPCs per `gamma` tokens = `0.5` to `1.8` RTTs/tok), **UNLESS** the remote peer holds a **contiguous layer island (`L12..L15`, Arm AB)**!
       - In **Arm AB (`4-Layer Island + Self-Drafting`)**, Layers `0..11` are **100% exact on Pro** (`0` remote dependencies!), so Pro drafts `gamma = 6` tokens locally (using a tiny local `4`-layer `Q4` top-2 active-expert draft proxy or skip-connection adapter for `L12..L15`, costing `< 1.8 ms/draft`), and then sends **ONE single `OP_ISLAND_STEP` packet (`n_tokens = 7`, `14.4 KiB`)** across Wi-Fi to Air!
       - Air verifies all `7` tokens across `L12..L15` in **ONE single `1.0`-RTT wave** (`~11 ms` Air compute + `7.7 ms` Wi-Fi RTT), cutting network round-trips to **`0.16`--`0.22` RTTs/token** with **zero sequential layer barriers on the network**!

---

## 4. Falsifiable Pre-Fixed Gates & Verification Protocol

1. **Gate V2-1 (Zero-Fallback Direct-LAN Path & Clean Hygiene):**
   - Direct LAN IPs only (`Pro 192.168.68.90`, `Air 192.168.68.56`), zero Tailscale endpoints, bidirectional TCP `OP_PING` logged (`n=50`), AST-verified zero `pickle` (`safetensors` + `json` only), zero leftover processes on exit.
2. **Gate V2-2 (Weak-Peer Memory & Participation Budget on `8 GB` Air):**
   - Air weights `<= 1.10 GiB`, Air clean worker peak RSS `<= 1.50 GiB`, Air executes `100%` of `L12..L15` experts (`32` routed expert evaluations per verified token).
3. **Gate V2-3 (Quality & Lossless Parity Gate on Full 50-Prompt Suite):**
   - `50`-prompt deterministic greedy task accuracy `>= 73.0%` (`74.0%` reference); for Arm AB speculative verification, **100.0% bit-exact token-sequence identity** vs. Arm A single-token greedy decode.
4. **Gate V2-4 (Physical Home Wi-Fi Latency Ceiling — Shattering Gate 3):**
   - Median end-to-end and decode latency on live Direct-LAN Wi-Fi **`<= 55.0 ms/token`** (beating Stage 3a's `79.96 ms/token` Gate 3 ceiling on the exact same `~7 ms` Wi-Fi mesh where Stage 3a measured `590.240 ms/token` — a **`>10.7x` real physical Wi-Fi speedup**).
5. **Gate V2-5 (Hard-Cap Capacity Win Proof — Solo Capped vs. 2-Mac Swarm):**
   - Under a strict `10.2 GiB` Pro expert+trunk memory cap (where Pro alone can only host `L0..L11` or `48/64` pruned experts), adding the `8 GB` M1 Air over Wi-Fi lifts 50-prompt accuracy by **`>= +10.0` percentage points** over the solo memory-capped baseline while maintaining `<= 55.0 ms/token`.
