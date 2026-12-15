# Logical Expert-Slot and Horizontal-Island Disaggregation for Open Mixture-of-Experts Across Heterogeneous Consumer Devices

**A Feasibility and Failure-Boundary Study on Frozen `allenai/OLMoE-1B-7B-0125-Instruct`**

**Author:** Gaurav Saini (Independent Researcher)

- **Interactive Research Article (GitHub Pages `/docs`):** [`docs/index.html`](docs/index.html)
- **Full 17-Page Technical Paper (PDF):** [`docs/paper.pdf`](docs/paper.pdf) · LaTeX source in [`paper/moe_slot_swarm/main.tex`](paper/moe_slot_swarm/main.tex)
- **Primary Empirical Artifacts (17 JSON files + 70-arm CSV):** [`results/`](results/)

## Overview

Can heterogeneous consumer devices pool memory to serve an unmodified open Mixture-of-Experts language model (`allenai/OLMoE-1B-7B-0125-Instruct`, `6.9B` total / `~1.3B` active parameters, `16` layers x `64` experts, top-`8` routing) over commodity Wi-Fi without retraining?

We evaluate two disaggregation topologies across a `32 GB` Apple M5 MacBook Pro and an `8 GB` Apple M1 MacBook Air using zero-`pickle` binary framing (`safetensors` + `json` only):

1. **Vertical Logical Expert-Slot Disaggregation (`64` logical slots across `2` physical Macs):**
   - **70-Arm Frozen Rate-Distortion Wall:** `0 / 70` training-free and frozen-backbone learned packet codecs at `<= 1,048 B` (`4x`) meet a `<= +2.0%` WikiText-2 perplexity gate (`102,200`–`102,400` tokens, out-of-domain HotpotQA calibration). Even `1,040 B` non-uniform 4-bit Lloyd-Max + Markov error feedback degrades perplexity by `+5.525%` (`KILL`), whereas `2,058 B` dynamic-gain `INT8` (`armA2`, `2.0x`) holds `+0.307%` OOD perplexity loss (`73.334%` greedy top-1 agreement vs `4.3945%` uniform chance).
   - **Why Vertical Slots Fail on Wi-Fi:** Per-layer stop-and-wait routing forces `16` sequential network round-trips (`514.500 KiB/tok` framed wire traffic) and `16` barrier-induced DVFS idle gaps (`+332.315 ms/tok` clock down-binning penalty), stalling live 2-Mac Direct-LAN Wi-Fi decode at `562.644 ms/tok` (`590.240 ms/tok` end-to-end). Even after remediating compute (`11.082 ms/tok` FP16 batched expert gather on M5 Pro + `0.068 ms/expert` custom C/ARM64 NEON `Q4` kernel in `fused_q4_neon.c` on M1 Air, `36.841 ms/tok` local zero-network decode), `16 x ~7.4 ms` Wi-Fi RTT imposes a `> 118 ms/tok` irreducible wireless floor.

2. **Routing Physics Audit & Horizontal 4-Layer Island (`L12..L15` on `8 GB` M1 Air):**
   - Auditing `6,208` real tokens (`results/stage_v2_routing_physics_audit.json`) shows uniform vertical 64-slot load (`Gini = 0.0953`, same-slot stickiness `12.38%` vs `12.50%` uniform) and domain-shift barrier rebound when prose-calibrated expert subsets encounter math/code decode (`8.853 -> 15.344` barriers/tok; top-48 hit rate drops `87.06% -> 67.44%`).
   - Placing layers `L0..L11` (`9.7619 GiB` FP16) on the M5 Pro and offloading the complete 4-layer tail `L12..L15` (`256` experts in group-64 `Q4` via `fused_q4_neon.c` + FP16 attention/norms = `0.8995 GiB` weights, `1.1587 GiB` peak RSS) onto the `8 GB` M1 Air deterministically collapses wireless exposure from `16` trips and `514.5 KiB/tok` to **`1.000` RTT/tok and `4.020 KiB/tok` (`128.0x` wire reduction)**.
   - **Live Direct-LAN Wi-Fi Pass (`results/stage_v2_step2b_direct_lan_results.json`):** With P-core QoS pinning + background clock-keeper on M1 Air (`7.338 ms` 4-layer island compute), zero-copy expert weight views + MPS idle-gap warmer on M5 Pro, Arm A achieves **`45.284 ms/tok` median physical Wi-Fi decode (`22.083 tok/s`, `12.42x` speedup over Stage 3a, `76.0%` task accuracy, `+72.0` percentage points over a solo memory-capped `L0..L11` Pro)**.
   - **Exact Batch-Invariant `gamma = 6` Self-Draft Verification (Arm AB) & LAN-vs-WAN Crossover:** Fixed-order per-token accumulation (`FLAG_BATCH_INVARIANT_VERIFY=0x04`) eliminates floating-point reduction drift (`0.0` IEEE-754 batch diff, **`100.0%` exact 64-token greedy sequence parity** across `50/50` prompts), while asynchronous `6 B` `OP_PING` keepalives cut 802.11 power-save wake latency from `69.923 ms` to `13.799 ms/wave` (`0.3077` RTT/tok, `52.0x` trip cut vs Stage 3a). Because `1` LAN RTT (`7.382 ms`) is cheaper than `6` local draft passes (`76.544 ms/tok`), 1-RTT Arm A dominates on local Wi-Fi while Arm AB crosses over above **`RTT* ~ 52.11 ms`** (WAN links).

## Repository Layout

| Path | Description |
| :--- | :--- |
| `docs/` | Self-contained interactive GitHub Pages research post (`index.html`, `styles.css`, `app.js`, 4 standalone vector SVGs in `diagrams/`, `data/verified_metrics.json`, and `paper.pdf`) |
| `paper/moe_slot_swarm/` | 17-page LaTeX paper (`main.tex`, `main.pdf`, `references.bib`, `appendix_provenance_table.tex`, 5 vector figures in `figures/`, and deterministic asset generator `generate_paper_assets.py`) |
| `results/` | Committed empirical JSON, CSV, and Markdown artifacts backing every table and figure in the paper and interactive article (checksums audited in Appendix Table 12) |
| `fused_q4_neon.c` | Custom C/ARM64 NEON 4-bit symmetric group-64 SwiGLU expert MLP kernel (`vdotq_s32` / `vpaddlq_s16`) with multi-token batched verification and `FLAG_BATCH_INVARIANT_VERIFY` |
| `olmoe_swarm.py` | Stage 0 vertical 64-slot disaggregation harness, exact token-equivalence verifier, and binary TCP wire protocol |
| `moe_packet_codec.py`, `moe_stage1c_codecs.py`, `moe_stage1d_codecs.py` | Frozen rate-distortion codec suite (`armA2` `2,058 B` dynamic-gain `INT8`, Hadamard/DCT/PCA, Lloyd-Max LUT, Markov error feedback, frozen-backbone distillation) |
| `run_stage3a_*.{py,sh}` | Stage 3a Direct-LAN benchmark, paired-clock barrier DVFS profiler, and Step 1C local hybrid remediation drivers |
| `run_stage_v2_routing_physics_audit.py` | 6,208-token OLMoE routing physics, skew, co-activation, lookahead, and submodular mincut audit |
| `run_stage_v2_island_swarm.py`, `run_stage_v2_direct_lan.sh` | Stage v2 Horizontal 4-Layer Island worker/coordinator (`Arm A` 1-RTT + `Arm AB` batch-invariant `gamma=6` self-draft + `OP_PING` 802.11 PSM keepalive + `--self_test`) |

## Reproducing Paper Figures, Provenance Tables, and Site Assets

All paper figures, Appendix A provenance/checksum tables, and interactive site metrics are generated deterministically from `results/*.json`:

```bash
python3 paper/moe_slot_swarm/generate_paper_assets.py
python3 docs/generate_site_assets.py
```

To run the offline single-machine socketpair verification for the Stage v2 Horizontal 4-Layer Island (verifying `0.0` IEEE-754 batch invariance, `100.0%` Arm AB vs Arm A greedy sequence parity, and zero-`pickle` framing):

```bash
python3 run_stage_v2_island_swarm.py --self_test
```

To preview the interactive GitHub Pages article locally:

```bash
python3 -m http.server 8080 --directory docs
```

## License

Source code (`*.py`, `*.c`, `*.sh`) is licensed under the MIT License; the paper manuscript, vector diagrams, and interactive article (`paper/` and `docs/`) are licensed under CC BY 4.0. See [`LICENSE`](LICENSE).
