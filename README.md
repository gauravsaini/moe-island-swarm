# The Forward Pass Is a Communication Protocol

**Communication-First Mixture of Experts: Why Distributed Intelligence Must Grow Around Narrow Latent Messages—Not Be Bolted Onto Single-Machine Models**

**Author:** Gaurav Saini (Independent Researcher)

- **Interactive Research Post (GitHub Pages `/docs`):** [`docs/index.html`](docs/index.html)
- **Paper I — Decentralized Knowledge Swarm & Blind-OPRF Latent Protocol (PDF):** [`docs/swarm-paper.pdf`](docs/swarm-paper.pdf)
- **Paper II — Why Communication Cannot Be Bolted Onto Frozen MoEs (PDF):** [`docs/paper.pdf`](docs/paper.pdf) · LaTeX source in [`paper/moe_slot_swarm/main.tex`](paper/moe_slot_swarm/main.tex)
- **Verified Empirical Artifacts & MD5 Manifest:** [`docs/data/verified_metrics.json`](docs/data/verified_metrics.json) · [`results/`](results/)

## The Architectural Premise

Every major Transformer and Mixture-of-Experts (MoE) system today begins from a single-machine illusion: design one monolithic brain assuming infinite local memory bandwidth, then try to bolt distribution onto it later—either shipping raw private documents into a central server (RAG) or stopping at every layer to spray megabytes of activations across `All-to-All` collectives.

**Communication-First Mixture of Experts** inverts that foundation: **distribution is the premise, and the forward pass itself is a communication protocol.** Separate experts and models keep their weights and private memory at home; local versus remote is just an address; and intelligence happens by exchanging tiny learned latent messages (`0` raw English words shipped).

Across two companion studies, every experiment points to two plain physical laws:

### 1. The Doorway Law (Bandwidth): Narrow Secret Languages Must Be Grown—or Spoken at Thought Boundaries—Never Sawed Into Frozen Plumbing

- **First, don't fool yourself (`Shuffle` control):** When we bolted a vector bridge onto frozen `Gemma-4-E2B`, cross-entropy dropped by `−6.84 nats` (`Link − Cut`). Swapping in a random wrong partner (`Shuffle`) gave almost the exact same drop (`Link − Shuffle = −0.019 nats`, `0.0%` Exact Match)—`99.7%` was generic bias knob-turning, not reading! Every experiment after was tested against a shuffled partner.
- **Born with it (`256 bytes/token` from scratch):** Putting remote-KV reading *inside* attention heads from step zero (with zero routing supervision, `λ_route = 0`) grew a genuine secret language: **`98.18 ± 0.97%` unseen-word Exact Match** at 128-dim and **`92.19%` at 32-dim (`256 B/tok`)** versus **`0.00%` on `Shuffle`**, with `99.2%–100%` self-learned routing, `99.74%` local refusal when outside help wasn't needed, zero-shot scaling from `N=4` to `N=8` peers, and `100.0%` accuracy across four pure parameter-specialized brains (`0` text documents, `6.0 KB`/query).
- **Between strangers (`Llama-3.2` ↔ `Qwen2.5` in `264 bytes`, `0` words spoken):** Holding `100%` of base LLM weights frozen and training just **`4.13 MiB`** of total adapters across four models, a weak peer pins private notes in resident local KV caches (**`21.6×` faster** `4,096`-token CPU reads) and fires a **`264-byte` pointer-latent packet** in **one forward pass (`0` decoded words, `3.9×–4.9×` faster than 6-word text)** across incompatible tokenizers—lifting Hop-2 discovery `+24` to `+33` points (`59.0%–65.0%` on `800` HotpotQA shards) and reaching **`47.0%–48.5%` oracle Exact Match** (beating `39.0%` fair centralized BM25 RAG while shipping `0` raw documents).
- **Why you cannot bolt it inside an existing single-machine MoE (`0 / 70` below `2 KB`):** When we tried `70` ways to squeeze internal `4,104-byte` expert packets inside frozen `OLMoE-1B-7B` (`16` layers × `64` experts, top-`8`) below `2 KB` (`≤ 1,048 B`), **every single one broke our `≤ +2.0%` perplexity limit** (`+5.525%` best 4-bit at `1,040 B`; `+11.682%` at 3-bit; `+143.8%` on distilled subspaces; `+6.10%` squeezing even 1 of 16 layers). Only `2,058 B` (`INT8` + one `2-byte` dynamic peak scale, `armA2`) holds `+0.307%` OOD perplexity.

### 2. The Crosswalk Law (Latency) & Real Privacy: Trips and Sleeping Chips Beat Bytes—and Vectors Are Not Encryption

- **Why 16 Wi-Fi stops crawl (`562.6 ms/word`):** Splitting `64` vertical logical expert slots across a `32 GB` M5 MacBook Pro (`48` slots) and an `8 GB` M1 MacBook Air (`16` slots = `256` `4-bit` experts, *64 logical slots on 2 laptops, never 64 physical machines*) preserves `74.0%` accuracy, but stops for Wi-Fi on `15.17` of `16` layers (`12.38%` vertical repeat rate = `12.50%` coin flip; prose-tuned min-cuts snap back from `8.85` to `15.34` trips as soon as you type Python or math). Worse, every `7 ms` Wi-Fi wait lulls Apple Silicon into battery-saving clock sleep (**`+332.3 ms/word` DVFS penalty**).
- **Talk once per word & keep silicon awake (`45.284 ms/word` = `22.08 words/s` on Home Wi-Fi):** Giving the `8 GB` Air a complete **4-layer Horizontal Island (`L12..L15`, all `256` `Q4` experts in `0.068 ms/expert` custom ARM C/NEON `fused_q4_neon.c`, `0.90 GiB` weights, `1.16 GiB` peak RAM)** while Pro runs `L0..L11` in zero-copy `FP16` with P-core/MPS clock-keepers collapses network traffic **`128.0×`** (`514.5 → 4.02 KiB/word`) and crossings to **`1.000` trip/word**—running **`12.42×` faster (`45.284 ms/word`)** on live home Wi-Fi (`+72.0` points over a solo memory-capped `L0..L11` Pro).
- **Zero-drift `γ = 6` WAN waves (`52.1 ms` crossover):** Locking floating-point addition order (`FLAG_BATCH_INVARIANT_VERIFY`) drives 7-token batched verification drift from `0.0256` (`84.0%` sequence match) to **literal IEEE-754 `0.0` (`50/50 = 100.0%` identical 64-word sequences)**, while `6-byte` `OP_PING` heartbeats stop macOS Wi-Fi from taking `70 ms` 802.11 power-save naps (`69.92 → 13.80 ms/wave`, `0.3077` trips/word, overtaking 1-trip islands past **`~52.1 ms` WAN RTT**).
- **Why "no English text" needs real cryptography:** Shared-key swarm HMAC tags let an insider hash `151,665` words in **`665 ms`** and steal **`58.2%–61.8%`** of proper nouns, while raw `OLMoE` hidden vectors leak **`73.3%`** (`L0`) to **`43.2%`** (`L15`) of exact `50,304`-vocab tokens. Replacing shared keys with **Per-Peer Blind NIST P-256 DH-OPRF (`RFC 9497`)** cuts offline insider dictionary theft to **`0.0%`** in `74.7 ms` (`528 B` wire).

## Reproduce Figures, Offline Self-Tests & Local Site Preview

```bash
python3 paper/moe_slot_swarm/generate_paper_assets.py
python3 docs/generate_site_assets.py
python3 run_stage_v2_island_swarm.py --self_test
python3 -m http.server 8080 --directory docs
```

## License

Source code (`*.py`, `*.c`, `*.sh`) is licensed under MIT; papers, diagrams, and the interactive article (`paper/` and `docs/`) are licensed under CC BY 4.0. See [`LICENSE`](LICENSE).
