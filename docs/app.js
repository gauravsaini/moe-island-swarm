/* Interactive controllers for the Unified Feynman-Style Comm-First MoE Post
   Every single number comes verbatim from committed JSON artifacts in docs/data/verified_metrics.json. */

(function () {
  "use strict";

  // 1. Sticky Reading Progress & Active Section Highlighter
  const progressFill = document.getElementById("toc-progress-fill");
  const progressText = document.getElementById("toc-progress-pct");
  const tocLinks = Array.from(document.querySelectorAll(".toc-list a"));
  const sections = tocLinks
    .map((a) => document.querySelector(a.getAttribute("href")))
    .filter(Boolean);

  function updateScrollProgress() {
    const docEl = document.documentElement;
    const scrollTop = window.scrollY || docEl.scrollTop;
    const maxScroll = Math.max(1, docEl.scrollHeight - window.innerHeight);
    const pct = Math.min(100, Math.max(0, Math.round((scrollTop / maxScroll) * 100)));
    if (progressFill) progressFill.style.width = pct + "%";
    if (progressText) progressText.textContent = pct + "%";

    let activeIdx = 0;
    for (let i = 0; i < sections.length; i++) {
      const rect = sections[i].getBoundingClientRect();
      if (rect.top <= 140) activeIdx = i;
    }
    tocLinks.forEach((link, idx) => {
      link.classList.toggle("active", idx === activeIdx);
    });
  }
  window.addEventListener("scroll", updateScrollProgress, { passive: true });
  updateScrollProgress();

  // 2. Widget 1: 6-Tab Unified Scoreboard (Secret Language -> Cross-Family -> OPRF -> Wi-Fi Island -> 70-Arm Wall -> Exact Wave)
  const SCORE_TABS = {
    secret_lang: {
      delta: "98.2% vs 0.0% Shuffle",
      title: "Trained from birth, two models invent a real 256-byte secret language — while bolted-on Gemma-4 scores 0%",
      subtitle: "Exact Match (%) on strictly unseen English words (higher is better). Swapping in a random wrong partner (Shuffle) tests whether communication is real or fake.",
      maxVal: 100,
      gateVal: null,
      bars: [
        { label: "Frozen Gemma-4 Bolted Bridge (Mirage)", val: 0.2, text: "0.0% EM", color: "#dc2626" },
        { label: "Wrong Partner Control (Shuffle / Cut)", val: 0.2, text: "0.0% EM", color: "#991b1b" },
        { label: "From-Scratch 32-dim (256 B/tok!)", val: 92.19, text: "92.19% ✓", color: "#2563eb" },
        { label: "From-Scratch 64-dim (512 B/tok)", val: 98.44, text: "98.44% ✓", color: "#0d9488" },
        { label: "From-Scratch 128-dim (3-Seed Mean)", val: 98.18, text: "98.18% ✓", color: "#0f766e" },
        { label: "4 Parametric Brains → 1.5M Reader (6 KB)", val: 100.0, text: "100.0% ✓", color: "#065f46" }
      ],
      note: "Sources: litmus/results/J1_early_raw.json, scratch_moe/results/results.json, campaign/results/phase1.json, next_phase/results/exp1_param_specialized_moe.json. Zero router labels were given during training (λ_route = 0), yet Top-1 routing reached 99.2%–100.0%."
    },
    cross_family: {
      delta: "264 B · 0 Words",
      title: "A 4.13 MiB translator lets frozen Llama-3.2 and Qwen2.5 share a 2-hop thought in one 264-byte pass",
      subtitle: "Unseen HotpotQA multi-hop Exact Match (%, n=200 questions across 800 private shards; 100% base LLM weights frozen).",
      maxVal: 60,
      gateVal: 39.0,
      bars: [
        { label: "Shuffle Control (Wrong 264 B Packet)", val: 1.5, text: "1.5% EM", color: "#dc2626" },
        { label: "Old 6-Word Text Gossip (Qwen-0.5B→3B)", val: 16.5, text: "16.5%", color: "#94a3b8" },
        { label: "Cross-Tokenizer Llama-1B→Qwen-3B (264 B)", val: 24.5, text: "24.5% E2E", color: "#2563eb" },
        { label: "Decentralized Qwen-1.5B→3B (264 B E2E)", val: 30.0, text: "30.0% E2E", color: "#0284c7" },
        { label: "Fair Central BM25 RAG (Ships Raw Docs!)", val: 39.0, text: "39.0% RAG", color: "#d97706" },
        { label: "264 B Latent Bridge (Oracle Qwen-1.5B→3B)", val: 47.0, text: "47.0% ✓", color: "#0d9488" },
        { label: "264 B Latent Bridge (Oracle Qwen-0.5B→1.5B)", val: 48.5, text: "48.5% ✓", color: "#0f766e" }
      ],
      note: "Source: results/trained_comm_swarm_eval.json (md5: 15b1087b...). Dashed line = 39.0% fair centralized BM25 RAG (which uploads raw documents). Hop 1 runs in 1 forward pass (0 decoded words, 3.9×–4.9× faster than 6-word text) while local resident KV makes 4K-token CPU reads 21.6× faster."
    },
    privacy_oprf: {
      delta: "61.8% → 0.0% Leak",
      title: "Hiding raw English text is NOT privacy — real cryptography (Blind P-256 OPRF) stops dictionary theft",
      subtitle: "Fraction of private words or proper nouns recovered by a curious peer (% leaked — lower is safer!).",
      maxVal: 80,
      gateVal: null,
      bars: [
        { label: "Raw OLMoE Layer-0 Vector (2,058 B INT8)", val: 73.334, text: "73.3% leak!", color: "#991b1b" },
        { label: "Raw OLMoE Layer-0 Vector (1,040 B 4-bit)", val: 71.552, text: "71.6% leak!", color: "#dc2626" },
        { label: "Shared-Key HMAC Sketch (Insider, 665 ms)", val: 61.78, text: "61.8% leak!", color: "#ea580c" },
        { label: "Raw OLMoE Layer-15 Vector (Deepest Layer)", val: 43.207, text: "43.2% leak!", color: "#d97706" },
        { label: "Unigram Guessing Baseline (OLMoE Test)", val: 4.395, text: "4.39% base", color: "#64748b" },
        { label: "Per-Peer Blind NIST P-256 OPRF (Offline)", val: 0.3, text: "0.0% leak ✓", color: "#0f766e" }
      ],
      note: "Sources: results/trained_comm_swarm_eval.json (Gate 3, |V|=151,665) & results/stage1d_dir_asym_results.json (|V|=50,304). Both papers prove the same rule: vectors and shared-key hashes can be inverted; cryptographic blinding (74.7 ms, 528 B wire) is what actually protects discovery."
    },
    wifi_latency: {
      delta: "562.6 → 45.3 ms",
      title: "Talking once per word instead of 16 times makes two Macs 12.42× faster over home Wi-Fi",
      subtitle: "Live physical Direct-LAN Wi-Fi median decode time on frozen OLMoE-1B-7B (ms/word, n=50 prompts, lower is faster; dashed line = 55.0 ms goal).",
      maxVal: 600,
      gateVal: 55.0,
      bars: [
        { label: "16-Trip Vertical Slots (FP16 Wire)", val: 589.019, text: "589.0 ms", color: "#94a3b8" },
        { label: "16-Trip Vertical Slots (armA2 INT8)", val: 562.644, text: "562.6 ms", color: "#dc2626" },
        { label: "4-Layer Island Before Wakeups (6-Word)", val: 136.287, text: "136.3 ms", color: "#f59e0b" },
        { label: "4-Layer Island Before Wakeups (1-Trip)", val: 126.532, text: "126.5 ms", color: "#d97706" },
        { label: "Awake 6-Word Wave (0.31 RTT, WAN Mode)", val: 76.544, text: "76.54 ms", color: "#2563eb" },
        { label: "Awake 1-Trip Island (FP16 Wire Control)", val: 55.588, text: "55.59 ms", color: "#64748b" },
        { label: "Awake 1-Trip Island (2,058 B armA2)", val: 45.284, text: "45.28 ms ✓", color: "#0f766e" }
      ],
      note: "Source: results/stage_v2_step2b_direct_lan_results.json (md5: 6e3f15dd...). 32 GB M5 Pro + 8 GB M1 Air over home Wi-Fi (7.382 ms median ping, zero Tailscale). Adding the 8 GB Air lifts task accuracy from 4.0% (capped 12-layer Pro) to 76.0% (+72.0 points) at 22.08 words/sec."
    },
    frozen_wall: {
      delta: "0 / 70 Pass ≤ 1 KB",
      title: "You cannot bolt a sub-2 KB secret code onto an already-trained single-machine MoE",
      subtitle: "WikiText-2 perplexity damage (%) vs uncompressed FP16 on 102,200 tokens (lower is better; dashed line = +2.0% quality ceiling; bars capped at 60%).",
      maxVal: 60,
      gateVal: 2.0,
      bars: [
        { label: "2,058 B INT8 + 2 B Peak Gain (armA2 OOD)", val: 0.307, text: "+0.307% ✓", color: "#0f766e" },
        { label: "4-bit Return Only (2,572 B Avg Diagnostic)", val: 2.634, text: "+2.634%", color: "#0284c7" },
        { label: "Best ≤1 KB: 1,040 B Lloyd-Max 4b + Memory", val: 5.525, text: "+5.525% FAIL", color: "#d97706" },
        { label: "Squeeze Just 1 of 16 Layers (L7 to 528 B)", val: 6.10, text: "+6.100% FAIL", color: "#ea580c" },
        { label: "3-bit Return Cliff (Uniform INT3)", val: 11.682, text: "+11.682% FAIL", color: "#dc2626" },
        { label: "2-bit Return Breakdown (Uniform INT2)", val: 51.994, text: "+51.994% DEAD", color: "#991b1b" },
        { label: "Distilled 1,024-d Subspace (1,048 B)", val: 60.0, text: "+143.81% DEAD", color: "#7f1d1d" }
      ],
      note: "Source: results/frozen_codec_negative_curve.json (md5: 8f4f6cb5...). Compare this 0/70 wall against Tab 1 (where training a 256-byte bottleneck from birth hit 92.2%–98.2%!). A frozen MoE spreads meaning across all 2,048 wires; narrow bottlenecks must be learned from birth."
    },
    batch_invariance: {
      delta: "0.0 IEEE-754 Drift",
      title: "Locking floating-point addition order makes 6-word wave verification 100.0% identical to 1-word decoding",
      subtitle: "Exact 64-word greedy sequence match (%) of 6-word wave verification (Arm AB) vs 1-word decoding (Arm A) over 50 live Wi-Fi prompts.",
      maxVal: 100,
      gateVal: 100.0,
      bars: [
        { label: "Naive Batched FP16 Wave (Full 64-Word Seq)", val: 84.0, text: "84.0% DRIFT", color: "#dc2626" },
        { label: "Naive Batched FP16 Wave (Per-Word Match)", val: 90.35, text: "90.35%", color: "#f59e0b" },
        { label: "Locked Math Order (Offline Self-Test)", val: 100.0, text: "100.0% ✓", color: "#2563eb" },
        { label: "Locked Math Order (Live Wi-Fi 50/50 Seq)", val: 100.0, text: "100.0% (50/50)", color: "#0f766e" },
        { label: "Locked Math Order (Live Wi-Fi All Words)", val: 100.0, text: "100.0% ✓", color: "#0d9488" }
      ],
      note: "Sources: results/stage_v2_step2b_local_verify.json & results/stage_v2_step2b_direct_lan_results.json. Computers don't obey (a+b)+c = a+(b+c) in floating point. Forcing single-token addition order drives T=7 batch difference from 0.025562 to literal 0.0, while 6-byte OP_PING taps cut Wi-Fi sleep from 69.92 ms to 13.80 ms."
    }
  };

  const pillButtons = Array.from(document.querySelectorAll("[data-score-tab]"));
  const scoreDeltaEl = document.getElementById("score-delta");
  const scoreTitleEl = document.getElementById("score-title");
  const scoreSubEl = document.getElementById("score-subtitle");
  const scoreBarsEl = document.getElementById("score-bars");
  const scoreNoteEl = document.getElementById("score-note");

  function renderScoreTab(key) {
    const cfg = SCORE_TABS[key];
    if (!cfg || !scoreBarsEl) return;
    pillButtons.forEach((b) => b.classList.toggle("active", b.dataset.scoreTab === key));
    scoreDeltaEl.textContent = cfg.delta;
    scoreTitleEl.textContent = cfg.title;
    scoreSubEl.textContent = cfg.subtitle;
    scoreNoteEl.textContent = cfg.note;

    scoreBarsEl.innerHTML = cfg.bars
      .map((b) => {
        const pct = Math.min(100, Math.max(0.8, (b.val / cfg.maxVal) * 100)).toFixed(2);
        const gateHtml =
          cfg.gateVal !== null
            ? `<div class="hbar-gate-line" style="left:${((cfg.gateVal / cfg.maxVal) * 100).toFixed(2)}%" title="Reference mark: ${cfg.gateVal}"></div>`
            : "";
        return `
          <div class="hbar-row">
            <div class="hbar-label">${b.label}</div>
            <div class="hbar-track">
              <div class="hbar-fill" style="width:${pct}%;background:${b.color};"></div>
              ${gateHtml}
            </div>
            <div class="hbar-val">${b.text}</div>
          </div>`;
      })
      .join("");
  }

  pillButtons.forEach((btn) => {
    btn.addEventListener("click", () => renderScoreTab(btn.dataset.scoreTab));
  });
  renderScoreTab("secret_lang");

  // 3. Widget 2: 4-Mode Interactive Protocol Walkthrough (Plain Feynman Narration)
  const SIM_MODES = {
    swarm_264b: {
      leftTitle: "Sender Peer (Llama-3.2-1B / Qwen-0.5B)",
      leftSub: "Private Doc Stayed Home · Resident KV",
      leftMain: "1-Pass Pointer-Latent Head",
      leftFoot: "21.6× faster 4K CPU read · 0 words decoded",
      rightTitle: "Receiver Peer (Qwen2.5-3B · 151k Vocab)",
      rightSub: "Different Tokenizer · Resident KV Shards",
      rightMain: "Soft-Manifold Reader + VerifierHead",
      rightFoot: "4.13 MiB total adapters · 100% frozen LLMs",
      linkTitle: "Cross-Family Swarm (0 Raw Docs Shipped)",
      steps: [
        {
          btn: "1. Blind P-256 Wax Seal",
          activeNode: "wire_out",
          cumMs: "74.66 ms",
          rtts: "1 OPRF Round",
          wire: "528 Bytes",
          clock: "0.0% Offline Leak",
          packetText: "8 blinded curve points",
          narration: "Step 1 — Before asking anyone, we blind our search words on the NIST P-256 elliptic curve. Each peer stamps them with a private key that never leaves their laptop. Unlike a shared swarm password (which an insider broke in 0.67 s to read 61.8% of proper nouns), offline dictionary theft drops to 0.0%."
        },
        {
          btn: "2. Read Local Memory (1 Pass)",
          activeNode: "pro",
          cumMs: "32.9–49.7 ms",
          rtts: "0 Trips",
          wire: "0 Bytes",
          clock: "21.6× Resident KV",
          packetText: "0 English words generated",
          narration: "Step 2 — The peer holding Clue #1 (say, Llama-3.2-1B) already pre-read its private notes into RAM (21.6× faster than re-reading 4,096 tokens on CPU). Instead of slowly typing out a 6-to-20 word English summary, it runs ONE forward pass and points at the bridge concepts in 32.9–49.7 ms (3.9×–4.9× faster)."
        },
        {
          btn: "3. Ship 264-Byte Secret Vector",
          activeNode: "wire_out",
          cumMs: "+1 Hop",
          rtts: "Query Hop Only",
          wire: "264 Bytes",
          clock: "Vocab-Free Packet",
          packetText: "4 × 64 int8 + 4 × fp16",
          narration: "Step 3 — Only 264 bytes cross the wire: three 64-number surface-word pointer vectors plus one 64-number continuous summary. No raw document leaves the sender, and it doesn't matter that Llama (128,256 tokens) and Qwen (151,665 tokens) speak completely different token IDs."
        },
        {
          btn: "4. Top-3 On-Manifold Answer",
          activeNode: "air",
          cumMs: "283.4 ms med",
          rtts: "0 / output word",
          wire: "264 B Bridge",
          clock: "47–48.5% Oracle EM",
          packetText: "Beats 39% Central BM25!",
          narration: "Step 4 — Qwen2.5-3B lands those 264 bytes gently onto its own embedding table, checks the Top-3 candidate shards with a tiny VerifierHead, and writes the final answer with zero per-token network trips — beating old 6-word gossip (+24..+33 pts Hop-2 discovery) and beating 39.0% fair centralized BM25 RAG under oracle routing (47.0%–48.5% EM)."
        }
      ]
    },
    arm_a: {
      leftTitle: "MacBook Pro M5 (32 GB RAM)",
      leftSub: "Home Wi-Fi .90 · Main Laptop",
      leftMain: "Layers 0..11 Complete in FP16",
      leftFoot: "250 µs GPU Warmer · 0 B Weight Copy",
      rightTitle: "MacBook Air M1 (8 GB RAM)",
      rightSub: "Home Wi-Fi .56 · Helper Laptop",
      rightMain: "Layers 12..15 Island (256 Q4 Experts)",
      rightFoot: "0.068 ms/expert C/NEON · 1.16 GiB RAM",
      linkTitle: "Direct Home Wi-Fi (7.38 ms Ping)",
      steps: [
        {
          btn: "1. Pro Finishes 12 Layers Locally",
          activeNode: "pro",
          cumMs: "30.63 ms",
          rtts: "0.000",
          wire: "0.00 KiB",
          clock: "GPU Hot (0 B Copy)",
          packetText: "12 layers · 0 Wi-Fi packets",
          narration: "Step 1 — Inside one frozen sparse MoE (OLMoE-1B-7B), Pro runs Layers 0 through 11 completely in its own RAM using zero-copy expert views (we stopped PyTorch from copying 1.12 GiB of weights per word). Zero Wi-Fi trips happen during the first 75% of the model."
        },
        {
          btn: "2. Cross Wi-Fi Once (2,058 B)",
          activeNode: "wire_out",
          cumMs: "34.17 ms",
          rtts: "0.500",
          wire: "2.01 KiB",
          clock: "250 µs GPU Pulse",
          packetText: "h12 → 2,058 B INT8+gain",
          narration: "Step 2 — After Layer 11, Pro packs the 2,048-number thought vector into 2,058 bytes (INT8 + one 2-byte peak scale, +0.307% PPL) and sends it to the 8 GB Air. While Pro waits ~14.7 ms for Air, a tiny 250 µs GPU pulse keeps macOS from turning Pro's GPU clock down."
        },
        {
          btn: "3. 8 GB Air Runs 32 C/NEON Experts",
          activeNode: "air",
          cumMs: "41.51 ms",
          rtts: "0.500",
          wire: "2.01 KiB",
          clock: "P-Core Awake (7.34 ms)",
          packetText: "L12..L15 in 7.338 ms",
          narration: "Step 3 — The 8 GB M1 Air owns all 256 4-bit experts of Layers 12..15 (0.90 GiB weights, 1.16 GiB total RAM). Isolating threads and keeping its 4 fast Firestorm cores awake cuts Air's 4-layer work from 30.43 ms down to 7.338 ms (0.068 ms per expert in custom ARM C/NEON)."
        },
        {
          btn: "4. Return & Speak (45.28 ms!)",
          activeNode: "wire_back",
          cumMs: "45.28 ms",
          rtts: "1.000",
          wire: "4.02 KiB",
          clock: "22.08 words/s PASS",
          packetText: "12.42× faster than 16-trip!",
          narration: "Step 4 — Air sends back one 2,058-byte vector (4.02 KiB round trip — 128× less traffic than vertical sharding) and Pro picks the next word. Final live home Wi-Fi speed: 45.284 ms/word (22.08 words/s), jumping accuracy from 4.0% (capped Pro alone) to 76.0%."
        }
      ]
    },
    arm_ab: {
      leftTitle: "MacBook Pro M5 (32 GB RAM)",
      leftSub: "Guesses γ=6 Words Locally",
      leftMain: "L0..L11 + Fast CPU Top-2 Sketch",
      leftFoot: "Sends 6-Byte Wi-Fi Wakeup Pings",
      rightTitle: "MacBook Air M1 (8 GB RAM)",
      rightSub: "Checks All 7 Vectors in 1 Wave",
      rightMain: "Batch-Invariant L12..L15 Verify",
      rightFoot: "Literal 0.0 IEEE-754 Rounding Drift",
      linkTitle: "WAN Wave Mode (Wins Above 52.1 ms RTT)",
      steps: [
        {
          btn: "1. Pro Guesses 6 Words Ahead",
          activeNode: "pro",
          cumMs: "50.17 ms/kept",
          rtts: "0.000",
          wire: "0.00 KiB",
          clock: "5.45 ms CPU Tail",
          packetText: "6 guesses + cached h12",
          narration: "Step 1 — If the two Macs sit in different cities (say 85 ms internet ping), even 1 trip per word is too slow. So Pro guesses 6 words ahead locally using a lightweight 2-expert CPU sketch (5.45 ms/step) while saving the exact Layer-12 vectors so it never does L0..L11 twice."
        },
        {
          btn: "2. 6-Byte Tap Stops Wi-Fi Naps",
          activeNode: "wire_out",
          cumMs: "+0.007 ms",
          rtts: "Heartbeat",
          wire: "6 Bytes × 3",
          clock: "802.11 Radio Awake!",
          packetText: "69.9 ms → 13.8 ms wake",
          narration: "Step 2 — Funny hardware bug we caught: when Wi-Fi stays quiet for ~150 ms while Pro thinks, macOS puts the Wi-Fi radio into 802.11 Power Save sleep, adding a 69.9 ms wake-up lag! Tapping the socket with a 6-byte OP_PING every 2 guesses (7.3 µs) cut wave RTT 5.07× to 13.80 ms."
        },
        {
          btn: "3. Zero-Drift Wave Check on Air",
          activeNode: "air",
          cumMs: "43.89 ms/wave",
          rtts: "1 / wave",
          wire: "14.07 KiB/wave",
          clock: "0.0 IEEE-754 Diff",
          packetText: "50/50 exact sequences!",
          narration: "Step 3 — Air checks all 7 candidate vectors in one wave. Naive batching changed floating-point addition order and drifted on 16% of prompts (84% match). Locking step-wise addition order (FLAG_BATCH_INVARIANT_VERIFY) drove batch error from 0.025562 to literal 0.0 (100.0% exact match!)."
        },
        {
          btn: "4. Keep 3.23 Words per Trip",
          activeNode: "wire_back",
          cumMs: "76.54 ms (LAN)",
          rtts: "0.3077 / word",
          wire: "10.47 KiB/word",
          clock: "Wins > 52.1 ms WAN",
          packetText: "52× fewer trips vs 16-hop",
          narration: "Step 4 — One network trip now produces 3.233 verified words on average (0.3077 trips/word — 52× fewer trips than Stage 3a!). On 7.4 ms living-room Wi-Fi, 1 simple trip (45.3 ms) is still faster than ~2.77 discarded 12-layer guesses (76.5 ms), but past 52.1 ms WAN latency, 6-word waves win."
        }
      ]
    },
    stage3a: {
      leftTitle: "MacBook Pro M5 (32 GB RAM)",
      leftSub: "Trunk + 48 Vertical Expert Slots",
      leftMain: "Stops at Every Layer L0..L15",
      leftFoot: "Drops Clock Speed While Waiting!",
      rightTitle: "MacBook Air M1 (8 GB RAM)",
      rightSub: "16 Vertical Expert Slots (0..15)",
      rightMain: "Called on 15.17 of 16 Layers",
      rightFoot: "0.77 GiB INT4 Weights",
      linkTitle: "16 Sequential Wi-Fi Stops per Word",
      steps: [
        {
          btn: "1. Router Scatters Every Layer",
          activeNode: "pro",
          cumMs: "Layer 0 of 16",
          rtts: "1 of 15.17",
          wire: "32.1 KiB/layer",
          clock: "Coin-Flip Locality",
          packetText: "94.8% of layers hit Air",
          narration: "Step 1 — When you slice 64 experts vertically across two laptops (48 on Pro, 16 on Air), OLMoE picks 8 experts per layer almost uniformly (vertical stickiness is 12.38% vs 12.50% coin flip). So 94.8% of layers need at least one expert sitting over on the Air."
        },
        {
          btn: "2. 16 Wi-Fi Round-Trip Stalls",
          activeNode: "wire_out",
          cumMs: "+122.96 ms",
          rtts: "15.17 / word",
          wire: "514.5 KiB/word",
          clock: "Speed-of-Light Floor",
          packetText: "16 × ~7.7 ms = 123 ms",
          narration: "Step 2 — Because Layer 1 cannot start until Layer 0's experts come back, the two laptops play ping-pong over Wi-Fi ~16 times for every single word. Even if both computers were infinitely fast, 16 Wi-Fi hops alone burn ~123 ms per word."
        },
        {
          btn: "3. Chips Fall Asleep (+332 ms!)",
          activeNode: "air",
          cumMs: "+332.3 ms sleep",
          rtts: "15.17 / word",
          wire: "514.5 KiB/word",
          clock: "2.37× Clock Slowdown",
          packetText: "DVFS downclocks 16×/word",
          narration: "Step 3 — Here was the shocker from our zero-network clock replay: pausing 18 ms between layers tricks Apple Silicon power management into thinking work is over. Both chips downclock 16 times per word, inflating compute from 242.8 ms to 575.1 ms (+332.3 ms of pure grogginess)."
        },
        {
          btn: "4. 562.6 ms/word Traffic Jam",
          activeNode: "wire_back",
          cumMs: "562.64 ms/word",
          rtts: "15.172",
          wire: "514.50 KiB",
          clock: "1.8 words/s (Too Slow)",
          packetText: "Proved trips > bytes!",
          narration: "Step 4 — Accuracy is fine (74.0%), Tailscale wasn't the culprit (only 4.6% difference), and INT8 packing took just 1.1 ms. The bottleneck was structural: you cannot stop 16 times per word over Wi-Fi. That failure led directly to the 1-trip Horizontal Island."
        }
      ]
    }
  };

  let currentMode = "swarm_264b";
  let currentStep = 0;
  let playTimer = null;

  const modeBtns = Array.from(document.querySelectorAll("[data-sim-mode]"));
  const stepPillsBox = document.getElementById("sim-step-pills");
  const playBtn = document.getElementById("sim-play-btn");
  const statMs = document.getElementById("sim-stat-ms");
  const statRtt = document.getElementById("sim-stat-rtt");
  const statWire = document.getElementById("sim-stat-wire");
  const statClock = document.getElementById("sim-stat-clock");
  const narrationEl = document.getElementById("sim-narration");
  const svgProBox = document.getElementById("svg-sim-pro");
  const svgAirBox = document.getElementById("svg-sim-air");
  const svgWireOut = document.getElementById("svg-sim-wire-out");
  const svgWireBack = document.getElementById("svg-sim-wire-back");
  const svgPacketLabel = document.getElementById("svg-sim-pkt-text");

  const svgLeftTitle = document.getElementById("svg-left-title");
  const svgLeftSub = document.getElementById("svg-left-sub");
  const svgLeftMain = document.getElementById("svg-left-main");
  const svgLeftFoot = document.getElementById("svg-left-foot");
  const svgRightTitle = document.getElementById("svg-right-title");
  const svgRightSub = document.getElementById("svg-right-sub");
  const svgRightMain = document.getElementById("svg-right-main");
  const svgRightFoot = document.getElementById("svg-right-foot");
  const svgLinkTitle = document.getElementById("svg-link-title");

  function stopAutoPlay() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
      if (playBtn) playBtn.textContent = "▶ Auto-play steps";
    }
  }

  function renderSim() {
    const modeObj = SIM_MODES[currentMode];
    const step = modeObj.steps[currentStep];
    modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.simMode === currentMode));

    if (svgLeftTitle) svgLeftTitle.textContent = modeObj.leftTitle;
    if (svgLeftSub) svgLeftSub.textContent = modeObj.leftSub;
    if (svgLeftMain) svgLeftMain.textContent = modeObj.leftMain;
    if (svgLeftFoot) svgLeftFoot.textContent = modeObj.leftFoot;
    if (svgRightTitle) svgRightTitle.textContent = modeObj.rightTitle;
    if (svgRightSub) svgRightSub.textContent = modeObj.rightSub;
    if (svgRightMain) svgRightMain.textContent = modeObj.rightMain;
    if (svgRightFoot) svgRightFoot.textContent = modeObj.rightFoot;
    if (svgLinkTitle) svgLinkTitle.textContent = modeObj.linkTitle;

    if (stepPillsBox) {
      stepPillsBox.innerHTML = modeObj.steps
        .map(
          (s, i) =>
            `<button type="button" class="step-pill ${i === currentStep ? "active" : ""}" data-step-idx="${i}">${s.btn}</button>`
        )
        .join("");
      Array.from(stepPillsBox.querySelectorAll("[data-step-idx]")).forEach((el) => {
        el.addEventListener("click", () => {
          stopAutoPlay();
          currentStep = Number(el.dataset.stepIdx);
          renderSim();
        });
      });
    }

    if (statMs) statMs.textContent = step.cumMs;
    if (statRtt) statRtt.textContent = step.rtts;
    if (statWire) statWire.textContent = step.wire;
    if (statClock) statClock.textContent = step.clock;
    if (narrationEl) narrationEl.textContent = step.narration;
    if (svgPacketLabel) svgPacketLabel.textContent = step.packetText;

    const hiPro = step.activeNode === "pro";
    const hiAir = step.activeNode === "air";
    const hiOut = step.activeNode === "wire_out";
    const hiBack = step.activeNode === "wire_back";

    if (svgProBox) {
      svgProBox.setAttribute("stroke", hiPro ? "#1d5ca8" : "#cbd5e1");
      svgProBox.setAttribute("stroke-width", hiPro ? "3" : "1.5");
      svgProBox.setAttribute("fill", hiPro ? "#eef5fc" : "#ffffff");
    }
    if (svgAirBox) {
      svgAirBox.setAttribute("stroke", hiAir ? "#0f766e" : "#cbd5e1");
      svgAirBox.setAttribute("stroke-width", hiAir ? "3" : "1.5");
      svgAirBox.setAttribute("fill", hiAir ? "#ecfbf8" : "#ffffff");
    }
    if (svgWireOut) {
      svgWireOut.setAttribute("stroke", hiOut ? "#d97706" : "#94a3b8");
      svgWireOut.setAttribute("stroke-width", hiOut ? "3.4" : "1.8");
    }
    if (svgWireBack) {
      svgWireBack.setAttribute("stroke", hiBack ? "#0f766e" : "#94a3b8");
      svgWireBack.setAttribute("stroke-width", hiBack ? "3.4" : "1.8");
    }
  }

  modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      stopAutoPlay();
      currentMode = btn.dataset.simMode;
      currentStep = 0;
      renderSim();
    });
  });

  if (playBtn) {
    playBtn.addEventListener("click", () => {
      if (playTimer) {
        stopAutoPlay();
        return;
      }
      playBtn.textContent = "⏸ Pause";
      playTimer = setInterval(() => {
        currentStep = (currentStep + 1) % SIM_MODES[currentMode].steps.length;
        renderSim();
      }, 2500);
    });
  }
  renderSim();

  // 4. Widget 3: Unified Wire Packet & Privacy Inspector (OPRF + 264 B Latent vs 2,058 B OLMoE Vectors)
  const PACKET_LAYERS = {
    oprf_264b: {
      bannerTitle: "264-Byte Cross-Family Thought Packet + 528-Byte Blind P-256 OPRF Discovery",
      seg1Bytes: "Discovery (528 B)",
      seg1Name: "Blind P-256 Points",
      seg1Desc: "8 × 33 B SEC1 curve points out & back (k_peer stays home)",
      seg2Bytes: "Scales (8 B)",
      seg2Name: "4 × FP16 Gains",
      seg2Desc: "One dynamic scale per 64-d slot",
      seg3Bytes: "Payload (256 B)",
      seg3Name: "4 × int8[64] Pointer-Latent Slots",
      seg3Desc: "3 JL word-anchor pointers + 1 neural summary · 0 decode steps",
      hexHdr: "02 7B 91 ... [33 B SEC1 P-256 point r·H(w)]",
      hexGain: "39 04 38 C2 37 8E 3A 10",
      hexPayload: "54 E1 09 7C ... [256 int8 numbers = 4×64d bridge] ... 2B D4",
      hdrExplain: "OP_OPRF_QUERY (blinded curve point) + OP_LATENT_HOP1 (264 B Llama-1B → Qwen-3B packet, 0 B raw doc)",
      boxSafe: true,
      leakTitle: "Cryptographic Discovery Privacy: 0.0% Offline Insider Dictionary Leak (vs 61.8% With Shared HMAC!)",
      leakBody: "When swarm peers shared one symmetric HMAC key (k_swarm), an insider hashed all 151,665 Qwen tokens in 665 ms and read 58.2%–61.8% of proper nouns (60% of gold answers). With Per-Peer Blind NIST P-256 OPRF (RFC 9497), each laptop keeps its own unshared scalar k_p: the querier blinds the word, the peer multiplies on the curve without seeing the word, and offline dictionary theft drops to 0.0% in 74.7 ms."
    },
    L12_island: {
      bannerTitle: "2,058-Byte OLMoE Island Packet = 8 B Header + 2 B FP16 Peak Gain + 2,048 B INT8 State",
      seg1Bytes: "Bytes 0..7 (8 B)",
      seg1Name: "!HHBBH Header",
      seg1Desc: "req_id, tok_pos, boundary=L12, dim=2048",
      seg2Bytes: "Bytes 8..9 (2 B)",
      seg2Name: "FP16 Peak Gain γ",
      seg2Desc: "Fixes +1,479% spike clipping down to +0.307%",
      seg3Bytes: "Bytes 10..2057 (2,048 B)",
      seg3Name: "int8[2048] Residual Vector",
      seg3Desc: "round((x / s_rms) / γ) ∈ [−127, +127] · packs in 1.12 ms",
      hexHdr: "00 2A 00 1F 0C FF 08 00",
      hexGain: "35 1E",
      hexPayload: "7F E2 19 04 C8 3B F1 54 ... [2,048 int8 coords, d=2048] ... 11 A9",
      hdrExplain: "req_id=42, tok_pos=31, boundary=L12_enter, island=all_64_experts, dim=2048 (0 B UTF-8 text)",
      boxSafe: false,
      leakTitle: "Horizontal Island Boundary (Layer 12 Only) — ~10× Above Chance Token Leakage",
      leakBody: "Layers 0..11 never touch Wi-Fi (0.0% wire exposure). Only Layer 12's vector goes out and Layer 15's comes back. Twelve layers of attention blur single-word identity compared to Layer 0, yet a simple neural probe still guesses exact words ~43%–49% of the time (vs 4.39% unigram guessing). Fine on your own two laptops at home — NOT encrypted for strangers on the internet!"
    },
    L0_entry: {
      bannerTitle: "2,058-Byte OLMoE Layer-0 Dispatch Packet (Vertical Slot Split)",
      seg1Bytes: "Bytes 0..7 (8 B)",
      seg1Name: "!HHBBH Header",
      seg1Desc: "req_id, tok_pos, layer=L0, slot_id=07",
      seg2Bytes: "Bytes 8..9 (2 B)",
      seg2Name: "FP16 Peak Gain γ",
      seg2Desc: "Per-packet spike scale",
      seg3Bytes: "Bytes 10..2057 (2,048 B)",
      seg3Name: "int8[2048] Layer-0 State",
      seg3Desc: "Barely mixed after 1 attention block!",
      hexHdr: "00 2A 00 1F 00 07 08 00",
      hexGain: "37 92",
      hexPayload: "6C 18 D4 7B 09 E1 43 9F ... [2,048 int8 coords, d=2048] ... 84 2D",
      hdrExplain: "req_id=42, tok_pos=31, layer_dir=L0_dispatch, slot_id=07, dim=2048 (Stage 3a vertical split)",
      boxSafe: false,
      leakTitle: "Layer 0 Entry Vector — 73.334% Exact Word Theft Out of 50,304 Words!",
      leakBody: "Don't let 'no English text on the wire' fool you. A tiny 2-layer neural probe trained on 16,384 separate packets reads back the exact input BPE token ID 73.334% of the time on 2,058 B armA2 — and 71.552% even when crushed to 4-bit (1,040 B arm1d_1), compared to 4.3945% unigram chance."
    },
    L15_final: {
      bannerTitle: "2,058-Byte OLMoE Layer-15 Final Dispatch Packet",
      seg1Bytes: "Bytes 0..7 (8 B)",
      seg1Name: "!HHBBH Header",
      seg1Desc: "req_id, tok_pos, layer=L15, slot_id=03",
      seg2Bytes: "Bytes 8..9 (2 B)",
      seg2Name: "FP16 Peak Gain γ",
      seg2Desc: "Per-packet spike scale",
      seg3Bytes: "Bytes 10..2057 (2,048 B)",
      seg3Name: "int8[2048] Deepest State",
      seg3Desc: "After 16 layers of context mixing",
      hexHdr: "00 2A 00 1F 1E 03 08 00",
      hexGain: "38 4A",
      hexPayload: "D9 31 7A 15 E6 4C 08 82 ... [2,048 int8 coords, d=2048] ... 57 C0",
      hdrExplain: "req_id=42, tok_pos=31, layer_dir=L15_dispatch, slot_id=03, dim=2048",
      boxSafe: false,
      leakTitle: "Even at Layer 15, 43.207% of Exact Input Words Are Still Readable",
      leakBody: "Sixteen layers of attention mix surrounding words in, yet 43.207% of exact input tokens (51.904% Top-5; 41.302% on 4-bit) can still be inverted from the raw vector. Lesson across both papers: vectors save bandwidth and compute; only real cryptography protects secrets."
    }
  };

  const pktLayerBtns = Array.from(document.querySelectorAll("[data-pkt-layer]"));
  const pktBannerTitle = document.getElementById("pkt-banner-title");
  const seg1B = document.getElementById("seg1-bytes");
  const seg1N = document.getElementById("seg1-name");
  const seg1D = document.getElementById("seg1-desc");
  const seg2B = document.getElementById("seg2-bytes");
  const seg2N = document.getElementById("seg2-name");
  const seg2D = document.getElementById("seg2-desc");
  const seg3B = document.getElementById("seg3-bytes");
  const seg3N = document.getElementById("seg3-name");
  const seg3D = document.getElementById("seg3-desc");
  const hexHdrEl = document.getElementById("pkt-hex-hdr");
  const hexGainEl = document.getElementById("pkt-hex-gain");
  const hexPayEl = document.getElementById("pkt-hex-payload");
  const hdrExpEl = document.getElementById("pkt-hdr-explain");
  const leakBoxEl = document.getElementById("pkt-leak-box");
  const leakTitleEl = document.getElementById("pkt-leak-title");
  const leakBodyEl = document.getElementById("pkt-leak-body");

  function renderPacketLayer(key) {
    const d = PACKET_LAYERS[key];
    if (!d) return;
    pktLayerBtns.forEach((b) => b.classList.toggle("active", b.dataset.pktLayer === key));
    if (pktBannerTitle) pktBannerTitle.textContent = d.bannerTitle;
    if (seg1B) seg1B.textContent = d.seg1Bytes;
    if (seg1N) seg1N.textContent = d.seg1Name;
    if (seg1D) seg1D.textContent = d.seg1Desc;
    if (seg2B) seg2B.textContent = d.seg2Bytes;
    if (seg2N) seg2N.textContent = d.seg2Name;
    if (seg2D) seg2D.textContent = d.seg2Desc;
    if (seg3B) seg3B.textContent = d.seg3Bytes;
    if (seg3N) seg3N.textContent = d.seg3Name;
    if (seg3D) seg3D.textContent = d.seg3Desc;
    if (hexHdrEl) hexHdrEl.textContent = d.hexHdr;
    if (hexGainEl) hexGainEl.textContent = d.hexGain;
    if (hexPayEl) hexPayEl.textContent = d.hexPayload;
    if (hdrExpEl) hdrExpEl.textContent = d.hdrExplain;
    if (leakTitleEl) {
      leakTitleEl.textContent = d.leakTitle;
      leakTitleEl.style.color = d.boxSafe ? "#065f46" : "#b91c1c";
    }
    if (leakBodyEl) {
      leakBodyEl.textContent = d.leakBody;
      leakBodyEl.style.color = d.boxSafe ? "#064e3b" : "#7f1d1d";
    }
    if (leakBoxEl) {
      leakBoxEl.style.background = d.boxSafe ? "#ecfdf5" : "#fef1f1";
      leakBoxEl.style.borderColor = d.boxSafe ? "#6ee7b7" : "#fecaca";
    }
  }

  pktLayerBtns.forEach((b) => {
    b.addEventListener("click", () => renderPacketLayer(b.dataset.pktLayer));
  });
  renderPacketLayer("oprf_264b");

  // 5. Widget 4: Interactive LAN-vs-WAN RTT Crossover Calculator
  const rttSlider = document.getElementById("rtt-slider");
  const rttReadout = document.getElementById("rtt-val-label");
  const barArmA = document.getElementById("xover-bar-a");
  const barArmAB = document.getElementById("xover-bar-ab");
  const valArmA = document.getElementById("xover-val-a");
  const valArmAB = document.getElementById("xover-val-ab");
  const valStage3a = document.getElementById("xover-val-s3a");
  const xoverVerdict = document.getElementById("xover-verdict");
  const presetBtns = Array.from(document.querySelectorAll("[data-rtt-preset]"));

  function updateCrossover(rttRaw) {
    const rtt = parseFloat(rttRaw);
    const isMeasuredWifi = Math.abs(rtt - 7.38) < 0.06;
    const latA = isMeasuredWifi ? 45.284 : 38.195 + 1.0 * rtt;
    const latAB = isMeasuredWifi ? 76.544 : 74.273 + 0.3077 * rtt;

    if (rttReadout) rttReadout.textContent = rtt.toFixed(1) + " ms";
    const scaleMax = 210.0;
    if (barArmA) barArmA.style.width = Math.min(100, (latA / scaleMax) * 100).toFixed(1) + "%";
    if (barArmAB) barArmAB.style.width = Math.min(100, (latAB / scaleMax) * 100).toFixed(1) + "%";
    if (valArmA) valArmA.textContent = latA.toFixed(2) + " ms/word (" + (1000 / latA).toFixed(1) + " tok/s)";
    if (valArmAB) valArmAB.textContent = latAB.toFixed(2) + " ms/word (" + (1000 / latAB).toFixed(1) + " tok/s)";
    if (valStage3a) valStage3a.textContent = (15.172 * rtt).toFixed(1) + " ms in empty 16-trip flight time alone";

    if (xoverVerdict) {
      if (Math.abs(latA - latAB) < 1.2) {
        xoverVerdict.innerHTML =
          "<strong>Dead Heat (~52.1 ms Ping):</strong> 1-trip islands and 6-word lossless waves tie at ~90.3 ms/word (~11.1 words/s).";
      } else if (latA < latAB) {
        const diff = (latAB - latA).toFixed(1);
        xoverVerdict.innerHTML =
          `<strong>1-Trip Island (Arm A) wins by ${diff} ms/word:</strong> At ${rtt.toFixed(1)} ms ping, walking across the room once is cheaper than guessing 6 words locally and throwing ~2.77 guesses away (${isMeasuredWifi ? "measured live on home Wi-Fi" : "from Step 2B compute medians"}).`;
      } else {
        const diff = (latA - latAB).toFixed(1);
        xoverVerdict.innerHTML =
          `<strong>6-Word Wave (Arm AB) wins by ${diff} ms/word:</strong> At ${rtt.toFixed(1)} ms internet ping, crossing the network 0.31 times per word instead of 1.00 time more than pays back local guessing — with zero change to the output words.`;
      }
    }
  }

  if (rttSlider) {
    rttSlider.addEventListener("input", (e) => updateCrossover(e.target.value));
    presetBtns.forEach((b) => {
      b.addEventListener("click", () => {
        rttSlider.value = b.dataset.rttPreset;
        updateCrossover(b.dataset.rttPreset);
      });
    });
    updateCrossover(7.38);
  }

  // 6. Copy BibTeX button
  const copyBtn = document.getElementById("copy-bibtex-btn");
  const bibPre = document.getElementById("bibtex-block");
  if (copyBtn && bibPre) {
    copyBtn.addEventListener("click", () => {
      navigator.clipboard.writeText(bibPre.textContent.trim()).then(() => {
        const prev = copyBtn.textContent;
        copyBtn.textContent = "Copied ✓";
        setTimeout(() => {
          copyBtn.textContent = prev;
        }, 1800);
      });
    });
  }
})();
