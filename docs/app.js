/* Interactive controllers for the Comm-First MoE Research Post
   All values strictly match docs/data/verified_metrics.json (zero invented figures). */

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

  // 2. Kohsuke-Ide Figure 3 Style: 5-Tab Headline Score & Latency Explorer
  const SCORE_TABS = {
    wifi_latency: {
      delta: "562.6 → 45.3 ms",
      title: "12.42× faster physical Direct-LAN Wi-Fi decode on the same two consumer Macs",
      subtitle: "Median decode latency (ms/token, n=50 deterministic greedy prompts, lower is faster). Dashed mark = 55.0 ms/tok pre-fixed Gate V2-4.",
      maxVal: 600,
      gateVal: 55.0,
      bars: [
        { label: "Stage 3a Direct-LAN FP16 (16 RTT)", val: 589.019, text: "589.0 ms", color: "#94a3b8" },
        { label: "Stage 3a Direct-LAN armA2 (16 RTT)", val: 562.644, text: "562.6 ms", color: "#dc2626" },
        { label: "Stage v2 Step 2 Arm AB (802.11 PSM)", val: 136.287, text: "136.3 ms", color: "#f59e0b" },
        { label: "Stage v2 Step 2 Arm A (DVFS idle)", val: 126.532, text: "126.5 ms", color: "#d97706" },
        { label: "Stage v2 Step 2B Arm AB (0.31 RTT)", val: 76.544, text: "76.54 ms", color: "#2563eb" },
        { label: "Stage v2 Step 2B FP16 Ctrl (n=20)", val: 55.588, text: "55.59 ms", color: "#64748b" },
        { label: "Stage v2 Step 2B Arm A (1.0 RTT)", val: 45.284, text: "45.28 ms ✓", color: "#0f766e" }
      ],
      note: "Source: results/stage_v2_step2b_direct_lan_results.json (md5: 6e3f15dd...) & results/stage3a_armA2_direct_lan_results.json. Pro 192.168.68.90 <-> Air 192.168.68.56:19610 (zero Tailscale, TCP OP_PING median 7.382 ms)."
    },
    wire_volume: {
      delta: "514.5 → 4.02 KiB",
      title: "128.0× smaller framed activation traffic per token across Wi-Fi",
      subtitle: "Framed KiB transmitted over the network per generated token (lower is better).",
      maxVal: 1050,
      gateVal: null,
      bars: [
        { label: "Stage 3a FP16 unicast64 (256 pkts)", val: 1026.0, text: "1,026.0 KiB", color: "#94a3b8" },
        { label: "Stage 3a armA2 unicast64 (256 pkts)", val: 514.5, text: "514.50 KiB", color: "#dc2626" },
        { label: "Stage 3a armA2 peer_dedup (live TCP)", val: 320.75, text: "320.75 KiB", color: "#d97706" },
        { label: "Stage v2 Arm AB γ=6 (wave per tok)", val: 10.47, text: "10.47 KiB", color: "#2563eb" },
        { label: "Stage v2 Arm A FP16 Control (2 pkts)", val: 8.016, text: "8.016 KiB", color: "#64748b" },
        { label: "Stage v2 Arm A armA2 (2 × 2,058 B)", val: 4.02, text: "4.020 KiB ✓", color: "#0f766e" }
      ],
      note: "Crossing horizontally between Layer 11 and Layer 12 ships one 2,048-d residual vector out and one back (2 × 2,058 B = 4,116 B = 4.020 KiB; live TCP 4.042 KiB/tok), eliminating 16 × top-8 scatter-gather."
    },
    weak_peer_gain: {
      delta: "4.0% → 76.0%",
      title: "The 8 GB M1 Air contributes +72.0 percentage points of task accuracy over memory-capped Solo Pro",
      subtitle: "50-prompt deterministic greedy benchmark accuracy (20 math, 15 code, 15 factual; Gate V2-3 floor = 73.0%).",
      maxVal: 100,
      gateVal: 73.0,
      bars: [
        { label: "Solo Pro Memory-Capped L0..L11 (No Air)", val: 4.0, text: "4.0% (2/50)", color: "#dc2626" },
        { label: "Unsharded Single-Host FP16 Reference", val: 74.0, text: "74.0%", color: "#64748b" },
        { label: "Stage 3a 2-Mac Direct-LAN (64 Slots)", val: 74.0, text: "74.0%", color: "#2563eb" },
        { label: "Stage v2 Step 2B Arm A (Pro + 8GB Air)", val: 76.0, text: "76.0% ✓", color: "#0f766e" },
        { label: "Stage v2 Step 2B Arm AB (γ=6 Verify)", val: 76.0, text: "76.0% ✓", color: "#0d9488" }
      ],
      note: "Air M1 holds all 256 experts of L12..L15 in 0.8995 GiB weights (1.1587 GiB peak RSS <= 1.50 GiB cap) and executes 32.0 active expert evaluations per token (341,120 expert calls served in the live run)."
    },
    batch_invariance: {
      delta: "84.0% → 100.0%",
      title: "FLAG_BATCH_INVARIANT_VERIFY eliminates FP16 batch rounding drift to literal IEEE-754 0.0",
      subtitle: "Exact 64-token greedy sequence parity of Arm AB (γ=6 wave verify) vs 1-token Arm A across n=50 prompts.",
      maxVal: 100,
      gateVal: 100.0,
      bars: [
        { label: "Step 2 Unremediated Arm AB (Seq Match)", val: 84.0, text: "84.0% FAIL", color: "#dc2626" },
        { label: "Step 2 Unremediated Arm AB (Tok Match)", val: 90.35, text: "90.35%", color: "#f59e0b" },
        { label: "Step 2B Offline Self-Test FP16 Parity", val: 100.0, text: "100.0% ✓", color: "#2563eb" },
        { label: "Step 2B Live LAN Arm AB (Seq Match)", val: 100.0, text: "100.0% (50/50)", color: "#0f766e" },
        { label: "Step 2B Live LAN Arm AB (Tok Match)", val: 100.0, text: "100.0% ✓", color: "#0d9488" }
      ],
      note: "Step-wise [1,1,d] RMSNorm/GQA/router + L2-sorted Q4 slot GEMV + fixed-order FP32 top-k sum cuts T=7 vs 7×T=1 max_abs_diff from 0.025562 to 0.0 while async 6-byte OP_PING cuts Wi-Fi wake from 69.92 ms to 13.80 ms/wave."
    },
    frozen_wall: {
      delta: "+0.31% vs +5.53%",
      title: "Across 70 frozen codecs, zero sub-2 KB (≤ 1,048 B) packets pass the +2.0% perplexity gate",
      subtitle: "WikiText-2 relative perplexity increase (%) vs uncompressed FP16 (13.32548 on 102,200 tokens; capped at 60% bar scale).",
      maxVal: 60,
      gateVal: 2.0,
      bars: [
        { label: "Locked armA2 INT8 + 2B Gain (2,058 B OOD)", val: 0.307, text: "+0.307% ✓", color: "#0f766e" },
        { label: "diag-C4 FP16 Disp + INT4 Comb (2,572 B)", val: 2.634, text: "+2.634%", color: "#0284c7" },
        { label: "Best ≤1 KB: 1d-1 Lloyd-Max 4b (1,040 B)", val: 5.525, text: "+5.525% KILL", color: "#d97706" },
        { label: "1-Layer K=1 L7 Distilled d=512 (528 B)", val: 6.10, text: "+6.100% KILL", color: "#ea580c" },
        { label: "diag-C3 INT3 Combine Cliff (2,444 B)", val: 11.682, text: "+11.682% KILL", color: "#dc2626" },
        { label: "diag-C2 INT2 Combine Cliff (2,316 B)", val: 51.994, text: "+51.994% BAN", color: "#991b1b" },
        { label: "armD4 E2E Distill Subspace d=1024 (1,048 B)", val: 60.0, text: "+143.81% DEAD", color: "#7f1d1d" }
      ],
      note: "Static INT8 without the 2-byte per-packet FP16 gain (armA1, 2,056 B) collapses to +1,479.15% PPL. Note: 2,058 B armA2 is standard 2.0× dynamic-gain INT8 wire quantization, not a compression breakthrough."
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
            ? `<div class="hbar-gate-line" style="left:${((cfg.gateVal / cfg.maxVal) * 100).toFixed(2)}%" title="Pre-fixed gate: ${cfg.gateVal}"></div>`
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
  renderScoreTab("wifi_latency");

  // 3. Widget 2: Step-by-Step Token Journey Simulator ("Click a step to play")
  const SIM_MODES = {
    arm_a: {
      steps: [
        {
          btn: "1. Pro L0..L11 Trunk",
          activeNode: "pro",
          cumMs: "30.63 ms",
          rtts: "0.000",
          wire: "0.00 KiB",
          clock: "MPS 250 µs Warm",
          packetText: "Local zero-copy FP16 (0 B copy)",
          narration: "Step 1 — Pro executes Layers 0..11 completely in-process using zero-copy slot-grouped FP16 views (8 B uint8 router indices, 0% network exposure on L0..L11). Total Pro in-loop time: 30.626 ms/tok."
        },
        {
          btn: "2. Send h12 (2,058 B)",
          activeNode: "wire_out",
          cumMs: "34.17 ms",
          rtts: "0.500",
          wire: "2.01 KiB",
          clock: "Both Clocks Hot",
          packetText: "h12 → 2,058 B armA2",
          narration: "Step 2 — At the L11→L12 boundary, Pro quantizes the single residual vector h12 into one 2,058-byte armA2 packet (3 TCP segments, zero raw text) and crosses Direct-LAN Wi-Fi once (~3.54 ms one-way)."
        },
        {
          btn: "3. Air L12..L15 C/NEON",
          activeNode: "air",
          cumMs: "41.51 ms",
          rtts: "0.500",
          wire: "2.01 KiB",
          clock: "P-Core QoS 0x21",
          packetText: "32 Q4 experts (0.068 ms/exp)",
          narration: "Step 3 — The 8 GB M1 Air runs all 4 layers L12..L15 locally (FP16 attention + local 4-layer KV cache + 32 active Q4 expert calls via fused_q4_neon.c with torch_threads=1 & P-core warmer) in 7.338 ms median (4.15× faster than unremediated 30.433 ms)."
        },
        {
          btn: "4. Return h15 & Commit",
          activeNode: "wire_back",
          cumMs: "45.28 ms",
          rtts: "1.000",
          wire: "4.02 KiB",
          clock: "22.08 tok/s PASS",
          packetText: "h15 ← 2,058 B armA2",
          narration: "Step 4 — Air returns h15 in one 2,058 B packet (~3.55 ms); Pro applies final RMSNorm + LM head while its 250 µs MPS keepwarm prevented GPU sleep during the 14.66 ms RPC. Final measured Wi-Fi decode: 45.284 ms/tok (12.42× faster than Stage 3a, PASS <= 55.0 ms)."
        }
      ]
    },
    arm_ab: {
      steps: [
        {
          btn: "1. γ=6 Self-Draft + h12 Cache",
          activeNode: "pro",
          cumMs: "50.17 ms/tok",
          rtts: "0.000",
          wire: "0.00 KiB",
          clock: "CPU Top-2 Draft",
          packetText: "6 draft tokens + cached h12",
          narration: "Step 1 — Pro drafts γ=6 candidate tokens using exact L0..L11 + a fast CPU-resident lite_q4_top2 tail (5.45 ms/step on CPU), reusing Phase A h12 states so L0..L11 never double-prefills. Because median acceptance is 48.41% (3.233 tok/wave), ~2.77 rejected L0..L11 passes cost 50.171 ms per verified token."
        },
        {
          btn: "2. Async 6-Byte OP_PING",
          activeNode: "wire_out",
          cumMs: "+0.007 ms",
          rtts: "Keepalive",
          wire: "+6 B × 3",
          clock: "802.11 PSM Awake!",
          packetText: "6 B OP_PING every 2 steps",
          narration: "Step 2 — Without traffic during the ~150 ms draft window, macOS puts the Wi-Fi radio into 802.11 Power Save Mode (69.923 ms wake penalty in Step 2!). Sending a non-blocking 6-byte OP_PING (7.3 µs) every 2 draft steps (1,927/1,927 drained) cuts exposed Wi-Fi wake 5.07× to 13.799 ms/wave."
        },
        {
          btn: "3. T=7 Batch-Invariant Wave",
          activeNode: "air",
          cumMs: "+43.89 ms/wave",
          rtts: "0.500/wave",
          wire: "14.07 KiB/wave",
          clock: "0.0 IEEE-754 Diff",
          packetText: "FLAG_BATCH_INVARIANT_VERIFY",
          narration: "Step 3 — Air verifies all T=7 candidate states in one wave (43.889 ms/wave = 13.58 ms/accepted tok). Step-wise [1,1,d] norms/GQA + L2-sorted Q4 slots + fixed-order FP32 reduction yields literal 0.0 drift vs T=1 and 100.0% exact 64-token greedy match (50/50 prompts)."
        },
        {
          btn: "4. Commit 3.23 Tokens/Wave",
          activeNode: "wire_back",
          cumMs: "76.54 ms/tok",
          rtts: "0.3077",
          wire: "10.47 KiB/tok",
          clock: "Wins > 52.1 ms WAN",
          packetText: "52.0× fewer trips vs Stage 3a",
          narration: "Step 4 — One round trip commits 3.233 median tokens (0.3077 RTT/tok overall, 52.0× fewer trips than Stage 3a). On 7.38 ms Wi-Fi, 1-RTT Arm A (45.28 ms) beats Arm AB (76.54 ms); above ~52.1 ms WAN RTT, Arm AB overtakes Arm A."
        }
      ]
    },
    stage3a: {
      steps: [
        {
          btn: "1. Layer l Router Scatter",
          activeNode: "pro",
          cumMs: "Layer 0 / 16",
          rtts: "1 / 15.17",
          wire: "32.1 KiB/layer",
          clock: "Unfused INT4 MPS",
          packetText: "Top-8 split across Pro & Air",
          narration: "Step 1 — In Stage 3a vertical sharding, router top-8 picks experts across both hosts on 94.8% of layers (same-slot vertical stickiness is 12.38% vs 12.50% random — zero locality)."
        },
        {
          btn: "2. Stop-and-Wait Wi-Fi Stall",
          activeNode: "wire_out",
          cumMs: "+7.69 ms × 16",
          rtts: "15.17 / tok",
          wire: "514.5 KiB/tok",
          clock: "Clocks Downscale!",
          packetText: "122.96 ms pure RTT floor",
          narration: "Step 2 — Synchronous dispatch-combine across 16 sequential layers creates a 122.96 ms/tok zero-compute Wi-Fi floor and forces 16 idle stalls per token."
        },
        {
          btn: "3. +332.3 ms DVFS Penalty",
          activeNode: "air",
          cumMs: "575.1 ms non-RTT",
          rtts: "15.17 / tok",
          wire: "514.5 KiB/tok",
          clock: "2.37× DVFS Slowdown",
          packetText: "Unfused dequant + cold clocks",
          narration: "Step 3 — Step 1 profiler proved that 18 ms stop-and-wait Wi-Fi gaps drop Apple Silicon clocks between every barrier, inflating non-RTT compute from 242.753 ms to 575.068 ms (+332.315 ms/tok DVFS tax)."
        },
        {
          btn: "4. 562.6 ms/tok Decode FAIL",
          activeNode: "wire_back",
          cumMs: "562.64 ms/tok",
          rtts: "15.172",
          wire: "514.50 KiB",
          clock: "FAIL > 79.96 ms",
          packetText: "74.0% acc, +8.02% @100Mbps",
          narration: "Step 4 — Accuracy passes (74.0%) and 100 Mbps throughput improves +8.017% over FP16, but latency hits 562.644 ms/tok decode (590.240 ms E2E) — proving trips and idle-sleep, not bytes or Tailscale, were the wall."
        }
      ]
    }
  };

  let currentMode = "arm_a";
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

  function stopAutoPlay() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
      if (playBtn) playBtn.textContent = "▶ Play steps";
    }
  }

  function renderSim() {
    const modeObj = SIM_MODES[currentMode];
    const step = modeObj.steps[currentStep];
    modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.simMode === currentMode));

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
      }, 2200);
    });
  }
  renderSim();

  // 4. Widget 3: 2,058 B Packet & Token-Inversion Inspector
  const PACKET_LAYERS = {
    L12_island: {
      hexHdr: "00 2A 00 1F 0C FF 08 00",
      hexGain: "35 1E",
      hexPayload: "7F E2 19 04 C8 3B F1 54 ... [2,048 int8 coords, d=2048] ... 11 A9",
      hdrExplain: "req_id=42, tok_pos=31, boundary=L12_enter, island=all_64_experts, dim=2048 (0 B UTF-8 text)",
      leakTitle: "Stage v2 Horizontal Island Boundary (Layer 12 Only)",
      leakBody: "Layers 0..11 have 0.0% wire exposure (executed inside Pro RAM). Only deeper contextualized state h12 crosses Wi-Fi once and h15 returns once. Deeper representations mix 12 layers of self-attention context (interpolation between L8 49.03% and L15 43.21% inversion), yet still leak ~10× above 4.3945% unigram chance — zero wire text is still NOT cryptographic privacy."
    },
    L0_entry: {
      hexHdr: "00 2A 00 1F 00 07 08 00",
      hexGain: "37 92",
      hexPayload: "6C 18 D4 7B 09 E1 43 9F ... [2,048 int8 coords, d=2048] ... 84 2D",
      hdrExplain: "req_id=42, tok_pos=31, layer_dir=L0_dispatch, slot_id=07, dim=2048 (Stage 3a vertical split)",
      leakTitle: "Layer 0 Entry Dispatch — 73.334% Exact Token Recovery (16.69× Unigram Chance!)",
      leakBody: "A 2-layer MLP trained on 16,384 disjoint packets recovers the exact originating BPE token ID (out of |V|=50,304) at 73.334% top-1 accuracy on 2,058 B armA2 — and 71.552% even on 1,040 B 4-bit Lloyd-Max LUT (arm1d_1) vs 4.3945% empirical unigram chance."
    },
    L8_mid: {
      hexHdr: "00 2A 00 1F 10 0B 08 00",
      hexGain: "36 04",
      hexPayload: "21 F4 58 9E 12 63 C7 0A ... [2,048 int8 coords, d=2048] ... 3E B1",
      hdrExplain: "req_id=42, tok_pos=31, layer_dir=L8_dispatch, slot_id=11, dim=2048",
      leakTitle: "Layer 8 Middle Dispatch — 49.030% Exact Token Recovery (Top-5: 55.499%)",
      leakBody: "After 8 attention blocks, contextual mixing lowers single-token inversion from 73.33% to 49.030% on armA2 (49.127% on 1,040 B 4-bit 1d-1), still 11.16× above 4.3945% unigram chance."
    },
    L15_final: {
      hexHdr: "00 2A 00 1F 1E 03 08 00",
      hexGain: "38 4A",
      hexPayload: "D9 31 7A 15 E6 4C 08 82 ... [2,048 int8 coords, d=2048] ... 57 C0",
      hdrExplain: "req_id=42, tok_pos=31, layer_dir=L15_dispatch, slot_id=03, dim=2048",
      leakTitle: "Layer 15 Final Dispatch — 43.207% Exact Token Recovery (Top-5: 51.904%)",
      leakBody: "Even at the deepest layer L15, an untrusted worker recovers exact input token IDs at 43.207% top-1 on armA2 (41.302% on 4-bit 1d-1). Never deploy unencrypted activation packets across untrusted internet peers for private prompts."
    }
  };

  const pktLayerBtns = Array.from(document.querySelectorAll("[data-pkt-layer]"));
  const hexHdrEl = document.getElementById("pkt-hex-hdr");
  const hexGainEl = document.getElementById("pkt-hex-gain");
  const hexPayEl = document.getElementById("pkt-hex-payload");
  const hdrExpEl = document.getElementById("pkt-hdr-explain");
  const leakTitleEl = document.getElementById("pkt-leak-title");
  const leakBodyEl = document.getElementById("pkt-leak-body");

  function renderPacketLayer(key) {
    const d = PACKET_LAYERS[key];
    if (!d) return;
    pktLayerBtns.forEach((b) => b.classList.toggle("active", b.dataset.pktLayer === key));
    if (hexHdrEl) hexHdrEl.textContent = d.hexHdr;
    if (hexGainEl) hexGainEl.textContent = d.hexGain;
    if (hexPayEl) hexPayEl.textContent = d.hexPayload;
    if (hdrExpEl) hdrExpEl.textContent = d.hdrExplain;
    if (leakTitleEl) leakTitleEl.textContent = d.leakTitle;
    if (leakBodyEl) leakBodyEl.textContent = d.leakBody;
  }

  pktLayerBtns.forEach((b) => {
    b.addEventListener("click", () => renderPacketLayer(b.dataset.pktLayer));
  });
  renderPacketLayer("L12_island");

  // 5. Widget 4: Interactive LAN-vs-WAN RTT Crossover Calculator
  // Grounded directly on Step 2B medians:
  // Arm A(RTT)  = 38.195 + 1.0000 * RTT  (at 7.089 ms exposed Wi-Fi -> 45.284 ms)
  // Arm AB(RTT) = 74.273 + 0.3077 * RTT  (at 7.382 ms TCP OP_PING   -> 76.544 ms)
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
    // At exact measured home Wi-Fi preset 7.382, display exact measured 45.284 ms & 76.544 ms
    const isMeasuredWifi = Math.abs(rtt - 7.38) < 0.06;
    const latA = isMeasuredWifi ? 45.284 : 38.195 + 1.0 * rtt;
    const latAB = isMeasuredWifi ? 76.544 : 74.273 + 0.3077 * rtt;
    const latS3a = 242.753 + 15.172 * rtt; // 16-layer vertical reference without DVFS, or >562ms with DVFS

    if (rttReadout) rttReadout.textContent = rtt.toFixed(1) + " ms";
    const scaleMax = 210.0;
    if (barArmA) barArmA.style.width = Math.min(100, (latA / scaleMax) * 100).toFixed(1) + "%";
    if (barArmAB) barArmAB.style.width = Math.min(100, (latAB / scaleMax) * 100).toFixed(1) + "%";
    if (valArmA) valArmA.textContent = latA.toFixed(2) + " ms/tok (" + (1000 / latA).toFixed(1) + " tok/s)";
    if (valArmAB) valArmAB.textContent = latAB.toFixed(2) + " ms/tok (" + (1000 / latAB).toFixed(1) + " tok/s)";
    if (valStage3a) valStage3a.textContent = (15.172 * rtt).toFixed(1) + " ms pure 16-hop RTT floor alone";

    if (xoverVerdict) {
      if (Math.abs(latA - latAB) < 1.2) {
        xoverVerdict.innerHTML =
          "<strong>Crossover Zone (~52.1 ms RTT):</strong> Arm A (1.000 RTT/tok) and lossless Arm AB (0.3077 RTT/tok) tie at ~90.3 ms/tok (~11.1 tok/s).";
      } else if (latA < latAB) {
        const diff = (latAB - latA).toFixed(1);
        xoverVerdict.innerHTML =
          `<strong>Arm A (1-RTT Horizontal Island) wins by ${diff} ms/tok:</strong> At ${rtt.toFixed(1)} ms RTT, 1 direct network trip is cheaper than running γ=6 local L0..L11 self-draft steps (${isMeasuredWifi ? "measured live on Direct-LAN Wi-Fi" : "modeled from Step 2B non-RTT floor"}).`;
      } else {
        const diff = (latA - latAB).toFixed(1);
        xoverVerdict.innerHTML =
          `<strong>Arm AB (γ=6 Batch-Invariant Wave) wins by ${diff} ms/tok:</strong> At ${rtt.toFixed(1)} ms WAN RTT, cutting trips 3.25× (0.3077 vs 1.000 RTT/tok) more than pays back the local Pro self-draft compute tax — with 100.0% exact greedy token parity.`;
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
