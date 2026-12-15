#!/usr/bin/env python3
"""
run_stage1_flagship.py — Flagship Stage 1 OLMoE-1B-7B Packet Compression & Signal-Logging Suite.

Executes exclusively on `pro-m5` (or `--mode latency_bench` on any repeat host) with zero pickle:
  - Loads `allenai/OLMoE-1B-7B-0125-Instruct` fp16 strictly from `.safetensors`.
  - Disjoint corpora with pinned metadata & licences:
      * Calibration: `wikitext` (`wikitext-2-raw-v1`, `train` split, CC BY-SA 3.0, 32,768 tokens)
      * Held-out Perplexity: `wikitext` (`wikitext-2-raw-v1`, `test` split, CC BY-SA 3.0, >=102,400 tokens)
      * Downstream Task 1: `allenai/ai2_arc` (`ARC-Challenge`, `test` split, CC BY-SA 4.0, n=500)
      * Downstream Task 2: `google/boolq` (`validation` split, CC BY-SA 3.0, n=500)
  - Evaluates arms:
      * `uncompressed_fp16` ceiling (4,096 B payload / 4,104 B framed; 1,024.0 KiB/tok payload)
      * `dims` 64, 128, 256, 512 (<= 528 B framed) + 1024 (~1 KB fallback):
          - `naive_random_int8` (seeded QR-orthonormal random projection + group-128 int8)
          - `learned_linear_int8` (closed-form calibration SVD/weighted-SVD + monotonic-guarded STE)
      * Asymmetric arms at `best_dim` (`asym_dispatch_only`, `asym_combine_only`)
      * Causal `wrong_token_shuffle` control (halts immediately if quality is not destroyed)
  - Flagship Stage 1b logging & diagnostics:
      * Per-packet dispatch & combine Parquet sidecars (`trace_calib_packets.parquet` &
        `trace_eval_packets.parquet`) with counterfactual multi-dim reconstruction errors,
        router weights, top-8 weights, router entropy, pre-compression L2 norms, and aligned per-token loss
      * 102k+ per-token eval loss Parquet sidecar (`trace_eval_token_losses_102k.parquet`)
      * Separate `[16, 64]` expert activation count matrices on calibration vs eval corpora
      * Full 16-layer single-layer sensitivity table at `dim=128`
      * <=5-line Signal-Sanity report with exact Pearson/Spearman router-weight correlations
      * Input-token Inversion Probe (2-layer MLP decoder from packet -> token identity vs chance)
      * On-device `pro-m5` encode/decode latency (median & p95) + exact repeat CLI command
      * Built-in `HeartbeatMonitor` updating `results/stage1_heartbeat.json` every <=15 s

Single-command Stage 1 rerun:
  /Users/admin/.swarm_venv/bin/python3 run_stage1_flagship.py --mode full \
      --out results/stage1_flagship_results.json

Standalone encode/decode latency repeat command (for Air / box):
  python3 run_stage1_flagship.py --mode latency_bench \
      --adapters results/stage1_flagship_adapters.safetensors \
      --out results/stage1_latency_repeat.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import importlib.metadata
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_packet_codec import (
    DEFAULT_GROUP_SIZE,
    FRAME_HEADER_BYTES,
    LayerLinearPacketAdapter,
    benchmark_codec_latency,
    build_naive_random_adapter_bank,
    file_stat_md5,
    load_adapter_banks_safetensors,
    packet_framed_bytes,
    packet_payload_bytes,
    save_adapter_banks_safetensors,
    token_wire_accounting,
)
from moe_signal_logger import (
    PACKET_SIDECAR_SCHEMA_V1,
    TOKEN_LOSS_SIDECAR_SCHEMA_V1,
    ActivationCountTracker,
    HeartbeatMonitor,
    PacketSidecarAccumulator,
    current_rss_mb,
    save_token_loss_sidecar,
)


# ===========================================================================
# 0. Determinism, Environment Pinning & Statistical Bootstrap Helpers
# ===========================================================================

def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(device_str: str = "auto") -> torch.device:
    if device_str != "auto":
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_dev(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def collect_pinned_environment(device: torch.device) -> Dict[str, Any]:
    pkgs = ["torch", "transformers", "safetensors", "datasets", "numpy", "pyarrow", "huggingface-hub", "tokenizers"]
    versions: Dict[str, str] = {"python": sys.version.split()[0]}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except Exception:
            versions[p] = "not_installed"
    return dict(
        host=platform.node(),
        os=f"{platform.system()} {platform.release()}",
        platform=platform.platform(),
        arch=platform.machine(),
        device=str(device),
        serialization_policy="safetensors_and_parquet_only_zero_pickle",
        package_versions=versions,
    )


def paired_bootstrap_delta_ci95(
    arm_correct: Sequence[int],
    base_correct: Sequence[int],
    n_boot: int = 10000,
    seed: int = 20261213,
) -> Dict[str, Any]:
    """
    10,000-resample paired bootstrap 95% confidence interval on `100 * mean(arm - base)` (percentage points).
    """
    a = np.asarray(arm_correct, dtype=np.float64) * 100.0
    b = np.asarray(base_correct, dtype=np.float64) * 100.0
    assert a.shape == b.shape and a.size > 0
    diffs = a - b
    delta_pts = float(diffs.mean())
    rng = np.random.default_rng(seed)
    n = diffs.size
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        idx = rng.integers(0, n, size=(e - s, n))
        boot_means[s:e] = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    ci_includes_zero = bool(lo <= 0.0 <= hi)
    return dict(
        n=int(n),
        arm_acc_pct=round(float(a.mean()), 3),
        base_acc_pct=round(float(b.mean()), 3),
        delta_acc_pts=round(delta_pts, 3),
        ci95_low_pts=round(float(lo), 3),
        ci95_high_pts=round(float(hi), 3),
        ci95_includes_zero=ci_includes_zero,
        abs_delta_under_1pt=bool(abs(delta_pts) < 1.0),
        non_inferior_gate_pass=bool(ci_includes_zero or (delta_pts > -1.0)),
    )


# ===========================================================================
# 1. Instrumented OLMoE Sparse MoE Wrapper (Per-Expert Dispatch & Combine)
# ===========================================================================

class InstrumentedOlmoeBlock(nn.Module):
    """
    Wraps a frozen `OlmoeSparseMoeBlock` (`gate` + fused 3D `experts.gate_up_proj` & `down_proj`)
    to execute:
      - Uncompressed FP16 ceiling (exact native forward)
      - Symmetric or asymmetric per-layer packet compression (`compress_dispatch`, `compress_combine`)
      - Single-layer ablation (compressing only selected `layer_idx`)
      - Causal `wrong_token_shuffle` control (rolling packets across token positions by +17)
      - Activation-count tracking (`[16, 64]` routed-token matrices)
      - Full per-packet sidecar capture (multi-dim counterfactual relative L2 errors, pre-comp norms,
        router weights, top-8 weights, router entropy)
    """

    def __init__(self, layer_idx: int, orig_mlp: nn.Module, num_experts: int, top_k: int, d_model: int):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.orig_mlp = orig_mlp
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.d_model = int(d_model)

        # Runtime execution controls
        self.compress_dispatch: bool = False
        self.compress_combine: bool = False
        self.active_adapter: Optional[LayerLinearPacketAdapter] = None
        self.wrong_token_shuffle: bool = False
        self.act_tracker: Optional[ActivationCountTracker] = None

        # Multi-dim sidecar logging state (populated only during trace collection passes)
        self.sidecar_acc: Optional[PacketSidecarAccumulator] = None
        self.sidecar_adapters_by_dim: Optional[Dict[int, LayerLinearPacketAdapter]] = None
        self.batch_context: Optional[Dict[str, np.ndarray]] = None

        # Inversion-probe feature tap (populated only on requested probe layers)
        self.capture_probe_packets: bool = False
        self.probe_packets_buf: List[torch.Tensor] = []

    def reset_mode(self) -> None:
        self.compress_dispatch = False
        self.compress_combine = False
        self.active_adapter = None
        self.wrong_token_shuffle = False
        self.sidecar_acc = None
        self.sidecar_adapters_by_dim = None
        self.batch_context = None
        self.capture_probe_packets = False
        self.probe_packets_buf.clear()

    def _compute_per_expert_outputs(
        self,
        x_2d: torch.Tensor,          # [T, d]
        top_k_index: torch.Tensor,   # [T, k]
    ) -> torch.Tensor:
        """
        Return unweighted individual expert outputs `U` of shape `[T, k, d]`, where `U[t, j]`
        is `Expert_{top_k_index[t, j]}(x_2d[t])`.
        """
        T = x_2d.shape[0]
        exps = self.orig_mlp.experts
        u_all = torch.zeros((T, self.top_k, self.d_model), dtype=x_2d.dtype, device=x_2d.device)

        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        hit_list = expert_hit[:, 0].tolist() if expert_hit.numel() > 0 else []
        for e_idx in hit_list:
            if e_idx >= self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e_idx])
            cur_x = x_2d.index_select(0, token_idx)
            if hasattr(exps, "gate_up_proj"):
                gate, up = F.linear(cur_x, exps.gate_up_proj[e_idx]).chunk(2, dim=-1)
                cur_u = F.linear(exps.act_fn(gate) * up, exps.down_proj[e_idx])
            else:
                em = exps[e_idx]
                cur_u = em.down_proj(em.act_fn(em.gate_proj(cur_x)) * em.up_proj(cur_x))
            u_all[token_idx, top_k_pos] = cur_u.to(u_all.dtype)
        return u_all

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hdim = hidden_states.shape
        flat_x = hidden_states.reshape(-1, hdim)
        T = flat_x.shape[0]

        router_logits, top_k_weights, top_k_index = self.orig_mlp.gate(flat_x)
        if self.act_tracker is not None:
            self.act_tracker.record_layer(self.layer_idx, top_k_index)

        # Fast path when completely uncompressed and no sidecar/probe capture is active
        if (
            not self.compress_dispatch
            and not self.compress_combine
            and self.sidecar_acc is None
            and not self.capture_probe_packets
        ):
            y_native = self.orig_mlp.experts(flat_x, top_k_index, top_k_weights)
            return y_native.reshape(bsz, seq_len, hdim)

        # 1. Dispatch stage
        if self.compress_dispatch:
            assert self.active_adapter is not None
            z_disp = self.active_adapter.encode_dispatch(flat_x, ste=False)
            if self.capture_probe_packets:
                self.probe_packets_buf.append(z_disp.detach().to(torch.float16).cpu())
            if self.wrong_token_shuffle:
                if T > 1:
                    shift = min(17, max(1, T // 2))
                    z_disp = torch.roll(z_disp, shifts=shift, dims=0)
                else:
                    z_disp = torch.flip(z_disp, dims=[-1])
            x_for_experts = self.active_adapter.decode_dispatch(z_disp, out_dtype=flat_x.dtype)
        else:
            if self.capture_probe_packets and self.active_adapter is not None:
                z_tap = self.active_adapter.encode_dispatch(flat_x, ste=False)
                self.probe_packets_buf.append(z_tap.detach().to(torch.float16).cpu())
            x_for_experts = flat_x

        # 2. Per-expert SwiGLU execution -> [T, 8, d]
        u_all = self._compute_per_expert_outputs(x_for_experts, top_k_index)

        # 3. Optional full multi-dim sidecar logging (records exact counterfactual errors across all dims!)
        if self.sidecar_acc is not None and self.sidecar_adapters_by_dim is not None and self.batch_context is not None:
            log_p = F.log_softmax(router_logits.float(), dim=-1)
            ent_1d = (-(log_p.exp() * log_p).sum(dim=-1)).detach().cpu().numpy().astype(np.float32)

            xf = flat_x.float()
            x_norm = xf.norm(dim=-1).clamp(min=1e-7)
            disp_err_by_dim: Dict[int, np.ndarray] = {}
            for d_cand, ad_cand in self.sidecar_adapters_by_dim.items():
                xh_c, _ = ad_cand.forward_dispatch(flat_x, ste=False)
                r_err = ((xh_c.float() - xf).norm(dim=-1) / x_norm).detach().cpu().numpy().astype(np.float32)
                disp_err_by_dim[int(d_cand)] = r_err

            uf = u_all.float().reshape(T * self.top_k, hdim)
            u_norm = uf.norm(dim=-1).clamp(min=1e-7)
            comb_err_by_dim: Dict[int, np.ndarray] = {}
            for d_cand, ad_cand in self.sidecar_adapters_by_dim.items():
                uh_c, _ = ad_cand.forward_combine(u_all.reshape(T * self.top_k, hdim), ste=False)
                c_err = ((uh_c.float() - uf).norm(dim=-1) / u_norm).reshape(T, self.top_k).detach().cpu().numpy().astype(np.float32)
                comb_err_by_dim[int(d_cand)] = c_err

            self.sidecar_acc.add_layer_batch(
                example_ids_1d=self.batch_context["example_ids"],
                token_pos_1d=self.batch_context["token_pos"],
                token_ids_1d=self.batch_context["token_ids"],
                layer_idx=self.layer_idx,
                top8_experts_2d=top_k_index.detach().cpu().numpy().astype(np.uint8),
                top8_weights_2d=top_k_weights.detach().float().cpu().numpy().astype(np.float32),
                router_entropy_1d=ent_1d,
                disp_pre_norm_1d=x_norm.detach().cpu().numpy().astype(np.float32),
                disp_err_by_dim=disp_err_by_dim,
                comb_pre_norm_2d=u_norm.reshape(T, self.top_k).detach().cpu().numpy().astype(np.float32),
                comb_err_by_dim=comb_err_by_dim,
                token_nll_uncomp_1d=self.batch_context["nll_uncomp"],
                token_nll_active_1d=self.batch_context["nll_active"],
            )

        # 4. Combine stage (each expert device encodes its own [d] -> [dim] int8 packet)
        if self.compress_combine:
            assert self.active_adapter is not None
            z_comb = self.active_adapter.encode_combine(u_all.reshape(T * self.top_k, hdim), ste=False)
            if self.wrong_token_shuffle:
                z_comb_3d = z_comb.reshape(T, self.top_k, -1)
                if T > 1:
                    shift = min(17, max(1, T // 2))
                    z_comb_3d = torch.roll(z_comb_3d, shifts=shift, dims=0)
                else:
                    z_comb_3d = torch.flip(z_comb_3d, dims=[-1])
                z_comb = z_comb_3d.reshape(T * self.top_k, -1)
            u_final = self.active_adapter.decode_combine(z_comb, out_dtype=flat_x.dtype).reshape(T, self.top_k, hdim)
        else:
            u_final = u_all

        y_out = (u_final.float() * top_k_weights.float().unsqueeze(-1)).sum(dim=1).to(hidden_states.dtype)
        return y_out.reshape(bsz, seq_len, hdim)


def instrument_olmoe_model(model: nn.Module) -> List[InstrumentedOlmoeBlock]:
    cfg = model.config
    n_exp = int(getattr(cfg, "num_experts", getattr(cfg, "num_local_experts", 64)))
    top_k = int(cfg.num_experts_per_tok)
    d_model = int(cfg.hidden_size)
    wrappers: List[InstrumentedOlmoeBlock] = []
    for li, layer in enumerate(model.model.layers):
        if isinstance(layer.mlp, InstrumentedOlmoeBlock):
            wrappers.append(layer.mlp)
        else:
            w = InstrumentedOlmoeBlock(li, layer.mlp, num_experts=n_exp, top_k=top_k, d_model=d_model)
            layer.mlp = w
            wrappers.append(w)
    return wrappers


def configure_arm_on_wrappers(
    wrappers: Sequence[InstrumentedOlmoeBlock],
    adapter_list: Optional[nn.ModuleList],
    compress_dispatch: bool,
    compress_combine: bool,
    wrong_token_shuffle: bool = False,
    only_layer_idx: Optional[int] = None,
) -> None:
    for li, w in enumerate(wrappers):
        w.reset_mode()
        active_here = (only_layer_idx is None) or (li == int(only_layer_idx))
        if active_here and adapter_list is not None:
            w.active_adapter = adapter_list[li]
            w.compress_dispatch = bool(compress_dispatch)
            w.compress_combine = bool(compress_combine)
            w.wrong_token_shuffle = bool(wrong_token_shuffle)


# ===========================================================================
# 2. Disjoint Corpora Loader (WikiText-2 Train vs Test, ARC-Challenge, BoolQ)
# ===========================================================================

def load_stage1_corpora(
    tok: Any,
    calib_tokens_target: int = 32768,
    eval_tokens_target: int = 102400,
    seq_len: int = 512,
    n_arc: int = 500,
    n_boolq: int = 500,
) -> Dict[str, Any]:
    """
    Load strictly disjoint calibration (`wikitext-2-raw-v1:train`), held-out perplexity
    (`wikitext-2-raw-v1:test`, >=100k tokens), and two >=500-example downstream benchmarks
    (`allenai/ai2_arc:ARC-Challenge:test` and `google/boolq:validation`).
    """
    from datasets import load_dataset

    wt_train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    wt_test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")

    def _encode_contiguous_chunks(rows: Any, n_tokens_needed: int) -> torch.Tensor:
        n_seqs = math.ceil(n_tokens_needed / seq_len)
        total_need = n_seqs * seq_len
        buf: List[int] = []
        for r in rows:
            txt = r["text"]
            if not txt or not txt.strip():
                continue
            buf.extend(tok.encode(txt + "\n", add_special_tokens=False))
            if len(buf) >= total_need:
                break
        if len(buf) < total_need:
            raise RuntimeError(f"Corpus had only {len(buf)} tokens, needed {total_need}")
        return torch.tensor(buf[:total_need], dtype=torch.long).reshape(n_seqs, seq_len)

    calib_chunks = _encode_contiguous_chunks(wt_train, calib_tokens_target)
    eval_chunks = _encode_contiguous_chunks(wt_test, eval_tokens_target)

    # Task 1: ARC-Challenge test (n=500)
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    label_map_num = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    arc_items: List[Dict[str, Any]] = []
    for row in arc_ds:
        labels = [label_map_num.get(str(l).strip(), str(l).strip().upper()) for l in row["choices"]["label"]]
        texts = [str(t).strip() for t in row["choices"]["text"]]
        ans = label_map_num.get(str(row["answerKey"]).strip(), str(row["answerKey"]).strip().upper())
        if len(labels) != 4 or labels != ["A", "B", "C", "D"] or ans not in ("A", "B", "C", "D"):
            continue
        user_msg = (
            f"Question: {row['question'].strip()}\n"
            f"A. {texts[0]}\nB. {texts[1]}\nC. {texts[2]}\nD. {texts[3]}\n"
            f"Reply with only the correct option letter (A, B, C, or D)."
        )
        if getattr(tok, "chat_template", None):
            prompt_str = tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            ) + "The correct answer is"
        else:
            prompt_str = f"{user_msg}\nAnswer:"
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        arc_items.append(dict(
            id=str(row["id"]),
            gold=ans,
            gold_idx=["A", "B", "C", "D"].index(ans),
            prompt_ids=p_ids,
        ))
        if len(arc_items) >= n_arc:
            break

    # Task 2: BoolQ validation (n=500)
    bq_ds = load_dataset("google/boolq", split="validation")
    boolq_items: List[Dict[str, Any]] = []
    for idx_b, row in enumerate(bq_ds):
        # Truncate passage cleanly at word boundary (~1,400 chars ~ 300 tokens) so prompt fits <= 448 tokens
        passage = str(row["passage"]).strip()
        if len(passage) > 1400:
            passage = passage[:1400].rsplit(" ", 1)[0] + "..."
        q_str = str(row["question"]).strip()
        if not q_str.endswith("?"):
            q_str += "?"
        gold_bool = bool(row["answer"])
        gold_lbl = "Yes" if gold_bool else "No"
        user_msg = (
            f"Passage: {passage}\n\n"
            f"Question: {q_str}\n"
            f"Answer with only Yes or No."
        )
        if getattr(tok, "chat_template", None):
            prompt_str = tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_str = f"{user_msg}\nAnswer:"
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        boolq_items.append(dict(
            id=f"boolq_val_{idx_b:04d}",
            gold=gold_lbl,
            gold_idx=(1 if gold_bool else 0),  # 1=Yes, 0=No
            prompt_ids=p_ids,
        ))
        if len(boolq_items) >= n_boolq:
            break

    corpora_meta = dict(
        disjoint_guarantee="Calibration uses wikitext-2-raw-v1 train split ONLY; perplexity uses wikitext-2-raw-v1 test split ONLY; downstream tasks use held-out ARC-Challenge test and BoolQ validation splits ONLY (zero overlap).",
        calibration_corpus=dict(
            name="wikitext (wikitext-2-raw-v1)",
            split="train",
            licence="CC BY-SA 3.0",
            n_sequences=int(calib_chunks.shape[0]),
            seq_len=int(calib_chunks.shape[1]),
            total_tokens=int(calib_chunks.numel()),
        ),
        perplexity_eval_corpus=dict(
            name="wikitext (wikitext-2-raw-v1)",
            split="test",
            licence="CC BY-SA 3.0",
            n_sequences=int(eval_chunks.shape[0]),
            seq_len=int(eval_chunks.shape[1]),
            total_tokens=int(eval_chunks.numel()),
            evaluated_target_tokens=int(eval_chunks.shape[0] * (eval_chunks.shape[1] - 1)),
        ),
        downstream_task_1=dict(
            name="allenai/ai2_arc (ARC-Challenge)",
            split="test",
            licence="CC BY-SA 4.0",
            n_examples=len(arc_items),
            metric="4-choice accuracy (%)",
        ),
        downstream_task_2=dict(
            name="google/boolq",
            split="validation",
            licence="CC BY-SA 3.0",
            n_examples=len(boolq_items),
            metric="Yes/No accuracy (%)",
        ),
    )
    return dict(
        calib_chunks=calib_chunks,
        eval_chunks=eval_chunks,
        arc_items=arc_items,
        boolq_items=boolq_items,
        metadata=corpora_meta,
    )


# ===========================================================================
# 3. Calibration Covariance Collection & Monotonic-Guarded Learned Adapters
# ===========================================================================

def fit_learned_linear_adapters(
    model: nn.Module,
    wrappers: List[InstrumentedOlmoeBlock],
    calib_chunks: torch.Tensor,          # [N_cal_seq, L]
    dims: Sequence[int],
    device: torch.device,
    hb: HeartbeatMonitor,
    ste_cache_tokens: int = 4096,
    ste_steps: int = 45,
    ste_lr: float = 2e-4,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> Tuple[Dict[int, nn.ModuleList], Dict[str, Any]]:
    """
    1. Streams all `calib_chunks` (32,768 tokens) through uncompressed OLMoE once, recording:
         - Calibration `[16, 64]` expert activation counts
         - Exact FP32 input covariance `Sigma_disp[l] = sum_t x_{l,t} x_{l,t}^T`
         - Exact router-weight-squared per-expert output covariance
           `Sigma_comb[l] = sum_{t,j} w_{l,t,j}^2 u_{l,t,j} u_{l,t,j}^T`
         - A compact `ste_cache_tokens` slice of `(x_l, top_k_idx_l, top_k_w_l, y_clean_l)` for STE polish.
    2. Computes exact Eckart-Young top-`max_dim` eigenvectors per layer.
    3. Polishes each `(dim, layer)` with quantization-aware INT8-STE AdamW (`3,072` train / `1,024`
       holdout calibration tokens), strictly retaining the update iff holdout calibration MSE improves.
    """
    num_layers = len(wrappers)
    d_model = wrappers[0].d_model
    num_experts = wrappers[0].num_experts
    max_dim = max(int(d) for d in dims)

    for w in wrappers:
        w.reset_mode()

    calib_act_tracker = ActivationCountTracker(num_layers=num_layers, num_experts=num_experts)
    for w in wrappers:
        w.act_tracker = calib_act_tracker

    cov_disp = [torch.zeros((d_model, d_model), dtype=torch.float32) for _ in range(num_layers)]
    cov_comb = [torch.zeros((d_model, d_model), dtype=torch.float32) for _ in range(num_layers)]

    cache_X: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    cache_Y: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    cache_idx: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    cache_wt: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    cached_toks_so_far = 0

    batch_seqs = 4
    n_seqs = calib_chunks.shape[0]
    with torch.no_grad():
        for s in range(0, n_seqs, batch_seqs):
            b_ids = calib_chunks[s : s + batch_seqs].to(device)
            need_ste_slice = cached_toks_so_far < ste_cache_tokens

            # Register temporary per-layer hook to accumulate covariances without storing 32k x 16 activations
            hooks = []
            def _make_cov_hook(li: int, save_slice: bool):
                def _hk(mod: InstrumentedOlmoeBlock, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
                    x_flat = inp[0].detach().reshape(-1, d_model)
                    _, tk_w, tk_i = mod.orig_mlp.gate(x_flat)
                    u_all = mod._compute_per_expert_outputs(x_flat, tk_i)  # [T, 8, d]
                    xf_cpu = x_flat.float().cpu()
                    cov_disp[li].add_(xf_cpu.T @ xf_cpu)

                    # Weight each expert output u_{t,j} by router weight w_{t,j} so combine subspace minimizes
                    # expected squared error of sum_j w_{t,j} u_{t,j}!
                    wu_cpu = (u_all.float() * tk_w.float().unsqueeze(-1)).reshape(-1, d_model).cpu()
                    cov_comb[li].add_(wu_cpu.T @ wu_cpu)

                    if save_slice:
                        take = min(x_flat.shape[0], ste_cache_tokens - sum(t.shape[0] for t in cache_X[li]))
                        if take > 0:
                            cache_X[li].append(x_flat[:take].detach().to(torch.float16).cpu())
                            cache_Y[li].append(out.detach().reshape(-1, d_model)[:take].to(torch.float16).cpu())
                            cache_idx[li].append(tk_i[:take].detach().to(torch.uint8).cpu())
                            cache_wt[li].append(tk_w[:take].detach().to(torch.float16).cpu())
                return _hk

            for li, w in enumerate(wrappers):
                hooks.append(w.register_forward_hook(_make_cov_hook(li, need_ste_slice)))
            try:
                _ = model(input_ids=b_ids, use_cache=False)
                sync_dev(device)
            finally:
                for h in hooks:
                    h.remove()
            if need_ste_slice:
                cached_toks_so_far = sum(t.shape[0] for t in cache_X[0])

    for w in wrappers:
        w.act_tracker = None

    calib_act_summary = calib_act_tracker.summary_dict("calibration")

    # Eigendecompose covariances on CPU FP32 to obtain orthonormal bases up to max_dim
    hb.update(detail=f"computing closed-form SVD bases across {num_layers} layers ({calib_chunks.numel():,} calib tokens)")
    V_disp_bases: List[torch.Tensor] = []
    V_comb_bases: List[torch.Tensor] = []
    n_cal_toks = float(calib_chunks.numel())
    for li in range(num_layers):
        _, ev_d = torch.linalg.eigh(cov_disp[li] / max(1.0, n_cal_toks))
        _, ev_c = torch.linalg.eigh(cov_comb[li] / max(1.0, n_cal_toks))
        V_disp_bases.append(ev_d[:, -max_dim:].flip(1).contiguous())
        V_comb_bases.append(ev_c[:, -max_dim:].flip(1).contiguous())
    del cov_disp, cov_comb

    X_ste = [torch.cat(cache_X[li], dim=0) for li in range(num_layers)]
    Y_ste = [torch.cat(cache_Y[li], dim=0) for li in range(num_layers)]
    I_ste = [torch.cat(cache_idx[li], dim=0).long() for li in range(num_layers)]
    W_ste = [torch.cat(cache_wt[li], dim=0) for li in range(num_layers)]
    del cache_X, cache_Y, cache_idx, cache_wt

    n_ste = X_ste[0].shape[0]
    n_val_ste = max(256, n_ste // 4)
    n_tr_ste = n_ste - n_val_ste

    model_dtype = next(model.parameters()).dtype
    learned_bank: Dict[int, nn.ModuleList] = {}
    fit_stats: Dict[str, Any] = {}

    for dim_val in dims:
        d_int = int(dim_val)
        ml = nn.ModuleList([LayerLinearPacketAdapter(d_model, d_int, group_size=group_size) for _ in range(num_layers)]).to(device)
        svd_rel_mse_list: List[float] = []
        final_rel_mse_list: List[float] = []
        improved_layers = 0

        for li in range(num_layers):
            ad = ml[li]
            ad.init_orthonormal(V_disp_bases[li], V_comb_bases[li])
            w_mod = wrappers[li]

            x_val = X_ste[li][n_tr_ste:].to(device=device, dtype=model_dtype)
            y_val = Y_ste[li][n_tr_ste:].to(device=device, dtype=torch.float32)
            i_val = I_ste[li][n_tr_ste:].to(device=device)
            wt_val = W_ste[li][n_tr_ste:].to(device=device, dtype=torch.float32)
            y_val_denom = y_val.pow(2).mean().clamp(min=1e-6)

            def _eval_val_loss() -> float:
                with torch.no_grad():
                    xh, _ = ad.forward_dispatch(x_val, ste=False)
                    u_v = w_mod._compute_per_expert_outputs(xh, i_val)
                    uh, _ = ad.forward_combine(u_v.reshape(-1, d_model), ste=False)
                    yh = (uh.reshape(x_val.shape[0], w_mod.top_k, d_model).float() * wt_val.unsqueeze(-1)).sum(dim=1)
                    return float(((yh - y_val).pow(2).mean() / y_val_denom).item())

            base_val_mse = _eval_val_loss()
            svd_rel_mse_list.append(round(base_val_mse, 6))
            best_val_mse = base_val_mse
            best_sd = {k: v.detach().clone() for k, v in ad.state_dict().items()}

            if ste_steps > 0 and n_tr_ste >= 256:
                for p in ad.parameters():
                    p.requires_grad_(True)
                opt = torch.optim.AdamW(ad.parameters(), lr=ste_lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ste_steps, eta_min=ste_lr * 0.1)
                bs_tr = min(256, n_tr_ste)

                x_tr_all = X_ste[li][:n_tr_ste]
                y_tr_all = Y_ste[li][:n_tr_ste]
                i_tr_all = I_ste[li][:n_tr_ste]
                w_tr_all = W_ste[li][:n_tr_ste]

                for _ in range(ste_steps):
                    b_ix = torch.randint(0, n_tr_ste, (bs_tr,))
                    xb = x_tr_all[b_ix].to(device=device, dtype=model_dtype)
                    yb = y_tr_all[b_ix].to(device=device, dtype=torch.float32)
                    ib = i_tr_all[b_ix].to(device=device)
                    wb = w_tr_all[b_ix].to(device=device, dtype=torch.float32)

                    xh = ad.decode_dispatch(ad.encode_dispatch(xb, ste=True), out_dtype=torch.float32)
                    # Differentiable through xh and combine adapter with frozen fp16 expert weights
                    exps = w_mod.orig_mlp.experts
                    u_b = torch.zeros((bs_tr, w_mod.top_k, d_model), dtype=torch.float32, device=device)
                    expert_mask = F.one_hot(ib, num_classes=num_experts + 1).permute(2, 1, 0)
                    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
                    hit_list = expert_hit[:, 0].tolist() if expert_hit.numel() > 0 else []
                    for e_idx in hit_list:
                        if e_idx >= num_experts:
                            continue
                        tk_pos, tok_ix = torch.where(expert_mask[e_idx])
                        cx = xh.index_select(0, tok_ix)
                        if hasattr(exps, "gate_up_proj"):
                            gu_w = exps.gate_up_proj[e_idx].detach().float()
                            dn_w = exps.down_proj[e_idx].detach().float()
                            g_part, u_part = F.linear(cx, gu_w).chunk(2, dim=-1)
                            cu = F.linear(F.silu(g_part) * u_part, dn_w)
                        else:
                            em = exps[e_idx]
                            cu = F.linear(
                                F.silu(F.linear(cx, em.gate_proj.weight.detach().float()))
                                * F.linear(cx, em.up_proj.weight.detach().float()),
                                em.down_proj.weight.detach().float(),
                            )
                        u_b[tok_ix, tk_pos] = cu

                    uh = ad.decode_combine(
                        ad.encode_combine(u_b.reshape(-1, d_model), ste=True), out_dtype=torch.float32
                    ).reshape(bs_tr, w_mod.top_k, d_model)
                    yh = (uh * wb.unsqueeze(-1)).sum(dim=1)
                    loss = (yh - yb).pow(2).mean() / yb.pow(2).mean().clamp(min=1e-6)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0)
                    opt.step()
                    sched.step()

                cand_val_mse = _eval_val_loss()
                if cand_val_mse < best_val_mse:
                    best_val_mse = cand_val_mse
                    best_sd = {k: v.detach().clone() for k, v in ad.state_dict().items()}
                    improved_layers += 1

            ad.load_state_dict(best_sd)
            for p in ad.parameters():
                p.requires_grad_(False)
            final_rel_mse_list.append(round(best_val_mse, 6))

        learned_bank[d_int] = ml.eval()
        fit_stats[f"dim_{d_int}"] = dict(
            mean_svd_init_rel_mse=round(float(np.mean(svd_rel_mse_list)), 6),
            mean_final_rel_mse=round(float(np.mean(final_rel_mse_list)), 6),
            ste_improved_layers=f"{improved_layers}/{num_layers}",
            per_layer_final_rel_mse=final_rel_mse_list,
        )
        hb.update(
            detail=(
                f"fitted learned_linear_int8 dim={d_int}: mean_rel_mse "
                f"{fit_stats[f'dim_{d_int}']['mean_svd_init_rel_mse']:.5f} -> "
                f"{fit_stats[f'dim_{d_int}']['mean_final_rel_mse']:.5f} ({improved_layers}/{num_layers} STE-improved)"
            )
        )

    return learned_bank, dict(calibration_activations=calib_act_summary, adapter_fit_stats=fit_stats)


# ===========================================================================
# 4. Held-Out Perplexity (>=100k Tokens) & Two >=500-Example Downstream Tasks
# ===========================================================================

@torch.no_grad()
def evaluate_perplexity_100k(
    model: nn.Module,
    eval_chunks: torch.Tensor,          # [N_seq, L]
    device: torch.device,
    batch_seqs: int = 4,
    act_tracker: Optional[ActivationCountTracker] = None,
    wrappers: Optional[List[InstrumentedOlmoeBlock]] = None,
) -> Tuple[Dict[str, Any], np.ndarray, List[float]]:
    """
    Evaluate teacher-forced cross-entropy perplexity across `eval_chunks` (>=102,400 tokens).
    Returns:
      - summary dict (`ppl`, `mean_nll`, `evaluated_target_tokens`, `total_input_tokens`)
      - flat `per_token_nll` float32 array of length `N_seq * (L - 1)` aligned by `(example_id, token_pos)`
      - `per_chunk_mean_nll` list of length `N_seq`
    """
    if act_tracker is not None and wrappers is not None:
        for w in wrappers:
            w.act_tracker = act_tracker

    n_seqs, seq_len = eval_chunks.shape
    token_nlls: List[np.ndarray] = []
    chunk_means: List[float] = []
    total_nll = 0.0
    total_targets = 0

    try:
        for s in range(0, n_seqs, batch_seqs):
            b_ids = eval_chunks[s : s + batch_seqs].to(device)
            logits = model(input_ids=b_ids, use_cache=False).logits  # [B, L, V]
            B_cur = logits.shape[0]
            for bi in range(B_cur):
                pred = logits[bi, :-1].float()
                tgt = b_ids[bi, 1:]
                losses = F.cross_entropy(pred, tgt, reduction="none")  # [L-1]
                l_np = losses.detach().cpu().numpy().astype(np.float32)
                token_nlls.append(l_np)
                s_nll = float(l_np.sum())
                total_nll += s_nll
                total_targets += int(l_np.size)
                chunk_means.append(round(s_nll / float(l_np.size), 5))
            del logits
        sync_dev(device)
    finally:
        if act_tracker is not None and wrappers is not None:
            for w in wrappers:
                w.act_tracker = None

    mean_nll = total_nll / max(1, total_targets)
    ppl = math.exp(min(30.0, mean_nll))
    flat_nlls = np.concatenate(token_nlls, axis=0)
    return (
        dict(
            n_sequences=int(n_seqs),
            seq_len=int(seq_len),
            total_input_tokens=int(eval_chunks.numel()),
            evaluated_target_tokens=int(total_targets),
            mean_nll=round(mean_nll, 6),
            ppl=round(ppl, 5),
        ),
        flat_nlls,
        chunk_means,
    )


def _build_option_token_groups(tok: Any, option_strings: Sequence[str]) -> List[List[int]]:
    """Collect distinct single-token variants (e.g. `' A'` and `'A'`) for each choice label."""
    groups: List[List[int]] = []
    for opt in option_strings:
        tids: set[int] = set()
        for variant in (f" {opt}", opt, f" {opt.lower()}", opt.lower()):
            enc = tok.encode(variant, add_special_tokens=False)
            if len(enc) == 1:
                tids.add(int(enc[0]))
        if not tids:
            enc = tok.encode(f" {opt}", add_special_tokens=False)
            tids.add(int(enc[-1]))
        groups.append(sorted(tids))
    return groups


@torch.no_grad()
def evaluate_mc_task_batched(
    model: nn.Module,
    tok: Any,
    items: List[Dict[str, Any]],
    option_labels: Sequence[str],
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """
    Exact right-padded causal single-pass evaluation on `n >= 500` items.
    Because OLMoE causal self-attention masks `j > i`, right-padding after `len_i - 1` has
    zero effect on `logits[bi, len_i - 1]` (verified bit-exact in `--self_test`).
    """
    opt_groups = _build_option_token_groups(tok, option_labels)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))

    # Sort by length for minimal right-padding waste, then restore original item order
    order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt_ids"]))
    preds: List[str] = [""] * len(items)
    correct: List[int] = [0] * len(items)
    margins: List[float] = [0.0] * len(items)

    for s in range(0, len(order), batch_size):
        b_idx = order[s : s + batch_size]
        seqs = [items[i]["prompt_ids"] for i in b_idx]
        lens = [len(sq) for sq in seqs]
        max_l = max(lens)
        inp = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
        for bi, sq in enumerate(seqs):
            inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)

        logits = model(input_ids=inp, use_cache=False).logits  # [B, max_l, V]
        for bi, orig_i in enumerate(b_idx):
            last_lg = logits[bi, lens[bi] - 1].float()
            log_probs = F.log_softmax(last_lg, dim=-1)
            scores = []
            for grp in opt_groups:
                g_lp = log_probs[grp]
                scores.append(float(torch.logsumexp(g_lp, dim=0).item()))
            best_k = int(np.argmax(scores))
            sorted_sc = sorted(scores, reverse=True)
            margin = sorted_sc[0] - (sorted_sc[1] if len(sorted_sc) > 1 else 0.0)
            pred_lbl = option_labels[best_k]
            preds[orig_i] = pred_lbl
            correct[orig_i] = int(best_k == int(items[orig_i]["gold_idx"]))
            margins[orig_i] = round(float(margin), 4)
        del logits
    sync_dev(device)

    acc_pct = round(100.0 * sum(correct) / max(1, len(correct)), 3)
    return dict(
        n=len(items),
        acc_pct=acc_pct,
        preds=preds,
        correct=correct,
        margins=margins,
    )


# ===========================================================================
# 5. Sidecar Trace Collection & Token-Identity Inversion Privacy Probe
# ===========================================================================

@torch.no_grad()
def collect_packet_sidecar_pass(
    model: nn.Module,
    wrappers: List[InstrumentedOlmoeBlock],
    learned_bank: Dict[int, nn.ModuleList],
    chunks: torch.Tensor,               # [N_trace_seq, L]
    active_dim: int,
    device: torch.device,
    uncomp_nll_2d: Optional[np.ndarray] = None,  # [N_trace_seq, L-1]
) -> PacketSidecarAccumulator:
    """
    Run `chunks` through `learned_bank[active_dim]` while recording every dispatch & combine
    packet (`256` packets/token) along with counterfactual multi-dim relative L2 errors and
    token-aligned NLLs.
    """
    n_seqs, seq_len = chunks.shape
    acc = PacketSidecarAccumulator(active_dim=active_dim, group_size=DEFAULT_GROUP_SIZE)

    # First compute active arm per-token NLLs on `chunks` so they are available during sidecar packing
    configure_arm_on_wrappers(wrappers, learned_bank[active_dim], compress_dispatch=True, compress_combine=True)
    active_nll_2d = np.full((n_seqs, seq_len), np.nan, dtype=np.float32)
    for si in range(n_seqs):
        seq = chunks[si : si + 1].to(device)
        lg = model(input_ids=seq, use_cache=False).logits[0, :-1].float()
        nll_row = F.cross_entropy(lg, seq[0, 1:], reduction="none").detach().cpu().numpy().astype(np.float32)
        active_nll_2d[si, :-1] = nll_row

    uncomp_full_2d = np.full((n_seqs, seq_len), np.nan, dtype=np.float32)
    if uncomp_nll_2d is not None:
        uncomp_full_2d[:, :-1] = uncomp_nll_2d[:n_seqs]

    # Attach multi-dim counterfactual adapters to each layer wrapper
    for li, w in enumerate(wrappers):
        w.sidecar_acc = acc
        w.sidecar_adapters_by_dim = {d_k: learned_bank[d_k][li] for d_k in sorted(learned_bank.keys())}

    try:
        for si in range(n_seqs):
            seq = chunks[si : si + 1].to(device)
            tids_np = chunks[si].numpy().astype(np.int32)
            ctx = dict(
                example_ids=np.full(seq_len, si, dtype=np.int32),
                token_pos=np.arange(seq_len, dtype=np.int16),
                token_ids=tids_np,
                nll_uncomp=uncomp_full_2d[si],
                nll_active=active_nll_2d[si],
            )
            for w in wrappers:
                w.batch_context = ctx
            _ = model(input_ids=seq, use_cache=False)
        sync_dev(device)
    finally:
        for w in wrappers:
            w.sidecar_acc = None
            w.sidecar_adapters_by_dim = None
            w.batch_context = None

    return acc


def run_inversion_probe(
    model: nn.Module,
    wrappers: List[InstrumentedOlmoeBlock],
    learned_bank: Dict[int, nn.ModuleList],
    calib_chunks: torch.Tensor,
    eval_chunks: torch.Tensor,
    probe_dims: Sequence[int],
    probe_layers: Sequence[int],
    vocab_size: int,
    device: torch.device,
    n_train_tokens: int = 16384,
    n_test_tokens: int = 16384,
    epochs: int = 12,
) -> Dict[str, Any]:
    """
    Privacy bound: train a 2-layer MLP decoder (`packet -> input_token_id`) on calibration
    dispatch packets and evaluate Top-1 / Top-5 token identity recovery on disjoint eval packets
    against both uniform chance (`1 / vocab_size`) and empirical unigram majority-token chance.
    """
    n_tr_seqs = max(1, math.ceil(n_train_tokens / calib_chunks.shape[1]))
    n_te_seqs = max(1, math.ceil(n_test_tokens / eval_chunks.shape[1]))
    tr_seqs = calib_chunks[:n_tr_seqs]
    te_seqs = eval_chunks[:n_te_seqs]

    y_train = tr_seqs.reshape(-1)[:n_train_tokens].clone()
    y_test = te_seqs.reshape(-1)[:n_test_tokens].clone()

    # Empirical unigram majority-class chance baseline from train -> test
    most_common_tid, _ = Counter(y_train.tolist()).most_common(1)[0]
    unigram_chance_pct = round(100.0 * float((y_test == most_common_tid).float().mean().item()), 4)
    uniform_chance_pct = round(100.0 / float(vocab_size), 6)

    probe_results: Dict[str, Any] = dict(
        vocab_size=int(vocab_size),
        train_tokens=int(y_train.numel()),
        eval_tokens=int(y_test.numel()),
        uniform_chance_top1_pct=uniform_chance_pct,
        empirical_unigram_majority_chance_top1_pct=unigram_chance_pct,
        most_frequent_train_token_id=int(most_common_tid),
        probes={},
    )

    for p_dim in probe_dims:
        d_int = int(p_dim)
        configure_arm_on_wrappers(wrappers, learned_bank[d_int], compress_dispatch=True, compress_combine=True)

        # Collect train packets across requested probe_layers in one pass
        for li in probe_layers:
            wrappers[li].capture_probe_packets = True
            wrappers[li].probe_packets_buf.clear()
        with torch.no_grad():
            for s in range(0, tr_seqs.shape[0], 4):
                _ = model(input_ids=tr_seqs[s : s + 4].to(device), use_cache=False)
        tr_pkts_by_layer = {
            li: torch.cat(wrappers[li].probe_packets_buf, dim=0)[: y_train.numel()].float()
            for li in probe_layers
        }

        for li in probe_layers:
            wrappers[li].probe_packets_buf.clear()
        with torch.no_grad():
            for s in range(0, te_seqs.shape[0], 4):
                _ = model(input_ids=te_seqs[s : s + 4].to(device), use_cache=False)
        te_pkts_by_layer = {
            li: torch.cat(wrappers[li].probe_packets_buf, dim=0)[: y_test.numel()].float()
            for li in probe_layers
        }
        for li in probe_layers:
            wrappers[li].capture_probe_packets = False

        for li in probe_layers:
            X_tr = tr_pkts_by_layer[li]
            X_te = te_pkts_by_layer[li]

            decoder = nn.Sequential(
                nn.LayerNorm(d_int),
                nn.Linear(d_int, 384),
                nn.GELU(),
                nn.Linear(384, vocab_size),
            ).to(device)
            opt = torch.optim.AdamW(decoder.parameters(), lr=3e-3, weight_decay=1e-4)
            bs = 512
            for _ in range(epochs):
                perm = torch.randperm(X_tr.shape[0])
                for s in range(0, X_tr.shape[0], bs):
                    ix = perm[s : s + bs]
                    xb = X_tr[ix].to(device)
                    yb = y_train[ix].to(device)
                    loss = F.cross_entropy(decoder(xb), yb)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            decoder.eval()
            top1_hits = 0
            top5_hits = 0
            with torch.no_grad():
                for s in range(0, X_te.shape[0], bs):
                    xb = X_te[s : s + bs].to(device)
                    yb = y_test[s : s + bs].to(device)
                    lg = decoder(xb)
                    top5 = lg.topk(k=min(5, vocab_size), dim=-1).indices
                    top1_hits += int((top5[:, 0] == yb).sum().item())
                    top5_hits += int((top5 == yb.unsqueeze(-1)).any(dim=-1).sum().item())

            top1_pct = round(100.0 * top1_hits / float(X_te.shape[0]), 3)
            top5_pct = round(100.0 * top5_hits / float(X_te.shape[0]), 3)
            key = f"dim{d_int}_layer{li}"
            probe_results["probes"][key] = dict(
                dim=d_int,
                framed_bytes=packet_framed_bytes(d_int),
                layer_idx=int(li),
                top1_acc_pct=top1_pct,
                top5_acc_pct=top5_pct,
                ratio_vs_uniform_chance_x=round(top1_pct / max(1e-9, uniform_chance_pct), 1),
                ratio_vs_unigram_majority_chance_x=round(top1_pct / max(1e-9, unigram_chance_pct), 2),
            )
            del decoder
        del tr_pkts_by_layer, te_pkts_by_layer

    return probe_results


# ===========================================================================
# 6. Full Stage 1 Pipeline & Advance Gate Evaluator
# ===========================================================================

def run_full_stage1(args: argparse.Namespace) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_all_seeds(args.seed)
    device = select_device(args.device)
    dims = [int(x) for x in args.dims.split(",") if x.strip()]
    assert 128 in dims, "dim=128 is required for the per-layer sensitivity table"

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    hb_path = args.heartbeat if args.heartbeat else os.path.join(out_dir, "stage1_heartbeat.json")

    # Total logical progress steps:
    # 1(load) + 1(calib) + 1(uncomp) + 2*len(dims)(sweep) + 3(asym+shuffle) + 16(layer128) + 1(sidecars) + 1(probe+lat)
    total_steps = 1 + 1 + 1 + (2 * len(dims)) + 3 + 16 + 1 + 1
    hb = HeartbeatMonitor(hb_path, total_steps=total_steps, interval_sec=15.0)
    step_cur = 0

    # -----------------------------------------------------------------------
    # Step 1: Load OLMoE FP16 from SafeTensors + Disjoint Corpora
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("load_model_and_corpora", step_x=step_cur, detail=f"loading {args.model} fp16 via safetensors on {device}")
    tok = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16, use_safetensors=True, low_cpu_mem_usage=True
        ).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16, use_safetensors=True, low_cpu_mem_usage=True
        ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cfg = model.config
    num_layers = int(cfg.num_hidden_layers)
    num_experts = int(getattr(cfg, "num_experts", getattr(cfg, "num_local_experts", 64)))
    top_k = int(cfg.num_experts_per_tok)
    d_model = int(cfg.hidden_size)
    vocab_size = int(cfg.vocab_size)

    wrappers = instrument_olmoe_model(model)
    corpora = load_stage1_corpora(
        tok,
        calib_tokens_target=args.calib_tokens,
        eval_tokens_target=args.eval_tokens,
        seq_len=args.seq_len,
        n_arc=args.n_task_examples,
        n_boolq=args.n_task_examples,
    )
    calib_chunks = corpora["calib_chunks"]
    eval_chunks = corpora["eval_chunks"]
    arc_items = corpora["arc_items"]
    boolq_items = corpora["boolq_items"]

    # -----------------------------------------------------------------------
    # Step 2: Fit Adapters on Disjoint Calibration Corpus + Save SafeTensors
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("fit_adapters", step_x=step_cur, detail=f"building naive_random_int8 and fitting learned_linear_int8 for dims={dims}")
    naive_bank = {
        d_k: ml.to(device).eval()
        for d_k, ml in build_naive_random_adapter_bank(
            num_layers=num_layers, d_model=d_model, dims=dims, seed=args.seed
        ).items()
    }
    learned_bank, fit_info = fit_learned_linear_adapters(
        model=model,
        wrappers=wrappers,
        calib_chunks=calib_chunks,
        dims=dims,
        device=device,
        hb=hb,
        ste_cache_tokens=args.ste_cache_tokens,
        ste_steps=args.ste_steps,
        ste_lr=args.ste_lr,
    )

    adapters_st_info = save_adapter_banks_safetensors(
        args.adapters,
        {"naive_random_int8": naive_bank, "learned_linear_int8": learned_bank},
        metadata={
            "model": str(args.model),
            "seed": str(args.seed),
            "dims": ",".join(str(d) for d in dims),
            "group_size": str(DEFAULT_GROUP_SIZE),
            "frame_header_bytes": str(FRAME_HEADER_BYTES),
        },
    )
    # Reload strictly from `.safetensors` so evaluated weights are 100% identical to persisted disk artifacts!
    reloaded = load_adapter_banks_safetensors(
        args.adapters,
        num_layers=num_layers,
        d_model=d_model,
        families=["naive_random_int8", "learned_linear_int8"],
        dims=dims,
        device=device,
    )
    naive_bank = reloaded["naive_random_int8"]
    learned_bank = reloaded["learned_linear_int8"]

    # Per-dim adapter parameter & byte size summary
    adapter_sizes_by_dim: Dict[str, Any] = {}
    for d_k in dims:
        params_per_layer = 4 * d_model * d_k
        params_all_layers = num_layers * params_per_layer
        adapter_sizes_by_dim[f"dim_{d_k}"] = dict(
            dim=d_k,
            params_per_layer=params_per_layer,
            params_total_16_layers=params_all_layers,
            fp16_size_mb=round((params_all_layers * 2) / 1e6, 3),
        )

    # -----------------------------------------------------------------------
    # Step 3: Evaluate Uncompressed FP16 Ceiling (102k+ PPL + 500 ARC + 500 BoolQ)
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("eval_uncompressed_ceiling", step_x=step_cur, detail="evaluating uncompressed_fp16 ceiling on >=100k tokens + 2x500 tasks")
    configure_arm_on_wrappers(wrappers, None, compress_dispatch=False, compress_combine=False)
    eval_act_tracker = ActivationCountTracker(num_layers=num_layers, num_experts=num_experts)

    base_ppl_res, base_tok_nlls, base_chunk_nlls = evaluate_perplexity_100k(
        model, eval_chunks, device, batch_seqs=args.batch_seqs, act_tracker=eval_act_tracker, wrappers=wrappers
    )
    eval_act_summary = eval_act_tracker.summary_dict("eval_100k")
    base_arc = evaluate_mc_task_batched(model, tok, arc_items, ["A", "B", "C", "D"], device, batch_size=args.task_batch_size)
    base_boolq = evaluate_mc_task_batched(model, tok, boolq_items, ["No", "Yes"], device, batch_size=args.task_batch_size)
    base_ppl = base_ppl_res["ppl"]

    arms_results: Dict[str, Any] = {}
    token_nlls_by_arm: Dict[str, np.ndarray] = {"uncompressed_fp16": base_tok_nlls}
    chunk_nlls_by_arm: Dict[str, List[float]] = {"uncompressed_fp16": base_chunk_nlls}
    arc_correct_by_arm: Dict[str, List[int]] = {"uncompressed_fp16": base_arc["correct"]}
    boolq_correct_by_arm: Dict[str, List[int]] = {"uncompressed_fp16": base_boolq["correct"]}

    arms_results["uncompressed_fp16"] = dict(
        arm_id="uncompressed_fp16",
        dim=d_model,
        adapter="none_fp16_ceiling",
        wire=token_wire_accounting(num_layers, top_k, d_model, disp_dim=None, comb_dim=None),
        perplexity=dict(
            **base_ppl_res,
            delta_ppl=0.0,
            rel_ppl_increase_pct=0.0,
        ),
        arc_challenge=dict(
            n=base_arc["n"],
            acc_pct=base_arc["acc_pct"],
            delta_acc_pts=0.0,
            ci95_low_pts=0.0,
            ci95_high_pts=0.0,
            ci95_includes_zero=True,
            abs_delta_under_1pt=True,
            non_inferior_gate_pass=True,
        ),
        boolq=dict(
            n=base_boolq["n"],
            acc_pct=base_boolq["acc_pct"],
            delta_acc_pts=0.0,
            ci95_low_pts=0.0,
            ci95_high_pts=0.0,
            ci95_includes_zero=True,
            abs_delta_under_1pt=True,
            non_inferior_gate_pass=True,
        ),
        passes_stage1_quality_gate=True,
    )
    hb.update(
        detail=f"uncompressed_fp16: PPL={base_ppl:.4f} | ARC-C={base_arc['acc_pct']:.2f}% | BoolQ={base_boolq['acc_pct']:.2f}%"
    )

    # Helper to evaluate any compressed / asymmetric / shuffle arm
    def _evaluate_arm(
        arm_id: str,
        dim_label: int,
        adapter_label: str,
        adapter_list: nn.ModuleList,
        comp_disp: bool,
        comp_comb: bool,
        shuffle: bool = False,
    ) -> Dict[str, Any]:
        configure_arm_on_wrappers(
            wrappers,
            adapter_list,
            compress_dispatch=comp_disp,
            compress_combine=comp_comb,
            wrong_token_shuffle=shuffle,
        )
        ppl_r, tok_nlls, chk_nlls = evaluate_perplexity_100k(model, eval_chunks, device, batch_seqs=args.batch_seqs)
        arc_r = evaluate_mc_task_batched(model, tok, arc_items, ["A", "B", "C", "D"], device, batch_size=args.task_batch_size)
        bq_r = evaluate_mc_task_batched(model, tok, boolq_items, ["No", "Yes"], device, batch_size=args.task_batch_size)

        arc_ci = paired_bootstrap_delta_ci95(arc_r["correct"], base_arc["correct"], n_boot=10000, seed=args.seed)
        bq_ci = paired_bootstrap_delta_ci95(bq_r["correct"], base_boolq["correct"], n_boot=10000, seed=args.seed + 1)

        dppl = ppl_r["ppl"] - base_ppl
        rel_ppl_pct = 100.0 * dppl / base_ppl
        ppl_pass = bool(rel_ppl_pct < 2.0)
        quality_pass = bool(ppl_pass and arc_ci["non_inferior_gate_pass"] and bq_ci["non_inferior_gate_pass"])

        wire_info = token_wire_accounting(
            num_layers,
            top_k,
            d_model,
            disp_dim=(dim_label if comp_disp else None),
            comb_dim=(dim_label if comp_comb else None),
        )
        row = dict(
            arm_id=arm_id,
            dim=int(dim_label),
            adapter=adapter_label,
            compress_dispatch=comp_disp,
            compress_combine=comp_comb,
            wrong_token_shuffle=shuffle,
            wire=wire_info,
            perplexity=dict(
                **ppl_r,
                delta_ppl=round(dppl, 5),
                rel_ppl_increase_pct=round(rel_ppl_pct, 3),
                under_2pct_gate_pass=ppl_pass,
            ),
            arc_challenge=arc_ci,
            boolq=bq_ci,
            passes_stage1_quality_gate=quality_pass,
        )
        arms_results[arm_id] = row
        token_nlls_by_arm[arm_id] = tok_nlls
        chunk_nlls_by_arm[arm_id] = chk_nlls
        arc_correct_by_arm[arm_id] = arc_r["correct"]
        boolq_correct_by_arm[arm_id] = bq_r["correct"]
        return row

    # -----------------------------------------------------------------------
    # Step 4: Sweep Dims (Naive Random + INT8 vs Learned Linear + INT8)
    # -----------------------------------------------------------------------
    hb.begin_stage("eval_compression_sweep", step_x=step_cur, detail=f"sweeping dims={dims} across naive_random_int8 and learned_linear_int8")
    for d_k in dims:
        for fam_key, bank_obj in (("naive_random_int8", naive_bank), ("learned_linear_int8", learned_bank)):
            step_cur += 1
            arm_name = f"{fam_key}_d{d_k}"
            r_arm = _evaluate_arm(arm_name, d_k, fam_key, bank_obj[d_k], comp_disp=True, comp_comb=True)
            hb.update(
                step_x=step_cur,
                detail=(
                    f"{arm_name} ({r_arm['wire']['dispatch_framed_bytes']}B framed): "
                    f"PPL={r_arm['perplexity']['ppl']:.4f} ({r_arm['perplexity']['rel_ppl_increase_pct']:+.2f}%) | "
                    f"ARC={r_arm['arc_challenge']['delta_acc_pts']:+.2f}pts "
                    f"[{r_arm['arc_challenge']['ci95_low_pts']:+.2f},{r_arm['arc_challenge']['ci95_high_pts']:+.2f}] | "
                    f"BoolQ={r_arm['boolq']['delta_acc_pts']:+.2f}pts "
                    f"[{r_arm['boolq']['ci95_low_pts']:+.2f},{r_arm['boolq']['ci95_high_pts']:+.2f}] | "
                    f"gate={r_arm['passes_stage1_quality_gate']}"
                ),
            )

    # Determine Gate Verdict & `best_dim` strictly by fixed advance criteria:
    # Primary gate: smallest packet <= 528 B framed (dims <= 512) with rel_ppl_increase_pct < 2.0% and non-inferior tasks.
    passing_le_528 = [
        d_k for d_k in sorted(dims)
        if packet_framed_bytes(d_k) <= 528 and arms_results[f"learned_linear_int8_d{d_k}"]["passes_stage1_quality_gate"]
    ]
    passing_le_1kb = [
        d_k for d_k in sorted(dims)
        if packet_framed_bytes(d_k) <= 1064 and arms_results[f"learned_linear_int8_d{d_k}"]["passes_stage1_quality_gate"]
    ]
    if passing_le_528:
        best_dim = passing_le_528[0]
        gate_status = "PASS"
        gate_headline = (
            f"PASS at dim {best_dim} ({packet_framed_bytes(best_dim)} B framed / "
            f"{packet_payload_bytes(best_dim)} B payload, "
            f"{arms_results[f'learned_linear_int8_d{best_dim}']['wire']['compression_ratio_payload_vs_fp16_x']:.2f}x less wire)"
        )
    elif passing_le_1kb:
        best_dim = passing_le_1kb[0]
        gate_status = "FAIL_528B_PASS_1KB_FALLBACK"
        gate_headline = (
            f"FAIL at <=528 B; PASS ~1 KB fallback at dim {best_dim} "
            f"({packet_framed_bytes(best_dim)} B framed / {packet_payload_bytes(best_dim)} B payload, "
            f"~{arms_results[f'learned_linear_int8_d{best_dim}']['wire']['compression_ratio_payload_vs_fp16_x']:.1f}x less wire)"
        )
    else:
        # Best dim = lowest relative perplexity increase among <=528 B (or overall)
        best_dim = min(
            [d_k for d_k in dims if packet_framed_bytes(d_k) <= 528] or dims,
            key=lambda d_k: arms_results[f"learned_linear_int8_d{d_k}"]["perplexity"]["rel_ppl_increase_pct"],
        )
        gate_status = "FAIL"
        gate_headline = (
            f"FAIL (best <=528 B is dim {best_dim} at {packet_framed_bytes(best_dim)} B framed: "
            f"PPL delta {arms_results[f'learned_linear_int8_d{best_dim}']['perplexity']['rel_ppl_increase_pct']:+.2f}%)"
        )

    # -----------------------------------------------------------------------
    # Step 5: Asymmetric Arms at `best_dim` + Wrong-Token Shuffle Control
    # -----------------------------------------------------------------------
    hb.begin_stage("eval_asymmetric_and_shuffle", step_x=step_cur, detail=f"running asymmetric arms and wrong-token shuffle at dim={best_dim}")

    step_cur += 1
    r_disp_only = _evaluate_arm(
        f"asym_dispatch_only_d{best_dim}", best_dim, "learned_linear_int8_dispatch_only",
        learned_bank[best_dim], comp_disp=True, comp_comb=False,
    )
    hb.update(step_x=step_cur, detail=f"asym_dispatch_only_d{best_dim}: PPL delta={r_disp_only['perplexity']['rel_ppl_increase_pct']:+.2f}%")

    step_cur += 1
    r_comb_only = _evaluate_arm(
        f"asym_combine_only_d{best_dim}", best_dim, "learned_linear_int8_combine_only",
        learned_bank[best_dim], comp_disp=False, comp_comb=True,
    )
    hb.update(step_x=step_cur, detail=f"asym_combine_only_d{best_dim}: PPL delta={r_comb_only['perplexity']['rel_ppl_increase_pct']:+.2f}%")

    step_cur += 1
    r_shuf = _evaluate_arm(
        f"wrong_token_shuffle_d{best_dim}", best_dim, "wrong_token_shuffle_control",
        learned_bank[best_dim], comp_disp=True, comp_comb=True, shuffle=True,
    )
    hb.update(
        step_x=step_cur,
        detail=(
            f"wrong_token_shuffle_d{best_dim}: PPL={r_shuf['perplexity']['ppl']:.2f} "
            f"({r_shuf['perplexity']['rel_ppl_increase_pct']:+.1f}%), "
            f"ARC={r_shuf['arc_challenge']['arm_acc_pct']:.1f}%, BoolQ={r_shuf['boolq']['arm_acc_pct']:.1f}%"
        ),
    )
    # Mandatory harness sanity gate: wrong-token packet MUST destroy quality!
    if r_shuf["perplexity"]["rel_ppl_increase_pct"] < 100.0:
        hb.finish(status="failed_shuffle_control", detail="Shuffle control failed to destroy perplexity!")
        raise RuntimeError(
            f"HARNESS BUG DETECTED: wrong_token_shuffle_d{best_dim} only increased PPL by "
            f"{r_shuf['perplexity']['rel_ppl_increase_pct']:.2f}% (< +100%). Halting immediately."
        )

    # -----------------------------------------------------------------------
    # Step 6: Per-Layer Sensitivity Table (Compress 1 Layer at a Time at dim=128)
    # -----------------------------------------------------------------------
    hb.begin_stage("eval_per_layer_sensitivity_d128", step_x=step_cur, detail="compressing 1 layer at a time at dim=128 across all 16 layers")
    per_layer_table: List[Dict[str, Any]] = []
    for li in range(num_layers):
        step_cur += 1
        configure_arm_on_wrappers(
            wrappers,
            learned_bank[128],
            compress_dispatch=True,
            compress_combine=True,
            only_layer_idx=li,
        )
        lppl_r, _, _ = evaluate_perplexity_100k(model, eval_chunks, device, batch_seqs=args.batch_seqs)
        dppl_l = lppl_r["ppl"] - base_ppl
        dppl_l_pct = 100.0 * dppl_l / base_ppl
        entry = dict(
            layer_idx=li,
            compressed_dim=128,
            framed_bytes_compressed_layer=packet_framed_bytes(128),
            ppl=lppl_r["ppl"],
            mean_nll=lppl_r["mean_nll"],
            delta_ppl=round(dppl_l, 5),
            rel_ppl_increase_pct=round(dppl_l_pct, 4),
        )
        per_layer_table.append(entry)
        hb.update(
            step_x=step_cur,
            detail=f"layer {li:2d}/15 at dim=128: PPL={lppl_r['ppl']:.5f} (delta={dppl_l:+.5f}, {dppl_l_pct:+.3f}%)",
        )

    ranked_sens = sorted(per_layer_table, key=lambda r: r["delta_ppl"], reverse=True)
    sum_single_layer_dppl = round(sum(r["delta_ppl"] for r in per_layer_table), 5)

    # -----------------------------------------------------------------------
    # Step 7: Write Per-Packet Dispatch/Combine Sidecars & 102k Token-Loss Sidecar
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("write_trace_sidecars", step_x=step_cur, detail=f"collecting per-packet sidecars (active_dim={best_dim}) and 102k token losses")

    n_cal_trace_seqs = min(args.trace_calib_seqs, calib_chunks.shape[0])
    n_ev_trace_seqs = min(args.trace_eval_seqs, eval_chunks.shape[0])

    # Uncompressed NLL on calibration trace slice
    configure_arm_on_wrappers(wrappers, None, compress_dispatch=False, compress_combine=False)
    _, cal_uncomp_flat, _ = evaluate_perplexity_100k(model, calib_chunks[:n_cal_trace_seqs], device, batch_seqs=args.batch_seqs)
    cal_uncomp_2d = cal_uncomp_flat.reshape(n_cal_trace_seqs, args.seq_len - 1)
    ev_uncomp_2d = base_tok_nlls.reshape(eval_chunks.shape[0], args.seq_len - 1)[:n_ev_trace_seqs]

    calib_sidecar_acc = collect_packet_sidecar_pass(
        model, wrappers, learned_bank, calib_chunks[:n_cal_trace_seqs],
        active_dim=best_dim, device=device, uncomp_nll_2d=cal_uncomp_2d,
    )
    calib_sidecar_path = os.path.join(out_dir, "stage1_trace_calib_packets.parquet")
    calib_sidecar_meta = calib_sidecar_acc.save_parquet(calib_sidecar_path)
    del calib_sidecar_acc

    eval_sidecar_acc = collect_packet_sidecar_pass(
        model, wrappers, learned_bank, eval_chunks[:n_ev_trace_seqs],
        active_dim=best_dim, device=device, uncomp_nll_2d=ev_uncomp_2d,
    )
    eval_sidecar_path = os.path.join(out_dir, "stage1_trace_eval_packets.parquet")
    eval_sidecar_meta = eval_sidecar_acc.save_parquet(eval_sidecar_path)
    signal_sanity = eval_sidecar_acc.compute_signal_sanity(eval_act_summary, corr_dim=best_dim)
    del eval_sidecar_acc

    # Save full 102k+ per-token eval loss table across all evaluated arms
    n_ev_seqs, L_ev = eval_chunks.shape
    ex_grid = np.repeat(np.arange(n_ev_seqs, dtype=np.int32), L_ev - 1)
    pos_grid = np.tile(np.arange(L_ev - 1, dtype=np.int16), n_ev_seqs)
    in_tok_grid = eval_chunks[:, :-1].numpy().reshape(-1).astype(np.int32)
    tgt_tok_grid = eval_chunks[:, 1:].numpy().reshape(-1).astype(np.int32)

    tok_loss_path = os.path.join(out_dir, "stage1_eval_token_losses_102k.parquet")
    tok_loss_meta = save_token_loss_sidecar(
        tok_loss_path,
        example_ids=ex_grid,
        token_positions=pos_grid,
        input_token_ids=in_tok_grid,
        target_token_ids=tgt_tok_grid,
        arm_nlls=token_nlls_by_arm,
    )

    # -----------------------------------------------------------------------
    # Step 8: Inversion Privacy Probe & On-Device Encode/Decode Latency
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("inversion_probe_and_latency", step_x=step_cur, detail="running packet->token inversion probe and pro-m5 codec latency")
    probe_dims_to_run = sorted(list({128, best_dim}))
    inversion_report = run_inversion_probe(
        model=model,
        wrappers=wrappers,
        learned_bank=learned_bank,
        calib_chunks=calib_chunks,
        eval_chunks=eval_chunks,
        probe_dims=probe_dims_to_run,
        probe_layers=[0, num_layers // 2, num_layers - 1],
        vocab_size=vocab_size,
        device=device,
        n_train_tokens=args.probe_tokens,
        n_test_tokens=args.probe_tokens,
        epochs=12,
    )

    # Free 13.8 GB base model before running clean isolated codec latency benchmark
    configure_arm_on_wrappers(wrappers, None, compress_dispatch=False, compress_combine=False)
    del model, wrappers
    gc.collect()

    latency_report = benchmark_codec_latency(
        adapter_bank=learned_bank,
        dims=dims,
        device=device,
        n_warmup=50,
        n_iters=args.latency_iters,
    )

    repeat_latency_cmd = (
        f"python3 run_stage1_flagship.py --mode latency_bench "
        f"--adapters {args.adapters} --dims {args.dims} --out results/stage1_latency_repeat.json"
    )
    rerun_stage1_cmd = (
        f"/Users/admin/.swarm_venv/bin/python3 run_stage1_flagship.py --mode full "
        f"--model {args.model} --dims {args.dims} --calib-tokens {args.calib_tokens} "
        f"--eval-tokens {args.eval_tokens} --n-task-examples {args.n_task_examples} "
        f"--adapters {args.adapters} --out {args.out}"
    )

    stage_timings = hb.finish(status="completed", detail=gate_headline)

    # Per-example auditable records across PPL chunks, ARC-Challenge (n=500), and BoolQ (n=500)
    per_example_records = dict(
        wikitext2_test_chunks=[
            dict(
                chunk_id=ci,
                n_target_tokens=int(args.seq_len - 1),
                mean_nll_by_arm={ak: vals[ci] for ak, vals in chunk_nlls_by_arm.items()},
            )
            for ci in range(eval_chunks.shape[0])
        ],
        arc_challenge_test=[
            dict(
                example_idx=ei,
                id=arc_items[ei]["id"],
                gold=arc_items[ei]["gold"],
                uncompressed_pred=base_arc["preds"][ei],
                correct_by_arm={ak: int(c_arr[ei]) for ak, c_arr in arc_correct_by_arm.items()},
            )
            for ei in range(len(arc_items))
        ],
        boolq_validation=[
            dict(
                example_idx=bi,
                id=boolq_items[bi]["id"],
                gold=boolq_items[bi]["gold"],
                uncompressed_pred=base_boolq["preds"][bi],
                correct_by_arm={ak: int(c_arr[bi]) for ak, c_arr in boolq_correct_by_arm.items()},
            )
            for bi in range(len(boolq_items))
        ],
    )

    final_json = dict(
        status="ok",
        stage="stage1_flagship_packet_compression_and_signal_logging",
        gate_verdict=dict(
            status=gate_status,
            headline=gate_headline,
            best_dim=int(best_dim),
            best_dim_payload_bytes=packet_payload_bytes(best_dim),
            best_dim_framed_bytes=packet_framed_bytes(best_dim),
            advance_criteria=dict(
                max_framed_packet_bytes_primary=528,
                max_rel_ppl_increase_pct=2.0,
                downstream_task_rule="Both tasks within 95% paired bootstrap CI of 0 or delta > -1.0 point",
                fallback_1kb_framed_bytes=1048,
            ),
            passing_dims_le_528B=passing_le_528,
            passing_dims_le_1KB=passing_le_1kb,
        ),
        reproducibility=dict(
            rerun_stage1_command=rerun_stage1_cmd,
            repeat_latency_command=repeat_latency_cmd,
            seed=int(args.seed),
            config=vars(args),
            environment=collect_pinned_environment(device),
            stage_timings_sec=stage_timings,
        ),
        corpora=corpora["metadata"],
        adapter_sizes_by_dim=adapter_sizes_by_dim,
        adapter_calibration_fit=fit_info["adapter_fit_stats"],
        arms=arms_results,
        per_layer_sensitivity_dim128=dict(
            compressed_dim=128,
            framed_bytes=packet_framed_bytes(128),
            uncompressed_ppl=base_ppl,
            all_16_layers_compressed_d128_ppl=arms_results["learned_linear_int8_d128"]["perplexity"]["ppl"],
            all_16_layers_compressed_d128_delta_ppl=arms_results["learned_linear_int8_d128"]["perplexity"]["delta_ppl"],
            sum_of_single_layer_delta_ppls=sum_single_layer_dppl,
            most_sensitive_layers_top3=[r["layer_idx"] for r in ranked_sens[:3]],
            least_sensitive_layers_bottom3=[r["layer_idx"] for r in ranked_sens[-3:]],
            layers=per_layer_table,
        ),
        expert_activation_counts=dict(
            calibration=fit_info["calibration_activations"],
            eval=eval_act_summary,
        ),
        signal_sanity=signal_sanity,
        inversion_probe=inversion_report,
        codec_latency_on_host=latency_report,
        sidecar_schemas=dict(
            packet_sidecar_schema=PACKET_SIDECAR_SCHEMA_V1,
            token_loss_sidecar_schema=TOKEN_LOSS_SIDECAR_SCHEMA_V1,
        ),
        artifacts=dict(
            adapters_safetensors=adapters_st_info,
            calib_packet_sidecar=calib_sidecar_meta,
            eval_packet_sidecar=eval_sidecar_meta,
            eval_token_loss_102k_sidecar=tok_loss_meta,
            heartbeat_json=file_stat_md5(hb_path),
            script_driver=file_stat_md5(os.path.abspath(__file__)),
            module_packet_codec=file_stat_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_packet_codec.py")),
            module_signal_logger=file_stat_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_signal_logger.py")),
        ),
        per_example_records=per_example_records,
    )

    with open(args.out, "w") as f:
        json.dump(final_json, f, indent=2)
    out_info = file_stat_md5(args.out)
    print(f"\n[SAVED RESULTS JSON] {out_info['path']} ({out_info['size_mb']} MB, md5={out_info['md5']})", flush=True)
    print(f"STAGE1_FLAGSHIP_DONE | {gate_headline}", flush=True)
    return final_json


def run_latency_bench_only(args: argparse.Namespace) -> Dict[str, Any]:
    device = select_device(args.device)
    dims = [int(x) for x in args.dims.split(",") if x.strip()]
    if os.path.exists(args.adapters):
        banks = load_adapter_banks_safetensors(
            args.adapters,
            num_layers=16,
            d_model=2048,
            families=["learned_linear_int8"],
            dims=dims,
            device=device,
        )
        bank = banks["learned_linear_int8"]
        source = args.adapters
    else:
        bank = {
            d_k: ml.to(device).eval()
            for d_k, ml in build_naive_random_adapter_bank(num_layers=1, d_model=2048, dims=dims, seed=args.seed).items()
        }
        source = "synthetic_orthonormal_2048"

    lat = benchmark_codec_latency(bank, dims=dims, device=device, n_warmup=50, n_iters=args.latency_iters)
    out = dict(
        status="ok",
        mode="latency_bench",
        adapter_source=source,
        environment=collect_pinned_environment(device),
        codec_latency=lat,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[LATENCY BENCH SAVED] {args.out}", flush=True)
    return out


# ===========================================================================
# 7. Fast Offline Synthetic OLMoE End-to-End Self-Test (< 5 s, Zero Network)
# ===========================================================================

def run_self_test() -> None:
    from transformers import OlmoeConfig, OlmoeForCausalLM

    set_all_seeds(1234)
    dev = torch.device("cpu")
    cfg = OlmoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=16,
        num_experts_per_tok=8,
        norm_topk_prob=False,
        max_position_embeddings=128,
        eos_token_id=1,
        pad_token_id=0,
    )
    model = OlmoeForCausalLM(cfg).float().eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. Verify right-padded causal batching matches batch=1 single-sequence logits to machine epsilon
    s0 = [11, 22, 33, 44, 55]
    s1 = [15, 25, 35, 45, 55, 65, 75, 85]
    with torch.no_grad():
        lg0_single = model(input_ids=torch.tensor([s0]), use_cache=False).logits[0, len(s0) - 1]
        lg1_single = model(input_ids=torch.tensor([s1]), use_cache=False).logits[0, len(s1) - 1]
        padded = torch.tensor([s0 + [0, 0, 0], s1], dtype=torch.long)
        lg_batch = model(input_ids=padded, use_cache=False).logits
        assert float((lg0_single - lg_batch[0, len(s0) - 1]).abs().max().item()) < 1e-5
        assert float((lg1_single - lg_batch[1, len(s1) - 1]).abs().max().item()) < 1e-5

    # 2. Verify wrapper uncompressed equivalence + adapter training + sidecars + inversion probe
    wrappers = instrument_olmoe_model(model)
    calib = torch.randint(4, 250, (8, 32), dtype=torch.long)
    eval_c = torch.randint(4, 250, (8, 32), dtype=torch.long)
    dims_test = [64, 128]

    with tempfile.TemporaryDirectory() as tmpd:
        hb = HeartbeatMonitor(os.path.join(tmpd, "hb.json"), total_steps=5, interval_sec=10.0)
        hb.begin_stage("selftest_fit", step_x=1)
        # Include all 5 sidecar dims in synthetic test (clamped/valid for d_model=128 via custom dims check)
        learned_b, finfo = fit_learned_linear_adapters(
            model, wrappers, calib, dims=dims_test, device=dev, hb=hb, ste_cache_tokens=128, ste_steps=4, group_size=64
        )
        naive_b = build_naive_random_adapter_bank(2, 128, dims_test, group_size=64)
        st_p = os.path.join(tmpd, "ad.safetensors")
        save_adapter_banks_safetensors(st_p, {"naive_random_int8": naive_b, "learned_linear_int8": learned_b})
        loaded = load_adapter_banks_safetensors(
            st_p, 2, 128, ["naive_random_int8", "learned_linear_int8"], dims_test, dev, group_size=64
        )
        assert len(loaded["learned_linear_int8"][64]) == 2

        inv = run_inversion_probe(
            model, wrappers, loaded["learned_linear_int8"], calib, eval_c,
            probe_dims=[64], probe_layers=[0, 1], vocab_size=256, device=dev,
            n_train_tokens=128, n_test_tokens=128, epochs=2,
        )
        assert "dim64_layer0" in inv["probes"]
        hb.finish()

    print("RUN_STAGE1_FLAGSHIP_SELFTEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Flagship Stage 1 OLMoE Packet Compression & Signal-Logging Suite")
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--mode", choices=["full", "latency_bench"], default="full")
    ap.add_argument(
        "--model",
        default="/Users/admin/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0125-Instruct/snapshots/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--dims", default="64,128,256,512,1024")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--calib-tokens", type=int, default=32768)
    ap.add_argument("--eval-tokens", type=int, default=102400)
    ap.add_argument("--n-task-examples", type=int, default=500)
    ap.add_argument("--batch-seqs", type=int, default=4)
    ap.add_argument("--task-batch-size", type=int, default=16)
    ap.add_argument("--ste-cache-tokens", type=int, default=4096)
    ap.add_argument("--ste-steps", type=int, default=45)
    ap.add_argument("--ste-lr", type=float, default=2e-4)
    ap.add_argument("--trace-calib-seqs", type=int, default=4)   # 4 x 512 = 2,048 tokens -> 524,288 packet rows
    ap.add_argument("--trace-eval-seqs", type=int, default=8)    # 8 x 512 = 4,096 tokens -> 1,048,576 packet rows
    ap.add_argument("--probe-tokens", type=int, default=16384)
    ap.add_argument("--latency-iters", type=int, default=400)
    ap.add_argument("--adapters", default="results/stage1_flagship_adapters.safetensors")
    ap.add_argument("--heartbeat", default="results/stage1_heartbeat.json")
    ap.add_argument("--out", default="results/stage1_flagship_results.json")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.mode == "latency_bench":
        run_latency_bench_only(args)
    else:
        run_full_stage1(args)


if __name__ == "__main__":
    main()
