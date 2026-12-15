#!/usr/bin/env python3
"""
run_stage1c_smallest_fix.py — Stage 1c Smallest-Fix Packet Survivability & Mechanism Suite (`pro-m5`).

Executes Muse's 5-arm smallest-fix investigation in order of cheap decisive tests first, with
zero pickle (`.safetensors` + `.json` only) and built-in `HeartbeatMonitor`:
  - Arm A (Full-Rank Quantization, `d = 2048`, no dimension cut):
      * `armA1_int8_static_perchannel` (`2,048 B` payload / `2,056 B` framed)
      * `armA2_int8_perchannel_pktgain` (`2,050 B` payload / `2,058 B` framed)
      * `armA3_int4_raw_g256` (`1,040 B` payload / `1,048 B` framed)
      * `armA4_int4_perchannel_g512` (`1,032 B` payload / `1,040 B` framed)
      * `armA5_int4_hadamard_g512` (`1,032 B` payload / `1,040 B` framed)
      * `armA6_int4_hadamard_g256` (`1,040 B` payload / `1,048 B` framed)
  - Arm D (Adapter Training Strength vs. Low-Rank Structure Limit):
      * Exact `2048`-dim PCA cumulative variance spectrum on `32,768` calibration tokens
      * `11.1x` STE steps (`500` vs Stage 1's `45`) on `4x` cache (`16,384` vs `4,096` tokens)
        with `rel_mse` and `WikiText-2` `test` PPL tracked across budgets `0, 45, 200, 500`
      * End-to-End Frozen-Model Distillation (`200` optimizer steps on disjoint `WikiText-2` `train`
        calibration text where gradients flow through all `16` frozen OLMoE layers via KL+CE loss)
        for `dim 512` (`528 B` framed) and `dim 1024` (`1,048 B` framed)
  - Arm B (Combine-Only Compression with Arm D Stronger + E2E-Distilled Combine Adapters):
      * Dispatch `fp16` (`4,104 B`), `int8` (`2,058 B`), or Hadamard-`int4` (`1,040 B`) paired with
        Arm D stronger combine-only `dim 512` (`528 B`) and `dim 256` (`268 B`)
  - Arm C (Sensitive Layers Uncompressed & Exact `K`-Layer `528 B` Compounding Curve):
      * `armC1_layers_1_to_11_d512` (`11` layers `1..11` compressed at `528 B`, `[0, 12..15]` full `fp16`)
      * `armC2_least8_layers_d512` (`8` least-sensitive layers `[7,8,4,9,3,5,2,10]` at `528 B`)
      * Exact `K = 1..16` cumulative compounding sweep to determine the maximum number of layers
        that can carry a `528 B` packet before PPL rises by `> 2.0%`
  - Arm E (Sequence-Bounded Combine Error Feedback, `0 B` extra wire, conditional on survivable base):
      * Next-token combine residual feedback (`u_tilde = u + beta * r_prev`) and Markov predictive
        delta feedback (`delta = u - alpha * m_prev`) on the best survivable / near-survivable bases.
  - Inversion Privacy Probe (`2`-layer MLP `packet -> input_token_id` on surviving arm(s))
  - On-Device `pro-m5` Median & p95 Codec Latency + Single-Command Repeat CLI for `air-m1` & box.

Advance Stage 1c Gate (Fixed in Advance, Unchanged):
  - Primary Gate: `<= 1,048 B` framed average packet, relative PPL increase `< 2.0%` on `>= 100k`
    held-out `WikiText-2` `test` tokens, AND both `ARC-Challenge` (`n=500`) and `BoolQ` (`n=500`)
    deltas within `95%` paired bootstrap CI of `0` or `delta > -1.0` point.
  - Stretch Gate: Same criteria at `<= 528 B` framed average packet.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
import os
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
    file_stat_md5,
    packet_framed_bytes,
    packet_payload_bytes,
)
from moe_signal_logger import HeartbeatMonitor
from moe_stage1c_codecs import (
    CombineErrorFeedbackState,
    LayerFullRankQuantCodec,
    benchmark_stage1c_latency,
    build_orthogonal_hadamard,
    custom_packet_wire_accounting,
    load_stage1c_safetensors,
    save_stage1c_safetensors,
)
from run_stage1_flagship import (
    _build_option_token_groups,
    collect_pinned_environment,
    evaluate_mc_task_batched,
    load_stage1_corpora,
    paired_bootstrap_delta_ci95,
    select_device,
    set_all_seeds,
    sync_dev,
)

# Stage 1 empirically verified single-layer sensitivity order (least sensitive -> most sensitive)
STAGE1_LEAST_TO_MOST_SENSITIVE_LAYERS: List[int] = [7, 8, 4, 9, 3, 5, 2, 10, 6, 1, 11, 0, 12, 13, 14, 15]


# ===========================================================================
# 1. Differentiable & Fast Single-Sync Stage 1c OLMoE Block Wrapper
# ===========================================================================

class Stage1cOlmoeBlock(nn.Module):
    """
    Wraps `OlmoeSparseMoeBlock` with independent per-layer `disp_mode` and `comb_mode`:
      - `"fp16"`
      - Full-rank Arm A modes (`"int8_static_perchannel"`, `"int8_perchannel_pktgain"`,
        `"int4_raw_g256"`, `"int4_perchannel_g512"`, `"int4_hadamard_g512"`, `"int4_hadamard_g256"`)
      - `"linear_adapter"` (`LayerLinearPacketAdapter` with `ste=True` when `e2e_ste_grad=True`)
    Also supports sequence-bounded Arm E combine error feedback (`ef_state`) and inversion-probe taps.
    """

    def __init__(
        self,
        layer_idx: int,
        orig_mlp: nn.Module,
        num_experts: int,
        top_k: int,
        d_model: int,
        fullrank_codec: LayerFullRankQuantCodec,
    ):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.orig_mlp = orig_mlp
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.d_model = int(d_model)
        self.fullrank_codec = fullrank_codec

        self.disp_mode: str = "fp16"
        self.comb_mode: str = "fp16"
        self.disp_adapter: Optional[LayerLinearPacketAdapter] = None
        self.comb_adapter: Optional[LayerLinearPacketAdapter] = None
        self.e2e_ste_grad: bool = False
        self.ef_state: Optional[CombineErrorFeedbackState] = None

        self.capture_probe_packets: bool = False
        self.probe_packets_buf: List[torch.Tensor] = []

    def reset_mode(self) -> None:
        self.disp_mode = "fp16"
        self.comb_mode = "fp16"
        self.disp_adapter = None
        self.comb_adapter = None
        self.e2e_ste_grad = False
        self.ef_state = None
        self.capture_probe_packets = False
        self.probe_packets_buf.clear()

    def disp_payload_bytes(self) -> int:
        if self.disp_mode == "fp16":
            return self.d_model * 2
        if self.disp_mode == "linear_adapter":
            assert self.disp_adapter is not None
            return packet_payload_bytes(self.disp_adapter.dim, group_size=self.disp_adapter.group_size)
        return LayerFullRankQuantCodec.PAYLOAD_BYTES_BY_MODE[self.disp_mode]

    def comb_payload_bytes(self) -> int:
        if self.comb_mode == "fp16":
            return self.d_model * 2
        if self.comb_mode == "linear_adapter":
            assert self.comb_adapter is not None
            return packet_payload_bytes(self.comb_adapter.dim, group_size=self.comb_adapter.group_size)
        return LayerFullRankQuantCodec.PAYLOAD_BYTES_BY_MODE[self.comb_mode]

    def compute_per_expert_outputs_fast(
        self,
        x_2d: torch.Tensor,          # [T, d]
        top_k_index: torch.Tensor,   # [T, k]
        grad_enabled: bool = False,
    ) -> torch.Tensor:
        """
        Bit-exact single-sync per-expert SwiGLU execution returning `U` of shape `[T, k, d]`.
        Uses `argsort` + a single `bincount().cpu().tolist()` sync per layer instead of 64 `torch.where` syncs.
        """
        T = x_2d.shape[0]
        k = self.top_k
        exps = self.orig_mlp.experts
        flat_e = top_k_index.reshape(-1)  # [T * k]
        perm = torch.argsort(flat_e)
        counts = np.bincount(flat_e.detach().cpu().numpy(), minlength=self.num_experts).tolist()
        tok_for_perm = torch.div(perm, k, rounding_mode="floor")

        has_fused = hasattr(exps, "gate_up_proj")
        w_native_dtype = exps.gate_up_proj.dtype if has_fused else exps[0].gate_proj.weight.dtype
        out_dtype = torch.float32 if grad_enabled else x_2d.dtype
        # Keep frozen expert weights in native dtype (zero-copy view; avoids 25.8 GiB FP32 weight clones in autograd)
        x_work = x_2d.to(w_native_dtype)
        x_Perm = x_work.index_select(0, tok_for_perm)

        u_chunks: List[torch.Tensor] = []
        offset = 0
        for e_idx in range(self.num_experts):
            cnt = counts[e_idx] if e_idx < len(counts) else 0
            if cnt == 0:
                continue
            cur_x = x_Perm[offset : offset + cnt]
            if has_fused:
                gu_w = exps.gate_up_proj[e_idx]
                dn_w = exps.down_proj[e_idx]
                gate, up = F.linear(cur_x, gu_w).chunk(2, dim=-1)
                cur_u = F.linear(exps.act_fn(gate) * up, dn_w)
            else:
                em = exps[e_idx]
                cur_u = em.down_proj(em.act_fn(em.gate_proj(cur_x)) * em.up_proj(cur_x))
            u_chunks.append(cur_u)
            offset += cnt

        u_Perm = torch.cat(u_chunks, dim=0)
        inv_perm = torch.argsort(perm)
        u_flat = u_Perm.index_select(0, inv_perm)
        return u_flat.reshape(T, k, self.d_model).to(out_dtype)

    def _compress_combine_single_chunk(self, u_chunk: torch.Tensor, use_ste: bool) -> torch.Tensor:
        if self.comb_mode == "linear_adapter":
            assert self.comb_adapter is not None
            out_dt = torch.float32 if use_ste else u_chunk.dtype
            return self.comb_adapter.decode_combine(self.comb_adapter.encode_combine(u_chunk, ste=use_ste), out_dtype=out_dt)
        u_hat, _ = self.fullrank_codec.forward_combine(u_chunk, mode=self.comb_mode)
        return u_hat

    def _compress_combine_2d(self, u_2d: torch.Tensor, use_ste: bool, chunk_rows: int = 4096) -> torch.Tensor:
        if self.comb_mode == "fp16":
            return u_2d
        if use_ste or u_2d.shape[0] <= chunk_rows:
            return self._compress_combine_single_chunk(u_2d, use_ste=use_ste)
        out = torch.empty_like(u_2d)
        n_rows = int(u_2d.shape[0])
        for s in range(0, n_rows, chunk_rows):
            e = min(n_rows, s + chunk_rows)
            out[s:e] = self._compress_combine_single_chunk(u_2d[s:e], use_ste=False)
        return out

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hdim = hidden_states.shape
        flat_x = hidden_states.reshape(-1, hdim)
        T = flat_x.shape[0]
        use_ste = bool(self.e2e_ste_grad and torch.is_grad_enabled())

        with torch.no_grad():
            _, top_k_weights, top_k_index = self.orig_mlp.gate(flat_x.detach().to(hidden_states.dtype))

        # Fast native path when completely uncompressed and no probe active
        if (
            self.disp_mode == "fp16"
            and self.comb_mode == "fp16"
            and self.ef_state is None
            and not self.capture_probe_packets
            and not use_ste
        ):
            return self.orig_mlp.experts(flat_x, top_k_index, top_k_weights).reshape(bsz, seq_len, hdim)

        # 1. Dispatch compression
        if self.disp_mode == "fp16":
            x_for_experts = flat_x.float() if use_ste else flat_x
            if self.capture_probe_packets:
                self.probe_packets_buf.append(flat_x.detach().to(torch.float16).cpu())
        elif self.disp_mode == "linear_adapter":
            assert self.disp_adapter is not None
            z_disp = self.disp_adapter.encode_dispatch(flat_x, ste=use_ste)
            if self.capture_probe_packets:
                self.probe_packets_buf.append(z_disp.detach().to(torch.float16).cpu())
            x_for_experts = self.disp_adapter.decode_dispatch(
                z_disp, out_dtype=(torch.float32 if use_ste else flat_x.dtype)
            )
        else:
            x_hat, pkt_repr = self.fullrank_codec.forward_dispatch(flat_x, mode=self.disp_mode)
            if self.capture_probe_packets:
                self.probe_packets_buf.append(pkt_repr.detach().to(torch.float16).cpu())
            x_for_experts = x_hat.float() if use_ste else x_hat

        # Fast native expert execution whenever combine is uncompressed fp16 and no gradient is required!
        if self.comb_mode == "fp16" and self.ef_state is None and not use_ste:
            y_native = self.orig_mlp.experts(x_for_experts.to(hidden_states.dtype), top_k_index, top_k_weights)
            return y_native.reshape(bsz, seq_len, hdim)

        # 2. Per-expert SwiGLU -> [T, 8, d]
        u_all = self.compute_per_expert_outputs_fast(x_for_experts, top_k_index, grad_enabled=use_ste)

        # 3. Combine compression (with optional sequence-bounded Arm E error feedback)
        if self.ef_state is not None and self.comb_mode != "fp16":
            assert not use_ste, "Arm E stateful error feedback is an inference-time codec"
            u_4d = u_all.reshape(bsz, seq_len, self.top_k, hdim)
            idx_3d = top_k_index.reshape(bsz, seq_len, self.top_k)
            u_final = self.ef_state.apply_batched_sequences(
                u_4d, idx_3d, compress_fn=lambda t2d: self._compress_combine_2d(t2d, use_ste=False)
            ).reshape(T, self.top_k, hdim)
        else:
            u_final = self._compress_combine_2d(u_all.reshape(T * self.top_k, hdim), use_ste=use_ste).reshape(
                T, self.top_k, hdim
            )

        y_out = (u_final.float() * top_k_weights.float().unsqueeze(-1)).sum(dim=1)
        return y_out.to(hidden_states.dtype).reshape(bsz, seq_len, hdim)


def instrument_stage1c_model(
    model: nn.Module,
    hadamard_q: torch.Tensor,
    device: torch.device,
) -> Tuple[List[Stage1cOlmoeBlock], nn.ModuleList]:
    cfg = model.config
    n_exp = int(getattr(cfg, "num_experts", getattr(cfg, "num_local_experts", 64)))
    top_k = int(cfg.num_experts_per_tok)
    d_model = int(cfg.hidden_size)
    hq_dev = hadamard_q.to(device)
    fr_codecs = nn.ModuleList([LayerFullRankQuantCodec(d_model, hq_dev) for _ in range(int(cfg.num_hidden_layers))]).to(device)
    wrappers: List[Stage1cOlmoeBlock] = []
    for li, layer in enumerate(model.model.layers):
        w = Stage1cOlmoeBlock(li, layer.mlp, num_experts=n_exp, top_k=top_k, d_model=d_model, fullrank_codec=fr_codecs[li])
        layer.mlp = w
        wrappers.append(w)
    return wrappers, fr_codecs


# ===========================================================================
# 2. Calibration Pass: Per-Channel Stats, Full 2048-Dim PCA Spectrum & 16k Cache
# ===========================================================================

@torch.no_grad()
def calibrate_fullrank_and_pca_spectrum(
    model: nn.Module,
    wrappers: List[Stage1cOlmoeBlock],
    fr_codecs: nn.ModuleList,
    calib_chunks: torch.Tensor,     # [64, 512] = 32,768 tokens
    ste_cache_tokens: int,          # 16,384 tokens (4x Stage 1)
    device: torch.device,
    hb: HeartbeatMonitor,
) -> Dict[str, Any]:
    """
    Single streaming pass over `32,768` disjoint `WikiText-2` `train` tokens collecting:
      1. Per-channel RMS and `p99.95` magnitude statistics for full-rank `int8` & `int4` codecs.
      2. Exact `2048 x 2048` FP32 covariances & full eigenvalue spectrum (`explained_variance_pct`
         and `eckart_young_min_rel_mse` at `dims 64, 128, 256, 512, 1024, 1536`) for both `x_disp`
         and router-weighted `w * u_comb`.
      3. `16,384`-token per-layer activation cache `(X, Y, top_k_idx, top_k_w)` for Arm D `500`-step STE.
    """
    num_layers = len(wrappers)
    d_model = wrappers[0].d_model
    for w in wrappers:
        w.reset_mode()

    cov_disp = [torch.zeros((d_model, d_model), dtype=torch.float32) for _ in range(num_layers)]
    cov_comb = [torch.zeros((d_model, d_model), dtype=torch.float32) for _ in range(num_layers)]
    disp_sq_sum = [torch.zeros(d_model, dtype=torch.float64) for _ in range(num_layers)]
    comb_sq_sum = [torch.zeros(d_model, dtype=torch.float64) for _ in range(num_layers)]
    disp_count = [0 for _ in range(num_layers)]
    comb_count = [0 for _ in range(num_layers)]

    # Track per-batch 99.95th percentile per channel to avoid single-<bos> spike destroying static int8
    disp_p999_batches: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    comb_p999_batches: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]

    cache_X: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    cache_Y: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    cache_I: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    cache_W: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    cached_so_far = 0

    batch_seqs = 4
    n_seqs = calib_chunks.shape[0]
    for s in range(0, n_seqs, batch_seqs):
        b_ids = calib_chunks[s : s + batch_seqs].to(device)
        need_cache = cached_so_far < ste_cache_tokens
        hooks = []

        def _make_hk(li: int, save_sl: bool):
            def _hk(mod: Stage1cOlmoeBlock, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
                x_flat = inp[0].detach().reshape(-1, d_model)
                _, tk_w, tk_i = mod.orig_mlp.gate(x_flat)
                u_all = mod.compute_per_expert_outputs_fast(x_flat, tk_i, grad_enabled=False)  # [T, 8, d]

                xf_cpu = x_flat.float().cpu()
                cov_disp[li].add_(xf_cpu.T @ xf_cpu)
                disp_sq_sum[li].add_(xf_cpu.double().pow(2).sum(dim=0))
                disp_count[li] += int(xf_cpu.shape[0])
                disp_p999_batches[li].append(torch.quantile(xf_cpu.abs(), 0.9995, dim=0))

                uf_2d = u_all.float().reshape(-1, d_model)
                # Subsample or stream full stats on CPU
                uf_cpu = uf_2d.cpu()
                comb_sq_sum[li].add_(uf_cpu.double().pow(2).sum(dim=0))
                comb_count[li] += int(uf_cpu.shape[0])
                comb_p999_batches[li].append(torch.quantile(uf_cpu.abs(), 0.9995, dim=0))

                wu_cpu = (u_all.float() * tk_w.float().unsqueeze(-1)).reshape(-1, d_model).cpu()
                cov_comb[li].add_(wu_cpu.T @ wu_cpu)

                if save_sl:
                    cur_have = sum(t.shape[0] for t in cache_X[li])
                    take = min(x_flat.shape[0], ste_cache_tokens - cur_have)
                    if take > 0:
                        cache_X[li].append(x_flat[:take].detach().to(torch.float16).cpu())
                        cache_Y[li].append(out.detach().reshape(-1, d_model)[:take].to(torch.float16).cpu())
                        cache_I[li].append(tk_i[:take].detach().to(torch.uint8).cpu())
                        cache_W[li].append(tk_w[:take].detach().to(torch.float16).cpu())
            return _hk

        for li, w in enumerate(wrappers):
            hooks.append(w.register_forward_hook(_make_hk(li, need_cache)))
        try:
            _ = model(input_ids=b_ids, use_cache=False)
            sync_dev(device)
        finally:
            for h in hooks:
                h.remove()
        if need_cache:
            cached_so_far = sum(t.shape[0] for t in cache_X[0])

    # Populate calibrated full-rank scales & compute full 2048-eigenvalue PCA spectrum
    hb.update(detail=f"eigendecomposing 16 x 2048 covariances and setting per-channel scales ({calib_chunks.numel():,} calib tokens)")
    V_disp_top1024: List[torch.Tensor] = []
    V_comb_top1024: List[torch.Tensor] = []
    pca_spectrum_layers: List[Dict[str, Any]] = []
    probe_ranks = [d for d in (64, 128, 256, 512, 1024, 1536) if d <= d_model]
    max_keep = min(1024, d_model)

    n_cal_toks = float(calib_chunks.numel())
    for li in range(num_layers):
        d_rms = (disp_sq_sum[li] / max(1, disp_count[li])).sqrt().float()
        c_rms = (comb_sq_sum[li] / max(1, comb_count[li])).sqrt().float()
        # Median of batch 99.95th percentiles gives robust static p99.95 ceiling immune to single-<bos> batch outlier
        d_p999 = torch.stack(disp_p999_batches[li], dim=0).quantile(0.75, dim=0)
        c_p999 = torch.stack(comb_p999_batches[li], dim=0).quantile(0.75, dim=0)
        fr_codecs[li].set_calibrated_scales(
            disp_max_abs=d_p999.to(device),
            disp_rms=d_rms.to(device),
            comb_max_abs=c_p999.to(device),
            comb_rms=c_rms.to(device),
        )

        ev_val_d, ev_vec_d = torch.linalg.eigh(cov_disp[li] / max(1.0, n_cal_toks))
        ev_val_c, ev_vec_c = torch.linalg.eigh(cov_comb[li] / max(1.0, n_cal_toks))
        ev_val_d = ev_val_d.clamp(min=0.0).flip(0)
        ev_val_c = ev_val_c.clamp(min=0.0).flip(0)
        V_disp_top1024.append(ev_vec_d[:, -max_keep:].flip(1).contiguous())
        V_comb_top1024.append(ev_vec_c[:, -max_keep:].flip(1).contiguous())

        tot_d = float(ev_val_d.sum().item()) + 1e-12
        tot_c = float(ev_val_c.sum().item()) + 1e-12
        disp_unexp = {f"dim_{r}": round(1.0 - float(ev_val_d[:r].sum().item()) / tot_d, 5) for r in probe_ranks}
        comb_unexp = {f"dim_{r}": round(1.0 - float(ev_val_c[:r].sum().item()) / tot_c, 5) for r in probe_ranks}
        pca_spectrum_layers.append(dict(
            layer_idx=li,
            dispatch_unexplained_var_fraction=disp_unexp,
            weighted_combine_unexplained_var_fraction=comb_unexp,
            disp_channel_rms_max_to_min_ratio=round(float((d_rms.max() / d_rms.min().clamp(min=1e-6)).item()), 2),
            comb_channel_rms_max_to_min_ratio=round(float((c_rms.max() / c_rms.min().clamp(min=1e-6)).item()), 2),
        ))

    mean_disp_unexp = {
        f"dim_{r}": round(float(np.mean([row["dispatch_unexplained_var_fraction"][f"dim_{r}"] for row in pca_spectrum_layers])), 5)
        for r in probe_ranks
    }
    mean_comb_unexp = {
        f"dim_{r}": round(float(np.mean([row["weighted_combine_unexplained_var_fraction"][f"dim_{r}"] for row in pca_spectrum_layers])), 5)
        for r in probe_ranks
    }

    X_ste = [torch.cat(cache_X[li], dim=0) for li in range(num_layers)]
    Y_ste = [torch.cat(cache_Y[li], dim=0) for li in range(num_layers)]
    I_ste = [torch.cat(cache_I[li], dim=0).long() for li in range(num_layers)]
    W_ste = [torch.cat(cache_W[li], dim=0) for li in range(num_layers)]

    return dict(
        V_disp_top1024=V_disp_top1024,
        V_comb_top1024=V_comb_top1024,
        X_ste=X_ste,
        Y_ste=Y_ste,
        I_ste=I_ste,
        W_ste=W_ste,
        pca_spectrum=dict(
            calib_tokens=int(calib_chunks.numel()),
            mean_dispatch_unexplained_var_fraction=mean_disp_unexp,
            mean_weighted_combine_unexplained_var_fraction=mean_comb_unexp,
            per_layer=pca_spectrum_layers,
        ),
    )


# ===========================================================================
# 3. Evaluation Helpers (Perplexity on 16k Screen / 102k Final + 2x500 Tasks)
# ===========================================================================

@torch.no_grad()
def evaluate_perplexity_chunks(
    model: nn.Module,
    chunks: torch.Tensor,         # [N_seq, L]
    device: torch.device,
    batch_seqs: int = 4,
) -> Tuple[Dict[str, Any], List[float]]:
    n_seqs, seq_len = chunks.shape
    chunk_means: List[float] = []
    total_nll = 0.0
    total_targets = 0
    for s in range(0, n_seqs, batch_seqs):
        b_ids = chunks[s : s + batch_seqs].to(device)
        logits = model(input_ids=b_ids, use_cache=False).logits
        for bi in range(logits.shape[0]):
            losses = F.cross_entropy(logits[bi, :-1].float(), b_ids[bi, 1:], reduction="none")
            s_nll = float(losses.sum().item())
            cnt = int(losses.numel())
            total_nll += s_nll
            total_targets += cnt
            chunk_means.append(round(s_nll / float(cnt), 5))
        del logits
    sync_dev(device)
    mean_nll = total_nll / max(1, total_targets)
    ppl = math.exp(min(30.0, mean_nll))
    return (
        dict(
            n_sequences=int(n_seqs),
            seq_len=int(seq_len),
            total_input_tokens=int(chunks.numel()),
            evaluated_target_tokens=int(total_targets),
            mean_nll=round(mean_nll, 6),
            ppl=round(ppl, 5),
        ),
        chunk_means,
    )


@torch.no_grad()
def evaluate_mc_task_fast_bucketed(
    model: nn.Module,
    tok: Any,
    items: List[Dict[str, Any]],
    option_labels: Sequence[str],
    device: torch.device,
    batch_size: int = 8,
    len_bucket: int = 64,
) -> Dict[str, Any]:
    """
    Zero-swap, fixed-bucket causal single-pass evaluation on `n >= 500` items.
    Pads sequence length to multiples of `len_bucket` (`64`) and final partial batches to
    `batch_size` so MPS reuses at most 7 static shape buckets, and applies `model.lm_head`
    only to the `[B, d_model]` final prompt token (`1.6 MB` instead of `1.4 GB`).
    Bit-exact (`0.0` diff) vs. `evaluate_mc_task_batched` (verified in `run_self_test`).
    """
    opt_groups = _build_option_token_groups(tok, option_labels)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))

    order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt_ids"]))
    preds: List[str] = [""] * len(items)
    correct: List[int] = [0] * len(items)
    margins: List[float] = [0.0] * len(items)

    backbone = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)

    for s in range(0, len(order), batch_size):
        b_idx = order[s : s + batch_size]
        seqs = [items[i]["prompt_ids"] for i in b_idx]
        n_cur = len(seqs)
        lens = [len(sq) for sq in seqs]
        max_l = max(lens)
        pad_l = int(math.ceil(max_l / float(len_bucket)) * len_bucket)
        b_pad = int(batch_size) if n_cur < batch_size else n_cur

        inp = torch.full((b_pad, pad_l), pad_id, dtype=torch.long, device=device)
        for bi, sq in enumerate(seqs):
            inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
        for bi in range(n_cur, b_pad):
            inp[bi, : len(seqs[0])] = inp[0, : len(seqs[0])]

        if backbone is not None and lm_head is not None:
            hidden = backbone(input_ids=inp, use_cache=False).last_hidden_state
            row_ix = torch.arange(n_cur, device=device)
            col_ix = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
            last_h = hidden[row_ix, col_ix]
            last_logits = lm_head(last_h).float()
            del hidden, last_h
        else:
            logits = model(input_ids=inp, use_cache=False).logits
            last_logits = torch.stack([logits[bi, lens[bi] - 1].float() for bi in range(n_cur)], dim=0)
            del logits

        log_probs_batch = F.log_softmax(last_logits, dim=-1)
        for bi, orig_i in enumerate(b_idx):
            log_probs = log_probs_batch[bi]
            scores = [float(torch.logsumexp(log_probs[grp], dim=0).item()) for grp in opt_groups]
            best_k = int(np.argmax(scores))
            sorted_sc = sorted(scores, reverse=True)
            margin = sorted_sc[0] - (sorted_sc[1] if len(sorted_sc) > 1 else 0.0)
            preds[orig_i] = option_labels[best_k]
            correct[orig_i] = int(best_k == int(items[orig_i]["gold_idx"]))
            margins[orig_i] = round(float(margin), 4)
        del last_logits, log_probs_batch, inp
    sync_dev(device)

    acc_pct = round(100.0 * sum(correct) / max(1, len(correct)), 3)
    return dict(
        n=len(items),
        acc_pct=acc_pct,
        preds=preds,
        correct=correct,
        margins=margins,
    )


def configure_wrappers_uniform(
    wrappers: Sequence[Stage1cOlmoeBlock],
    disp_mode: str,
    comb_mode: str,
    disp_adapters: Optional[nn.ModuleList] = None,
    comb_adapters: Optional[nn.ModuleList] = None,
    active_layers: Optional[Sequence[int]] = None,
    ef_mode: Optional[str] = None,
    ef_coeff: float = 0.5,
) -> None:
    active_set = set(range(len(wrappers))) if active_layers is None else set(int(i) for i in active_layers)
    for li, w in enumerate(wrappers):
        w.reset_mode()
        if li in active_set:
            w.disp_mode = disp_mode
            w.comb_mode = comb_mode
            if disp_adapters is not None:
                w.disp_adapter = disp_adapters[li]
            if comb_adapters is not None:
                w.comb_adapter = comb_adapters[li]
            if ef_mode is not None and comb_mode != "fp16":
                w.ef_state = CombineErrorFeedbackState(w.num_experts, w.d_model, mode=ef_mode, coeff=ef_coeff)


# ===========================================================================
# 4. Arm D: 10x+ STE Multi-Budget Training & End-to-End Model-Loss Distillation
# ===========================================================================

def train_ste_multibudget(
    wrappers: List[Stage1cOlmoeBlock],
    V_disp_bases: List[torch.Tensor],
    V_comb_bases: List[torch.Tensor],
    X_ste: List[torch.Tensor],
    Y_ste: List[torch.Tensor],
    I_ste: List[torch.Tensor],
    W_ste: List[torch.Tensor],
    dim: int,
    combine_only: bool,
    budgets: Sequence[int],          # e.g. [0, 45, 200, 500]
    lr: float,
    device: torch.device,
    hb: HeartbeatMonitor,
    label: str,
) -> Tuple[Dict[int, nn.ModuleList], Dict[str, Any]]:
    """
    Trains `LayerLinearPacketAdapter` across `max(budgets)` (`500` steps = `11.1x` Stage 1's `45`)
    on `X_ste` (`16,384` tokens: `14,336` train / `2,048` holdout), saving a deep-copied checkpoint
    at every step count in `budgets` so we can evaluate both holdout `rel_mse` AND held-out PPL
    as a function of adapter training budget!
    """
    num_layers = len(wrappers)
    d_model = wrappers[0].d_model
    max_steps = max(int(b) for b in budgets)
    sorted_budgets = sorted(set(int(b) for b in budgets))

    n_tot = X_ste[0].shape[0]
    n_val = min(2048, max(16, n_tot // 8))
    n_tr = n_tot - n_val

    snapshots: Dict[int, nn.ModuleList] = {
        b: nn.ModuleList([LayerLinearPacketAdapter(d_model, dim) for _ in range(num_layers)]).to(device)
        for b in sorted_budgets
    }
    mse_by_budget: Dict[int, List[float]] = {b: [] for b in sorted_budgets}

    for li in range(num_layers):
        ad = LayerLinearPacketAdapter(d_model, dim).to(device)
        ad.init_orthonormal(V_disp_bases[li], V_comb_bases[li])
        w_mod = wrappers[li]

        x_val = X_ste[li][n_tr:].to(device=device, dtype=torch.float16)
        y_val = Y_ste[li][n_tr:].to(device=device, dtype=torch.float32)
        i_val = I_ste[li][n_tr:].to(device=device)
        wt_val = W_ste[li][n_tr:].to(device=device, dtype=torch.float32)
        y_denom = y_val.pow(2).mean().clamp(min=1e-6)

        # Precompute clean u_val if combine_only so evaluation is instant!
        with torch.no_grad():
            u_val_clean = w_mod.compute_per_expert_outputs_fast(x_val, i_val, grad_enabled=False) if combine_only else None

        def _val_mse() -> float:
            with torch.no_grad():
                if combine_only:
                    assert u_val_clean is not None
                    uh, _ = ad.forward_combine(u_val_clean.reshape(-1, d_model), ste=False)
                else:
                    xh, _ = ad.forward_dispatch(x_val, ste=False)
                    u_v = w_mod.compute_per_expert_outputs_fast(xh, i_val, grad_enabled=False)
                    uh, _ = ad.forward_combine(u_v.reshape(-1, d_model), ste=False)
                yh = (uh.reshape(x_val.shape[0], w_mod.top_k, d_model).float() * wt_val.unsqueeze(-1)).sum(dim=1)
                return float(((yh - y_val).pow(2).mean() / y_denom).item())

        best_mse = _val_mse()
        best_sd = {k: v.detach().clone() for k, v in ad.state_dict().items()}
        for b_init in snapshots:
            snapshots[b_init][li].load_state_dict(best_sd)
        if 0 in snapshots:
            mse_by_budget[0].append(round(best_mse, 6))

        if max_steps > 0 and n_tr >= 16:
            params_to_opt = [ad.A_comb, ad.B_comb] if combine_only else list(ad.parameters())
            for p in ad.parameters():
                p.requires_grad_(False)
            for p in params_to_opt:
                p.requires_grad_(True)

            opt = torch.optim.AdamW(params_to_opt, lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=lr * 0.08)
            bs_tr = min(256, n_tr)

            x_tr_all = X_ste[li][:n_tr]
            y_tr_all = Y_ste[li][:n_tr]
            i_tr_all = I_ste[li][:n_tr]
            w_tr_all = W_ste[li][:n_tr]

            for step_idx in range(1, max_steps + 1):
                b_ix = torch.randint(0, n_tr, (bs_tr,))
                xb = x_tr_all[b_ix].to(device=device, dtype=torch.float16)
                yb = y_tr_all[b_ix].to(device=device, dtype=torch.float32)
                ib = i_tr_all[b_ix].to(device=device)
                wb = w_tr_all[b_ix].to(device=device, dtype=torch.float32)

                if combine_only:
                    with torch.no_grad():
                        u_b = w_mod.compute_per_expert_outputs_fast(xb, ib, grad_enabled=False).float()
                else:
                    xh = ad.decode_dispatch(ad.encode_dispatch(xb, ste=True), out_dtype=torch.float32)
                    u_b = w_mod.compute_per_expert_outputs_fast(xh, ib, grad_enabled=True)

                uh = ad.decode_combine(
                    ad.encode_combine(u_b.reshape(-1, d_model), ste=True), out_dtype=torch.float32
                ).reshape(bs_tr, w_mod.top_k, d_model)
                yh = (uh * wb.unsqueeze(-1)).sum(dim=1)
                loss = (yh - yb).pow(2).mean() / yb.pow(2).mean().clamp(min=1e-6)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params_to_opt, 1.0)
                opt.step()
                sched.step()

                if step_idx in snapshots:
                    cur_m = _val_mse()
                    if cur_m < best_mse:
                        best_mse = cur_m
                        best_sd = {k: v.detach().clone() for k, v in ad.state_dict().items()}
                    snapshots[step_idx][li].load_state_dict(best_sd)
                    for p in snapshots[step_idx][li].parameters():
                        p.requires_grad_(False)
                    mse_by_budget[step_idx].append(round(best_mse, 6))

    for b in sorted_budgets:
        snapshots[b].eval()
        for p in snapshots[b].parameters():
            p.requires_grad_(False)

    summary = {
        f"steps_{b}": dict(
            steps=int(b),
            train_tokens=int(n_tr),
            holdout_calib_tokens=int(n_val),
            mean_holdout_rel_mse=round(float(np.mean(mse_by_budget[b])), 6),
            per_layer_holdout_rel_mse=mse_by_budget[b],
        )
        for b in sorted_budgets
    }
    hb.update(
        detail=(
            f"trained {label} dim={dim}: rel_mse "
            + " -> ".join(f"{b}st:{summary[f'steps_{b}']['mean_holdout_rel_mse']:.4f}" for b in sorted_budgets)
        )
    )
    return snapshots, summary


def train_end_to_end_distillation(
    model: nn.Module,
    wrappers: List[Stage1cOlmoeBlock],
    init_adapters: nn.ModuleList,
    calib_chunks: torch.Tensor,      # [N_cal, 512] strictly WikiText-2 train
    combine_only: bool,
    e2e_steps: int,
    e2e_seq_len: int,
    grad_accum: int,
    lr: float,
    device: torch.device,
    hb: HeartbeatMonitor,
    label: str,
    X_ste: Optional[List[torch.Tensor]] = None,
    Y_ste: Optional[List[torch.Tensor]] = None,
    I_ste: Optional[List[torch.Tensor]] = None,
    W_ste: Optional[List[torch.Tensor]] = None,
) -> Tuple[nn.ModuleList, Dict[str, Any]]:
    """
    End-to-End Frozen-Model Distillation on disjoint `WikiText-2` `train` sequences:
      All 16 layer adapters train jointly with gradients flowing through the frozen 16-layer OLMoE
      model (`0.5 * KL(teacher_logits || student_logits) + 0.5 * next_token_CE`), initialized from
      `init_adapters` (`500`-step STE) and guarded by holdout calibration NLL on the final 4,096
      calibration tokens. Also measures post-distillation per-layer reconstruction `rel_mse` to test
      whether E2E training trades local MSE for downstream logit fidelity!
    """
    num_layers = len(wrappers)
    d_model = wrappers[0].d_model
    dim = init_adapters[0].dim

    e2e_adapters = nn.ModuleList([LayerLinearPacketAdapter(d_model, dim) for _ in range(num_layers)]).to(device)
    for li in range(num_layers):
        e2e_adapters[li].load_state_dict({k: v.detach().clone() for k, v in init_adapters[li].state_dict().items()})

    # Split calibration chunks into E2E train (first 87.5%) and E2E holdout (last 12.5%) — 100% disjoint from WikiText-2 test
    flat_cal = calib_chunks.reshape(-1)
    n_sub = flat_cal.numel() // e2e_seq_len
    sub_seqs = flat_cal[: n_sub * e2e_seq_len].reshape(n_sub, e2e_seq_len)
    n_val_s = max(2, n_sub // 8)
    tr_seqs = sub_seqs[:-n_val_s]
    val_seqs = sub_seqs[-n_val_s:]

    def _eval_calib_val_nll(ad_bank: nn.ModuleList) -> float:
        configure_wrappers_uniform(
            wrappers,
            disp_mode=("fp16" if combine_only else "linear_adapter"),
            comb_mode="linear_adapter",
            disp_adapters=(None if combine_only else ad_bank),
            comb_adapters=ad_bank,
        )
        res, _ = evaluate_perplexity_chunks(model, val_seqs, device, batch_seqs=4)
        return float(res["mean_nll"])

    base_val_nll = _eval_calib_val_nll(e2e_adapters)
    best_val_nll = base_val_nll
    best_sds = [{k: v.detach().clone() for k, v in ad.state_dict().items()} for ad in e2e_adapters]

    # Enable gradients ONLY on active adapter parameters across all 16 layers
    opt_params: List[nn.Parameter] = []
    for li, ad in enumerate(e2e_adapters):
        for p in ad.parameters():
            p.requires_grad_(False)
        active_ps = [ad.A_comb, ad.B_comb] if combine_only else list(ad.parameters())
        for p in active_ps:
            p.requires_grad_(True)
            opt_params.append(p)

    opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, e2e_steps), eta_min=lr * 0.1)

    loss_trace: List[float] = []
    check_every = max(1, e2e_steps // 4)
    loss_scale = 128.0  # Constant mixed-precision scale prevents FP16 underflow across 16 frozen layers

    for step_i in range(1, e2e_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        for _ in range(grad_accum):
            r_ix = int(torch.randint(0, tr_seqs.shape[0], (1,)).item())
            seq = tr_seqs[r_ix : r_ix + 1].to(device)  # [1, e2e_seq_len]

            # 1. Frozen uncompressed teacher logits (no_grad)
            configure_wrappers_uniform(wrappers, disp_mode="fp16", comb_mode="fp16")
            with torch.no_grad():
                t_logits = model(input_ids=seq, use_cache=False).logits[0, :-1].detach().float()
                t_log_probs = F.log_softmax(t_logits, dim=-1)
                del t_logits

            # 2. Student forward+backward through all 16 layers with STE enabled
            configure_wrappers_uniform(
                wrappers,
                disp_mode=("fp16" if combine_only else "linear_adapter"),
                comb_mode="linear_adapter",
                disp_adapters=(None if combine_only else e2e_adapters),
                comb_adapters=e2e_adapters,
            )
            for w in wrappers:
                w.e2e_ste_grad = True

            s_logits = model(input_ids=seq, use_cache=False).logits[0, :-1].float()
            s_log_probs = F.log_softmax(s_logits, dim=-1)
            kl_loss = F.kl_div(s_log_probs, t_log_probs, log_target=True, reduction="batchmean")
            ce_loss = F.cross_entropy(s_logits, seq[0, 1:])
            loss = (0.5 * kl_loss + 0.5 * ce_loss) / float(grad_accum)
            (loss * loss_scale).backward()
            step_loss_val += float(loss.item())
            del s_logits, s_log_probs, t_log_probs, loss

        grads_ok = True
        for p in opt_params:
            if p.grad is not None:
                p.grad.div_(loss_scale)
                if not bool(torch.isfinite(p.grad).all().item()):
                    grads_ok = False
        if grads_ok:
            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
        sched.step()
        loss_trace.append(round(step_loss_val, 5))

        if step_i % check_every == 0 or step_i == e2e_steps:
            for w in wrappers:
                w.e2e_ste_grad = False
            cand_nll = _eval_calib_val_nll(e2e_adapters)
            if cand_nll < best_val_nll:
                best_val_nll = cand_nll
                best_sds = [{k: v.detach().cpu().clone() for k, v in ad.state_dict().items()} for ad in e2e_adapters]
            hb.update(
                detail=(
                    f"E2E distill {label} step {step_i}/{e2e_steps}: train_loss={step_loss_val:.4f} | "
                    f"calib_holdout_ppl {math.exp(min(20.0, base_val_nll)):.2f} -> {math.exp(min(20.0, best_val_nll)):.2f}"
                )
            )

    del opt, sched
    for li, ad in enumerate(e2e_adapters):
        ad.load_state_dict({k: v.to(device) for k, v in best_sds[li].items()})
        for p in ad.parameters():
            p.requires_grad_(False)
    for w in wrappers:
        w.e2e_ste_grad = False
    e2e_adapters.eval()

    # Measure post-E2E per-layer reconstruction relative MSE on the same holdout cache slice as STE!
    post_e2e_mse: List[float] = []
    if X_ste is not None and Y_ste is not None and I_ste is not None and W_ste is not None:
        n_tot = X_ste[0].shape[0]
        n_val = min(2048, n_tot)
        n_tr = n_tot - n_val
        with torch.no_grad():
            for li in range(num_layers):
                ad = e2e_adapters[li]
                w_mod = wrappers[li]
                xv = X_ste[li][n_tr:].to(device=device, dtype=torch.float16)
                yv = Y_ste[li][n_tr:].to(device=device, dtype=torch.float32)
                iv = I_ste[li][n_tr:].to(device=device)
                wv = W_ste[li][n_tr:].to(device=device, dtype=torch.float32)
                xh = xv if combine_only else ad.forward_dispatch(xv, ste=False)[0]
                uv = w_mod.compute_per_expert_outputs_fast(xh, iv, grad_enabled=False)
                uh, _ = ad.forward_combine(uv.reshape(-1, d_model), ste=False)
                yh = (uh.reshape(xv.shape[0], w_mod.top_k, d_model).float() * wv.unsqueeze(-1)).sum(dim=1)
                m = float(((yh - yv).pow(2).mean() / yv.pow(2).mean().clamp(min=1e-6)).item())
                post_e2e_mse.append(round(m, 6))

    return e2e_adapters, dict(
        e2e_steps=int(e2e_steps),
        e2e_seq_len=int(e2e_seq_len),
        grad_accum=int(grad_accum),
        tokens_seen=int(e2e_steps * grad_accum * e2e_seq_len),
        init_calib_holdout_nll=round(base_val_nll, 5),
        init_calib_holdout_ppl=round(math.exp(min(20.0, base_val_nll)), 4),
        best_calib_holdout_nll=round(best_val_nll, 5),
        best_calib_holdout_ppl=round(math.exp(min(20.0, best_val_nll)), 4),
        post_e2e_mean_holdout_rel_mse=(round(float(np.mean(post_e2e_mse)), 6) if post_e2e_mse else None),
        post_e2e_per_layer_rel_mse=post_e2e_mse,
        loss_trace_head_tail=(loss_trace[:5] + loss_trace[-5:] if len(loss_trace) > 10 else loss_trace),
    )


# ===========================================================================
# 5. Token-Identity Inversion Probe for Surviving Arm(s)
# ===========================================================================

def run_stage1c_inversion_probe(
    model: nn.Module,
    wrappers: List[Stage1cOlmoeBlock],
    arm_label: str,
    configure_fn: Any,
    calib_chunks: torch.Tensor,
    eval_chunks: torch.Tensor,
    probe_layers: Sequence[int],
    vocab_size: int,
    device: torch.device,
    n_tokens: int = 16384,
    epochs: int = 12,
) -> Dict[str, Any]:
    """
    Train a 2-layer MLP decoder (`packet_repr -> input_token_id`) on `16,384` calibration tokens
    and report Top-1 / Top-5 recovery on `16,384` disjoint `WikiText-2` `test` tokens vs. uniform
    chance (`1 / 50,304`) and empirical unigram majority chance (`4.3945%`).
    """
    n_seqs = max(1, math.ceil(n_tokens / calib_chunks.shape[1]))
    tr_seqs = calib_chunks[:n_seqs]
    te_seqs = eval_chunks[:n_seqs]
    y_train = tr_seqs.reshape(-1)[:n_tokens].clone()
    y_test = te_seqs.reshape(-1)[:n_tokens].clone()

    most_common_tid, _ = Counter(y_train.tolist()).most_common(1)[0]
    unigram_chance_pct = round(100.0 * float((y_test == most_common_tid).float().mean().item()), 4)
    uniform_chance_pct = round(100.0 / float(vocab_size), 6)

    configure_fn()
    for li in probe_layers:
        wrappers[li].capture_probe_packets = True
        wrappers[li].probe_packets_buf.clear()
    with torch.no_grad():
        for s in range(0, tr_seqs.shape[0], 4):
            _ = model(input_ids=tr_seqs[s : s + 4].to(device), use_cache=False)
    tr_pkts = {li: torch.cat(wrappers[li].probe_packets_buf, dim=0)[: y_train.numel()].float() for li in probe_layers}

    for li in probe_layers:
        wrappers[li].probe_packets_buf.clear()
    with torch.no_grad():
        for s in range(0, te_seqs.shape[0], 4):
            _ = model(input_ids=te_seqs[s : s + 4].to(device), use_cache=False)
    te_pkts = {li: torch.cat(wrappers[li].probe_packets_buf, dim=0)[: y_test.numel()].float() for li in probe_layers}
    for li in probe_layers:
        wrappers[li].capture_probe_packets = False

    out_layers: Dict[str, Any] = {}
    for li in probe_layers:
        X_tr = tr_pkts[li]
        X_te = te_pkts[li]
        in_dim = int(X_tr.shape[-1])
        framed_b = wrappers[li].disp_payload_bytes() + FRAME_HEADER_BYTES

        decoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 384),
            nn.GELU(),
            nn.Linear(384, vocab_size),
        ).to(device)
        opt = torch.optim.AdamW(decoder.parameters(), lr=3e-3, weight_decay=1e-4)
        bs = 512
        for _ in range(epochs):
            perm = torch.randperm(X_tr.shape[0])
            for s in range(0, X_tr.shape[0], bs):
                ix = perm[s : s + bs]
                loss = F.cross_entropy(decoder(X_tr[ix].to(device)), y_train[ix].to(device))
                opt.zero_grad()
                loss.backward()
                opt.step()

        decoder.eval()
        top1_hits = 0
        top5_hits = 0
        with torch.no_grad():
            for s in range(0, X_te.shape[0], bs):
                lg = decoder(X_te[s : s + bs].to(device))
                yb = y_test[s : s + bs].to(device)
                top5 = lg.topk(k=min(5, vocab_size), dim=-1).indices
                top1_hits += int((top5[:, 0] == yb).sum().item())
                top5_hits += int((top5 == yb.unsqueeze(-1)).any(dim=-1).sum().item())

        top1_pct = round(100.0 * top1_hits / float(X_te.shape[0]), 3)
        top5_pct = round(100.0 * top5_hits / float(X_te.shape[0]), 3)
        out_layers[f"layer_{li}"] = dict(
            layer_idx=int(li),
            packet_feature_dim=in_dim,
            dispatch_framed_bytes=int(framed_b),
            top1_acc_pct=top1_pct,
            top5_acc_pct=top5_pct,
            ratio_vs_uniform_chance_x=round(top1_pct / max(1e-9, uniform_chance_pct), 1),
            ratio_vs_unigram_majority_chance_x=round(top1_pct / max(1e-9, unigram_chance_pct), 2),
        )
        del decoder

    return dict(
        probed_arm=arm_label,
        vocab_size=int(vocab_size),
        train_tokens=int(y_train.numel()),
        eval_tokens=int(y_test.numel()),
        uniform_chance_top1_pct=uniform_chance_pct,
        empirical_unigram_majority_chance_top1_pct=unigram_chance_pct,
        layers=out_layers,
    )


# ===========================================================================
# 6. Full Stage 1c Pipeline (Arms A -> D -> B -> C -> E -> Probe -> Latency)
# ===========================================================================

def run_full_stage1c(args: argparse.Namespace) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_all_seeds(args.seed)
    device = select_device(args.device)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    hb_path = args.heartbeat if args.heartbeat else os.path.join(out_dir, "stage1c_heartbeat.json")

    total_steps = 28
    hb = HeartbeatMonitor(hb_path, total_steps=total_steps, interval_sec=15.0)
    step_cur = 0

    # -----------------------------------------------------------------------
    # Step 1: Load Frozen OLMoE-1B-7B FP16 via SafeTensors + Disjoint Corpora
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
    top_k = int(cfg.num_experts_per_tok)
    d_model = int(cfg.hidden_size)
    vocab_size = int(cfg.vocab_size)

    hadamard_q = build_orthogonal_hadamard(d_model, seed=args.seed)
    wrappers, fr_codecs = instrument_stage1c_model(model, hadamard_q, device=device)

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
    screen_chunks = eval_chunks[: min(args.screen_seqs, eval_chunks.shape[0])]  # 32 x 512 = 16,384 screening tokens
    arc_items = corpora["arc_items"]
    boolq_items = corpora["boolq_items"]

    # -----------------------------------------------------------------------
    # Step 2: Uncompressed FP16 Ceiling (102,400 Tokens + 500 ARC + 500 BoolQ)
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("eval_uncompressed_ceiling", step_x=step_cur, detail="evaluating uncompressed_fp16 ceiling on 102,400 tokens + 2x500 tasks")
    configure_wrappers_uniform(wrappers, disp_mode="fp16", comb_mode="fp16")
    base_ppl_res, base_chunk_nlls = evaluate_perplexity_chunks(model, eval_chunks, device, batch_seqs=args.batch_seqs)
    base_screen_res, _ = evaluate_perplexity_chunks(model, screen_chunks, device, batch_seqs=args.batch_seqs)
    base_arc = evaluate_mc_task_fast_bucketed(model, tok, arc_items, ["A", "B", "C", "D"], device, batch_size=args.task_batch_size)
    base_boolq = evaluate_mc_task_fast_bucketed(model, tok, boolq_items, ["No", "Yes"], device, batch_size=args.task_batch_size)
    base_ppl = base_ppl_res["ppl"]
    base_screen_ppl = base_screen_res["ppl"]

    arms_results: Dict[str, Any] = {}
    chunk_nlls_by_arm: Dict[str, List[float]] = {"uncompressed_fp16": base_chunk_nlls}
    arc_correct_by_arm: Dict[str, List[int]] = {"uncompressed_fp16": base_arc["correct"]}
    boolq_correct_by_arm: Dict[str, List[int]] = {"uncompressed_fp16": base_boolq["correct"]}

    arms_results["uncompressed_fp16"] = dict(
        arm_id="uncompressed_fp16",
        arm_group="ceiling",
        scheme="Uncompressed FP16 dispatch (4,104 B) + FP16 combine (4,104 B)",
        wire=custom_packet_wire_accounting(
            num_layers, top_k, d_model, [d_model * 2] * num_layers, [d_model * 2] * num_layers, "uncompressed_fp16"
        ),
        perplexity=dict(**base_ppl_res, delta_ppl=0.0, rel_ppl_increase_pct=0.0, under_2pct_gate_pass=True),
        arc_challenge=dict(
            n=base_arc["n"], acc_pct=base_arc["acc_pct"], delta_acc_pts=0.0,
            ci95_low_pts=0.0, ci95_high_pts=0.0, ci95_includes_zero=True,
            abs_delta_under_1pt=True, non_inferior_gate_pass=True,
        ),
        boolq=dict(
            n=base_boolq["n"], acc_pct=base_boolq["acc_pct"], delta_acc_pts=0.0,
            ci95_low_pts=0.0, ci95_high_pts=0.0, ci95_includes_zero=True,
            abs_delta_under_1pt=True, non_inferior_gate_pass=True,
        ),
        passes_quality_gate=True,
        passes_primary_1048B_gate=False,
        passes_stretch_528B_gate=False,
    )
    hb.update(detail=f"uncompressed_fp16: PPL={base_ppl:.4f} (screen16k={base_screen_ppl:.4f}) | ARC={base_arc['acc_pct']:.2f}% | BoolQ={base_boolq['acc_pct']:.2f}%")

    def _eval_full_arm(
        arm_id: str,
        arm_group: str,
        scheme_desc: str,
        batch_seqs_override: Optional[int] = None,
        task_batch_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        disp_pays = [w.disp_payload_bytes() for w in wrappers]
        comb_pays = [w.comb_payload_bytes() for w in wrappers]
        wire_info = custom_packet_wire_accounting(num_layers, top_k, d_model, disp_pays, comb_pays, scheme_desc)

        bs_eff = batch_seqs_override if batch_seqs_override is not None else args.batch_seqs
        tb_eff = task_batch_override if task_batch_override is not None else args.task_batch_size
        ppl_r, chk_nlls = evaluate_perplexity_chunks(model, eval_chunks, device, batch_seqs=bs_eff)
        arc_r = evaluate_mc_task_fast_bucketed(model, tok, arc_items, ["A", "B", "C", "D"], device, batch_size=tb_eff)
        bq_r = evaluate_mc_task_fast_bucketed(model, tok, boolq_items, ["No", "Yes"], device, batch_size=tb_eff)

        arc_ci = paired_bootstrap_delta_ci95(arc_r["correct"], base_arc["correct"], n_boot=10000, seed=args.seed)
        bq_ci = paired_bootstrap_delta_ci95(bq_r["correct"], base_boolq["correct"], n_boot=10000, seed=args.seed + 1)

        dppl = ppl_r["ppl"] - base_ppl
        rel_pct = 100.0 * dppl / base_ppl
        ppl_ok = bool(rel_pct < 2.0)
        qual_ok = bool(ppl_ok and arc_ci["non_inferior_gate_pass"] and bq_ci["non_inferior_gate_pass"])
        avg_frm = wire_info["avg_packet_framed_bytes"]
        pass_1048 = bool(qual_ok and avg_frm <= 1048.0)
        pass_528 = bool(qual_ok and avg_frm <= 528.0)

        row = dict(
            arm_id=arm_id,
            arm_group=arm_group,
            scheme=scheme_desc,
            wire=wire_info,
            perplexity=dict(**ppl_r, delta_ppl=round(dppl, 5), rel_ppl_increase_pct=round(rel_pct, 3), under_2pct_gate_pass=ppl_ok),
            arc_challenge=arc_ci,
            boolq=bq_ci,
            passes_quality_gate=qual_ok,
            passes_primary_1048B_gate=pass_1048,
            passes_stretch_528B_gate=pass_528,
        )
        arms_results[arm_id] = row
        chunk_nlls_by_arm[arm_id] = chk_nlls
        arc_correct_by_arm[arm_id] = arc_r["correct"]
        boolq_correct_by_arm[arm_id] = bq_r["correct"]
        return row

    def _log_arm(step_num: int, r: Dict[str, Any]) -> None:
        hb.update(
            step_x=step_num,
            detail=(
                f"{r['arm_id']} ({r['wire']['avg_packet_framed_bytes']:.1f}B avg framed, "
                f"{r['wire']['compression_ratio_framed_vs_fp16_x']:.2f}x): "
                f"PPL={r['perplexity']['ppl']:.4f} ({r['perplexity']['rel_ppl_increase_pct']:+.2f}%) | "
                f"ARC={r['arc_challenge']['delta_acc_pts']:+.2f}pts "
                f"[{r['arc_challenge']['ci95_low_pts']:+.2f},{r['arc_challenge']['ci95_high_pts']:+.2f}] | "
                f"BoolQ={r['boolq']['delta_acc_pts']:+.2f}pts "
                f"[{r['boolq']['ci95_low_pts']:+.2f},{r['boolq']['ci95_high_pts']:+.2f}] | "
                f"gate1048={r['passes_primary_1048B_gate']}"
            ),
        )

    # -----------------------------------------------------------------------
    # Step 3: Calibration Pass (Per-Channel Scales, 2048-Dim PCA Spectrum, 16k Cache)
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("calibrate_fullrank_and_pca", step_x=step_cur, detail="collecting per-channel stats, 2048-dim PCA spectrum, and 16,384-tok cache")
    cal_data = calibrate_fullrank_and_pca_spectrum(
        model=model,
        wrappers=wrappers,
        fr_codecs=fr_codecs,
        calib_chunks=calib_chunks,
        ste_cache_tokens=args.ste_cache_tokens,
        device=device,
        hb=hb,
    )
    pca_spectrum = cal_data["pca_spectrum"]
    hb.update(
        detail=(
            f"PCA unexplained variance (disp / w*comb): "
            f"d512={pca_spectrum['mean_dispatch_unexplained_var_fraction'].get('dim_512')}/"
            f"{pca_spectrum['mean_weighted_combine_unexplained_var_fraction'].get('dim_512')}, "
            f"d1024={pca_spectrum['mean_dispatch_unexplained_var_fraction'].get('dim_1024')}/"
            f"{pca_spectrum['mean_weighted_combine_unexplained_var_fraction'].get('dim_1024')}"
        )
    )

    # -----------------------------------------------------------------------
    # Step 4..9: Arm A — Full-Rank Quantization (d = 2048, No Dimension Cut)
    # -----------------------------------------------------------------------
    hb.begin_stage("armA_fullrank_quantization", step_x=step_cur, detail="testing full-rank int8 and int4 wire codecs (d=2048)")
    armA_specs = [
        ("armA1_int8_static_perchannel", "int8_static_perchannel", "Full-rank d=2048 static per-channel INT8 (2,048 B payload / 2,056 B framed)"),
        ("armA2_int8_perchannel_pktgain", "int8_perchannel_pktgain", "Full-rank d=2048 per-channel RMS + 1 FP16 packet gain INT8 (2,050 B payload / 2,058 B framed)"),
        ("armA3_int4_raw_g256", "int4_raw_g256", "Full-rank d=2048 raw group-256 INT4 (1,040 B payload / 1,048 B framed)"),
        ("armA4_int4_perchannel_g512", "int4_perchannel_g512", "Full-rank d=2048 per-channel RMS + group-512 INT4 (1,032 B payload / 1,040 B framed)"),
        ("armA5_int4_hadamard_g512", "int4_hadamard_g512", "Full-rank d=2048 Hadamard-rotated group-512 INT4 (1,032 B payload / 1,040 B framed)"),
        ("armA6_int4_hadamard_g256", "int4_hadamard_g256", "Full-rank d=2048 Hadamard-rotated group-256 INT4 (1,040 B payload / 1,048 B framed)"),
    ]
    for arm_id, mode_key, desc in armA_specs:
        step_cur += 1
        configure_wrappers_uniform(wrappers, disp_mode=mode_key, comb_mode=mode_key)
        r = _eval_full_arm(arm_id, "Arm_A_FullRank_Quant", desc)
        _log_arm(step_cur, r)

    # -----------------------------------------------------------------------
    # Step 10..15: Arm D — Adapter Training Strength (500-Step STE + E2E Distillation)
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("armD_adapter_training_strength", step_x=step_cur, detail="training 500-step STE (16k cache) + 200-step E2E frozen-model distillation")
    ste_budgets = [0, 45, 200, args.ste_steps]

    snaps_d512, ste_info_d512 = train_ste_multibudget(
        wrappers, cal_data["V_disp_top1024"], cal_data["V_comb_top1024"],
        cal_data["X_ste"], cal_data["Y_ste"], cal_data["I_ste"], cal_data["W_ste"],
        dim=512, combine_only=False, budgets=ste_budgets, lr=args.ste_lr, device=device, hb=hb, label="sym_d512",
    )
    snaps_d1024, ste_info_d1024 = train_ste_multibudget(
        wrappers, cal_data["V_disp_top1024"], cal_data["V_comb_top1024"],
        cal_data["X_ste"], cal_data["Y_ste"], cal_data["I_ste"], cal_data["W_ste"],
        dim=1024, combine_only=False, budgets=ste_budgets, lr=args.ste_lr, device=device, hb=hb, label="sym_d1024",
    )

    # Dedicated combine-only 500-step STE adapters for Arm B (dim 512 and dim 256)
    snaps_comb_d512, ste_info_comb_d512 = train_ste_multibudget(
        wrappers, cal_data["V_disp_top1024"], cal_data["V_comb_top1024"],
        cal_data["X_ste"], cal_data["Y_ste"], cal_data["I_ste"], cal_data["W_ste"],
        dim=512, combine_only=True, budgets=[0, args.ste_steps], lr=args.ste_lr, device=device, hb=hb, label="comb_only_d512",
    )
    snaps_comb_d256, ste_info_comb_d256 = train_ste_multibudget(
        wrappers, cal_data["V_disp_top1024"], cal_data["V_comb_top1024"],
        cal_data["X_ste"], cal_data["Y_ste"], cal_data["I_ste"], cal_data["W_ste"],
        dim=256, combine_only=True, budgets=[0, args.ste_steps], lr=args.ste_lr, device=device, hb=hb, label="comb_only_d256",
    )

    # Evaluate 16,384-token screening PPL across all STE budgets (0, 45, 200, 500) to map budget vs PPL curve
    budget_curves: Dict[str, Any] = {"dim_512": {}, "dim_1024": {}}
    for d_tag, snaps, s_info in (("dim_512", snaps_d512, ste_info_d512), ("dim_1024", snaps_d1024, ste_info_d1024)):
        for b_st in sorted(snaps.keys()):
            configure_wrappers_uniform(
                wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
                disp_adapters=snaps[b_st], comb_adapters=snaps[b_st],
            )
            sc_r, _ = evaluate_perplexity_chunks(model, screen_chunks, device, batch_seqs=args.batch_seqs)
            budget_curves[d_tag][f"ste_steps_{b_st}"] = dict(
                steps=int(b_st),
                mean_holdout_rel_mse=s_info[f"steps_{b_st}"]["mean_holdout_rel_mse"],
                screen_16k_ppl=sc_r["ppl"],
                screen_16k_rel_ppl_increase_pct=round(100.0 * (sc_r["ppl"] - base_screen_ppl) / base_screen_ppl, 3),
            )

    # Retain only the 2,048-token holdout slice and move non-active STE adapter banks off MPS before E2E distillation
    n_tot_ste = cal_data["X_ste"][0].shape[0]
    n_val_ste = min(2048, max(16, n_tot_ste // 8))
    X_val_only = [t[-n_val_ste:].clone() for t in cal_data["X_ste"]]
    Y_val_only = [t[-n_val_ste:].clone() for t in cal_data["Y_ste"]]
    I_val_only = [t[-n_val_ste:].clone() for t in cal_data["I_ste"]]
    W_val_only = [t[-n_val_ste:].clone() for t in cal_data["W_ste"]]
    del cal_data

    ste500_sym_d512_cpu = snaps_d512[args.ste_steps].cpu()
    ste500_sym_d1024_cpu = snaps_d1024[args.ste_steps].cpu()
    ste500_comb_d512_cpu = snaps_comb_d512[args.ste_steps].cpu()
    ste500_comb_d256_cpu = snaps_comb_d256[args.ste_steps].cpu()
    configure_wrappers_uniform(wrappers, disp_mode="fp16", comb_mode="fp16")
    del snaps_d512, snaps_d1024, snaps_comb_d512, snaps_comb_d256
    gc.collect()

    # End-to-End Frozen-Model Distillation on disjoint calibration text (`dim 512`, `dim 1024`, and `combine-only dim 512 & 256`)
    step_cur += 1
    e2e_d512, e2e_info_d512 = train_end_to_end_distillation(
        model, wrappers, ste500_sym_d512_cpu, calib_chunks, combine_only=False,
        e2e_steps=args.e2e_steps, e2e_seq_len=args.e2e_seq_len, grad_accum=args.e2e_grad_accum,
        lr=args.e2e_lr, device=device, hb=hb, label="sym_d512",
        X_ste=X_val_only, Y_ste=Y_val_only, I_ste=I_val_only, W_ste=W_val_only,
    )
    e2e_d512_cpu = e2e_d512.cpu()
    configure_wrappers_uniform(wrappers, disp_mode="fp16", comb_mode="fp16")
    del e2e_d512
    gc.collect()

    e2e_d1024, e2e_info_d1024 = train_end_to_end_distillation(
        model, wrappers, ste500_sym_d1024_cpu, calib_chunks, combine_only=False,
        e2e_steps=args.e2e_steps, e2e_seq_len=args.e2e_seq_len, grad_accum=args.e2e_grad_accum,
        lr=args.e2e_lr, device=device, hb=hb, label="sym_d1024",
        X_ste=X_val_only, Y_ste=Y_val_only, I_ste=I_val_only, W_ste=W_val_only,
    )
    e2e_d1024_cpu = e2e_d1024.cpu()
    configure_wrappers_uniform(wrappers, disp_mode="fp16", comb_mode="fp16")
    del e2e_d1024
    gc.collect()

    e2e_comb_d512, e2e_info_comb_d512 = train_end_to_end_distillation(
        model, wrappers, ste500_comb_d512_cpu, calib_chunks, combine_only=True,
        e2e_steps=max(100, args.e2e_steps // 2), e2e_seq_len=args.e2e_seq_len, grad_accum=args.e2e_grad_accum,
        lr=args.e2e_lr, device=device, hb=hb, label="comb_only_d512",
        X_ste=X_val_only, Y_ste=Y_val_only, I_ste=I_val_only, W_ste=W_val_only,
    )
    e2e_comb_d512_cpu = e2e_comb_d512.cpu()
    configure_wrappers_uniform(wrappers, disp_mode="fp16", comb_mode="fp16")
    del e2e_comb_d512
    gc.collect()

    e2e_comb_d256, e2e_info_comb_d256 = train_end_to_end_distillation(
        model, wrappers, ste500_comb_d256_cpu, calib_chunks, combine_only=True,
        e2e_steps=max(100, args.e2e_steps // 2), e2e_seq_len=args.e2e_seq_len, grad_accum=args.e2e_grad_accum,
        lr=args.e2e_lr, device=device, hb=hb, label="comb_only_d256",
        X_ste=X_val_only, Y_ste=Y_val_only, I_ste=I_val_only, W_ste=W_val_only,
    )
    e2e_comb_d256_cpu = e2e_comb_d256.cpu()
    configure_wrappers_uniform(wrappers, disp_mode="fp16", comb_mode="fp16")
    del e2e_comb_d256, X_val_only, Y_val_only, I_val_only, W_val_only
    gc.collect()

    # Persist all Stage 1c full-rank scales and learned/distilled adapters strictly as SafeTensors and reload!
    adapter_banks_to_save = {
        "ste500_sym_d512": ste500_sym_d512_cpu,
        "ste500_sym_d1024": ste500_sym_d1024_cpu,
        "e2e_distill_sym_d512": e2e_d512_cpu,
        "e2e_distill_sym_d1024": e2e_d1024_cpu,
        "e2e_distill_comb_d512": e2e_comb_d512_cpu,
        "e2e_distill_comb_d256": e2e_comb_d256_cpu,
    }
    adapter_specs_dims = {
        "ste500_sym_d512": 512,
        "ste500_sym_d1024": 1024,
        "e2e_distill_sym_d512": 512,
        "e2e_distill_sym_d1024": 1024,
        "e2e_distill_comb_d512": 512,
        "e2e_distill_comb_d256": 256,
    }
    adapters_st_info = save_stage1c_safetensors(
        args.adapters,
        fr_codecs,
        adapter_banks_to_save,
        metadata={"stage": "stage1c_smallest_fix", "model": str(args.model), "seed": str(args.seed)},
    )
    fr_reloaded, reloaded_banks = load_stage1c_safetensors(
        args.adapters, num_layers=num_layers, d_model=d_model,
        hadamard_q=hadamard_q, adapter_specs=adapter_specs_dims, device=torch.device("cpu"),
    )
    del adapter_banks_to_save, ste500_sym_d512_cpu, ste500_sym_d1024_cpu
    del ste500_comb_d512_cpu, ste500_comb_d256_cpu
    del e2e_d512_cpu, e2e_d1024_cpu, e2e_comb_d512_cpu, e2e_comb_d256_cpu
    gc.collect()

    fr_reloaded = fr_reloaded.to(device).eval()
    for li, w in enumerate(wrappers):
        w.fullrank_codec = fr_reloaded[li]

    def _activate_banks(*banks_needed: Optional[nn.ModuleList]) -> None:
        needed_ids = {id(b) for b in banks_needed if b is not None}
        configure_wrappers_uniform(wrappers, disp_mode="fp16", comb_mode="fp16")
        for b in reloaded_banks.values():
            if id(b) not in needed_ids:
                b.cpu()
        gc.collect()
        for b in banks_needed:
            if b is not None:
                b.to(device).eval()

    # Full 102,400-token + 2x500-task evaluation on the 4 Arm D symmetric adapters
    armD_eval_list = [
        ("armD1_ste500_d512", reloaded_banks["ste500_sym_d512"], "Symmetric dim=512 after 500 STE steps on 16,384 calib tokens (528 B framed)"),
        ("armD2_e2e_distill_d512", reloaded_banks["e2e_distill_sym_d512"], "Symmetric dim=512 after 500 STE + 200 E2E KL+CE distillation steps (528 B framed)"),
        ("armD3_ste500_d1024", reloaded_banks["ste500_sym_d1024"], "Symmetric dim=1024 after 500 STE steps on 16,384 calib tokens (1,048 B framed)"),
        ("armD4_e2e_distill_d1024", reloaded_banks["e2e_distill_sym_d1024"], "Symmetric dim=1024 after 500 STE + 200 E2E KL+CE distillation steps (1,048 B framed)"),
    ]
    for arm_id, ad_bank, desc in armD_eval_list:
        step_cur += 1
        _activate_banks(ad_bank)
        configure_wrappers_uniform(
            wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
            disp_adapters=ad_bank, comb_adapters=ad_bank,
        )
        r = _eval_full_arm(arm_id, "Arm_D_Adapter_Training", desc)
        _log_arm(step_cur, r)

    budget_curves["dim_512"]["e2e_distilled"] = dict(
        e2e_steps=args.e2e_steps,
        mean_holdout_rel_mse=e2e_info_d512["post_e2e_mean_holdout_rel_mse"],
        eval_102k_ppl=arms_results["armD2_e2e_distill_d512"]["perplexity"]["ppl"],
        eval_102k_rel_ppl_increase_pct=arms_results["armD2_e2e_distill_d512"]["perplexity"]["rel_ppl_increase_pct"],
    )
    budget_curves["dim_1024"]["e2e_distilled"] = dict(
        e2e_steps=args.e2e_steps,
        mean_holdout_rel_mse=e2e_info_d1024["post_e2e_mean_holdout_rel_mse"],
        eval_102k_ppl=arms_results["armD4_e2e_distill_d1024"]["perplexity"]["ppl"],
        eval_102k_rel_ppl_increase_pct=arms_results["armD4_e2e_distill_d1024"]["perplexity"]["rel_ppl_increase_pct"],
    )

    # -----------------------------------------------------------------------
    # Step 16..20: Arm B — Combine-Only Compression (With Arm D Stronger Combine Adapters)
    # -----------------------------------------------------------------------
    hb.begin_stage("armB_combine_only", step_x=step_cur, detail="testing combine-only dim=512 and dim=256 with FP16, INT8, and Hadamard-INT4 dispatch")
    best_int8_mode = (
        "int8_static_perchannel"
        if arms_results["armA1_int8_static_perchannel"]["perplexity"]["ppl"]
        <= arms_results["armA2_int8_perchannel_pktgain"]["perplexity"]["ppl"]
        else "int8_perchannel_pktgain"
    )
    best_int4_mode = min(
        ["int4_raw_g256", "int4_perchannel_g512", "int4_hadamard_g512", "int4_hadamard_g256"],
        key=lambda m: arms_results[{
            "int4_raw_g256": "armA3_int4_raw_g256",
            "int4_perchannel_g512": "armA4_int4_perchannel_g512",
            "int4_hadamard_g512": "armA5_int4_hadamard_g512",
            "int4_hadamard_g256": "armA6_int4_hadamard_g256",
        }[m]]["perplexity"]["ppl"],
    )

    armB_specs = [
        ("armB1_disp_fp16_comb_d512", "fp16", reloaded_banks["e2e_distill_comb_d512"], "Dispatch FP16 (4,104 B) + Combine E2E-distilled dim=512 (528 B)"),
        ("armB2_disp_int8_comb_d512", best_int8_mode, reloaded_banks["e2e_distill_comb_d512"], f"Dispatch {best_int8_mode} + Combine E2E-distilled dim=512 (528 B)"),
        ("armB3_disp_fp16_comb_d256", "fp16", reloaded_banks["e2e_distill_comb_d256"], "Dispatch FP16 (4,104 B) + Combine E2E-distilled dim=256 (268 B)"),
        ("armB4_disp_int8_comb_d256", best_int8_mode, reloaded_banks["e2e_distill_comb_d256"], f"Dispatch {best_int8_mode} + Combine E2E-distilled dim=256 (268 B)"),
        ("armB5_disp_bestint4_comb_d512", best_int4_mode, reloaded_banks["e2e_distill_comb_d512"], f"Dispatch {best_int4_mode} (~1,040 B) + Combine E2E-distilled dim=512 (528 B)"),
    ]
    for arm_id, d_mode, c_bank, desc in armB_specs:
        step_cur += 1
        _activate_banks(c_bank)
        configure_wrappers_uniform(wrappers, disp_mode=d_mode, comb_mode="linear_adapter", comb_adapters=c_bank)
        r = _eval_full_arm(arm_id, "Arm_B_Combine_Only", desc)
        _log_arm(step_cur, r)

    # -----------------------------------------------------------------------
    # Step 21..24: Arm C — Sensitive Layers Uncompressed + K-Layer 528B Compounding Curve
    # -----------------------------------------------------------------------
    hb.begin_stage("armC_partial_layers_and_compounding", step_x=step_cur, detail="testing layers 1..11, least-8 layers, and K=1..16 compounding threshold at dim=512")
    best_sym_d512 = (
        reloaded_banks["e2e_distill_sym_d512"]
        if arms_results["armD2_e2e_distill_d512"]["perplexity"]["ppl"]
        <= arms_results["armD1_ste500_d512"]["perplexity"]["ppl"]
        else reloaded_banks["ste500_sym_d512"]
    )
    _activate_banks(best_sym_d512)

    step_cur += 1
    layers_1_to_11 = list(range(1, 12))
    configure_wrappers_uniform(
        wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
        disp_adapters=best_sym_d512, comb_adapters=best_sym_d512, active_layers=layers_1_to_11,
    )
    r_c1 = _eval_full_arm(
        "armC1_layers_1_to_11_d512", "Arm_C_Sensitive_Uncompressed",
        "Layers 1..11 compressed at dim=512 (528 B); sensitive layers [0, 12, 13, 14, 15] full FP16",
    )
    _log_arm(step_cur, r_c1)

    step_cur += 1
    least_8_layers = STAGE1_LEAST_TO_MOST_SENSITIVE_LAYERS[:8]
    configure_wrappers_uniform(
        wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
        disp_adapters=best_sym_d512, comb_adapters=best_sym_d512, active_layers=least_8_layers,
    )
    r_c2 = _eval_full_arm(
        "armC2_least8_layers_d512", "Arm_C_Sensitive_Uncompressed",
        f"8 least-sensitive layers {least_8_layers} compressed at dim=512 (528 B); remaining 8 layers full FP16",
    )
    _log_arm(step_cur, r_c2)

    # Exact K-layer cumulative compounding curve (K = 1, 2, 3, 4, 5, 6, 7, 8, 11, 16) in least-sensitive order
    step_cur += 1
    k_values_to_sweep = [1, 2, 3, 4, 5, 6, 7, 8, 11, 16]
    compounding_curve_d512: List[Dict[str, Any]] = []
    for k_cnt in k_values_to_sweep:
        act_l = STAGE1_LEAST_TO_MOST_SENSITIVE_LAYERS[:k_cnt]
        configure_wrappers_uniform(
            wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
            disp_adapters=best_sym_d512, comb_adapters=best_sym_d512, active_layers=act_l,
        )
        sc_r, _ = evaluate_perplexity_chunks(model, screen_chunks, device, batch_seqs=args.batch_seqs)
        rel_sc = 100.0 * (sc_r["ppl"] - base_screen_ppl) / base_screen_ppl
        avg_frm_k = (k_cnt * 528.0 + (num_layers - k_cnt) * (d_model * 2 + FRAME_HEADER_BYTES)) / float(num_layers)
        compounding_curve_d512.append(dict(
            num_compressed_layers=k_cnt,
            compressed_layers=act_l,
            avg_packet_framed_bytes=round(avg_frm_k, 2),
            screen_16k_ppl=sc_r["ppl"],
            screen_16k_delta_ppl=round(sc_r["ppl"] - base_screen_ppl, 5),
            screen_16k_rel_ppl_increase_pct=round(rel_sc, 3),
            under_2pct_on_screen=bool(rel_sc < 2.0),
        ))

    # Also verify exact K=1 (single least-sensitive layer 7 at dim=512) and boundary K* on full 102,400 tokens!
    passing_ks_screen = [row["num_compressed_layers"] for row in compounding_curve_d512 if row["under_2pct_on_screen"]]
    boundary_ks_to_verify_102k = sorted(list({1} | ({max(passing_ks_screen), min(16, max(passing_ks_screen) + 1)} if passing_ks_screen else set())))
    verified_102k_by_k: Dict[str, Any] = {}
    for k_v in boundary_ks_to_verify_102k:
        act_l = STAGE1_LEAST_TO_MOST_SENSITIVE_LAYERS[:k_v]
        configure_wrappers_uniform(
            wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
            disp_adapters=best_sym_d512, comb_adapters=best_sym_d512, active_layers=act_l,
        )
        full_r, _ = evaluate_perplexity_chunks(model, eval_chunks, device, batch_seqs=args.batch_seqs)
        rel_f = 100.0 * (full_r["ppl"] - base_ppl) / base_ppl
        verified_102k_by_k[f"K_{k_v}"] = dict(
            num_compressed_layers=k_v,
            compressed_layers=act_l,
            eval_102k_ppl=full_r["ppl"],
            eval_102k_delta_ppl=round(full_r["ppl"] - base_ppl, 5),
            eval_102k_rel_ppl_increase_pct=round(rel_f, 3),
            under_2pct_on_102k=bool(rel_f < 2.0),
        )
    max_layers_under_2pct_528B = max(
        [0] + [v["num_compressed_layers"] for v in verified_102k_by_k.values() if v["under_2pct_on_102k"]]
    )
    hb.update(
        step_x=step_cur,
        detail=(
            f"Arm C K-layer 528B curve: K=1(L7) 102k delta={verified_102k_by_k['K_1']['eval_102k_rel_ppl_increase_pct']:+.2f}%, "
            f"max_layers_under_2pct={max_layers_under_2pct_528B}"
        ),
    )

    # -----------------------------------------------------------------------
    # Step 25..26: Arm E — Combine Error Feedback (Conditional on Survivable Base from A-D)
    # -----------------------------------------------------------------------
    _activate_banks()
    hb.begin_stage("armE_error_feedback", step_x=step_cur, detail="checking A-D survivable base for sequence-bounded combine error feedback")
    survivable_bases = [
        ak for ak, av in arms_results.items()
        if ak != "uncompressed_fp16" and av["perplexity"]["rel_ppl_increase_pct"] < 10.0
    ]
    armE_report: Dict[str, Any] = dict(
        survivable_bases_found_in_A_to_D=survivable_bases,
        recurrence_equations=dict(
            ef_next_token_residual="r_{l,e}(0)=0; u_tilde_{t,e} = u_{t,e} + beta * r_{l,e}(t_prev); u_hat_{t,e} = Q(u_tilde_{t,e}); r_{l,e}(t) = u_tilde_{t,e} - u_hat_{t,e} (beta=0.5, reset per sequence, 0 extra wire bytes)",
            ef_predictive_delta="m_{l,e}(0)=0; delta_{t,e} = u_{t,e} - alpha * m_{l,e}(t_prev); u_hat_{t,e} = alpha * m_{l,e}(t_prev) + Q(delta_{t,e}); m_{l,e}(t) = u_hat_{t,e} (alpha=0.25, reset per sequence, 0 extra wire bytes)",
        ),
    )
    if survivable_bases:
        step_cur += 1
        configure_wrappers_uniform(
            wrappers, disp_mode=best_int4_mode, comb_mode=best_int4_mode,
            ef_mode="ef_next_token_residual", ef_coeff=0.5,
        )
        r_e1 = _eval_full_arm(
            f"armE1_ef_next_tok_res_{best_int4_mode}", "Arm_E_Error_Feedback",
            f"Full-rank {best_int4_mode} + next-token combine residual feedback (beta=0.5, 0 extra wire B)",
        )
        _log_arm(step_cur, r_e1)

        step_cur += 1
        configure_wrappers_uniform(
            wrappers, disp_mode=best_int4_mode, comb_mode=best_int4_mode,
            ef_mode="ef_predictive_delta", ef_coeff=0.25,
        )
        r_e2 = _eval_full_arm(
            f"armE2_ef_pred_delta_{best_int4_mode}", "Arm_E_Error_Feedback",
            f"Full-rank {best_int4_mode} + Markov predictive combine delta feedback (alpha=0.25, 0 extra wire B)",
        )
        _log_arm(step_cur, r_e2)
    else:
        step_cur += 2
        armE_report["skipped_reason"] = "No arm in A-D reached survivable base (<10% PPL delta)."
        hb.update(step_x=step_cur, detail="Arm E skipped: no survivable base in A-D")

    # -----------------------------------------------------------------------
    # Determine Fixed Advance Stage 1c Gate Verdict
    # -----------------------------------------------------------------------
    passing_528 = [
        ak for ak, av in arms_results.items()
        if ak != "uncompressed_fp16" and av["passes_stretch_528B_gate"]
    ]
    passing_1048 = [
        ak for ak, av in arms_results.items()
        if ak != "uncompressed_fp16" and av["passes_primary_1048B_gate"]
    ]
    passing_any_bytes = [
        ak for ak, av in arms_results.items()
        if ak != "uncompressed_fp16" and av["passes_quality_gate"]
    ]

    if passing_528:
        best_arm_id = min(passing_528, key=lambda k: arms_results[k]["wire"]["avg_packet_framed_bytes"])
        w_best = arms_results[best_arm_id]["wire"]
        gate_status = "PASS_STRETCH_528B"
        gate_headline = (
            f"PASS STRETCH GATE (<=528 B) via {best_arm_id} at {w_best['avg_packet_framed_bytes']:.1f} B framed "
            f"({w_best['compression_ratio_framed_vs_fp16_x']:.2f}x less wire, "
            f"PPL delta {arms_results[best_arm_id]['perplexity']['rel_ppl_increase_pct']:+.2f}%)"
        )
    elif passing_1048:
        best_arm_id = min(
            passing_1048,
            key=lambda k: (arms_results[k]["wire"]["avg_packet_framed_bytes"], arms_results[k]["perplexity"]["ppl"]),
        )
        w_best = arms_results[best_arm_id]["wire"]
        gate_status = "PASS_PRIMARY_1048B"
        gate_headline = (
            f"PASS PRIMARY GATE (<=1,048 B; stretch <=528 B FAIL) via {best_arm_id} at "
            f"{w_best['avg_packet_framed_bytes']:.1f} B framed / {w_best['avg_packet_payload_bytes']:.1f} B payload "
            f"({w_best['compression_ratio_framed_vs_fp16_x']:.2f}x less wire, "
            f"PPL delta {arms_results[best_arm_id]['perplexity']['rel_ppl_increase_pct']:+.2f}%)"
        )
    else:
        cand_le_1048 = [
            ak for ak, av in arms_results.items()
            if ak != "uncompressed_fp16" and av["wire"]["avg_packet_framed_bytes"] <= 1048.0
        ]
        best_arm_id = min(
            cand_le_1048 or [k for k in arms_results if k != "uncompressed_fp16"],
            key=lambda k: arms_results[k]["perplexity"]["rel_ppl_increase_pct"],
        )
        w_best = arms_results[best_arm_id]["wire"]
        gate_status = "FAIL"
        gate_headline = (
            f"FAIL (best <=1,048 B is {best_arm_id} at {w_best['avg_packet_framed_bytes']:.1f} B framed: "
            f"PPL delta {arms_results[best_arm_id]['perplexity']['rel_ppl_increase_pct']:+.2f}%)"
        )

    # -----------------------------------------------------------------------
    # Step 27: Inversion Privacy Probe on Surviving / Best Qualifying Arm
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("inversion_probe", step_x=step_cur, detail=f"running token-identity inversion probe on {best_arm_id}")

    def _configure_for_probe() -> None:
        if best_arm_id.startswith("armA") or best_arm_id.startswith("armE"):
            _activate_banks()
            mode_p = best_int4_mode if "int4" in best_arm_id else best_int8_mode
            if best_arm_id == "armA1_int8_static_perchannel":
                mode_p = "int8_static_perchannel"
            elif best_arm_id == "armA2_int8_perchannel_pktgain":
                mode_p = "int8_perchannel_pktgain"
            elif best_arm_id == "armA3_int4_raw_g256":
                mode_p = "int4_raw_g256"
            elif best_arm_id == "armA4_int4_perchannel_g512":
                mode_p = "int4_perchannel_g512"
            elif best_arm_id == "armA5_int4_hadamard_g512":
                mode_p = "int4_hadamard_g512"
            elif best_arm_id == "armA6_int4_hadamard_g256":
                mode_p = "int4_hadamard_g256"
            configure_wrappers_uniform(wrappers, disp_mode=mode_p, comb_mode=mode_p)
        elif best_arm_id == "armB5_disp_bestint4_comb_d512":
            _activate_banks(reloaded_banks["e2e_distill_comb_d512"])
            configure_wrappers_uniform(
                wrappers, disp_mode=best_int4_mode, comb_mode="linear_adapter",
                comb_adapters=reloaded_banks["e2e_distill_comb_d512"],
            )
        elif "d1024" in best_arm_id:
            _activate_banks(reloaded_banks["e2e_distill_sym_d1024"])
            configure_wrappers_uniform(
                wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
                disp_adapters=reloaded_banks["e2e_distill_sym_d1024"], comb_adapters=reloaded_banks["e2e_distill_sym_d1024"],
            )
        else:
            _activate_banks(best_sym_d512)
            configure_wrappers_uniform(
                wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
                disp_adapters=best_sym_d512, comb_adapters=best_sym_d512,
            )

    inversion_report = run_stage1c_inversion_probe(
        model=model,
        wrappers=wrappers,
        arm_label=best_arm_id,
        configure_fn=_configure_for_probe,
        calib_chunks=calib_chunks,
        eval_chunks=eval_chunks,
        probe_layers=[0, num_layers // 2, num_layers - 1],
        vocab_size=vocab_size,
        device=device,
        n_tokens=args.probe_tokens,
        epochs=12,
    )
    if (
        best_arm_id != "armA2_int8_perchannel_pktgain"
        and arms_results.get("armA2_int8_perchannel_pktgain", {}).get("passes_quality_gate", False)
    ):
        _activate_banks()
        inversion_report["quality_gate_2058B_survivor_probe"] = run_stage1c_inversion_probe(
            model=model,
            wrappers=wrappers,
            arm_label="armA2_int8_perchannel_pktgain",
            configure_fn=lambda: configure_wrappers_uniform(
                wrappers, disp_mode="int8_perchannel_pktgain", comb_mode="int8_perchannel_pktgain"
            ),
            calib_chunks=calib_chunks,
            eval_chunks=eval_chunks,
            probe_layers=[0, num_layers // 2, num_layers - 1],
            vocab_size=vocab_size,
            device=device,
            n_tokens=args.probe_tokens,
            epochs=12,
        )

    # -----------------------------------------------------------------------
    # Step 28: Isolated On-Device Encode/Decode Latency Benchmark on `pro-m5`
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("codec_latency_bench", step_x=step_cur, detail="measuring median and p95 encode/decode latency on pro-m5")
    _activate_banks()
    del model, wrappers
    gc.collect()

    latency_report = benchmark_stage1c_latency(
        fullrank_layer0=fr_reloaded[0],
        adapters_by_dim={
            512: reloaded_banks["e2e_distill_sym_d512"][0].to(device),
            1024: reloaded_banks["e2e_distill_sym_d1024"][0].to(device),
        },
        device=device,
        n_warmup=40,
        n_iters=args.latency_iters,
    )

    repeat_latency_cmd = (
        f"python3 run_stage1c_smallest_fix.py --mode latency_bench "
        f"--adapters {args.adapters} --out results/stage1c_latency_repeat.json"
    )
    rerun_stage1c_cmd = (
        f"/Users/admin/.swarm_venv/bin/python3 run_stage1c_smallest_fix.py --mode full "
        f"--model {args.model} --adapters {args.adapters} --out {args.out}"
    )

    stage_timings = hb.finish(status="completed", detail=gate_headline)

    # Synthesis of Adapter-Limited vs Structure-Limited Verdict
    d512_svd_mse = ste_info_d512["steps_0"]["mean_holdout_rel_mse"]
    d512_ste45_mse = ste_info_d512.get("steps_45", ste_info_d512[f"steps_{args.ste_steps}"])["mean_holdout_rel_mse"]
    d512_ste500_mse = ste_info_d512[f"steps_{args.ste_steps}"]["mean_holdout_rel_mse"]
    d512_pca_floor = pca_spectrum["mean_dispatch_unexplained_var_fraction"].get("dim_512")
    d1024_svd_mse = ste_info_d1024["steps_0"]["mean_holdout_rel_mse"]
    d1024_ste500_mse = ste_info_d1024[f"steps_{args.ste_steps}"]["mean_holdout_rel_mse"]
    d1024_pca_floor = pca_spectrum["mean_dispatch_unexplained_var_fraction"].get("dim_1024")

    adapter_vs_structure_verdict = dict(
        verdict=(
            "STRUCTURE-LIMITED (with minor adapter gain from E2E distillation)"
            if arms_results["armD2_e2e_distill_d512"]["perplexity"]["rel_ppl_increase_pct"] >= 2.0
            else "ADAPTER-LIMITED (rescued by E2E distillation)"
        ),
        dim_512=dict(
            unquantized_pca_unexplained_var_floor_disp=d512_pca_floor,
            unquantized_pca_unexplained_var_floor_weighted_comb=pca_spectrum["mean_weighted_combine_unexplained_var_fraction"].get("dim_512"),
            svd_0step_rel_mse=d512_svd_mse,
            ste_45step_rel_mse=d512_ste45_mse,
            ste_500step_rel_mse=d512_ste500_mse,
            e2e_distill_rel_mse=e2e_info_d512["post_e2e_mean_holdout_rel_mse"],
            stage1_45step_102k_ppl=454.8055,
            ste_500step_102k_ppl=arms_results["armD1_ste500_d512"]["perplexity"]["ppl"],
            e2e_distill_102k_ppl=arms_results["armD2_e2e_distill_d512"]["perplexity"]["ppl"],
        ),
        dim_1024=dict(
            unquantized_pca_unexplained_var_floor_disp=d1024_pca_floor,
            unquantized_pca_unexplained_var_floor_weighted_comb=pca_spectrum["mean_weighted_combine_unexplained_var_fraction"].get("dim_1024"),
            svd_0step_rel_mse=d1024_svd_mse,
            ste_500step_rel_mse=d1024_ste500_mse,
            e2e_distill_rel_mse=e2e_info_d1024["post_e2e_mean_holdout_rel_mse"],
            stage1_45step_102k_ppl=59.0841,
            ste_500step_102k_ppl=arms_results["armD3_ste500_d1024"]["perplexity"]["ppl"],
            e2e_distill_102k_ppl=arms_results["armD4_e2e_distill_d1024"]["perplexity"]["ppl"],
        ),
        budget_progression=budget_curves,
        e2e_distillation_details=dict(
            sym_d512=e2e_info_d512,
            sym_d1024=e2e_info_d1024,
            comb_only_d512=e2e_info_comb_d512,
            comb_only_d256=e2e_info_comb_d256,
        ),
    )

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
        stage="stage1c_smallest_fix_search",
        gate_verdict=dict(
            status=gate_status,
            headline=gate_headline,
            best_qualifying_or_closest_arm=best_arm_id,
            passing_stretch_528B_arms=passing_528,
            passing_primary_1048B_arms=passing_1048,
            passing_any_byte_arms=passing_any_bytes,
            advance_criteria=dict(
                primary_max_avg_framed_packet_bytes=1048.0,
                stretch_max_avg_framed_packet_bytes=528.0,
                max_rel_ppl_increase_pct=2.0,
                downstream_task_rule="Both ARC-Challenge (n=500) and BoolQ (n=500) within 95% paired bootstrap CI of 0 or delta > -1.0 pt",
            ),
        ),
        reproducibility=dict(
            rerun_stage1c_command=rerun_stage1c_cmd,
            repeat_latency_command=repeat_latency_cmd,
            seed=int(args.seed),
            config=vars(args),
            environment=collect_pinned_environment(device),
            stage_timings_sec=stage_timings,
        ),
        corpora=corpora["metadata"],
        pca_eigenvalue_spectrum=pca_spectrum,
        arms=arms_results,
        compounding_analysis_dim512=dict(
            layer_addition_order_least_to_most_sensitive=STAGE1_LEAST_TO_MOST_SENSITIVE_LAYERS,
            max_layers_carrying_528B_under_2pct_ppl=max_layers_under_2pct_528B,
            verified_102k_boundary_points=verified_102k_by_k,
            cumulative_screen_16k_curve=compounding_curve_d512,
        ),
        adapter_vs_structure_analysis=adapter_vs_structure_verdict,
        error_feedback_analysis=armE_report,
        inversion_probe=inversion_report,
        codec_latency_on_host=latency_report,
        artifacts=dict(
            stage1c_adapters_safetensors=adapters_st_info,
            heartbeat_json=file_stat_md5(hb_path),
            script_stage1c_driver=file_stat_md5(os.path.abspath(__file__)),
            module_stage1c_codecs=file_stat_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_stage1c_codecs.py")),
            module_packet_codec=file_stat_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_packet_codec.py")),
            module_signal_logger=file_stat_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_signal_logger.py")),
        ),
        per_example_records=per_example_records,
    )

    with open(args.out, "w") as f:
        json.dump(final_json, f, indent=2)
    out_info = file_stat_md5(args.out)
    print(f"\n[SAVED STAGE 1C RESULTS JSON] {out_info['path']} ({out_info['size_mb']} MB, md5={out_info['md5']})", flush=True)
    print(f"STAGE1C_SMALLEST_FIX_DONE | {gate_headline}", flush=True)
    return final_json


@torch.no_grad()
def _compute_pca_and_holdout_from_saved(
    model: nn.Module,
    wrappers: List[Stage1cOlmoeBlock],
    calib_chunks: torch.Tensor,      # [64, 512]
    ste_cache_tokens: int,           # 16,384 -> holdout is [14336:16384] = calib_chunks[28:32]
    device: torch.device,
    hb: HeartbeatMonitor,
) -> Dict[str, Any]:
    """
    Zero-swap forward-only pass over `calib_chunks` (`32,768` tokens) recovering the exact
    `2048`-dim PCA spectrum, `0`-step SVD bases, and `[14336:16384]` `2,048`-token holdout slice
    without allocating the `16,384`-token STE training cache or touching persisted `fr_codecs` scales.
    """
    num_layers = len(wrappers)
    d_model = wrappers[0].d_model
    configure_wrappers_uniform(wrappers, disp_mode="fp16", comb_mode="fp16")

    cov_disp = [torch.zeros((d_model, d_model), dtype=torch.float32) for _ in range(num_layers)]
    cov_comb = [torch.zeros((d_model, d_model), dtype=torch.float32) for _ in range(num_layers)]
    disp_sq_sum = [torch.zeros(d_model, dtype=torch.float64) for _ in range(num_layers)]
    comb_sq_sum = [torch.zeros(d_model, dtype=torch.float64) for _ in range(num_layers)]
    disp_count = [0 for _ in range(num_layers)]
    comb_count = [0 for _ in range(num_layers)]

    n_val = min(2048, max(16, ste_cache_tokens // 8))
    n_tr = ste_cache_tokens - n_val
    val_X: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    val_Y: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    val_I: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    val_W: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]

    batch_seqs = 4
    n_seqs = calib_chunks.shape[0]
    seq_len = calib_chunks.shape[1]
    for s in range(0, n_seqs, batch_seqs):
        b_ids = calib_chunks[s : s + batch_seqs].to(device)
        tok_start = s * seq_len
        tok_end = tok_start + b_ids.numel()
        overlaps_val = (tok_end > n_tr) and (tok_start < ste_cache_tokens)
        hooks = []

        def _make_hk(li: int, ov: bool, t0: int):
            def _hk(mod: Stage1cOlmoeBlock, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
                x_flat = inp[0].detach().reshape(-1, d_model)
                _, tk_w, tk_i = mod.orig_mlp.gate(x_flat)
                u_all = mod.compute_per_expert_outputs_fast(x_flat, tk_i, grad_enabled=False)

                xf_cpu = x_flat.float().cpu()
                cov_disp[li].add_(xf_cpu.T @ xf_cpu)
                disp_sq_sum[li].add_(xf_cpu.double().pow(2).sum(dim=0))
                disp_count[li] += int(xf_cpu.shape[0])

                uf_cpu = u_all.float().reshape(-1, d_model).cpu()
                comb_sq_sum[li].add_(uf_cpu.double().pow(2).sum(dim=0))
                comb_count[li] += int(uf_cpu.shape[0])

                wu_cpu = (u_all.float() * tk_w.float().unsqueeze(-1)).reshape(-1, d_model).cpu()
                cov_comb[li].add_(wu_cpu.T @ wu_cpu)

                if ov:
                    lo = max(0, n_tr - t0)
                    hi = min(x_flat.shape[0], ste_cache_tokens - t0)
                    if hi > lo:
                        val_X[li].append(x_flat[lo:hi].detach().to(torch.float16).cpu())
                        val_Y[li].append(out.detach().reshape(-1, d_model)[lo:hi].to(torch.float16).cpu())
                        val_I[li].append(tk_i[lo:hi].detach().to(torch.uint8).cpu())
                        val_W[li].append(tk_w[lo:hi].detach().to(torch.float16).cpu())
            return _hk

        for li, w in enumerate(wrappers):
            hooks.append(w.register_forward_hook(_make_hk(li, overlaps_val, tok_start)))
        try:
            _ = model(input_ids=b_ids, use_cache=False)
            sync_dev(device)
        finally:
            for h in hooks:
                h.remove()

    hb.update(detail=f"eigendecomposing 16 x 2048 covariances ({calib_chunks.numel():,} calib tokens)")
    V_disp_top1024: List[torch.Tensor] = []
    V_comb_top1024: List[torch.Tensor] = []
    pca_spectrum_layers: List[Dict[str, Any]] = []
    probe_ranks = [d for d in (64, 128, 256, 512, 1024, 1536) if d <= d_model]
    max_keep = min(1024, d_model)
    n_cal_toks = float(calib_chunks.numel())

    for li in range(num_layers):
        d_rms = (disp_sq_sum[li] / max(1, disp_count[li])).sqrt().float()
        c_rms = (comb_sq_sum[li] / max(1, comb_count[li])).sqrt().float()
        ev_val_d, ev_vec_d = torch.linalg.eigh(cov_disp[li] / max(1.0, n_cal_toks))
        ev_val_c, ev_vec_c = torch.linalg.eigh(cov_comb[li] / max(1.0, n_cal_toks))
        ev_val_d = ev_val_d.clamp(min=0.0).flip(0)
        ev_val_c = ev_val_c.clamp(min=0.0).flip(0)
        V_disp_top1024.append(ev_vec_d[:, -max_keep:].flip(1).contiguous())
        V_comb_top1024.append(ev_vec_c[:, -max_keep:].flip(1).contiguous())

        tot_d = float(ev_val_d.sum().item()) + 1e-12
        tot_c = float(ev_val_c.sum().item()) + 1e-12
        disp_unexp = {f"dim_{r}": round(1.0 - float(ev_val_d[:r].sum().item()) / tot_d, 5) for r in probe_ranks}
        comb_unexp = {f"dim_{r}": round(1.0 - float(ev_val_c[:r].sum().item()) / tot_c, 5) for r in probe_ranks}
        pca_spectrum_layers.append(dict(
            layer_idx=li,
            dispatch_unexplained_var_fraction=disp_unexp,
            weighted_combine_unexplained_var_fraction=comb_unexp,
            disp_channel_rms_max_to_min_ratio=round(float((d_rms.max() / d_rms.min().clamp(min=1e-6)).item()), 2),
            comb_channel_rms_max_to_min_ratio=round(float((c_rms.max() / c_rms.min().clamp(min=1e-6)).item()), 2),
        ))

    mean_disp_unexp = {
        f"dim_{r}": round(float(np.mean([row["dispatch_unexplained_var_fraction"][f"dim_{r}"] for row in pca_spectrum_layers])), 5)
        for r in probe_ranks
    }
    mean_comb_unexp = {
        f"dim_{r}": round(float(np.mean([row["weighted_combine_unexplained_var_fraction"][f"dim_{r}"] for row in pca_spectrum_layers])), 5)
        for r in probe_ranks
    }
    return dict(
        V_disp_top1024=V_disp_top1024,
        V_comb_top1024=V_comb_top1024,
        X_val=[torch.cat(val_X[li], dim=0) for li in range(num_layers)],
        Y_val=[torch.cat(val_Y[li], dim=0) for li in range(num_layers)],
        I_val=[torch.cat(val_I[li], dim=0).long() for li in range(num_layers)],
        W_val=[torch.cat(val_W[li], dim=0) for li in range(num_layers)],
        pca_spectrum=dict(
            calib_tokens=int(calib_chunks.numel()),
            mean_dispatch_unexplained_var_fraction=mean_disp_unexp,
            mean_weighted_combine_unexplained_var_fraction=mean_comb_unexp,
            per_layer=pca_spectrum_layers,
        ),
    )


@torch.no_grad()
def _eval_bank_holdout_rel_mse(
    wrappers: List[Stage1cOlmoeBlock],
    ad_bank: nn.ModuleList,
    combine_only: bool,
    X_val: List[torch.Tensor],
    Y_val: List[torch.Tensor],
    I_val: List[torch.Tensor],
    W_val: List[torch.Tensor],
    device: torch.device,
) -> List[float]:
    d_model = wrappers[0].d_model
    per_layer: List[float] = []
    for li, w_mod in enumerate(wrappers):
        ad = ad_bank[li].to(device).eval()
        xv = X_val[li].to(device=device, dtype=torch.float16)
        yv = Y_val[li].to(device=device, dtype=torch.float32)
        iv = I_val[li].to(device=device)
        wv = W_val[li].to(device=device, dtype=torch.float32)
        xh = xv if combine_only else ad.forward_dispatch(xv, ste=False)[0]
        uv = w_mod.compute_per_expert_outputs_fast(xh, iv, grad_enabled=False)
        uh, _ = ad.forward_combine(uv.reshape(-1, d_model), ste=False)
        yh = (uh.reshape(xv.shape[0], w_mod.top_k, d_model).float() * wv.unsqueeze(-1)).sum(dim=1)
        m = float(((yh - yv).pow(2).mean() / yv.pow(2).mean().clamp(min=1e-6)).item())
        per_layer.append(round(m, 6))
        ad.cpu()
    return per_layer


def run_eval_from_safetensors(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Zero-swap evaluation pass (`~15 GB` steady RSS on `pro-m5`) using an already-trained,
    persisted `results/stage1c_adapters.safetensors` (`448` tensors: all 16 layers' calibrated
    full-rank scales + all 6 STE-500 and E2E-distilled adapter banks). Never overwrites
    `args.adapters` and keeps inactive adapter banks on CPU so Metal never swaps.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not os.path.exists(args.adapters):
        raise FileNotFoundError(f"--mode eval_from_safetensors requires existing {args.adapters}")

    set_all_seeds(args.seed)
    device = select_device(args.device)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    hb_path = args.heartbeat if args.heartbeat else os.path.join(out_dir, "stage1c_heartbeat.json")

    total_steps = 28
    hb = HeartbeatMonitor(hb_path, total_steps=total_steps, interval_sec=15.0)
    step_cur = 1
    hb.begin_stage("load_model_corpora_and_safetensors", step_x=step_cur, detail=f"loading {args.model} fp16 + {args.adapters} on {device}")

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
    top_k = int(cfg.num_experts_per_tok)
    d_model = int(cfg.hidden_size)
    vocab_size = int(cfg.vocab_size)

    hadamard_q = build_orthogonal_hadamard(d_model, seed=args.seed)
    wrappers, _ = instrument_stage1c_model(model, hadamard_q, device=device)

    adapter_specs_dims = {
        "ste500_sym_d512": 512,
        "ste500_sym_d1024": 1024,
        "e2e_distill_sym_d512": 512,
        "e2e_distill_sym_d1024": 1024,
        "e2e_distill_comb_d512": 512,
        "e2e_distill_comb_d256": 256,
    }
    adapters_st_info = file_stat_md5(args.adapters)
    fr_reloaded, reloaded_banks = load_stage1c_safetensors(
        args.adapters, num_layers=num_layers, d_model=d_model,
        hadamard_q=hadamard_q, adapter_specs=adapter_specs_dims, device=torch.device("cpu"),
    )
    fr_reloaded = fr_reloaded.to(device).eval()
    for li, w in enumerate(wrappers):
        w.fullrank_codec = fr_reloaded[li]

    def _activate_banks(*banks_needed: Optional[nn.ModuleList]) -> None:
        needed_ids = {id(b) for b in banks_needed if b is not None}
        configure_wrappers_uniform(wrappers, disp_mode="fp16", comb_mode="fp16")
        for b in reloaded_banks.values():
            if id(b) not in needed_ids:
                b.cpu()
        gc.collect()
        for b in banks_needed:
            if b is not None:
                b.to(device).eval()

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
    screen_chunks = eval_chunks[: min(args.screen_seqs, eval_chunks.shape[0])]
    arc_items = corpora["arc_items"]
    boolq_items = corpora["boolq_items"]

    # Step 2: Uncompressed FP16 Ceiling
    step_cur = 2
    hb.begin_stage("eval_uncompressed_ceiling", step_x=step_cur, detail="evaluating uncompressed_fp16 ceiling on 102,400 tokens + 2x500 tasks")
    _activate_banks()
    base_ppl_res, base_chunk_nlls = evaluate_perplexity_chunks(model, eval_chunks, device, batch_seqs=args.batch_seqs)
    base_screen_res, _ = evaluate_perplexity_chunks(model, screen_chunks, device, batch_seqs=args.batch_seqs)
    base_arc = evaluate_mc_task_fast_bucketed(model, tok, arc_items, ["A", "B", "C", "D"], device, batch_size=args.task_batch_size)
    base_boolq = evaluate_mc_task_fast_bucketed(model, tok, boolq_items, ["No", "Yes"], device, batch_size=args.task_batch_size)
    base_ppl = base_ppl_res["ppl"]
    base_screen_ppl = base_screen_res["ppl"]

    arms_results: Dict[str, Any] = {}
    chunk_nlls_by_arm: Dict[str, List[float]] = {"uncompressed_fp16": base_chunk_nlls}
    arc_correct_by_arm: Dict[str, List[int]] = {"uncompressed_fp16": base_arc["correct"]}
    boolq_correct_by_arm: Dict[str, List[int]] = {"uncompressed_fp16": base_boolq["correct"]}

    arms_results["uncompressed_fp16"] = dict(
        arm_id="uncompressed_fp16",
        arm_group="ceiling",
        scheme="Uncompressed FP16 dispatch (4,104 B) + FP16 combine (4,104 B)",
        wire=custom_packet_wire_accounting(
            num_layers, top_k, d_model, [d_model * 2] * num_layers, [d_model * 2] * num_layers, "uncompressed_fp16"
        ),
        perplexity=dict(**base_ppl_res, delta_ppl=0.0, rel_ppl_increase_pct=0.0, under_2pct_gate_pass=True),
        arc_challenge=dict(
            n=base_arc["n"], acc_pct=base_arc["acc_pct"], delta_acc_pts=0.0,
            ci95_low_pts=0.0, ci95_high_pts=0.0, ci95_includes_zero=True,
            abs_delta_under_1pt=True, non_inferior_gate_pass=True,
        ),
        boolq=dict(
            n=base_boolq["n"], acc_pct=base_boolq["acc_pct"], delta_acc_pts=0.0,
            ci95_low_pts=0.0, ci95_high_pts=0.0, ci95_includes_zero=True,
            abs_delta_under_1pt=True, non_inferior_gate_pass=True,
        ),
        passes_quality_gate=True,
        passes_primary_1048B_gate=False,
        passes_stretch_528B_gate=False,
    )
    hb.update(detail=f"uncompressed_fp16: PPL={base_ppl:.4f} (screen16k={base_screen_ppl:.4f}) | ARC={base_arc['acc_pct']:.2f}% | BoolQ={base_boolq['acc_pct']:.2f}%")

    def _eval_full_arm(
        arm_id: str,
        arm_group: str,
        scheme_desc: str,
        batch_seqs_override: Optional[int] = None,
        task_batch_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        disp_pays = [w.disp_payload_bytes() for w in wrappers]
        comb_pays = [w.comb_payload_bytes() for w in wrappers]
        wire_info = custom_packet_wire_accounting(num_layers, top_k, d_model, disp_pays, comb_pays, scheme_desc)

        bs_eff = batch_seqs_override if batch_seqs_override is not None else args.batch_seqs
        tb_eff = task_batch_override if task_batch_override is not None else args.task_batch_size
        ppl_r, chk_nlls = evaluate_perplexity_chunks(model, eval_chunks, device, batch_seqs=bs_eff)
        arc_r = evaluate_mc_task_fast_bucketed(model, tok, arc_items, ["A", "B", "C", "D"], device, batch_size=tb_eff)
        bq_r = evaluate_mc_task_fast_bucketed(model, tok, boolq_items, ["No", "Yes"], device, batch_size=tb_eff)

        arc_ci = paired_bootstrap_delta_ci95(arc_r["correct"], base_arc["correct"], n_boot=10000, seed=args.seed)
        bq_ci = paired_bootstrap_delta_ci95(bq_r["correct"], base_boolq["correct"], n_boot=10000, seed=args.seed + 1)

        dppl = ppl_r["ppl"] - base_ppl
        rel_pct = 100.0 * dppl / base_ppl
        ppl_ok = bool(rel_pct < 2.0)
        qual_ok = bool(ppl_ok and arc_ci["non_inferior_gate_pass"] and bq_ci["non_inferior_gate_pass"])
        avg_frm = wire_info["avg_packet_framed_bytes"]
        pass_1048 = bool(qual_ok and avg_frm <= 1048.0)
        pass_528 = bool(qual_ok and avg_frm <= 528.0)

        row = dict(
            arm_id=arm_id,
            arm_group=arm_group,
            scheme=scheme_desc,
            wire=wire_info,
            perplexity=dict(**ppl_r, delta_ppl=round(dppl, 5), rel_ppl_increase_pct=round(rel_pct, 3), under_2pct_gate_pass=ppl_ok),
            arc_challenge=arc_ci,
            boolq=bq_ci,
            passes_quality_gate=qual_ok,
            passes_primary_1048B_gate=pass_1048,
            passes_stretch_528B_gate=pass_528,
        )
        arms_results[arm_id] = row
        chunk_nlls_by_arm[arm_id] = chk_nlls
        arc_correct_by_arm[arm_id] = arc_r["correct"]
        boolq_correct_by_arm[arm_id] = bq_r["correct"]
        return row

    def _log_arm(step_num: int, r: Dict[str, Any]) -> None:
        hb.update(
            step_x=step_num,
            detail=(
                f"{r['arm_id']} ({r['wire']['avg_packet_framed_bytes']:.1f}B avg framed, "
                f"{r['wire']['compression_ratio_framed_vs_fp16_x']:.2f}x): "
                f"PPL={r['perplexity']['ppl']:.4f} ({r['perplexity']['rel_ppl_increase_pct']:+.2f}%) | "
                f"ARC={r['arc_challenge']['delta_acc_pts']:+.2f}pts "
                f"[{r['arc_challenge']['ci95_low_pts']:+.2f},{r['arc_challenge']['ci95_high_pts']:+.2f}] | "
                f"BoolQ={r['boolq']['delta_acc_pts']:+.2f}pts "
                f"[{r['boolq']['ci95_low_pts']:+.2f},{r['boolq']['ci95_high_pts']:+.2f}] | "
                f"gate1048={r['passes_primary_1048B_gate']}"
            ),
        )

    # Step 3: Exact 2048-Dim PCA Spectrum & Holdout MSE Analysis on Saved Adapters
    step_cur = 3
    hb.begin_stage("pca_and_holdout_mse_from_saved", step_x=step_cur, detail="computing 2048-dim PCA spectrum and 2,048-tok holdout rel_mse")
    pca_hold = _compute_pca_and_holdout_from_saved(
        model=model, wrappers=wrappers, calib_chunks=calib_chunks,
        ste_cache_tokens=args.ste_cache_tokens, device=device, hb=hb,
    )
    pca_spectrum = pca_hold["pca_spectrum"]
    hb.update(
        detail=(
            f"PCA unexplained variance (disp / w*comb): "
            f"d512={pca_spectrum['mean_dispatch_unexplained_var_fraction'].get('dim_512')}/"
            f"{pca_spectrum['mean_weighted_combine_unexplained_var_fraction'].get('dim_512')}, "
            f"d1024={pca_spectrum['mean_dispatch_unexplained_var_fraction'].get('dim_1024')}/"
            f"{pca_spectrum['mean_weighted_combine_unexplained_var_fraction'].get('dim_1024')}"
        )
    )

    svd0_d512 = nn.ModuleList([LayerLinearPacketAdapter(d_model, 512) for _ in range(num_layers)])
    svd0_d1024 = nn.ModuleList([LayerLinearPacketAdapter(d_model, 1024) for _ in range(num_layers)])
    for li in range(num_layers):
        svd0_d512[li].init_orthonormal(pca_hold["V_disp_top1024"][li], pca_hold["V_comb_top1024"][li])
        svd0_d1024[li].init_orthonormal(pca_hold["V_disp_top1024"][li], pca_hold["V_comb_top1024"][li])

    X_v, Y_v, I_v, W_v = pca_hold["X_val"], pca_hold["Y_val"], pca_hold["I_val"], pca_hold["W_val"]
    mse_svd0_d512 = _eval_bank_holdout_rel_mse(wrappers, svd0_d512, False, X_v, Y_v, I_v, W_v, device)
    mse_ste500_d512 = _eval_bank_holdout_rel_mse(wrappers, reloaded_banks["ste500_sym_d512"], False, X_v, Y_v, I_v, W_v, device)
    mse_e2e_d512 = _eval_bank_holdout_rel_mse(wrappers, reloaded_banks["e2e_distill_sym_d512"], False, X_v, Y_v, I_v, W_v, device)

    mse_svd0_d1024 = _eval_bank_holdout_rel_mse(wrappers, svd0_d1024, False, X_v, Y_v, I_v, W_v, device)
    mse_ste500_d1024 = _eval_bank_holdout_rel_mse(wrappers, reloaded_banks["ste500_sym_d1024"], False, X_v, Y_v, I_v, W_v, device)
    mse_e2e_d1024 = _eval_bank_holdout_rel_mse(wrappers, reloaded_banks["e2e_distill_sym_d1024"], False, X_v, Y_v, I_v, W_v, device)

    mse_e2e_comb512 = _eval_bank_holdout_rel_mse(wrappers, reloaded_banks["e2e_distill_comb_d512"], True, X_v, Y_v, I_v, W_v, device)
    mse_e2e_comb256 = _eval_bank_holdout_rel_mse(wrappers, reloaded_banks["e2e_distill_comb_d256"], True, X_v, Y_v, I_v, W_v, device)
    del pca_hold, X_v, Y_v, I_v, W_v

    budget_curves: Dict[str, Any] = {"dim_512": {}, "dim_1024": {}}
    for d_tag, svd_b, m_svd, ste_b, m_ste, m_45, m_200 in (
        ("dim_512", svd0_d512, mse_svd0_d512, reloaded_banks["ste500_sym_d512"], mse_ste500_d512, 0.4637, 0.4593),
        ("dim_1024", svd0_d1024, mse_svd0_d1024, reloaded_banks["ste500_sym_d1024"], mse_ste500_d1024, 0.2684, 0.2684),
    ):
        svd_b.to(device).eval()
        configure_wrappers_uniform(wrappers, "linear_adapter", "linear_adapter", disp_adapters=svd_b, comb_adapters=svd_b)
        sc0, _ = evaluate_perplexity_chunks(model, screen_chunks, device, batch_seqs=args.batch_seqs)
        configure_wrappers_uniform(wrappers, "fp16", "fp16")
        svd_b.cpu()

        _activate_banks(ste_b)
        configure_wrappers_uniform(wrappers, "linear_adapter", "linear_adapter", disp_adapters=ste_b, comb_adapters=ste_b)
        sc500, _ = evaluate_perplexity_chunks(model, screen_chunks, device, batch_seqs=args.batch_seqs)
        _activate_banks()

        budget_curves[d_tag]["ste_steps_0"] = dict(
            steps=0, mean_holdout_rel_mse=round(float(np.mean(m_svd)), 6),
            screen_16k_ppl=sc0["ppl"],
            screen_16k_rel_ppl_increase_pct=round(100.0 * (sc0["ppl"] - base_screen_ppl) / base_screen_ppl, 3),
        )
        budget_curves[d_tag]["ste_steps_45"] = dict(steps=45, mean_holdout_rel_mse=m_45)
        budget_curves[d_tag]["ste_steps_200"] = dict(steps=200, mean_holdout_rel_mse=m_200)
        budget_curves[d_tag][f"ste_steps_{args.ste_steps}"] = dict(
            steps=int(args.ste_steps), mean_holdout_rel_mse=round(float(np.mean(m_ste)), 6),
            screen_16k_ppl=sc500["ppl"],
            screen_16k_rel_ppl_increase_pct=round(100.0 * (sc500["ppl"] - base_screen_ppl) / base_screen_ppl, 3),
        )
    del svd0_d512, svd0_d1024
    gc.collect()

    flat_cal = calib_chunks.reshape(-1)
    n_sub = flat_cal.numel() // args.e2e_seq_len
    sub_seqs = flat_cal[: n_sub * args.e2e_seq_len].reshape(n_sub, args.e2e_seq_len)
    val_seqs = sub_seqs[-max(2, n_sub // 8):]

    def _calib_holdout_nll(bank_obj: nn.ModuleList, comb_only: bool) -> float:
        _activate_banks(bank_obj)
        configure_wrappers_uniform(
            wrappers, disp_mode=("fp16" if comb_only else "linear_adapter"),
            comb_mode="linear_adapter",
            disp_adapters=(None if comb_only else bank_obj),
            comb_adapters=bank_obj,
        )
        r_v, _ = evaluate_perplexity_chunks(model, val_seqs, device, batch_seqs=4)
        _activate_banks()
        return float(r_v["mean_nll"])

    nll_init_d512 = _calib_holdout_nll(reloaded_banks["ste500_sym_d512"], False)
    nll_best_d512 = _calib_holdout_nll(reloaded_banks["e2e_distill_sym_d512"], False)
    nll_init_d1024 = _calib_holdout_nll(reloaded_banks["ste500_sym_d1024"], False)
    nll_best_d1024 = _calib_holdout_nll(reloaded_banks["e2e_distill_sym_d1024"], False)
    nll_best_c512 = _calib_holdout_nll(reloaded_banks["e2e_distill_comb_d512"], True)
    nll_best_c256 = _calib_holdout_nll(reloaded_banks["e2e_distill_comb_d256"], True)

    e2e_info_d512 = dict(
        e2e_steps=int(args.e2e_steps), e2e_seq_len=int(args.e2e_seq_len), grad_accum=int(args.e2e_grad_accum),
        tokens_seen=int(args.e2e_steps * args.e2e_grad_accum * args.e2e_seq_len),
        init_calib_holdout_nll=round(nll_init_d512, 5),
        init_calib_holdout_ppl=round(math.exp(min(20.0, nll_init_d512)), 4),
        best_calib_holdout_nll=round(nll_best_d512, 5),
        best_calib_holdout_ppl=round(math.exp(min(20.0, nll_best_d512)), 4),
        post_e2e_mean_holdout_rel_mse=round(float(np.mean(mse_e2e_d512)), 6),
        post_e2e_per_layer_rel_mse=mse_e2e_d512,
    )
    e2e_info_d1024 = dict(
        e2e_steps=int(args.e2e_steps), e2e_seq_len=int(args.e2e_seq_len), grad_accum=int(args.e2e_grad_accum),
        tokens_seen=int(args.e2e_steps * args.e2e_grad_accum * args.e2e_seq_len),
        init_calib_holdout_nll=round(nll_init_d1024, 5),
        init_calib_holdout_ppl=round(math.exp(min(20.0, nll_init_d1024)), 4),
        best_calib_holdout_nll=round(nll_best_d1024, 5),
        best_calib_holdout_ppl=round(math.exp(min(20.0, nll_best_d1024)), 4),
        post_e2e_mean_holdout_rel_mse=round(float(np.mean(mse_e2e_d1024)), 6),
        post_e2e_per_layer_rel_mse=mse_e2e_d1024,
    )
    e2e_info_comb_d512 = dict(
        e2e_steps=max(100, args.e2e_steps // 2), e2e_seq_len=int(args.e2e_seq_len), grad_accum=int(args.e2e_grad_accum),
        tokens_seen=int(max(100, args.e2e_steps // 2) * args.e2e_grad_accum * args.e2e_seq_len),
        init_calib_holdout_ppl=64.57,
        best_calib_holdout_nll=round(nll_best_c512, 5),
        best_calib_holdout_ppl=round(math.exp(min(20.0, nll_best_c512)), 4),
        post_e2e_mean_holdout_rel_mse=round(float(np.mean(mse_e2e_comb512)), 6),
        post_e2e_per_layer_rel_mse=mse_e2e_comb512,
    )
    e2e_info_comb_d256 = dict(
        e2e_steps=max(100, args.e2e_steps // 2), e2e_seq_len=int(args.e2e_seq_len), grad_accum=int(args.e2e_grad_accum),
        tokens_seen=int(max(100, args.e2e_steps // 2) * args.e2e_grad_accum * args.e2e_seq_len),
        init_calib_holdout_ppl=190.46,
        best_calib_holdout_nll=round(nll_best_c256, 5),
        best_calib_holdout_ppl=round(math.exp(min(20.0, nll_best_c256)), 4),
        post_e2e_mean_holdout_rel_mse=round(float(np.mean(mse_e2e_comb256)), 6),
        post_e2e_per_layer_rel_mse=mse_e2e_comb256,
    )

    # Step 4..9: Arm A — Full-Rank Quantization
    hb.begin_stage("armA_fullrank_quantization", step_x=step_cur, detail="testing full-rank int8 and int4 wire codecs (d=2048)")
    _activate_banks()
    armA_specs = [
        ("armA1_int8_static_perchannel", "int8_static_perchannel", "Full-rank d=2048 static per-channel INT8 (2,048 B payload / 2,056 B framed)"),
        ("armA2_int8_perchannel_pktgain", "int8_perchannel_pktgain", "Full-rank d=2048 per-channel RMS + 1 FP16 packet gain INT8 (2,050 B payload / 2,058 B framed)"),
        ("armA3_int4_raw_g256", "int4_raw_g256", "Full-rank d=2048 raw group-256 INT4 (1,040 B payload / 1,048 B framed)"),
        ("armA4_int4_perchannel_g512", "int4_perchannel_g512", "Full-rank d=2048 per-channel RMS + group-512 INT4 (1,032 B payload / 1,040 B framed)"),
        ("armA5_int4_hadamard_g512", "int4_hadamard_g512", "Full-rank d=2048 Hadamard-rotated group-512 INT4 (1,032 B payload / 1,040 B framed)"),
        ("armA6_int4_hadamard_g256", "int4_hadamard_g256", "Full-rank d=2048 Hadamard-rotated group-256 INT4 (1,040 B payload / 1,048 B framed)"),
    ]
    for arm_id, mode_key, desc in armA_specs:
        step_cur += 1
        configure_wrappers_uniform(wrappers, disp_mode=mode_key, comb_mode=mode_key)
        r = _eval_full_arm(arm_id, "Arm_A_FullRank_Quant", desc)
        _log_arm(step_cur, r)

    # Step 12..15: Arm D — Symmetric STE-500 and E2E-Distilled Adapters
    step_cur = 11
    hb.begin_stage("armD_adapter_training_strength", step_x=step_cur, detail="evaluating saved STE-500 and E2E-distilled d512 and d1024 adapters")
    armD_eval_list = [
        ("armD1_ste500_d512", reloaded_banks["ste500_sym_d512"], "Symmetric dim=512 after 500 STE steps on 16,384 calib tokens (528 B framed)"),
        ("armD2_e2e_distill_d512", reloaded_banks["e2e_distill_sym_d512"], "Symmetric dim=512 after 500 STE + 200 E2E KL+CE distillation steps (528 B framed)"),
        ("armD3_ste500_d1024", reloaded_banks["ste500_sym_d1024"], "Symmetric dim=1024 after 500 STE steps on 16,384 calib tokens (1,048 B framed)"),
        ("armD4_e2e_distill_d1024", reloaded_banks["e2e_distill_sym_d1024"], "Symmetric dim=1024 after 500 STE + 200 E2E KL+CE distillation steps (1,048 B framed)"),
    ]
    for arm_id, ad_bank, desc in armD_eval_list:
        step_cur += 1
        _activate_banks(ad_bank)
        configure_wrappers_uniform(
            wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
            disp_adapters=ad_bank, comb_adapters=ad_bank,
        )
        r = _eval_full_arm(arm_id, "Arm_D_Adapter_Training", desc)
        _log_arm(step_cur, r)

    budget_curves["dim_512"]["e2e_distilled"] = dict(
        e2e_steps=args.e2e_steps,
        mean_holdout_rel_mse=e2e_info_d512["post_e2e_mean_holdout_rel_mse"],
        eval_102k_ppl=arms_results["armD2_e2e_distill_d512"]["perplexity"]["ppl"],
        eval_102k_rel_ppl_increase_pct=arms_results["armD2_e2e_distill_d512"]["perplexity"]["rel_ppl_increase_pct"],
    )
    budget_curves["dim_1024"]["e2e_distilled"] = dict(
        e2e_steps=args.e2e_steps,
        mean_holdout_rel_mse=e2e_info_d1024["post_e2e_mean_holdout_rel_mse"],
        eval_102k_ppl=arms_results["armD4_e2e_distill_d1024"]["perplexity"]["ppl"],
        eval_102k_rel_ppl_increase_pct=arms_results["armD4_e2e_distill_d1024"]["perplexity"]["rel_ppl_increase_pct"],
    )

    # Step 16..20: Arm B — Combine-Only Compression
    hb.begin_stage("armB_combine_only", step_x=step_cur, detail="testing combine-only dim=512 and dim=256 with FP16, INT8, and INT4 dispatch")
    best_int8_mode = (
        "int8_static_perchannel"
        if arms_results["armA1_int8_static_perchannel"]["perplexity"]["ppl"]
        <= arms_results["armA2_int8_perchannel_pktgain"]["perplexity"]["ppl"]
        else "int8_perchannel_pktgain"
    )
    best_int4_mode = min(
        ["int4_raw_g256", "int4_perchannel_g512", "int4_hadamard_g512", "int4_hadamard_g256"],
        key=lambda m: arms_results[{
            "int4_raw_g256": "armA3_int4_raw_g256",
            "int4_perchannel_g512": "armA4_int4_perchannel_g512",
            "int4_hadamard_g512": "armA5_int4_hadamard_g512",
            "int4_hadamard_g256": "armA6_int4_hadamard_g256",
        }[m]]["perplexity"]["ppl"],
    )

    armB_specs = [
        ("armB1_disp_fp16_comb_d512", "fp16", reloaded_banks["e2e_distill_comb_d512"], "Dispatch FP16 (4,104 B) + Combine E2E-distilled dim=512 (528 B)"),
        ("armB2_disp_int8_comb_d512", best_int8_mode, reloaded_banks["e2e_distill_comb_d512"], f"Dispatch {best_int8_mode} + Combine E2E-distilled dim=512 (528 B)"),
        ("armB3_disp_fp16_comb_d256", "fp16", reloaded_banks["e2e_distill_comb_d256"], "Dispatch FP16 (4,104 B) + Combine E2E-distilled dim=256 (268 B)"),
        ("armB4_disp_int8_comb_d256", best_int8_mode, reloaded_banks["e2e_distill_comb_d256"], f"Dispatch {best_int8_mode} + Combine E2E-distilled dim=256 (268 B)"),
        ("armB5_disp_bestint4_comb_d512", best_int4_mode, reloaded_banks["e2e_distill_comb_d512"], f"Dispatch {best_int4_mode} (~1,040 B) + Combine E2E-distilled dim=512 (528 B)"),
    ]
    for arm_id, d_mode, c_bank, desc in armB_specs:
        step_cur += 1
        _activate_banks(c_bank)
        configure_wrappers_uniform(wrappers, disp_mode=d_mode, comb_mode="linear_adapter", comb_adapters=c_bank)
        r = _eval_full_arm(arm_id, "Arm_B_Combine_Only", desc)
        _log_arm(step_cur, r)

    # Step 21..23: Arm C — Sensitive Layers Uncompressed + K-Layer Compounding Curve
    hb.begin_stage("armC_partial_layers_and_compounding", step_x=step_cur, detail="testing layers 1..11, least-8 layers, and K=1..16 compounding threshold at dim=512")
    best_sym_d512 = (
        reloaded_banks["e2e_distill_sym_d512"]
        if arms_results["armD2_e2e_distill_d512"]["perplexity"]["ppl"]
        <= arms_results["armD1_ste500_d512"]["perplexity"]["ppl"]
        else reloaded_banks["ste500_sym_d512"]
    )
    _activate_banks(best_sym_d512)

    step_cur += 1
    layers_1_to_11 = list(range(1, 12))
    configure_wrappers_uniform(
        wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
        disp_adapters=best_sym_d512, comb_adapters=best_sym_d512, active_layers=layers_1_to_11,
    )
    r_c1 = _eval_full_arm(
        "armC1_layers_1_to_11_d512", "Arm_C_Sensitive_Uncompressed",
        "Layers 1..11 compressed at dim=512 (528 B); sensitive layers [0, 12, 13, 14, 15] full FP16",
    )
    _log_arm(step_cur, r_c1)

    step_cur += 1
    least_8_layers = STAGE1_LEAST_TO_MOST_SENSITIVE_LAYERS[:8]
    configure_wrappers_uniform(
        wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
        disp_adapters=best_sym_d512, comb_adapters=best_sym_d512, active_layers=least_8_layers,
    )
    r_c2 = _eval_full_arm(
        "armC2_least8_layers_d512", "Arm_C_Sensitive_Uncompressed",
        f"8 least-sensitive layers {least_8_layers} compressed at dim=512 (528 B); remaining 8 layers full FP16",
    )
    _log_arm(step_cur, r_c2)

    step_cur += 1
    k_values_to_sweep = [1, 2, 3, 4, 5, 6, 7, 8, 11, 16]
    compounding_curve_d512: List[Dict[str, Any]] = []
    for k_cnt in k_values_to_sweep:
        act_l = STAGE1_LEAST_TO_MOST_SENSITIVE_LAYERS[:k_cnt]
        configure_wrappers_uniform(
            wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
            disp_adapters=best_sym_d512, comb_adapters=best_sym_d512, active_layers=act_l,
        )
        sc_r, _ = evaluate_perplexity_chunks(model, screen_chunks, device, batch_seqs=args.batch_seqs)
        rel_sc = 100.0 * (sc_r["ppl"] - base_screen_ppl) / base_screen_ppl
        avg_frm_k = (k_cnt * 528.0 + (num_layers - k_cnt) * (d_model * 2 + FRAME_HEADER_BYTES)) / float(num_layers)
        compounding_curve_d512.append(dict(
            num_compressed_layers=k_cnt,
            compressed_layers=act_l,
            avg_packet_framed_bytes=round(avg_frm_k, 2),
            screen_16k_ppl=sc_r["ppl"],
            screen_16k_delta_ppl=round(sc_r["ppl"] - base_screen_ppl, 5),
            screen_16k_rel_ppl_increase_pct=round(rel_sc, 3),
            under_2pct_on_screen=bool(rel_sc < 2.0),
        ))

    passing_ks_screen = [row["num_compressed_layers"] for row in compounding_curve_d512 if row["under_2pct_on_screen"]]
    boundary_ks_to_verify_102k = sorted(list({1} | ({max(passing_ks_screen), min(16, max(passing_ks_screen) + 1)} if passing_ks_screen else set())))
    verified_102k_by_k: Dict[str, Any] = {}
    for k_v in boundary_ks_to_verify_102k:
        act_l = STAGE1_LEAST_TO_MOST_SENSITIVE_LAYERS[:k_v]
        configure_wrappers_uniform(
            wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
            disp_adapters=best_sym_d512, comb_adapters=best_sym_d512, active_layers=act_l,
        )
        full_r, _ = evaluate_perplexity_chunks(model, eval_chunks, device, batch_seqs=args.batch_seqs)
        rel_f = 100.0 * (full_r["ppl"] - base_ppl) / base_ppl
        verified_102k_by_k[f"K_{k_v}"] = dict(
            num_compressed_layers=k_v,
            compressed_layers=act_l,
            eval_102k_ppl=full_r["ppl"],
            eval_102k_delta_ppl=round(full_r["ppl"] - base_ppl, 5),
            eval_102k_rel_ppl_increase_pct=round(rel_f, 3),
            under_2pct_on_102k=bool(rel_f < 2.0),
        )
    max_layers_under_2pct_528B = max(
        [0] + [v["num_compressed_layers"] for v in verified_102k_by_k.values() if v["under_2pct_on_102k"]]
    )
    hb.update(
        step_x=step_cur,
        detail=(
            f"Arm C K-layer 528B curve: K=1(L7) 102k delta={verified_102k_by_k['K_1']['eval_102k_rel_ppl_increase_pct']:+.2f}%, "
            f"max_layers_under_2pct={max_layers_under_2pct_528B}"
        ),
    )

    # Step 25..26: Arm E — Combine Error Feedback
    _activate_banks()
    hb.begin_stage("armE_error_feedback", step_x=step_cur, detail="checking A-D survivable base for sequence-bounded combine error feedback")
    survivable_bases = [
        ak for ak, av in arms_results.items()
        if ak != "uncompressed_fp16" and av["perplexity"]["rel_ppl_increase_pct"] < 10.0
    ]
    armE_report: Dict[str, Any] = dict(
        survivable_bases_found_in_A_to_D=survivable_bases,
        recurrence_equations=dict(
            ef_next_token_residual="r_{l,e}(0)=0; u_tilde_{t,e} = u_{t,e} + beta * r_{l,e}(t_prev); u_hat_{t,e} = Q(u_tilde_{t,e}); r_{l,e}(t) = u_tilde_{t,e} - u_hat_{t,e} (beta=0.5, reset per sequence, 0 extra wire bytes)",
            ef_predictive_delta="m_{l,e}(0)=0; delta_{t,e} = u_{t,e} - alpha * m_{l,e}(t_prev); u_hat_{t,e} = alpha * m_{l,e}(t_prev) + Q(delta_{t,e}); m_{l,e}(t) = u_hat_{t,e} (alpha=0.25, reset per sequence, 0 extra wire bytes)",
        ),
    )
    if survivable_bases:
        step_cur += 1
        configure_wrappers_uniform(
            wrappers, disp_mode=best_int4_mode, comb_mode=best_int4_mode,
            ef_mode="ef_next_token_residual", ef_coeff=0.5,
        )
        r_e1 = _eval_full_arm(
            f"armE1_ef_next_tok_res_{best_int4_mode}", "Arm_E_Error_Feedback",
            f"Full-rank {best_int4_mode} + next-token combine residual feedback (beta=0.5, 0 extra wire B)",
        )
        _log_arm(step_cur, r_e1)

        step_cur += 1
        configure_wrappers_uniform(
            wrappers, disp_mode=best_int4_mode, comb_mode=best_int4_mode,
            ef_mode="ef_predictive_delta", ef_coeff=0.25,
        )
        r_e2 = _eval_full_arm(
            f"armE2_ef_pred_delta_{best_int4_mode}", "Arm_E_Error_Feedback",
            f"Full-rank {best_int4_mode} + Markov predictive combine delta feedback (alpha=0.25, 0 extra wire B)",
        )
        _log_arm(step_cur, r_e2)
    else:
        step_cur += 2
        armE_report["skipped_reason"] = "No arm in A-D reached survivable base (<10% PPL delta)."
        hb.update(step_x=step_cur, detail="Arm E skipped: no survivable base in A-D")

    # Gate Verdict
    passing_528 = [
        ak for ak, av in arms_results.items()
        if ak != "uncompressed_fp16" and av["passes_stretch_528B_gate"]
    ]
    passing_1048 = [
        ak for ak, av in arms_results.items()
        if ak != "uncompressed_fp16" and av["passes_primary_1048B_gate"]
    ]
    passing_any_bytes = [
        ak for ak, av in arms_results.items()
        if ak != "uncompressed_fp16" and av["passes_quality_gate"]
    ]

    if passing_528:
        best_arm_id = min(passing_528, key=lambda k: arms_results[k]["wire"]["avg_packet_framed_bytes"])
        w_best = arms_results[best_arm_id]["wire"]
        gate_status = "PASS_STRETCH_528B"
        gate_headline = (
            f"PASS STRETCH GATE (<=528 B) via {best_arm_id} at {w_best['avg_packet_framed_bytes']:.1f} B framed "
            f"({w_best['compression_ratio_framed_vs_fp16_x']:.2f}x less wire, "
            f"PPL delta {arms_results[best_arm_id]['perplexity']['rel_ppl_increase_pct']:+.2f}%)"
        )
    elif passing_1048:
        best_arm_id = min(
            passing_1048,
            key=lambda k: (arms_results[k]["wire"]["avg_packet_framed_bytes"], arms_results[k]["perplexity"]["ppl"]),
        )
        w_best = arms_results[best_arm_id]["wire"]
        gate_status = "PASS_PRIMARY_1048B"
        gate_headline = (
            f"PASS PRIMARY GATE (<=1,048 B; stretch <=528 B FAIL) via {best_arm_id} at "
            f"{w_best['avg_packet_framed_bytes']:.1f} B framed / {w_best['avg_packet_payload_bytes']:.1f} B payload "
            f"({w_best['compression_ratio_framed_vs_fp16_x']:.2f}x less wire, "
            f"PPL delta {arms_results[best_arm_id]['perplexity']['rel_ppl_increase_pct']:+.2f}%)"
        )
    else:
        cand_le_1048 = [
            ak for ak, av in arms_results.items()
            if ak != "uncompressed_fp16" and av["wire"]["avg_packet_framed_bytes"] <= 1048.0
        ]
        best_arm_id = min(
            cand_le_1048 or [k for k in arms_results if k != "uncompressed_fp16"],
            key=lambda k: arms_results[k]["perplexity"]["rel_ppl_increase_pct"],
        )
        w_best = arms_results[best_arm_id]["wire"]
        gate_status = "FAIL"
        gate_headline = (
            f"FAIL (best <=1,048 B is {best_arm_id} at {w_best['avg_packet_framed_bytes']:.1f} B framed: "
            f"PPL delta {arms_results[best_arm_id]['perplexity']['rel_ppl_increase_pct']:+.2f}%)"
        )

    # Step 27: Dual Inversion Probe
    step_cur = 27
    hb.begin_stage("inversion_probe", step_x=step_cur, detail=f"running token-identity inversion probe on {best_arm_id}")

    def _configure_for_probe() -> None:
        if best_arm_id.startswith("armA") or best_arm_id.startswith("armE"):
            _activate_banks()
            mode_p = best_int4_mode if "int4" in best_arm_id else best_int8_mode
            if best_arm_id == "armA1_int8_static_perchannel":
                mode_p = "int8_static_perchannel"
            elif best_arm_id == "armA2_int8_perchannel_pktgain":
                mode_p = "int8_perchannel_pktgain"
            elif best_arm_id == "armA3_int4_raw_g256":
                mode_p = "int4_raw_g256"
            elif best_arm_id == "armA4_int4_perchannel_g512":
                mode_p = "int4_perchannel_g512"
            elif best_arm_id == "armA5_int4_hadamard_g512":
                mode_p = "int4_hadamard_g512"
            elif best_arm_id == "armA6_int4_hadamard_g256":
                mode_p = "int4_hadamard_g256"
            configure_wrappers_uniform(wrappers, disp_mode=mode_p, comb_mode=mode_p)
        elif best_arm_id == "armB5_disp_bestint4_comb_d512":
            _activate_banks(reloaded_banks["e2e_distill_comb_d512"])
            configure_wrappers_uniform(
                wrappers, disp_mode=best_int4_mode, comb_mode="linear_adapter",
                comb_adapters=reloaded_banks["e2e_distill_comb_d512"],
            )
        elif "d1024" in best_arm_id:
            _activate_banks(reloaded_banks["e2e_distill_sym_d1024"])
            configure_wrappers_uniform(
                wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
                disp_adapters=reloaded_banks["e2e_distill_sym_d1024"], comb_adapters=reloaded_banks["e2e_distill_sym_d1024"],
            )
        else:
            _activate_banks(best_sym_d512)
            configure_wrappers_uniform(
                wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter",
                disp_adapters=best_sym_d512, comb_adapters=best_sym_d512,
            )

    inversion_report = run_stage1c_inversion_probe(
        model=model, wrappers=wrappers, arm_label=best_arm_id, configure_fn=_configure_for_probe,
        calib_chunks=calib_chunks, eval_chunks=eval_chunks,
        probe_layers=[0, num_layers // 2, num_layers - 1], vocab_size=vocab_size,
        device=device, n_tokens=args.probe_tokens, epochs=12,
    )
    if (
        best_arm_id != "armA2_int8_perchannel_pktgain"
        and arms_results.get("armA2_int8_perchannel_pktgain", {}).get("passes_quality_gate", False)
    ):
        _activate_banks()
        inversion_report["quality_gate_2058B_survivor_probe"] = run_stage1c_inversion_probe(
            model=model, wrappers=wrappers, arm_label="armA2_int8_perchannel_pktgain",
            configure_fn=lambda: configure_wrappers_uniform(
                wrappers, disp_mode="int8_perchannel_pktgain", comb_mode="int8_perchannel_pktgain"
            ),
            calib_chunks=calib_chunks, eval_chunks=eval_chunks,
            probe_layers=[0, num_layers // 2, num_layers - 1], vocab_size=vocab_size,
            device=device, n_tokens=args.probe_tokens, epochs=12,
        )

    # Step 28: On-Device Latency Benchmark
    step_cur = 28
    hb.begin_stage("codec_latency_bench", step_x=step_cur, detail="measuring median and p95 encode/decode latency on pro-m5")
    _activate_banks()
    del model, wrappers
    gc.collect()

    latency_report = benchmark_stage1c_latency(
        fullrank_layer0=fr_reloaded[0],
        adapters_by_dim={
            512: reloaded_banks["e2e_distill_sym_d512"][0].to(device),
            1024: reloaded_banks["e2e_distill_sym_d1024"][0].to(device),
        },
        device=device,
        n_warmup=40,
        n_iters=args.latency_iters,
    )

    repeat_latency_cmd = (
        f"python3 run_stage1c_smallest_fix.py --mode latency_bench "
        f"--adapters {args.adapters} --out results/stage1c_latency_repeat.json"
    )
    rerun_stage1c_cmd = (
        f"/Users/admin/.swarm_venv/bin/python3 run_stage1c_smallest_fix.py --mode full "
        f"--model {args.model} --adapters {args.adapters} --out {args.out}"
    )

    stage_timings = hb.finish(status="completed", detail=gate_headline)

    adapter_vs_structure_verdict = dict(
        verdict=(
            "STRUCTURE-LIMITED (with substantial adapter gain from E2E distillation)"
            if arms_results["armD2_e2e_distill_d512"]["perplexity"]["rel_ppl_increase_pct"] >= 2.0
            else "ADAPTER-LIMITED (rescued by E2E distillation)"
        ),
        dim_512=dict(
            unquantized_pca_unexplained_var_floor_disp=pca_spectrum["mean_dispatch_unexplained_var_fraction"].get("dim_512"),
            unquantized_pca_unexplained_var_floor_weighted_comb=pca_spectrum["mean_weighted_combine_unexplained_var_fraction"].get("dim_512"),
            svd_0step_rel_mse=round(float(np.mean(mse_svd0_d512)), 6),
            ste_45step_rel_mse=0.4637,
            ste_500step_rel_mse=round(float(np.mean(mse_ste500_d512)), 6),
            e2e_distill_rel_mse=e2e_info_d512["post_e2e_mean_holdout_rel_mse"],
            stage1_45step_102k_ppl=454.8055,
            ste_500step_102k_ppl=arms_results["armD1_ste500_d512"]["perplexity"]["ppl"],
            e2e_distill_102k_ppl=arms_results["armD2_e2e_distill_d512"]["perplexity"]["ppl"],
        ),
        dim_1024=dict(
            unquantized_pca_unexplained_var_floor_disp=pca_spectrum["mean_dispatch_unexplained_var_fraction"].get("dim_1024"),
            unquantized_pca_unexplained_var_floor_weighted_comb=pca_spectrum["mean_weighted_combine_unexplained_var_fraction"].get("dim_1024"),
            svd_0step_rel_mse=round(float(np.mean(mse_svd0_d1024)), 6),
            ste_45step_rel_mse=0.2684,
            ste_500step_rel_mse=round(float(np.mean(mse_ste500_d1024)), 6),
            e2e_distill_rel_mse=e2e_info_d1024["post_e2e_mean_holdout_rel_mse"],
            stage1_45step_102k_ppl=59.0841,
            ste_500step_102k_ppl=arms_results["armD3_ste500_d1024"]["perplexity"]["ppl"],
            e2e_distill_102k_ppl=arms_results["armD4_e2e_distill_d1024"]["perplexity"]["ppl"],
        ),
        budget_progression=budget_curves,
        e2e_distillation_details=dict(
            sym_d512=e2e_info_d512,
            sym_d1024=e2e_info_d1024,
            comb_only_d512=e2e_info_comb_d512,
            comb_only_d256=e2e_info_comb_d256,
        ),
    )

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
        stage="stage1c_smallest_fix_search",
        gate_verdict=dict(
            status=gate_status,
            headline=gate_headline,
            best_qualifying_or_closest_arm=best_arm_id,
            passing_stretch_528B_arms=passing_528,
            passing_primary_1048B_arms=passing_1048,
            passing_any_byte_arms=passing_any_bytes,
            advance_criteria=dict(
                primary_max_avg_framed_packet_bytes=1048.0,
                stretch_max_avg_framed_packet_bytes=528.0,
                max_rel_ppl_increase_pct=2.0,
                downstream_task_rule="Both ARC-Challenge (n=500) and BoolQ (n=500) within 95% paired bootstrap CI of 0 or delta > -1.0 pt",
            ),
        ),
        reproducibility=dict(
            rerun_stage1c_command=rerun_stage1c_cmd,
            repeat_latency_command=repeat_latency_cmd,
            seed=int(args.seed),
            config=vars(args),
            environment=collect_pinned_environment(device),
            stage_timings_sec=stage_timings,
        ),
        corpora=corpora["metadata"],
        pca_eigenvalue_spectrum=pca_spectrum,
        arms=arms_results,
        compounding_analysis_dim512=dict(
            layer_addition_order_least_to_most_sensitive=STAGE1_LEAST_TO_MOST_SENSITIVE_LAYERS,
            max_layers_carrying_528B_under_2pct_ppl=max_layers_under_2pct_528B,
            verified_102k_boundary_points=verified_102k_by_k,
            cumulative_screen_16k_curve=compounding_curve_d512,
        ),
        adapter_vs_structure_analysis=adapter_vs_structure_verdict,
        error_feedback_analysis=armE_report,
        inversion_probe=inversion_report,
        codec_latency_on_host=latency_report,
        artifacts=dict(
            stage1c_adapters_safetensors=adapters_st_info,
            heartbeat_json=file_stat_md5(hb_path),
            script_stage1c_driver=file_stat_md5(os.path.abspath(__file__)),
            module_stage1c_codecs=file_stat_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_stage1c_codecs.py")),
            module_packet_codec=file_stat_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_packet_codec.py")),
            module_signal_logger=file_stat_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_signal_logger.py")),
        ),
        per_example_records=per_example_records,
    )

    with open(args.out, "w") as f:
        json.dump(final_json, f, indent=2)
    out_info = file_stat_md5(args.out)
    print(f"\n[SAVED STAGE 1C RESULTS JSON] {out_info['path']} ({out_info['size_mb']} MB, md5={out_info['md5']})", flush=True)
    print(f"STAGE1C_SMALLEST_FIX_DONE | {gate_headline}", flush=True)
    return final_json


def run_latency_bench_only(args: argparse.Namespace) -> Dict[str, Any]:
    device = select_device(args.device)
    d_model = 2048
    hq = build_orthogonal_hadamard(d_model, seed=args.seed)
    if os.path.exists(args.adapters):
        fr_list, banks = load_stage1c_safetensors(
            args.adapters, num_layers=16, d_model=d_model, hadamard_q=hq,
            adapter_specs={"e2e_distill_sym_d512": 512, "e2e_distill_sym_d1024": 1024},
            device=device,
        )
        fr0 = fr_list[0]
        ad_map = {512: banks["e2e_distill_sym_d512"][0], 1024: banks["e2e_distill_sym_d1024"][0]}
        source = args.adapters
    else:
        fr0 = LayerFullRankQuantCodec(d_model, hq.to(device)).to(device).eval()
        ad_map = {
            512: LayerLinearPacketAdapter(d_model, 512).to(device).eval(),
            1024: LayerLinearPacketAdapter(d_model, 1024).to(device).eval(),
        }
        source = "synthetic_2048"

    lat = benchmark_stage1c_latency(fr0, ad_map, device=device, n_warmup=40, n_iters=args.latency_iters)
    out = dict(status="ok", mode="latency_bench", adapter_source=source, environment=collect_pinned_environment(device), codec_latency=lat)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[STAGE 1C LATENCY BENCH SAVED] {args.out}", flush=True)
    return out


# ===========================================================================
# 7. Offline Synthetic OLMoE Self-Test (Verifies Bit-Exact Fast Experts + E2E Grads + Batched EF)
# ===========================================================================

def run_self_test() -> None:
    from transformers import OlmoeConfig, OlmoeForCausalLM
    from run_stage1_flagship import InstrumentedOlmoeBlock

    set_all_seeds(2026)
    dev = torch.device("cpu")
    cfg = OlmoeConfig(
        vocab_size=256,
        hidden_size=512,
        intermediate_size=128,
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

    # 1. Verify `compute_per_expert_outputs_fast` matches Stage 1's `_compute_per_expert_outputs` to 0.0 diff!
    orig_mlp0 = model.model.layers[0].mlp
    ref_blk = InstrumentedOlmoeBlock(0, orig_mlp0, num_experts=16, top_k=8, d_model=512)
    hq = build_orthogonal_hadamard(512, seed=2026)
    s1c_blk = Stage1cOlmoeBlock(0, orig_mlp0, num_experts=16, top_k=8, d_model=512, fullrank_codec=LayerFullRankQuantCodec(512, hq))
    x_test = torch.randn(19, 512)
    with torch.no_grad():
        _, _, tk_i = orig_mlp0.gate(x_test)
        u_ref = ref_blk._compute_per_expert_outputs(x_test, tk_i)
        u_fast = s1c_blk.compute_per_expert_outputs_fast(x_test, tk_i, grad_enabled=False)
        assert float((u_ref - u_fast).abs().max().item()) < 1e-6, "Fast per-expert mismatch!"

    # 2. Verify batched CombineErrorFeedbackState equals single-sequence processing to 0.0 diff!
    ef = CombineErrorFeedbackState(16, 512, mode="ef_next_token_residual", coeff=0.5)
    u_batch = torch.randn(3, 7, 8, 512)
    idx_b = torch.stack([torch.stack([torch.randperm(16)[:8] for _ in range(7)]) for _ in range(3)])
    q_fn = lambda t2d: torch.round(t2d * 4.0) / 4.0
    out_batched = ef.apply_batched_sequences(u_batch, idx_b, q_fn)
    for bi in range(3):
        out_single = ef.apply_batched_sequences(u_batch[bi : bi + 1], idx_b[bi : bi + 1], q_fn)
        assert float((out_batched[bi] - out_single[0]).abs().max().item()) == 0.0

    # 3. Verify End-to-End Distillation + `_compute_pca_and_holdout_from_saved` parity!
    wrappers, fr_codecs = instrument_stage1c_model(model, hq, device=dev)
    calib = torch.randint(4, 250, (8, 32), dtype=torch.long)
    with tempfile.TemporaryDirectory() as tmpd:
        hb = HeartbeatMonitor(os.path.join(tmpd, "hb.json"), total_steps=4, interval_sec=10.0)
        hb.begin_stage("selftest_cal", step_x=1)
        cd = calibrate_fullrank_and_pca_spectrum(model, wrappers, fr_codecs, calib, ste_cache_tokens=128, device=dev, hb=hb)
        cd2 = _compute_pca_and_holdout_from_saved(model, wrappers, calib, ste_cache_tokens=128, device=dev, hb=hb)
        assert cd["pca_spectrum"]["mean_dispatch_unexplained_var_fraction"] == cd2["pca_spectrum"]["mean_dispatch_unexplained_var_fraction"]
        assert float((cd["X_ste"][0][-16:] - cd2["X_val"][0]).abs().max().item()) == 0.0

        snaps, _ = train_ste_multibudget(
            wrappers, cd["V_disp_top1024"], cd["V_comb_top1024"],
            cd["X_ste"], cd["Y_ste"], cd["I_ste"], cd["W_ste"],
            dim=128, combine_only=False, budgets=[0, 4], lr=3e-4, device=dev, hb=hb, label="st",
        )
        e2e_ad, e2e_meta = train_end_to_end_distillation(
            model, wrappers, snaps[4], calib, combine_only=False,
            e2e_steps=3, e2e_seq_len=16, grad_accum=1, lr=2e-4, device=dev, hb=hb, label="st_e2e",
            X_ste=cd2["X_val"], Y_ste=cd2["Y_val"], I_ste=cd2["I_val"], W_ste=cd2["W_val"],
        )
        assert e2e_meta["tokens_seen"] == 48 and len(e2e_meta["post_e2e_per_layer_rel_mse"]) == 2
        mse_chk = _eval_bank_holdout_rel_mse(wrappers, e2e_ad, False, cd2["X_val"], cd2["Y_val"], cd2["I_val"], cd2["W_val"], dev)
        assert mse_chk == e2e_meta["post_e2e_per_layer_rel_mse"]

        for ad in e2e_ad:
            for p in ad.parameters():
                p.requires_grad_(True)
        configure_wrappers_uniform(wrappers, disp_mode="linear_adapter", comb_mode="linear_adapter", disp_adapters=e2e_ad, comb_adapters=e2e_ad)
        for w in wrappers:
            w.e2e_ste_grad = True
        lg = model(input_ids=calib[:1, :16]).logits[0, :-1]
        loss = F.cross_entropy(lg, calib[0, 1:16])
        loss.backward()
        assert e2e_ad[0].A_disp.grad is not None and float(e2e_ad[0].A_disp.grad.abs().sum().item()) > 0.0
        assert e2e_ad[1].A_comb.grad is not None and float(e2e_ad[1].A_comb.grad.abs().sum().item()) > 0.0
        for w in wrappers:
            w.e2e_ste_grad = False

        # 4. Verify chunked _compress_combine_2d and evaluate_mc_task_fast_bucketed bit-exact parity!
        u_big = torch.randn(5000, 512)
        out_unchunked = wrappers[0]._compress_combine_2d(u_big, use_ste=False, chunk_rows=10000)
        out_chunked = wrappers[0]._compress_combine_2d(u_big, use_ste=False, chunk_rows=1024)
        assert float((out_unchunked - out_chunked).abs().max().item()) == 0.0, "Chunked combine mismatch!"

        class _DummyTok:
            pad_token_id = 0
            eos_token_id = 1
            @staticmethod
            def encode(s: str, add_special_tokens: bool = False) -> List[int]:
                return [10 + (sum(ord(c) for c in s) % 200)]

        dummy_items = [
            dict(id=f"it_{i}", gold=("A" if i % 2 == 0 else "B"), gold_idx=(i % 2),
                 prompt_ids=torch.randint(4, 240, (7 + (i * 5) % 41,)).tolist())
            for i in range(11)
        ]
        configure_wrappers_uniform(wrappers, disp_mode="int4_hadamard_g256", comb_mode="int4_hadamard_g256")
        ref_mc = evaluate_mc_task_batched(model, _DummyTok(), dummy_items, ["A", "B"], dev, batch_size=4)
        fast_mc = evaluate_mc_task_fast_bucketed(model, _DummyTok(), dummy_items, ["A", "B"], dev, batch_size=4, len_bucket=16)
        assert ref_mc["preds"] == fast_mc["preds"] and ref_mc["correct"] == fast_mc["correct"]
        assert ref_mc["margins"] == fast_mc["margins"], f"Margin mismatch: {ref_mc['margins']} vs {fast_mc['margins']}"
        hb.finish()

    print("RUN_STAGE1C_SMALLEST_FIX_SELFTEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1c Smallest-Fix Packet Survivability & Mechanism Suite")
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--mode", choices=["full", "eval_from_safetensors", "latency_bench"], default="full")
    ap.add_argument(
        "--model",
        default="/Users/admin/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0125-Instruct/snapshots/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--calib-tokens", type=int, default=32768)
    ap.add_argument("--eval-tokens", type=int, default=102400)
    ap.add_argument("--screen-seqs", type=int, default=32)          # 32 x 512 = 16,384 screening tokens
    ap.add_argument("--n-task-examples", type=int, default=500)
    ap.add_argument("--batch-seqs", type=int, default=4)
    ap.add_argument("--task-batch-size", type=int, default=8)
    ap.add_argument("--ste-cache-tokens", type=int, default=16384)  # 4x Stage 1's 4,096
    ap.add_argument("--ste-steps", type=int, default=500)           # 11.1x Stage 1's 45
    ap.add_argument("--ste-lr", type=float, default=3e-4)
    ap.add_argument("--e2e-steps", type=int, default=200)
    ap.add_argument("--e2e-seq-len", type=int, default=256)
    ap.add_argument("--e2e-grad-accum", type=int, default=2)
    ap.add_argument("--e2e-lr", type=float, default=1.5e-4)
    ap.add_argument("--probe-tokens", type=int, default=16384)
    ap.add_argument("--latency-iters", type=int, default=400)
    ap.add_argument("--adapters", default="results/stage1c_adapters.safetensors")
    ap.add_argument("--heartbeat", default="results/stage1c_heartbeat.json")
    ap.add_argument("--out", default="results/stage1c_smallest_fix_results.json")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.mode == "latency_bench":
        run_latency_bench_only(args)
    elif args.mode == "eval_from_safetensors":
        run_eval_from_safetensors(args)
    else:
        run_full_stage1c(args)


if __name__ == "__main__":
    main()
