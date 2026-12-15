#!/usr/bin/env python3
"""
moe_stage1c_codecs.py — Zero-Pickle Full-Rank Quantization, Hadamard-INT4, & Error-Feedback Codecs for Stage 1c.

Extends `moe_packet_codec.py` without modifying Stage 1 verified files:
  - Arm A Full-Rank (`d = 2048`, no dimension cut) wire codecs:
      1. `int8_static_perchannel` : `2,048 B` payload / `2,056 B` framed (`0 B` wire scale; calibrated per-channel `fp16` scales in `.safetensors`).
      2. `int8_perchannel_pktgain`: `2,050 B` payload / `2,058 B` framed (`2 B` per-packet `fp16` dynamic gain + calibrated per-channel RMS in `.safetensors`; immune to `<bos>` attention-sink norm spikes).
      3. `int4_raw_g256`          : `1,040 B` payload / `1,048 B` framed (`1,024 B` packed `int4` nibbles + `8 x 2 B` `fp16` group-256 scales, data-free).
      4. `int4_perchannel_g512`   : `1,032 B` payload / `1,040 B` framed (`1,024 B` packed `int4` + `4 x 2 B` `fp16` group-512 scales + calibrated per-channel RMS in `.safetensors`).
      5. `int4_hadamard_g512`     : `1,032 B` payload / `1,040 B` framed (`1,024 B` packed `int4` + `4 x 2 B` `fp16` group-512 scales after fixed orthogonal `2048`-dim Walsh-Hadamard rotation, data-free).
      6. `int4_hadamard_g256`     : `1,040 B` payload / `1,048 B` framed (`1,024 B` packed `int4` + `8 x 2 B` `fp16` group-256 scales after fixed orthogonal `2048`-dim Walsh-Hadamard rotation, data-free).
  - Arm E Sequence-Bounded Combine Error-Feedback State Machines (`0 B` extra wire overhead):
      1. `ef_next_token_residual` : Carries combine packet quantization residual `r_{l,e}` into the next routed token of expert `(l, e)` within the same sequence (`u_tilde = u + beta * r_prev; u_hat = Q(u_tilde); r = u_tilde - u_hat`).
      2. `ef_predictive_delta`    : Carries shared last-decoded expert state `m_{l,e}` on both expert and coordinator and quantizes only the innovation `delta = u - alpha * m_prev` (`u_hat = alpha * m_prev + Q(delta); m = u_hat`).
  - Strict `.safetensors` persistence (zero pickle anywhere) + median/p95 on-device codec latency benchmark.
"""

from __future__ import annotations

import math
import os
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from moe_packet_codec import (
    DEFAULT_GROUP_SIZE,
    FRAME_HEADER_BYTES,
    FRAME_HEADER_FMT,
    LayerLinearPacketAdapter,
    file_stat_md5,
    pack_framed_int8_packet,
    packet_payload_bytes,
    unpack_framed_int8_packet,
)


# ===========================================================================
# 1. Exact Wire Byte Accounting for Mixed / Full-Rank / Partial-Layer Arms
# ===========================================================================

def custom_packet_wire_accounting(
    num_layers: int,
    top_k: int,
    d_model: int,
    per_layer_disp_payload_bytes: Sequence[int],
    per_layer_comb_payload_bytes: Sequence[int],
    scheme_description: str,
) -> Dict[str, Any]:
    """
    Compute exact per-packet and per-token wire bytes (payload and `8 B`-framed) across all 16 layers,
    supporting full-rank `int8`/`int4`, asymmetric `dispatch != combine`, and Arm C partial-layer compression.
    """
    assert len(per_layer_disp_payload_bytes) == num_layers
    assert len(per_layer_comb_payload_bytes) == num_layers

    disp_pay_list = [int(b) for b in per_layer_disp_payload_bytes]
    comb_pay_list = [int(b) for b in per_layer_comb_payload_bytes]
    disp_frm_list = [b + FRAME_HEADER_BYTES for b in disp_pay_list]
    comb_frm_list = [b + FRAME_HEADER_BYTES for b in comb_pay_list]

    pay_per_tok = int(top_k * sum(d + c for d, c in zip(disp_pay_list, comb_pay_list)))
    frm_per_tok = int(top_k * sum(d + c for d, c in zip(disp_frm_list, comb_frm_list)))
    n_pkts = int(2 * num_layers * top_k)  # 256 packets/token

    ceil_pay_per_tok = n_pkts * (d_model * 2)  # 1,048,576 B
    ceil_frm_per_tok = n_pkts * (d_model * 2 + FRAME_HEADER_BYTES)  # 1,050,624 B

    avg_pay_pkt = pay_per_tok / float(n_pkts)
    avg_frm_pkt = frm_per_tok / float(n_pkts)

    return dict(
        framing_header_bytes=FRAME_HEADER_BYTES,
        framing_header_schema="uint16 req_id, uint16 tok_pos, uint8 layer_dir, uint8 expert_id, uint16 dim_or_code",
        scheme=scheme_description,
        packets_per_token=n_pkts,
        avg_dispatch_payload_bytes=round(sum(disp_pay_list) / float(num_layers), 2),
        avg_dispatch_framed_bytes=round(sum(disp_frm_list) / float(num_layers), 2),
        avg_combine_payload_bytes=round(sum(comb_pay_list) / float(num_layers), 2),
        avg_combine_framed_bytes=round(sum(comb_frm_list) / float(num_layers), 2),
        avg_packet_payload_bytes=round(avg_pay_pkt, 2),
        avg_packet_framed_bytes=round(avg_frm_pkt, 2),
        payload_bytes_per_token=pay_per_tok,
        framed_bytes_per_token=frm_per_tok,
        payload_kib_per_token=round(pay_per_tok / 1024.0, 3),
        framed_kib_per_token=round(frm_per_tok / 1024.0, 3),
        compression_ratio_payload_vs_fp16_x=round(ceil_pay_per_tok / float(pay_per_tok), 3),
        compression_ratio_framed_vs_fp16_x=round(ceil_frm_per_tok / float(frm_per_tok), 3),
    )


# ===========================================================================
# 2. Deterministic Orthogonal Walsh-Hadamard Matrix & Packed INT4 Wire Format
# ===========================================================================

def build_orthogonal_hadamard(d_model: int, seed: int = 20261213) -> torch.Tensor:
    """
    Construct a deterministic `d_model x d_model` signed orthogonal Sylvester-Hadamard matrix
    `Q = diag(signs) @ H_d / sqrt(d)` (`Q @ Q^T = I_d`, `Q^T = Q^{-1}`), zero learned parameters.
    """
    if d_model <= 0 or (d_model & (d_model - 1)) != 0:
        raise ValueError(f"Walsh-Hadamard requires power-of-2 d_model, got {d_model}")
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < d_model:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(float(d_model))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    signs = torch.randint(0, 2, (d_model,), generator=gen, dtype=torch.float32) * 2.0 - 1.0
    # Q[i, j] = signs[i] * H[i, j] / sqrt(d) -> Q^T @ Q = H^T diag(signs^2) H / d = I_d
    q_orth = (signs.unsqueeze(1) * h).contiguous()
    return q_orth


def quantize_int4_group_tensor(z: torch.Tensor, group_size: int = 256, ste: bool = False) -> torch.Tensor:
    """
    Symmetric group-scaled signed INT4 quantization (`q in [-7, +7]`, exact 0, `fp16` group scale)
    matching `pack_framed_int4_packet` / `unpack_framed_int4_packet` bit-for-bit.
    """
    orig_shape = z.shape
    dim = orig_shape[-1]
    g = min(int(group_size), int(dim))
    if dim % g != 0:
        raise ValueError(f"dim={dim} must be divisible by group_size={g}")
    n_g = dim // g
    zr = z.float().reshape(-1, n_g, g)
    max_abs = zr.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (max_abs / 7.0).to(torch.float16).float().clamp(min=1e-7)
    q = torch.clamp(torch.round(zr / scale), -7.0, 7.0)
    z_deq = (q * scale).reshape(orig_shape).to(z.dtype)
    if ste:
        return z + (z_deq - z).detach()
    return z_deq


def pack_framed_int4_packet(
    z_1d: torch.Tensor,
    req_id: int = 0,
    tok_pos: int = 0,
    layer_idx: int = 0,
    expert_id: int = 0,
    is_combine: bool = False,
    group_size: int = 256,
) -> bytes:
    """
    Serialize a 1D `[dim]` tensor (`dim` even) into an `8 B`-framed packed INT4 wire packet:
      `8 B header` + `(dim // group_size) * 2 B fp16 scales` + `(dim // 2) B packed nibbles`.
      At `dim = 2048, group_size = 256`: `8 + 16 + 1024 = 1,048 B` framed (`1,040 B` payload).
      At `dim = 2048, group_size = 512`: `8 +  8 + 1024 = 1,040 B` framed (`1,032 B` payload).
    """
    zf = z_1d.detach().float().cpu().reshape(-1)
    dim = int(zf.numel())
    assert dim % 2 == 0
    g = min(int(group_size), dim)
    n_g = dim // g
    zr = zf.reshape(n_g, g)
    max_abs = zr.abs().amax(dim=-1).clamp(min=1e-6)
    scale_f16 = (max_abs / 7.0).to(torch.float16)
    q_i8 = torch.clamp(torch.round(zr / scale_f16.float().clamp(min=1e-7).unsqueeze(-1)), -7.0, 7.0).to(torch.int8)
    u_nib = (q_i8.reshape(dim).numpy().astype(np.int16) + 8).astype(np.uint8)  # [1..15]
    packed = (u_nib[0::2] | (u_nib[1::2] << 4)).astype(np.uint8)

    layer_dir = ((1 << 7) if is_combine else 0) | (int(layer_idx) & 0x7F)
    hdr = struct.pack(
        FRAME_HEADER_FMT,
        int(req_id) & 0xFFFF,
        int(tok_pos) & 0xFFFF,
        layer_dir,
        int(expert_id) & 0xFF,
        dim,
    )
    return hdr + scale_f16.numpy().tobytes() + packed.tobytes()


def unpack_framed_int4_packet(
    pkt: bytes,
    group_size: int = 256,
    dtype: torch.dtype = torch.float16,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, int], torch.Tensor]:
    """Deserialize an `8 B`-framed packed INT4 wire packet back into `(header_dict, z_deq [dim])`."""
    req_id, tok_pos, layer_dir, expert_id, dim = struct.unpack(FRAME_HEADER_FMT, pkt[:FRAME_HEADER_BYTES])
    is_combine = bool(layer_dir & 0x80)
    layer_idx = int(layer_dir & 0x7F)
    g = min(int(group_size), dim)
    n_g = dim // g
    s_bytes = 2 * n_g
    scales = np.frombuffer(pkt, dtype=np.float16, count=n_g, offset=FRAME_HEADER_BYTES).astype(np.float32).reshape(n_g, 1)
    packed = np.frombuffer(pkt, dtype=np.uint8, count=dim // 2, offset=FRAME_HEADER_BYTES + s_bytes)
    lo = (packed & 0x0F).astype(np.int8) - 8
    hi = ((packed >> 4) & 0x0F).astype(np.int8) - 8
    q = np.empty(dim, dtype=np.float32)
    q[0::2] = lo
    q[1::2] = hi
    z_deq = torch.from_numpy((q.reshape(n_g, g) * scales).reshape(dim)).to(dtype)
    if device is not None:
        z_deq = z_deq.to(device)
    meta = dict(req_id=req_id, tok_pos=tok_pos, layer_idx=layer_idx, expert_id=expert_id, is_combine=int(is_combine), dim=dim)
    return meta, z_deq


def pack_framed_perchannel_int8_packet(
    x_1d: torch.Tensor,
    inv_scale_1d: torch.Tensor,
    with_pkt_gain: bool,
    req_id: int = 0,
    tok_pos: int = 0,
    layer_idx: int = 0,
    expert_id: int = 0,
    is_combine: bool = False,
) -> bytes:
    """
    Serialize a full-rank `[2048]` vector using calibrated per-channel scales:
      - `with_pkt_gain=False`: `8 B header + 2,048 B int8 = 2,056 B` framed (`2,048 B` payload).
      - `with_pkt_gain=True` : `8 B header + 2 B fp16 gain + 2,048 B int8 = 2,058 B` framed (`2,050 B` payload).
    """
    xf = (x_1d.detach().float() * inv_scale_1d.detach().float()).cpu().reshape(-1)
    dim = int(xf.numel())
    layer_dir = ((1 << 7) if is_combine else 0) | (int(layer_idx) & 0x7F)
    hdr = struct.pack(FRAME_HEADER_FMT, int(req_id) & 0xFFFF, int(tok_pos) & 0xFFFF, layer_dir, int(expert_id) & 0xFF, dim)
    if with_pkt_gain:
        g_f16 = (xf.abs().max().clamp(min=1e-6) / 127.0).to(torch.float16)
        q_i8 = torch.clamp(torch.round(xf / g_f16.float().clamp(min=1e-7)), -127.0, 127.0).to(torch.int8)
        return hdr + g_f16.numpy().tobytes() + q_i8.numpy().tobytes()
    q_i8 = torch.clamp(torch.round(xf), -127.0, 127.0).to(torch.int8)
    return hdr + q_i8.numpy().tobytes()


def unpack_framed_perchannel_int8_packet(
    pkt: bytes,
    scale_1d: torch.Tensor,
    with_pkt_gain: bool,
    dtype: torch.dtype = torch.float16,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, int], torch.Tensor]:
    req_id, tok_pos, layer_dir, expert_id, dim = struct.unpack(FRAME_HEADER_FMT, pkt[:FRAME_HEADER_BYTES])
    is_combine = bool(layer_dir & 0x80)
    layer_idx = int(layer_dir & 0x7F)
    if with_pkt_gain:
        gain = float(np.frombuffer(pkt, dtype=np.float16, count=1, offset=FRAME_HEADER_BYTES)[0])
        q = torch.from_numpy(np.frombuffer(pkt, dtype=np.int8, count=dim, offset=FRAME_HEADER_BYTES + 2).copy()).float()
        if device is not None:
            q = q.to(device)
        x_rec = (q * gain * scale_1d.float()).to(dtype)
    else:
        q = torch.from_numpy(np.frombuffer(pkt, dtype=np.int8, count=dim, offset=FRAME_HEADER_BYTES).copy()).float()
        if device is not None:
            q = q.to(device)
        x_rec = (q * scale_1d.float()).to(dtype)
    meta = dict(req_id=req_id, tok_pos=tok_pos, layer_idx=layer_idx, expert_id=expert_id, is_combine=int(is_combine), dim=dim)
    return meta, x_rec


# ===========================================================================
# 3. Layer Full-Rank Calibration & Quantization Module (Arm A)
# ===========================================================================

class LayerFullRankQuantCodec(nn.Module):
    """
    Holds per-layer calibrated per-channel scales (saved as `.safetensors` fp16 buffers) and
    a shared orthogonal Walsh-Hadamard basis for Arm A full-rank (`d = 2048`) quantization modes:
      - `int8_static_perchannel`   : `2,048 B` payload (`2,056 B` framed)
      - `int8_perchannel_pktgain`  : `2,050 B` payload (`2,058 B` framed)
      - `int4_raw_g256`            : `1,040 B` payload (`1,048 B` framed)
      - `int4_perchannel_g512`     : `1,032 B` payload (`1,040 B` framed)
      - `int4_hadamard_g512`       : `1,032 B` payload (`1,040 B` framed)
      - `int4_hadamard_g256`       : `1,040 B` payload (`1,048 B` framed)
    """

    PAYLOAD_BYTES_BY_MODE = {
        "int8_static_perchannel": 2048,
        "int8_perchannel_pktgain": 2050,
        "int4_raw_g256": 1040,
        "int4_perchannel_g512": 1032,
        "int4_hadamard_g512": 1032,
        "int4_hadamard_g256": 1040,
    }

    def __init__(self, d_model: int, hadamard_q: torch.Tensor):
        super().__init__()
        self.d_model = int(d_model)
        # Calibrated static per-channel int8 scales (abs_max_calib / 127)
        self.register_buffer("disp_static_scale", torch.ones(d_model, dtype=torch.float32))
        self.register_buffer("comb_static_scale", torch.ones(d_model, dtype=torch.float32))
        # Calibrated per-channel RMS equalizers (sqrt(E[x_c^2]))
        self.register_buffer("disp_rms_scale", torch.ones(d_model, dtype=torch.float32))
        self.register_buffer("comb_rms_scale", torch.ones(d_model, dtype=torch.float32))
        # Shared deterministic orthogonal Walsh-Hadamard matrix
        self.register_buffer("hadamard_q", hadamard_q.float(), persistent=False)

    def set_calibrated_scales(
        self,
        disp_max_abs: torch.Tensor,
        disp_rms: torch.Tensor,
        comb_max_abs: torch.Tensor,
        comb_rms: torch.Tensor,
    ) -> None:
        self.disp_static_scale.copy_((disp_max_abs.float().clamp(min=1e-5) / 127.0).to(torch.float16).float().clamp(min=1e-6))
        self.comb_static_scale.copy_((comb_max_abs.float().clamp(min=1e-5) / 127.0).to(torch.float16).float().clamp(min=1e-6))
        self.disp_rms_scale.copy_(disp_rms.float().clamp(min=1e-5).to(torch.float16).float().clamp(min=1e-5))
        self.comb_rms_scale.copy_(comb_rms.float().clamp(min=1e-5).to(torch.float16).float().clamp(min=1e-5))

    def _quant_dequant(self, v: torch.Tensor, mode: str, is_combine: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(v_hat, packet_repr_for_probe)`."""
        orig_dtype = v.dtype
        vf = v.float()
        if mode == "int8_static_perchannel":
            sc = (self.comb_static_scale if is_combine else self.disp_static_scale).float()
            q = torch.clamp(torch.round(vf / sc), -127.0, 127.0)
            return (q * sc).to(orig_dtype), q
        if mode == "int8_perchannel_pktgain":
            rms = (self.comb_rms_scale if is_combine else self.disp_rms_scale).float()
            vw = vf / rms
            gain = (vw.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0).to(torch.float16).float().clamp(min=1e-7)
            q = torch.clamp(torch.round(vw / gain), -127.0, 127.0)
            pkt_repr = q * gain
            return (pkt_repr * rms).to(orig_dtype), pkt_repr
        if mode == "int4_raw_g256":
            vh = quantize_int4_group_tensor(vf, group_size=256, ste=False)
            return vh.to(orig_dtype), vh
        if mode == "int4_perchannel_g512":
            rms = (self.comb_rms_scale if is_combine else self.disp_rms_scale).float()
            vw = vf / rms
            vw_q = quantize_int4_group_tensor(vw, group_size=512, ste=False)
            return (vw_q * rms).to(orig_dtype), vw_q
        if mode == "int4_hadamard_g512":
            hq = self.hadamard_q
            vr = vf @ hq.T
            vr_q = quantize_int4_group_tensor(vr, group_size=512, ste=False)
            return (vr_q @ hq).to(orig_dtype), vr_q
        if mode == "int4_hadamard_g256":
            hq = self.hadamard_q
            vr = vf @ hq.T
            vr_q = quantize_int4_group_tensor(vr, group_size=256, ste=False)
            return (vr_q @ hq).to(orig_dtype), vr_q
        raise ValueError(f"Unknown full-rank mode: {mode}")

    def forward_dispatch(self, x: torch.Tensor, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._quant_dequant(x, mode=mode, is_combine=False)

    def forward_combine(self, u: torch.Tensor, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._quant_dequant(u, mode=mode, is_combine=True)


# ===========================================================================
# 4. Arm E Sequence-Bounded Combine Error-Feedback State Machine
# ===========================================================================

class CombineErrorFeedbackState:
    """
    Maintains per-sequence, per-(layer, expert) state `[B, num_experts, d_model]` across consecutive
    tokens within each independent sequence in a batch (strictly zeroed at the start of every batch
    of sequences so zero cross-example leakage can ever occur).

    Modes:
      - `ef_next_token_residual`:
          Expert `(l, e)` holds residual `r[b, e]` from the last token in sequence `b` routed to `(l, e)`.
          When routed token `t` produces `u`, expert forms `u_tilde = u + beta * r[b, e]`,
          transmits compressed `u_hat = CompressDecompress(u_tilde)`, and updates `r[b, e] = u_tilde - u_hat`.
          Coordinator receives `u_hat` (`0` extra wire bytes).
      - `ef_predictive_delta`:
          Both expert `(l, e)` and coordinator maintain identical last-decoded vector `m[b, e]` (`0` initially).
          When routed token `t` produces `u`, expert forms innovation `delta = u - alpha * m[b, e]`,
          transmits compressed `delta_hat = CompressDecompress(delta)`, reconstructs `u_hat = alpha * m[b, e] + delta_hat`,
          and both expert and coordinator update `m[b, e] = u_hat` (`0` extra wire bytes).
    """

    def __init__(self, num_experts: int, d_model: int, mode: str, coeff: float):
        assert mode in ("ef_next_token_residual", "ef_predictive_delta")
        self.num_experts = int(num_experts)
        self.d_model = int(d_model)
        self.mode = mode
        self.coeff = float(coeff)

    @torch.no_grad()
    def apply_batched_sequences(
        self,
        u_4d: torch.Tensor,            # [B, L_seq, top_k, d]
        top_k_idx_3d: torch.Tensor,    # [B, L_seq, top_k] (distinct top-k experts per (b, t))
        compress_fn: Any,              # callable(Tensor [M, d]) -> Tensor [M, d]
    ) -> torch.Tensor:
        B, L_seq, top_k, d = u_4d.shape
        state = torch.zeros((B, self.num_experts, d), dtype=torch.float32, device=u_4d.device)
        out = torch.empty_like(u_4d)
        uf = u_4d.float()
        idx_all = top_k_idx_3d.long()

        for t in range(L_seq):
            e_ids = idx_all[:, t, :]  # [B, top_k]
            idx_exp = e_ids.unsqueeze(-1).expand(B, top_k, d)
            prev = torch.gather(state, 1, idx_exp)  # [B, top_k, d]
            if self.mode == "ef_next_token_residual":
                u_tilde = uf[:, t] + self.coeff * prev
                u_hat = compress_fn(u_tilde.to(u_4d.dtype).reshape(B * top_k, d)).reshape(B, top_k, d).float()
                new_res = (u_tilde - u_hat).clamp(-20.0, 20.0)
                state.scatter_(1, idx_exp, new_res)
                out[:, t] = u_hat.to(u_4d.dtype)
            else:
                pred = self.coeff * prev
                delta = uf[:, t] - pred
                delta_hat = compress_fn(delta.to(u_4d.dtype).reshape(B * top_k, d)).reshape(B, top_k, d).float()
                u_hat = pred + delta_hat
                state.scatter_(1, idx_exp, u_hat)
                out[:, t] = u_hat.to(u_4d.dtype)
        return out


# ===========================================================================
# 5. SafeTensors Persistence & On-Device Latency Benchmark (Zero Pickle)
# ===========================================================================

def save_stage1c_safetensors(
    path: str,
    fullrank_codecs: Sequence[LayerFullRankQuantCodec],
    adapter_banks: Dict[str, nn.ModuleList],
    metadata: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    tensors: Dict[str, torch.Tensor] = {}
    for li, fc in enumerate(fullrank_codecs):
        tensors[f"fullrank.layer{li}.disp_static_scale"] = fc.disp_static_scale.detach().to(torch.float16).cpu().contiguous()
        tensors[f"fullrank.layer{li}.comb_static_scale"] = fc.comb_static_scale.detach().to(torch.float16).cpu().contiguous()
        tensors[f"fullrank.layer{li}.disp_rms_scale"] = fc.disp_rms_scale.detach().to(torch.float16).cpu().contiguous()
        tensors[f"fullrank.layer{li}.comb_rms_scale"] = fc.comb_rms_scale.detach().to(torch.float16).cpu().contiguous()

    for bank_name, mod_list in adapter_banks.items():
        for li, ad in enumerate(mod_list):
            p = f"adapters.{bank_name}.layer{li}"
            tensors[f"{p}.A_disp"] = ad.A_disp.detach().to(torch.float16).cpu().contiguous()
            tensors[f"{p}.B_disp"] = ad.B_disp.detach().to(torch.float16).cpu().contiguous()
            tensors[f"{p}.A_comb"] = ad.A_comb.detach().to(torch.float16).cpu().contiguous()
            tensors[f"{p}.B_comb"] = ad.B_comb.detach().to(torch.float16).cpu().contiguous()

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    meta_clean = {str(k): str(v) for k, v in (metadata or {}).items()}
    safetensors_save_file(tensors, path, metadata=meta_clean)
    return file_stat_md5(path)


def load_stage1c_safetensors(
    path: str,
    num_layers: int,
    d_model: int,
    hadamard_q: torch.Tensor,
    adapter_specs: Dict[str, int],
    device: torch.device,
) -> Tuple[nn.ModuleList, Dict[str, nn.ModuleList]]:
    flat = safetensors_load_file(path, device="cpu")
    hq_dev = hadamard_q.to(device)
    fr_list = nn.ModuleList([LayerFullRankQuantCodec(d_model, hq_dev) for _ in range(num_layers)])
    for li in range(num_layers):
        fr_list[li].disp_static_scale.data.copy_(flat[f"fullrank.layer{li}.disp_static_scale"].float())
        fr_list[li].comb_static_scale.data.copy_(flat[f"fullrank.layer{li}.comb_static_scale"].float())
        fr_list[li].disp_rms_scale.data.copy_(flat[f"fullrank.layer{li}.disp_rms_scale"].float())
        fr_list[li].comb_rms_scale.data.copy_(flat[f"fullrank.layer{li}.comb_rms_scale"].float())
    fr_list = fr_list.to(device).eval()

    banks: Dict[str, nn.ModuleList] = {}
    for bname, dim_val in adapter_specs.items():
        ml = nn.ModuleList([LayerLinearPacketAdapter(d_model, int(dim_val)) for _ in range(num_layers)])
        for li in range(num_layers):
            p = f"adapters.{bname}.layer{li}"
            ml[li].A_disp.data.copy_(flat[f"{p}.A_disp"].float())
            ml[li].B_disp.data.copy_(flat[f"{p}.B_disp"].float())
            ml[li].A_comb.data.copy_(flat[f"{p}.A_comb"].float())
            ml[li].B_comb.data.copy_(flat[f"{p}.B_comb"].float())
        banks[bname] = ml.to(device).eval()
    return fr_list, banks


def _sync_dev(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _pct(vals: Sequence[float], q: float) -> float:
    s = sorted(float(v) for v in vals)
    if not s:
        return 0.0
    idx = (len(s) - 1) * (q / 100.0)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return s[lo] if lo == hi else (s[lo] + (s[hi] - s[lo]) * (idx - lo))


@torch.no_grad()
def benchmark_stage1c_latency(
    fullrank_layer0: LayerFullRankQuantCodec,
    adapters_by_dim: Dict[int, LayerLinearPacketAdapter],
    device: torch.device,
    n_warmup: int = 40,
    n_iters: int = 400,
) -> Dict[str, Any]:
    """
    Measure median and p95 per-call encode/decode latency on `pro-m5` (or repeat host) for:
      - Full-rank `int8_static_perchannel` (`2,056 B` framed), `int8_perchannel_pktgain` (`2,058 B` framed)
      - Full-rank `int4_raw_g256` (`1,048 B` framed), `int4_hadamard_g512` (`1,040 B` framed), `int4_hadamard_g256` (`1,048 B` framed)
      - Learned linear adapters `dim 512` (`528 B` framed) and `dim 1024` (`1,048 B` framed)
    Includes both single-packet wire pack/unpack (`1 x d_model`) and batched top-8 on-device (`8 x d_model`).
    """
    d_model = fullrank_layer0.d_model
    x1 = torch.randn((1, d_model), dtype=torch.float16, device=device)
    u8 = torch.randn((8, d_model), dtype=torch.float16, device=device)
    hq = fullrank_layer0.hadamard_q.to(device)
    inv_rms = (1.0 / fullrank_layer0.disp_rms_scale).to(device)
    rms = fullrank_layer0.disp_rms_scale.to(device)
    inv_st = (1.0 / fullrank_layer0.disp_static_scale).to(device)
    st_sc = fullrank_layer0.disp_static_scale.to(device)

    specs: List[Tuple[str, int, Any, Any, Any]] = [
        (
            "armA_int8_static_perchannel_2056B",
            2056,
            lambda it: pack_framed_perchannel_int8_packet(x1[0], inv_st, with_pkt_gain=False, tok_pos=it),
            lambda pkt: unpack_framed_perchannel_int8_packet(pkt, st_sc, with_pkt_gain=False, device=device)[1],
            lambda: fullrank_layer0.forward_combine(u8, mode="int8_static_perchannel")[0],
        ),
        (
            "armA_int8_perchannel_pktgain_2058B",
            2058,
            lambda it: pack_framed_perchannel_int8_packet(x1[0], inv_rms, with_pkt_gain=True, tok_pos=it),
            lambda pkt: unpack_framed_perchannel_int8_packet(pkt, rms, with_pkt_gain=True, device=device)[1],
            lambda: fullrank_layer0.forward_combine(u8, mode="int8_perchannel_pktgain")[0],
        ),
        (
            "armA_int4_raw_g256_1048B",
            1048,
            lambda it: pack_framed_int4_packet(x1[0], tok_pos=it, group_size=256),
            lambda pkt: unpack_framed_int4_packet(pkt, group_size=256, device=device)[1],
            lambda: fullrank_layer0.forward_combine(u8, mode="int4_raw_g256")[0],
        ),
        (
            "armA_int4_perchannel_g512_1040B",
            1040,
            lambda it: pack_framed_int4_packet(x1[0].float() * inv_rms, tok_pos=it, group_size=512),
            lambda pkt: (unpack_framed_int4_packet(pkt, group_size=512, dtype=torch.float32, device=device)[1] * rms).half(),
            lambda: fullrank_layer0.forward_combine(u8, mode="int4_perchannel_g512")[0],
        ),
        (
            "armA_int4_hadamard_g512_1040B",
            1040,
            lambda it: pack_framed_int4_packet((x1.float() @ hq.T)[0], tok_pos=it, group_size=512),
            lambda pkt: (unpack_framed_int4_packet(pkt, group_size=512, dtype=torch.float32, device=device)[1].unsqueeze(0) @ hq).half(),
            lambda: fullrank_layer0.forward_combine(u8, mode="int4_hadamard_g512")[0],
        ),
        (
            "armA_int4_hadamard_g256_1048B",
            1048,
            lambda it: pack_framed_int4_packet((x1.float() @ hq.T)[0], tok_pos=it, group_size=256),
            lambda pkt: (unpack_framed_int4_packet(pkt, group_size=256, dtype=torch.float32, device=device)[1].unsqueeze(0) @ hq).half(),
            lambda: fullrank_layer0.forward_combine(u8, mode="int4_hadamard_g256")[0],
        ),
    ]
    for d_k, ad in sorted(adapters_by_dim.items()):
        ad_dev = ad.to(device).eval()
        g = ad_dev.group_size
        frm_b = FRAME_HEADER_BYTES + packet_payload_bytes(d_k, group_size=g)
        specs.append((
            f"linear_int8_dim{d_k}_{frm_b}B",
            frm_b,
            lambda it, _ad=ad_dev, _g=g: pack_framed_int8_packet((x1.float() @ _ad.A_disp.float())[0], tok_pos=it, group_size=_g),
            lambda pkt, _ad=ad_dev, _g=g: (unpack_framed_int8_packet(pkt, group_size=_g, dtype=torch.float32, device=device)[1].unsqueeze(0) @ _ad.B_disp.float()).half(),
            lambda _ad=ad_dev: _ad.decode_combine(_ad.encode_combine(u8, ste=False), out_dtype=torch.float16),
        ))

    out: Dict[str, Any] = {}
    for name, frm_b, enc_fn, dec_fn, batch8_fn in specs:
        for w_it in range(n_warmup):
            pkt = enc_fn(w_it)
            _ = dec_fn(pkt)
            _ = batch8_fn()
        _sync_dev(device)

        enc_us: List[float] = []
        dec_us: List[float] = []
        b8_us: List[float] = []
        for it in range(n_iters):
            _sync_dev(device)
            t0 = time.perf_counter()
            pkt = enc_fn(it)
            _sync_dev(device)
            enc_us.append((time.perf_counter() - t0) * 1e6)

            t1 = time.perf_counter()
            _ = dec_fn(pkt)
            _sync_dev(device)
            dec_us.append((time.perf_counter() - t1) * 1e6)

            t2 = time.perf_counter()
            _ = batch8_fn()
            _sync_dev(device)
            b8_us.append((time.perf_counter() - t2) * 1e6)

        out[name] = dict(
            framed_bytes=int(frm_b),
            payload_bytes=int(frm_b - FRAME_HEADER_BYTES),
            n_iters=int(n_iters),
            single_packet_encode_wire=dict(
                median_us=round(_pct(enc_us, 50.0), 2),
                p95_us=round(_pct(enc_us, 95.0), 2),
                median_ms=round(_pct(enc_us, 50.0) / 1000.0, 4),
                p95_ms=round(_pct(enc_us, 95.0) / 1000.0, 4),
            ),
            single_packet_decode_wire=dict(
                median_us=round(_pct(dec_us, 50.0), 2),
                p95_us=round(_pct(dec_us, 95.0), 2),
                median_ms=round(_pct(dec_us, 50.0) / 1000.0, 4),
                p95_ms=round(_pct(dec_us, 95.0) / 1000.0, 4),
            ),
            batched_top8_roundtrip_on_device=dict(
                median_us=round(_pct(b8_us, 50.0), 2),
                p95_us=round(_pct(b8_us, 95.0), 2),
                median_ms=round(_pct(b8_us, 50.0) / 1000.0, 4),
                p95_ms=round(_pct(b8_us, 95.0) / 1000.0, 4),
            ),
        )
    return out


def run_self_test() -> None:
    import tempfile

    # 1. Verify Hadamard orthogonality on d=2048
    hq = build_orthogonal_hadamard(2048, seed=20261213)
    eye_err = float((hq @ hq.T - torch.eye(2048)).abs().max().item())
    assert eye_err < 1e-5, f"Hadamard orthogonality error: {eye_err}"

    # 2. Verify exact wire packet sizes & bit-exact tensor/wire equivalence for INT4 and per-channel INT8
    set_gen = torch.Generator(device="cpu")
    set_gen.manual_seed(20261213)
    z = torch.randn(2048, generator=set_gen) * 3.0
    z[17] = 120.0  # outlier channel spike!
    p_256 = pack_framed_int4_packet(z, req_id=9, tok_pos=3, layer_idx=14, expert_id=61, is_combine=True, group_size=256)
    p_512 = pack_framed_int4_packet(z, req_id=9, tok_pos=3, layer_idx=14, expert_id=61, is_combine=True, group_size=512)
    assert len(p_256) == 1048, f"Expected 1048 B, got {len(p_256)}"
    assert len(p_512) == 1040, f"Expected 1040 B, got {len(p_512)}"

    meta, z_u256 = unpack_framed_int4_packet(p_256, group_size=256, dtype=torch.float32)
    assert meta["req_id"] == 9 and meta["layer_idx"] == 14 and meta["expert_id"] == 61 and meta["is_combine"] == 1
    z_t256 = quantize_int4_group_tensor(z, group_size=256, ste=False)
    assert float((z_u256 - z_t256).abs().max().item()) == 0.0

    # Verify Hadamard rotation crushes outlier error vs raw int4 on spike vector!
    fc = LayerFullRankQuantCodec(2048, hq)
    fc.set_calibrated_scales(torch.ones(2048) * 5.0, torch.ones(2048), torch.ones(2048) * 5.0, torch.ones(2048))
    raw_hat, _ = fc.forward_dispatch(z.unsqueeze(0), mode="int4_raw_g256")
    had_hat, _ = fc.forward_dispatch(z.unsqueeze(0), mode="int4_hadamard_g256")
    raw_err = float((raw_hat[0] - z).norm() / z.norm())
    had_err = float((had_hat[0] - z).norm() / z.norm())
    assert had_err < raw_err * 0.65, f"Expected Hadamard INT4 ({had_err:.4f}) << raw INT4 ({raw_err:.4f}) on spike!"

    # Verify per-channel INT8 wire packets (2056 B and 2058 B)
    p_i8_st = pack_framed_perchannel_int8_packet(z, 1.0 / fc.disp_static_scale, with_pkt_gain=False)
    p_i8_dy = pack_framed_perchannel_int8_packet(z, 1.0 / fc.disp_rms_scale, with_pkt_gain=True)
    assert len(p_i8_st) == 2056 and len(p_i8_dy) == 2058
    _, z_dy = unpack_framed_perchannel_int8_packet(p_i8_dy, fc.disp_rms_scale, with_pkt_gain=True, dtype=torch.float32)
    z_dy_t, _ = fc.forward_dispatch(z.unsqueeze(0), mode="int8_perchannel_pktgain")
    assert float((z_dy - z_dy_t[0]).abs().max().item()) < 1e-5

    # 3. Verify SafeTensors persistence roundtrip (zero pickle)
    ad_list = nn.ModuleList([LayerLinearPacketAdapter(128, 64) for _ in range(2)])
    fr_small = nn.ModuleList([LayerFullRankQuantCodec(128, build_orthogonal_hadamard(128)) for _ in range(2)])
    with tempfile.TemporaryDirectory() as tmpd:
        stp = os.path.join(tmpd, "s1c.safetensors")
        info = save_stage1c_safetensors(stp, fr_small, {"test_d64": ad_list}, metadata={"stage": "1c_selftest"})
        assert info["size_bytes"] > 0
        fr_ld, b_ld = load_stage1c_safetensors(stp, 2, 128, build_orthogonal_hadamard(128), {"test_d64": 64}, torch.device("cpu"))
        assert len(fr_ld) == 2 and len(b_ld["test_d64"]) == 2

    print("MOE_STAGE1C_CODECS_SELFTEST_OK")


if __name__ == "__main__":
    run_self_test()
