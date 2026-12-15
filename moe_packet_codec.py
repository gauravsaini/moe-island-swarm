#!/usr/bin/env python3
"""
moe_packet_codec.py — Importable Zero-Pickle Packet Codec & Adapter Module for OLMoE Stage 1 / 1b.

Provides:
  - Binary wire packet framing (`FRAME_HEADER_BYTES = 8`, `!HHBBH`: req_id, tok_pos,
    layer_and_dir, expert_id, dim) + group-scaled symmetric INT8 activation quantization.
  - Exact per-packet and per-token wire byte accounting (both raw payload and framed bytes)
    for 64-device per-layer MoE routing (`16 layers x 8 experts x (dispatch + combine) = 256 pkts/tok`).
  - Data-free `naive_random_int8` orthonormal projections and `learned_linear_int8` per-layer
    linear dispatch/combine adapters, persisted strictly via `safetensors` (zero pickle anywhere).
  - Standalone on-device encode/decode latency microbenchmark (median & p95, zero A100 numbers).
"""

from __future__ import annotations

import hashlib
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

# 8-byte binary packet header:
#   req_id        : uint16 (2 B)
#   tok_pos       : uint16 (2 B)
#   layer_and_dir : uint8  (1 B: bit 7 = 0 dispatch / 1 combine; bits 0..6 = layer_idx 0..127)
#   expert_id     : uint8  (1 B: 0..255)
#   dim           : uint16 (2 B: latent dimension)
FRAME_HEADER_FMT = "!HHBBH"
FRAME_HEADER_BYTES = struct.calcsize(FRAME_HEADER_FMT)  # 8 bytes
DEFAULT_GROUP_SIZE = 128  # At dim=512: 512 B int8 + 4*2 B fp16 scales = 520 B payload + 8 B header = 528 B framed exact!


def packet_payload_bytes(dim: int, is_fp16_uncompressed: bool = False, group_size: int = DEFAULT_GROUP_SIZE) -> int:
    """Return unframed payload bytes for a single dispatch or combine packet."""
    if is_fp16_uncompressed:
        return int(dim * 2)
    g = min(int(group_size), int(dim))
    if dim % g != 0:
        raise ValueError(f"dim={dim} must be divisible by group_size={g}")
    n_groups = dim // g
    return int(dim + 2 * n_groups)


def packet_framed_bytes(dim: int, is_fp16_uncompressed: bool = False, group_size: int = DEFAULT_GROUP_SIZE) -> int:
    """Return total wire bytes including the 8-byte binary routing/framing header."""
    return FRAME_HEADER_BYTES + packet_payload_bytes(dim, is_fp16_uncompressed=is_fp16_uncompressed, group_size=group_size)


def token_wire_accounting(
    num_layers: int,
    top_k: int,
    d_model: int,
    disp_dim: Optional[int],
    comb_dim: Optional[int],
    group_size: int = DEFAULT_GROUP_SIZE,
) -> Dict[str, Any]:
    """
    Exact per-token wire accounting for 1-expert-per-device MoE execution:
      Each token performs `num_layers * top_k` unicast dispatches and `num_layers * top_k` combines.
      `disp_dim=None` or `comb_dim=None` denotes uncompressed fp16 (`d_model * 2` payload bytes).
    """
    disp_uncomp = disp_dim is None
    comb_uncomp = comb_dim is None
    d_eff = d_model if disp_uncomp else int(disp_dim)
    c_eff = d_model if comb_uncomp else int(comb_dim)

    disp_pay = packet_payload_bytes(d_eff, is_fp16_uncompressed=disp_uncomp, group_size=group_size)
    comb_pay = packet_payload_bytes(c_eff, is_fp16_uncompressed=comb_uncomp, group_size=group_size)
    disp_frm = disp_pay + FRAME_HEADER_BYTES
    comb_frm = comb_pay + FRAME_HEADER_BYTES

    n_one_way = int(num_layers * top_k)  # 16 * 8 = 128 packets each way
    pay_per_tok = n_one_way * (disp_pay + comb_pay)
    frm_per_tok = n_one_way * (disp_frm + comb_frm)

    ceil_pay_per_tok = n_one_way * 2 * (d_model * 2)  # 1,048,576 B (1.00 MiB/tok)
    ceil_frm_per_tok = n_one_way * 2 * (d_model * 2 + FRAME_HEADER_BYTES)  # 1,050,624 B

    return dict(
        framing_header_bytes=FRAME_HEADER_BYTES,
        framing_header_schema="uint16 req_id, uint16 tok_pos, uint8 layer_dir, uint8 expert_id, uint16 dim",
        quant_group_size=(None if (disp_uncomp and comb_uncomp) else group_size),
        dispatch_dim=d_eff,
        combine_dim=c_eff,
        dispatch_payload_bytes=disp_pay,
        dispatch_framed_bytes=disp_frm,
        combine_payload_bytes=comb_pay,
        combine_framed_bytes=comb_frm,
        avg_packet_payload_bytes=round(0.5 * (disp_pay + comb_pay), 2),
        avg_packet_framed_bytes=round(0.5 * (disp_frm + comb_frm), 2),
        packets_per_token=2 * n_one_way,
        payload_bytes_per_token=pay_per_tok,
        framed_bytes_per_token=frm_per_tok,
        payload_kib_per_token=round(pay_per_tok / 1024.0, 3),
        framed_kib_per_token=round(frm_per_tok / 1024.0, 3),
        compression_ratio_payload_vs_fp16_x=round(ceil_pay_per_tok / float(pay_per_tok), 3),
        compression_ratio_framed_vs_fp16_x=round(ceil_frm_per_tok / float(frm_per_tok), 3),
    )


def quantize_int8_group(z: torch.Tensor, group_size: int = DEFAULT_GROUP_SIZE, ste: bool = False) -> torch.Tensor:
    """
    Vectorized symmetric group-scaled INT8 quantization -> dequantized float tensor on same device.
    Matches exact fp16 scale rounding + [-127, 127] int8 clamping of `pack_framed_int8_packet`.
    """
    orig_shape = z.shape
    dim = orig_shape[-1]
    g = min(group_size, dim)
    n_g = dim // g
    zr = z.float().reshape(-1, n_g, g)
    max_abs = zr.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (max_abs / 127.0).to(torch.float16).float().clamp(min=1e-7)
    q = torch.clamp(torch.round(zr / scale), -127.0, 127.0)
    z_deq = (q * scale).reshape(orig_shape).to(z.dtype)
    if ste:
        return z + (z_deq - z).detach()
    return z_deq


def pack_framed_int8_packet(
    z_1d: torch.Tensor,
    req_id: int = 0,
    tok_pos: int = 0,
    layer_idx: int = 0,
    expert_id: int = 0,
    is_combine: bool = False,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> bytes:
    """Serialize a 1D `[dim]` latent tensor into an exact framed binary wire packet."""
    zf = z_1d.detach().float().cpu().reshape(-1)
    dim = int(zf.numel())
    g = min(group_size, dim)
    n_g = dim // g
    zr = zf.reshape(n_g, g)
    max_abs = zr.abs().amax(dim=-1).clamp(min=1e-6)
    scale_f16 = (max_abs / 127.0).to(torch.float16)
    q_i8 = torch.clamp(torch.round(zr / scale_f16.float().clamp(min=1e-7).unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
    layer_dir = ((1 << 7) if is_combine else 0) | (int(layer_idx) & 0x7F)
    hdr = struct.pack(
        FRAME_HEADER_FMT,
        int(req_id) & 0xFFFF,
        int(tok_pos) & 0xFFFF,
        layer_dir,
        int(expert_id) & 0xFF,
        dim,
    )
    return hdr + scale_f16.numpy().tobytes() + q_i8.reshape(dim).numpy().tobytes()


def unpack_framed_int8_packet(
    pkt: bytes,
    group_size: int = DEFAULT_GROUP_SIZE,
    dtype: torch.dtype = torch.float16,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, int], torch.Tensor]:
    """Deserialize a framed binary wire packet back into `(header_dict, z_deq [dim])`."""
    req_id, tok_pos, layer_dir, expert_id, dim = struct.unpack(FRAME_HEADER_FMT, pkt[:FRAME_HEADER_BYTES])
    is_combine = bool(layer_dir & 0x80)
    layer_idx = int(layer_dir & 0x7F)
    g = min(group_size, dim)
    n_g = dim // g
    s_bytes = 2 * n_g
    scales = torch.from_numpy(
        np.frombuffer(pkt, dtype=np.float16, count=n_g, offset=FRAME_HEADER_BYTES).copy()
    ).float().reshape(n_g, 1)
    q = torch.from_numpy(
        np.frombuffer(pkt, dtype=np.int8, count=dim, offset=FRAME_HEADER_BYTES + s_bytes).copy()
    ).float().reshape(n_g, g)
    z_deq = (q * scales).reshape(dim).to(dtype)
    if device is not None:
        z_deq = z_deq.to(device)
    meta = dict(
        req_id=req_id,
        tok_pos=tok_pos,
        layer_idx=layer_idx,
        expert_id=expert_id,
        is_combine=int(is_combine),
        dim=dim,
    )
    return meta, z_deq


class LayerLinearPacketAdapter(nn.Module):
    """
    Per-layer linear dispatch and combine projections for bottleneck dimension `dim`:
      Dispatch : z_disp = Q_int8(x @ A_disp),  x_hat = z_disp @ B_disp
      Combine  : z_comb = Q_int8(u @ A_comb),  u_hat = z_comb @ B_comb
    """

    def __init__(self, d_model: int, dim: int, group_size: int = DEFAULT_GROUP_SIZE):
        super().__init__()
        self.d_model = int(d_model)
        self.dim = int(dim)
        self.group_size = min(int(group_size), int(dim))
        self.A_disp = nn.Parameter(torch.zeros(d_model, dim, dtype=torch.float32))
        self.B_disp = nn.Parameter(torch.zeros(dim, d_model, dtype=torch.float32))
        self.A_comb = nn.Parameter(torch.zeros(d_model, dim, dtype=torch.float32))
        self.B_comb = nn.Parameter(torch.zeros(dim, d_model, dtype=torch.float32))

    @torch.no_grad()
    def init_orthonormal(self, V_disp: torch.Tensor, V_comb: torch.Tensor) -> None:
        self.A_disp.copy_(V_disp[:, : self.dim].float())
        self.B_disp.copy_(V_disp[:, : self.dim].T.float())
        self.A_comb.copy_(V_comb[:, : self.dim].float())
        self.B_comb.copy_(V_comb[:, : self.dim].T.float())

    def encode_dispatch(self, x: torch.Tensor, ste: bool = False) -> torch.Tensor:
        z = x.float() @ self.A_disp.float()
        return quantize_int8_group(z, group_size=self.group_size, ste=ste)

    def decode_dispatch(self, z_q: torch.Tensor, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
        return (z_q.float() @ self.B_disp.float()).to(out_dtype)

    def forward_dispatch(self, x: torch.Tensor, ste: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        z_q = self.encode_dispatch(x, ste=ste)
        return self.decode_dispatch(z_q, out_dtype=x.dtype), z_q

    def encode_combine(self, u: torch.Tensor, ste: bool = False) -> torch.Tensor:
        z = u.float() @ self.A_comb.float()
        return quantize_int8_group(z, group_size=self.group_size, ste=ste)

    def decode_combine(self, z_q: torch.Tensor, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
        return (z_q.float() @ self.B_comb.float()).to(out_dtype)

    def forward_combine(self, u: torch.Tensor, ste: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        z_q = self.encode_combine(u, ste=ste)
        return self.decode_combine(z_q, out_dtype=u.dtype), z_q


@torch.no_grad()
def build_naive_random_adapter_bank(
    num_layers: int,
    d_model: int,
    dims: Sequence[int],
    seed: int = 20261213,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> Dict[int, nn.ModuleList]:
    """
    Build data-free seeded QR-orthonormal random projections (`A = Q`, `B = Q^T`) per layer & dim.
    """
    max_d = max(int(x) for x in dims)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    disp_bases: List[torch.Tensor] = []
    comb_bases: List[torch.Tensor] = []
    for _ in range(num_layers):
        g_in = torch.randn((d_model, max_d), generator=gen, dtype=torch.float32)
        q_in, r_in = torch.linalg.qr(g_in, mode="reduced")
        signs_in = torch.sign(torch.diag(r_in))
        signs_in[signs_in == 0] = 1.0
        q_in = q_in * signs_in.unsqueeze(0)

        g_out = torch.randn((d_model, max_d), generator=gen, dtype=torch.float32)
        q_out, r_out = torch.linalg.qr(g_out, mode="reduced")
        signs_out = torch.sign(torch.diag(r_out))
        signs_out[signs_out == 0] = 1.0
        q_out = q_out * signs_out.unsqueeze(0)

        disp_bases.append(q_in.contiguous())
        comb_bases.append(q_out.contiguous())

    bank: Dict[int, nn.ModuleList] = {}
    for d_pkt in dims:
        ml = nn.ModuleList([LayerLinearPacketAdapter(d_model, int(d_pkt), group_size=group_size) for _ in range(num_layers)])
        for li in range(num_layers):
            ml[li].init_orthonormal(disp_bases[li], comb_bases[li])
        bank[int(d_pkt)] = ml
    return bank


def save_adapter_banks_safetensors(
    path: str,
    banks: Dict[str, Dict[int, nn.ModuleList]],
    metadata: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Persist all adapter banks (`naive_random_int8`, `learned_linear_int8`) strictly in `.safetensors`
    format (fp16 weights, zero pickle anywhere). Returns size and MD5 info.
    """
    flat_tensors: Dict[str, torch.Tensor] = {}
    for family_name, dim_map in banks.items():
        for dim_val, mod_list in dim_map.items():
            for li, ad in enumerate(mod_list):
                prefix = f"{family_name}.d{int(dim_val)}.layer{li}"
                flat_tensors[f"{prefix}.A_disp"] = ad.A_disp.detach().to(torch.float16).cpu().contiguous()
                flat_tensors[f"{prefix}.B_disp"] = ad.B_disp.detach().to(torch.float16).cpu().contiguous()
                flat_tensors[f"{prefix}.A_comb"] = ad.A_comb.detach().to(torch.float16).cpu().contiguous()
                flat_tensors[f"{prefix}.B_comb"] = ad.B_comb.detach().to(torch.float16).cpu().contiguous()

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    meta_clean = {str(k): str(v) for k, v in (metadata or {}).items()}
    safetensors_save_file(flat_tensors, path, metadata=meta_clean)
    return file_stat_md5(path)


def load_adapter_banks_safetensors(
    path: str,
    num_layers: int,
    d_model: int,
    families: Sequence[str],
    dims: Sequence[int],
    device: torch.device,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> Dict[str, Dict[int, nn.ModuleList]]:
    """Load adapter banks strictly from `.safetensors` (zero pickle)."""
    flat = safetensors_load_file(path, device="cpu")
    banks: Dict[str, Dict[int, nn.ModuleList]] = {}
    for fam in families:
        banks[fam] = {}
        for dim_val in dims:
            ml = nn.ModuleList([LayerLinearPacketAdapter(d_model, int(dim_val), group_size=group_size) for _ in range(num_layers)])
            for li in range(num_layers):
                prefix = f"{fam}.d{int(dim_val)}.layer{li}"
                ml[li].A_disp.data.copy_(flat[f"{prefix}.A_disp"].float())
                ml[li].B_disp.data.copy_(flat[f"{prefix}.B_disp"].float())
                ml[li].A_comb.data.copy_(flat[f"{prefix}.A_comb"].float())
                ml[li].B_comb.data.copy_(flat[f"{prefix}.B_comb"].float())
            banks[fam][int(dim_val)] = ml.to(device).eval()
    return banks


def file_stat_md5(path: str) -> Dict[str, Any]:
    """Compute exact byte size and MD5 checksum for an artifact file."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    sz = os.path.getsize(path)
    return dict(
        path=os.path.abspath(path),
        rel_path=path,
        size_bytes=int(sz),
        size_mb=round(sz / 1e6, 3),
        md5=h.hexdigest(),
    )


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
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


@torch.no_grad()
def benchmark_codec_latency(
    adapter_bank: Dict[int, nn.ModuleList],
    dims: Sequence[int],
    device: torch.device,
    n_warmup: int = 40,
    n_iters: int = 400,
) -> Dict[str, Any]:
    """
    Measure per-call encode and decode latency (median and p95, in microseconds and milliseconds)
    on the target device across single-packet wire serialization (`1 x 2048`) and batched top-8
    layer combine (`8 x 2048`).
    """
    d_model = adapter_bank[int(dims[0])][0].d_model
    x_1 = torch.randn((1, d_model), dtype=torch.float16, device=device)
    u_8 = torch.randn((8, d_model), dtype=torch.float16, device=device)

    results: Dict[str, Any] = {}
    for dim_val in dims:
        ad = adapter_bank[int(dim_val)][0].to(device).eval()
        g = ad.group_size

        # Warmup
        for _ in range(n_warmup):
            z1 = x_1.float() @ ad.A_disp.float()
            pkt = pack_framed_int8_packet(z1[0], req_id=1, tok_pos=0, layer_idx=0, expert_id=3, is_combine=False, group_size=g)
            _, z_u = unpack_framed_int8_packet(pkt, group_size=g, dtype=torch.float32, device=device)
            _ = (z_u.unsqueeze(0) @ ad.B_disp.float()).half()
            zq8 = ad.encode_combine(u_8, ste=False)
            _ = ad.decode_combine(zq8, out_dtype=torch.float16)
        _sync_dev(device)

        enc_wire_us: List[float] = []
        dec_wire_us: List[float] = []
        enc_tensor_top8_us: List[float] = []
        dec_tensor_top8_us: List[float] = []

        for it in range(n_iters):
            _sync_dev(device)
            t0 = time.perf_counter()
            z1 = x_1.float() @ ad.A_disp.float()
            pkt = pack_framed_int8_packet(z1[0], req_id=1, tok_pos=it, layer_idx=0, expert_id=3, is_combine=False, group_size=g)
            _sync_dev(device)
            enc_wire_us.append((time.perf_counter() - t0) * 1e6)

            t1 = time.perf_counter()
            _, z_u = unpack_framed_int8_packet(pkt, group_size=g, dtype=torch.float32, device=device)
            _ = (z_u.unsqueeze(0) @ ad.B_disp.float()).half()
            _sync_dev(device)
            dec_wire_us.append((time.perf_counter() - t1) * 1e6)

            t2 = time.perf_counter()
            zq8 = ad.encode_combine(u_8, ste=False)
            _sync_dev(device)
            enc_tensor_top8_us.append((time.perf_counter() - t2) * 1e6)

            t3 = time.perf_counter()
            _ = ad.decode_combine(zq8, out_dtype=torch.float16)
            _sync_dev(device)
            dec_tensor_top8_us.append((time.perf_counter() - t3) * 1e6)

        results[f"dim_{int(dim_val)}"] = dict(
            dim=int(dim_val),
            payload_bytes=packet_payload_bytes(int(dim_val), group_size=g),
            framed_bytes=packet_framed_bytes(int(dim_val), group_size=g),
            n_iters=n_iters,
            single_packet_encode_with_wire_pack=dict(
                median_us=round(_pct(enc_wire_us, 50.0), 2),
                p95_us=round(_pct(enc_wire_us, 95.0), 2),
                median_ms=round(_pct(enc_wire_us, 50.0) / 1000.0, 4),
                p95_ms=round(_pct(enc_wire_us, 95.0) / 1000.0, 4),
            ),
            single_packet_decode_with_wire_unpack=dict(
                median_us=round(_pct(dec_wire_us, 50.0), 2),
                p95_us=round(_pct(dec_wire_us, 95.0), 2),
                median_ms=round(_pct(dec_wire_us, 50.0) / 1000.0, 4),
                p95_ms=round(_pct(dec_wire_us, 95.0) / 1000.0, 4),
            ),
            batched_top8_on_device_encode=dict(
                median_us=round(_pct(enc_tensor_top8_us, 50.0), 2),
                p95_us=round(_pct(enc_tensor_top8_us, 95.0), 2),
                median_ms=round(_pct(enc_tensor_top8_us, 50.0) / 1000.0, 4),
                p95_ms=round(_pct(enc_tensor_top8_us, 95.0) / 1000.0, 4),
            ),
            batched_top8_on_device_decode=dict(
                median_us=round(_pct(dec_tensor_top8_us, 50.0), 2),
                p95_us=round(_pct(dec_tensor_top8_us, 95.0), 2),
                median_ms=round(_pct(dec_tensor_top8_us, 50.0) / 1000.0, 4),
                p95_ms=round(_pct(dec_tensor_top8_us, 95.0) / 1000.0, 4),
            ),
        )
    return results


def run_self_test() -> None:
    import tempfile

    # Verify exact byte accounting across dims 64, 128, 256, 512, 1024
    expected_framed = {64: 74, 128: 138, 256: 268, 512: 528, 1024: 1048}
    for d, exp_b in expected_framed.items():
        z = torch.randn(d)
        pkt = pack_framed_int8_packet(z, req_id=7, tok_pos=19, layer_idx=11, expert_id=42, is_combine=True)
        assert len(pkt) == exp_b, f"dim={d}: got {len(pkt)} != {exp_b}"
        meta, z_rec = unpack_framed_int8_packet(pkt, dtype=torch.float32)
        assert meta["req_id"] == 7 and meta["tok_pos"] == 19 and meta["layer_idx"] == 11 and meta["expert_id"] == 42 and meta["is_combine"] == 1
        rel_l2 = float((z - z_rec).norm() / z.norm())
        assert rel_l2 < 0.02, f"High int8 wire error: {rel_l2}"

    # Verify safetensors round-trip with zero pickle
    bank = build_naive_random_adapter_bank(num_layers=2, d_model=128, dims=[64, 128])
    with tempfile.TemporaryDirectory() as tmpd:
        st_path = os.path.join(tmpd, "test_adapters.safetensors")
        info = save_adapter_banks_safetensors(st_path, {"naive_random_int8": bank}, metadata={"stage": "selftest"})
        assert info["size_bytes"] > 0 and len(info["md5"]) == 32
        loaded = load_adapter_banks_safetensors(st_path, 2, 128, ["naive_random_int8"], [64, 128], torch.device("cpu"))
        diff = (bank[64][0].A_disp.half().float() - loaded["naive_random_int8"][64][0].A_disp).abs().max().item()
        assert diff == 0.0

    print("MOE_PACKET_CODEC_SELFTEST_OK")


if __name__ == "__main__":
    run_self_test()
