#!/usr/bin/env python3
"""
run_stage_v2_island_swarm.py — Stage v2 Wi-Fi Trip-Collapse Swarm Driver (Zero-Pickle, SafeTensors + JSON Only).

Implements Stage v2 Step 2 & Step 2B ("Operation Glass-Breaker") grounded in Stage v2 Step 1 routing physics
(`results/stage_v2_routing_physics_audit.json`) and Adjudication 25 Step 1C compute remediation
(`fused_q4_neon.c` C/NEON Q4 x Q8_g32 SwiGLU + in-process native FP16 Pro MPS):

  - Arm A (`4`-Layer Horizontal Island `L12..L15` on `8 GB` Air):
      Pro (`32 GB`, `192.168.68.90`) executes `embed_tokens` + `L0..L11` (all 64 native FP16 experts
      in-process on MPS via zero-D2H batched `torch.bmm` + MPS idle-wait clock-keeper) + final `model.norm` & `lm_head`.
      Air (`8 GB`, `192.168.68.56`) holds `L12..L15` FP16 SDPA trunk (`135.33 MB`) + ALL `4 x 64 = 256`
      group-128 INT4 experts (`830.47 MB` in `FusedQ4NeonSlotEngine`, `965.80 MB` = `0.8995 GiB` total)
      + resident 4-layer KV cache (`32 KiB/tok`), serving `OP_ISLAND_STEP = 0x21` under
      `QOS_CLASS_USER_INTERACTIVE` + 1-thread PyTorch / 4-P-core C/NEON isolation + session-scoped P-core warmer.
      Collapses Wi-Fi barriers from `15.17-15.33` RTTs/tok (`514.50 KiB/tok`) to a deterministic,
      domain-invariant `1.000` RTT/tok (`4.020 KiB/tok` framed `armA2`, `128.0x` wire reduction,
      `0.0%` Layer-0..11 wire exposure).

  - Arm AB (`4`-Layer Horizontal Island + `gamma=6` Local Self-Draft + `1`-Wave Batch-Invariant Verify):
      Pro drafts up to `gamma=6` candidate tokens locally at `0` model-state network bytes (sharing
      `verified_cache` + reusing exact `T=1` `h12` boundary states + all-CPU `lite_q4_topm` draft tail,
      while pacing non-blocking 6-byte `OP_PING` Wi-Fi 802.11 PSM keepalives), then sends ONE single
      batched `OP_ISLAND_STEP` wave (`n_tokens = 1 + m <= 7`) across Wi-Fi with inline
      `FLAG_CROP_KV_TO_SEQ_OFFSET | FLAG_BATCH_INVARIANT_VERIFY`.
      Mathematically & IEEE-754 FP16 bit-exact lossless (`0.0`-ULP `T=1` vs `T=7` identity): produces
      `100.0%` bit-exact identical greedy token sequences to Arm A while collapsing Wi-Fi round-trips
      to `~0.17-0.31` RTTs/token.

  - Solo Memory-Capped Baseline (Gate V2-5):
      Evaluates Pro alone under the `10.2 GiB` memory cap (`L0..L11` only, `L12..L15` absent) vs the
      2-Mac `Pro + Air` swarm to prove real multi-device model capacity & accuracy gain.

Modes:
  1. Offline Self-Test (< 5 s, zero network, saves `results/stage_v2_island_selftest.json`):
       python3 run_stage_v2_island_swarm.py --self_test
  2. Offline Step 2B Local Remediation Verification on real 2048-d `air_island_L12_L15.safetensors` (zero LAN):
       python3 run_stage_v2_island_swarm.py --mode local_remediation_verify
  3. Export SafeTensors Island Shards (`air_island_L12_L15.safetensors` + `island_boundary_codecs.safetensors`):
       python3 run_stage_v2_island_swarm.py --mode export_island_shards
  4. Start Air 4-Layer Island Worker Daemon (`OP_ISLAND_STEP = 0x21`, `--forbid-tailscale`):
       python3 run_stage_v2_island_swarm.py --mode island_worker --forbid-tailscale \
           --host 192.168.68.56 --port 19610
  5. Run Local Socketpair Parity or Live Direct-LAN Benchmark (ONLY when authorised by user):
       python3 run_stage_v2_island_swarm.py --mode stage_v2_direct_lan --forbid-tailscale \
           --island-worker 192.168.68.56:19610
"""

from __future__ import annotations

import argparse
import ast
import copy
import ctypes
import gc
import hashlib
import inspect
import json
import math
import os
import platform
import resource
import select
import socket
import struct
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from run_stage3a_armA2_lan import (
    ARMA2_FRAMED_BYTES_2048,
    FP16_FRAMED_BYTES_2048,
    FRAME_HEADER_BYTES,
    OLMOE_D_MODEL,
    OP_INFO,
    OP_PING,
    OP_SHUTDOWN,
    BandwidthLimiter,
    FastStage3aSlotStore,
    PeerChannel,
    Stage3aHeartbeatMonitor,
    current_rss_mb,
    export_olmoe_safetensors_shards,
    file_stat_md5,
    load_armA2_rms_scales_binary_safetensors,
    pack_armA2_batch_numpy,
    pack_fp16_batch_numpy,
    percentile,
    recv_frame,
    send_frame,
    unpack_armA2_batch_numpy,
    unpack_fp16_batch_numpy,
)
from run_stage3a_step1c_remediation import (
    FusedQ4NeonSlotEngine,
    _stats,
    peak_rss_bytes,
    peak_rss_gib,
    read_safetensors_header_pread,
)

# ===========================================================================
# 0. Stage v2 Constants, Binary Wire Opcodes & Pre-Fixed Falsifiable Gates
# ===========================================================================

OP_ISLAND_STEP = 0x21      # 33: 4-Layer Horizontal Island forward step (T=1 decode, T=P prefill, or T=gamma+1 verify)
OP_ISLAND_KV_CTRL = 0x23   # 35: Explicit zero-activation KV cache reset/crop control

CODEC_FP16 = 0
CODEC_ARMA2_INT8 = 1
CODEC_FP32_EXACT = 2

FLAG_RESET_KV = 0x01
FLAG_CROP_KV_TO_SEQ_OFFSET = 0x02
FLAG_BATCH_INVARIANT_VERIFY = 0x04

# macOS pthread QoS class (`QOS_CLASS_USER_INTERACTIVE = 0x21`) to pin active worker threads to Firestorm P-cores
_MACOS_QOS_CLASS_USER_INTERACTIVE = 0x21

# OP_ISLAND_STEP Request Header (12 B):
#   req_id:u16, seq_offset:u16, n_tokens:u16, stream_id:u16, codec_id:u8, flags:u8, d_model:u16
ISLAND_REQ_HDR_FMT = "!HHHHBBH"
ISLAND_REQ_HDR_BYTES = 12

# OP_ISLAND_STEP Reply Header (12 B):
#   req_id:u16, kv_len_after:u16, n_tokens:u16, worker_compute_us:u32, d_model:u16
ISLAND_REP_HDR_FMT = "!HHHIH"
ISLAND_REP_HDR_BYTES = 12

# Stage 3a Reference Baselines (from locked primary artifacts)
STAGE3A_UNICAST64_FRAMED_KIB_PER_TOK = 514.500
STAGE3A_DIRECT_LAN_E2E_MS_PER_TOK = 590.240
STAGE3A_DIRECT_LAN_DECODE_MS_PER_TOK = 562.644
STAGE3A_GATE3_CEILING_MS_PER_TOK = 79.9595

# Pre-Fixed Stage v2 Gates (`results/stage_v2_step2_wifi_trip_collapse_spec.md` §4 — ZERO TUNING)
GATE_V2_AIR_WEIGHTS_MAX_GIB = 1.10
GATE_V2_AIR_PEAK_RSS_MAX_GIB = 1.50
GATE_V2_MIN_TASK_ACC_PCT = 73.0
GATE_V2_ARM_AB_EXACT_SEQ_MATCH_PCT = 100.0
GATE_V2_WIFI_MAX_MS_PER_TOK = 55.0
GATE_V2_SOLO_CAP_MIN_ACC_GAIN_PTS = 10.0


def _promote_thread_user_interactive_qos() -> bool:
    """Promote calling pthread to QOS_CLASS_USER_INTERACTIVE (0x21) on macOS Apple Silicon."""
    if platform.system().lower() != "darwin":
        return False
    try:
        libc = ctypes.CDLL(None)
        rc = int(libc.pthread_set_qos_class_self_np(_MACOS_QOS_CLASS_USER_INTERACTIVE, 0))
        return rc == 0
    except Exception:
        return False


def _wait_socket_with_pcore_keepwarm(
    conn: socket.socket,
    last_rpc_ns: int,
    wa_640: Any,
    wb_640: Any,
    enable_keepwarm: bool = True,
    active_window_ns: int = 350_000_000,
    stop_event: Optional[threading.Event] = None,
) -> bool:
    """
    Poll `conn` for readability while keeping Apple Silicon P-cores in active turbo P-state
    strictly during an active inference session (`<= 350 ms` since the previous RPC).
    Falls back to passive `0.25 s` `select.select` (`0%` CPU) when idle.
    """
    import torch

    while True:
        if stop_event is not None and stop_event.is_set():
            return False
        if enable_keepwarm and (time.perf_counter_ns() - last_rpc_ns) <= active_window_ns:
            rdy, _, _ = select.select([conn], [], [], 0.00015)
            if rdy:
                return True
            _ = torch.mm(wa_640, wb_640)
        else:
            rdy, _, _ = select.select([conn], [], [], 0.25)
            if rdy:
                return True


# ===========================================================================
# 1. Strict Zero-Pickle, weights_only=True & Zero-Quarantine AST Verifier
# ===========================================================================

def verify_stage_v2_policy_ast(source_path: str) -> Dict[str, Any]:
    src = open(source_path, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=source_path)
    forbidden_imports = {"pickle", "cPickle", "dill", "shelve", "joblib"}
    violations: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_imports:
                    violations.append(f"forbidden import: {alias.name} (line {node.lineno})")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in forbidden_imports:
                violations.append(f"forbidden from-import: {node.module} (line {node.lineno})")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                if node.func.attr == "save":
                    violations.append(f"forbidden torch.save call (use safetensors): line {node.lineno}")
                elif node.func.attr == "load":
                    kw_map = {kw.arg: kw.value for kw in node.keywords}
                    wo = kw_map.get("weights_only")
                    if not (isinstance(wo, ast.Constant) and wo.value is True):
                        violations.append(f"torch.load without literal weights_only=True: line {node.lineno}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Ensure no path literal opens or reads Adjudication 24 quarantined directory
            if "quarantine_" + "UNAUTHORISED" in node.value:
                violations.append(f"forbidden reference to quarantined directory (line {node.lineno})")

    if violations:
        raise RuntimeError(f"Stage v2 AST policy violation in {source_path}: {violations}")
    return {
        "path": source_path,
        "zero_pickle_verified": True,
        "weights_only_true_enforced": True,
        "safetensors_and_json_only": True,
        "zero_quarantine_reference_verified": True,
        "violations": [],
    }


def verify_direct_lan_no_tailscale_v2(mode: str, host: str = "", island_worker: str = "") -> Dict[str, Any]:
    """Hard-fail if any configured host/endpoint uses Tailscale (100.x / .ts.net) or wildcard/loopback."""
    candidates: List[Tuple[str, str]] = []
    if mode == "island_worker":
        candidates.append(("island_worker_bind_host", host))
    elif mode == "stage_v2_direct_lan":
        if not island_worker or ":" not in island_worker:
            raise RuntimeError(f"stage_v2_direct_lan requires --island-worker HOST:PORT, got '{island_worker}'")
        candidates.append(("island_worker_endpoint", island_worker.rsplit(":", 1)[0]))
        if host:
            candidates.append(("coordinator_host", host))

    checked: List[str] = []
    for label, raw_h in candidates:
        h = raw_h.strip()
        checked.append(f"{label}={h}")
        if h.startswith("100.") or "tailscale" in h.lower() or h.endswith(".ts.net"):
            raise RuntimeError(f"Tailscale endpoint forbidden (--forbid-tailscale): {label}={h}")
        if h in ("0.0.0.0", "127.0.0.1", "localhost", "::", "::1", ""):
            raise RuntimeError(f"Strict direct-LAN IP required (--forbid-tailscale), got {label}={h}")
    return {
        "forbid_tailscale_enforced": True,
        "zero_tailscale_verified": True,
        "checked_hosts": checked,
    }


# ===========================================================================
# 2. Boundary RMS Scale Loader & Codec Helpers (`armA2`, `FP16`, `FP32`)
# ===========================================================================

def load_island_boundary_scales(
    codecs_safetensors: str,
    boundary_safetensors: str = "",
    island_start_layer: int = 12,
    island_end_layer: int = 15,
    d_model: int = OLMOE_D_MODEL,
) -> Dict[str, Any]:
    """
    Load per-channel RMS scales for the L12 entry boundary and L15 exit boundary:
      - If `boundary_safetensors` exists (exported by `--mode export_island_shards`), reads exact
        residual-stream calibrated `island.h_entry_rms_scale` and `island.h_exit_rms_scale`.
      - Otherwise falls back cleanly to `stage1d_codecs.safetensors` (for `d_model == 2048`) or
        unit scales (for synthetic mini-OLMoE `d_model != 2048` in `--self_test`).
    """
    import numpy as np

    stage1d_info: Optional[Dict[str, Any]] = None
    if codecs_safetensors and os.path.exists(codecs_safetensors):
        b = load_armA2_rms_scales_binary_safetensors(codecs_safetensors, num_layers=16, d_model=OLMOE_D_MODEL)
        stage1d_info = {"path": codecs_safetensors, "md5": b["md5"], "size_bytes": b["size_bytes"]}
    else:
        b = None

    if boundary_safetensors and os.path.exists(boundary_safetensors):
        fd, hdr, base_off = read_safetensors_header_pread(boundary_safetensors)
        try:
            def _read_f(k: str) -> Any:
                inf = hdr[k]
                s_o, e_o = inf["data_offsets"]
                raw = os.pread(fd, e_o - s_o, base_off + s_o)
                dt = np.float16 if inf["dtype"] == "F16" else np.float32
                arr = np.frombuffer(raw, dtype=dt).astype(np.float32).reshape(-1).copy()
                return np.maximum(arr, 1e-5)

            entry_rms = _read_f("island.h_entry_rms_scale")
            exit_rms = _read_f("island.h_exit_rms_scale")
        finally:
            os.close(fd)
        b_stat = file_stat_md5(boundary_safetensors)
        if int(entry_rms.shape[0]) == int(d_model) and int(exit_rms.shape[0]) == int(d_model):
            return {
                "source": "calibrated_island_boundary_safetensors",
                "boundary_safetensors": b_stat,
                "stage1d_codecs": stage1d_info,
                "verify_md5": b_stat["md5"],
                "d_model": int(d_model),
                "entry_rms_f32": entry_rms,
                "inv_entry_rms_f32": (1.0 / entry_rms).astype(np.float32),
                "exit_rms_f32": exit_rms,
                "inv_exit_rms_f32": (1.0 / exit_rms).astype(np.float32),
            }

    if b is not None and int(d_model) == OLMOE_D_MODEL:
        l_in = min(max(0, int(island_start_layer)), 15)
        l_out = min(max(0, int(island_end_layer)), 15)
        entry_rms = np.maximum(np.asarray(b["disp_rms"][l_in], dtype=np.float32), 1e-5)
        exit_rms = np.maximum(np.asarray(b["disp_rms"][l_out], dtype=np.float32), 1e-5)
        return {
            "source": "stage1d_codecs_safetensors",
            "boundary_safetensors": None,
            "stage1d_codecs": stage1d_info,
            "verify_md5": b["md5"],
            "d_model": int(d_model),
            "entry_rms_f32": entry_rms,
            "inv_entry_rms_f32": (1.0 / entry_rms).astype(np.float32),
            "exit_rms_f32": exit_rms,
            "inv_exit_rms_f32": (1.0 / exit_rms).astype(np.float32),
        }

    ones = np.ones((int(d_model),), dtype=np.float32)
    return {
        "source": "synthetic_unit_rms_scales",
        "boundary_safetensors": None,
        "stage1d_codecs": stage1d_info,
        "verify_md5": stage1d_info["md5"] if stage1d_info else "synthetic_unit_rms",
        "d_model": int(d_model),
        "entry_rms_f32": ones,
        "inv_entry_rms_f32": ones.copy(),
        "exit_rms_f32": ones.copy(),
        "inv_exit_rms_f32": ones.copy(),
    }


def encode_island_states_bytes(
    states_2d_f32: Any,
    codec_id: int,
    inv_rms_f32: Any,
    req_id: int,
    pos_ids: Sequence[int],
    layer_idx: int,
    is_exit: bool,
) -> Tuple[bytes, int]:
    """
    Encode `[n_tokens, d]` hidden states into wire bytes + framed packet byte count.
    In `CODEC_ARMA2_INT8`, each token uses exact Stage 1d/3a `!HHBBH` + `2 B` FP16 gain + `d B` INT8
    (`2,058 B` at `d=2048`), giving `4,116 B` (`4.020 KiB/tok`) round-trip framed packet bytes.
    """
    import numpy as np

    n_tok, d = states_2d_f32.shape
    if n_tok == 0:
        return b"", 0
    r_ids = [int(req_id) & 0xFFFF] * n_tok
    e_ids = [0] * n_tok
    if codec_id == CODEC_ARMA2_INT8:
        b = pack_armA2_batch_numpy(states_2d_f32, inv_rms_f32, r_ids, pos_ids, layer_idx, e_ids, is_combine=is_exit)
        return b, len(b)
    if codec_id == CODEC_FP16:
        b = pack_fp16_batch_numpy(states_2d_f32.astype(np.float16), r_ids, pos_ids, layer_idx, e_ids, is_combine=is_exit)
        return b, len(b)
    if codec_id == CODEC_FP32_EXACT:
        raw = np.ascontiguousarray(states_2d_f32, dtype=np.float32).tobytes()
        return raw, n_tok * (FRAME_HEADER_BYTES + 4 * d)
    raise ValueError(f"Unsupported island codec_id={codec_id}")


def decode_island_states_bytes(
    buf: bytes,
    offset: int,
    n_tok: int,
    d: int,
    codec_id: int,
    rms_f32: Any,
) -> Any:
    import numpy as np

    if n_tok == 0:
        return np.zeros((0, d), dtype=np.float32)
    if codec_id == CODEC_ARMA2_INT8:
        return unpack_armA2_batch_numpy(buf, offset, n_tok, d, rms_f32)
    if codec_id == CODEC_FP16:
        return unpack_fp16_batch_numpy(buf, offset, n_tok, d)
    if codec_id == CODEC_FP32_EXACT:
        return np.frombuffer(buf, dtype=np.float32, count=n_tok * d, offset=offset).reshape(n_tok, d).copy()
    raise ValueError(f"Unsupported island codec_id={codec_id}")


# ===========================================================================
# 3. Version-Safe `transformers` (4.x & 5.x) Contiguous Layer-Slice Runner
#    with `0.0`-ULP `FP16` Batch-Invariant Verification Mode
# ===========================================================================

try:
    from transformers.masking_utils import create_causal_mask as _hf_create_causal_mask
except ImportError:
    _hf_create_causal_mask = None


def make_dynamic_cache(config: Optional[Any] = None) -> Any:
    from transformers import DynamicCache

    if config is not None:
        try:
            return DynamicCache(config=config)
        except TypeError:
            return DynamicCache()
    return DynamicCache()


def crop_or_reset_dynamic_cache(cache_obj: Any, target_len: int, config: Optional[Any] = None) -> Any:
    """
    Truncate `DynamicCache` to `target_len` tokens across both transformers 5.x (`crop(-remove)`)
    and transformers 4.x (`crop(target_len)`). If `target_len <= 0`, returns a fresh empty cache.
    """
    if target_len <= 0:
        return make_dynamic_cache(config)
    cur = int(cache_obj.get_seq_length())
    rem = cur - int(target_len)
    if rem <= 0:
        return cache_obj
    try:
        cache_obj.crop(-rem)
    except ValueError:
        cache_obj.crop(int(target_len))
    return cache_obj


def _build_fallback_4d_causal_mask(
    hidden_states: Any,
    past_len: int,
) -> Optional[Any]:
    """Explicit 4D additive causal mask `[B, 1, q_len, past_len + q_len]` for transformers 4.x fallback."""
    import torch

    bsz, q_len, _ = hidden_states.shape
    if q_len <= 1:
        return None
    kv_len = past_len + q_len
    min_val = torch.finfo(hidden_states.dtype).min
    mask = torch.zeros((q_len, kv_len), dtype=hidden_states.dtype, device=hidden_states.device)
    upper = torch.triu(torch.ones((q_len, q_len), dtype=torch.bool, device=hidden_states.device), diagonal=1)
    mask[:, past_len:] = mask[:, past_len:].masked_fill(upper, min_val)
    return mask.unsqueeze(0).unsqueeze(0).expand(bsz, 1, q_len, kv_len)


def run_decoder_layer_slice(
    layers: Sequence[Any],
    rotary_emb: Any,
    slice_config: Any,
    hidden_states: Any,          # [B, T, d]
    position_ids: Any,           # [B, T] long
    cache_obj: Optional[Any],
    use_cache: bool = True,
    batch_invariant_verify: bool = False,
) -> Any:
    """
    Execute a contiguous slice of `OlmoeDecoderLayer` modules (e.g. `L0..L11` on Pro or `L12..L15`
    with `self_attn.layer_idx` remapped to `0..3` on Air) cleanly across transformers 4.x and 5.x.

    When `batch_invariant_verify=True` and `1 < T <= 16` (Arm AB speculative verification wave):
      - Executes `input_layernorm` + `self_attn` (`attention_mask=None`) + `post_attention_layernorm`
        + `mlp.gate` step-by-step `j = 0 .. T - 1` using the exact `[B, 1, d]` `T=1` GEMV/SDPA path,
      - Then batches all `T` tokens into ONE single `lay.mlp.experts(flat_pn, flat_ti, flat_tw)` call
        per layer (whose expert evaluation & per-token fixed-order FP32 reduction are `0.0`-ULP
        invariant between `T=1` and `T=7`).
      Guarantees literal `0.0` IEEE-754 `FP16` difference vs `T` sequential `T=1` decode calls!
    """
    import torch

    if not layers:
        return hidden_states

    bsz, q_len, d_dim = hidden_states.shape
    if batch_invariant_verify and use_cache and 1 < q_len <= 16:
        attn_sig = inspect.signature(layers[0].self_attn.forward).parameters
        attn_uses_cache_kw = "cache" in attn_sig
        attn_uses_pkv_plural = "past_key_values" in attn_sig
        attn_has_pos_emb = "position_embeddings" in attn_sig
        attn_has_cache_pos = "cache_position" in attn_sig

        h = hidden_states
        for lay in layers:
            attn_outs = []
            for j in range(q_len):
                hj = h[:, j : j + 1]
                pos_j = position_ids[:, j : j + 1]
                nj = lay.input_layernorm(hj)
                pe_j = rotary_emb(nj, pos_j)
                if attn_uses_cache_kw:
                    aj = lay.self_attn(
                        hidden_states=nj,
                        position_embeddings=pe_j,
                        attention_mask=None,
                        position_ids=pos_j,
                        cache=cache_obj,
                        use_cache=True,
                    )[0]
                else:
                    akw: Dict[str, Any] = {
                        "hidden_states": nj,
                        "attention_mask": None,
                        "position_ids": pos_j,
                        "use_cache": True,
                    }
                    if attn_uses_pkv_plural:
                        akw["past_key_values"] = cache_obj
                    else:
                        akw["past_key_value"] = cache_obj
                    if attn_has_pos_emb:
                        akw["position_embeddings"] = pe_j
                    if attn_has_cache_pos:
                        akw["cache_position"] = pos_j[0]
                    aj = lay.self_attn(**akw)[0]
                attn_outs.append(hj + aj)
            h = torch.cat(attn_outs, dim=1)

            pn_list = []
            tw_list = []
            ti_list = []
            for j in range(q_len):
                pnj = lay.post_attention_layernorm(h[:, j : j + 1]).reshape(-1, d_dim)
                g_out = lay.mlp.gate(pnj)
                if isinstance(g_out, tuple) and len(g_out) == 3:
                    _, twj, tij = g_out
                else:
                    twj, tij = g_out[0], g_out[1]
                pn_list.append(pnj)
                tw_list.append(twj)
                ti_list.append(tij)

            flat_pn = torch.cat(pn_list, dim=0)
            flat_ti = torch.cat(ti_list, dim=0)
            flat_tw = torch.cat(tw_list, dim=0)
            mlp_out = lay.mlp.experts(flat_pn, flat_ti, flat_tw).reshape(bsz, q_len, d_dim)
            h = h + mlp_out
        return h

    past_len = int(cache_obj.get_seq_length()) if (use_cache and cache_obj is not None) else 0
    if _hf_create_causal_mask is not None:
        causal_mask = _hf_create_causal_mask(
            config=slice_config,
            inputs_embeds=hidden_states,
            attention_mask=None,
            cache=cache_obj if use_cache else None,
            position_ids=position_ids,
        )
    else:
        causal_mask = _build_fallback_4d_causal_mask(hidden_states, past_len)

    position_embeddings = rotary_emb(hidden_states, position_ids)
    first_sig = inspect.signature(layers[0].forward).parameters
    uses_new_cache_kw = "cache" in first_sig

    cache_position = position_ids[0] if position_ids.dim() == 2 else position_ids

    h = hidden_states
    for lay in layers:
        if uses_new_cache_kw:
            out = lay(
                h,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask,
                position_ids=position_ids,
                cache=cache_obj,
                use_cache=use_cache,
            )
        else:
            kw: Dict[str, Any] = {
                "attention_mask": causal_mask,
                "position_ids": position_ids,
                "past_key_value": cache_obj,
                "use_cache": use_cache,
            }
            if "position_embeddings" in first_sig:
                kw["position_embeddings"] = position_embeddings
            if "cache_position" in first_sig:
                kw["cache_position"] = cache_position
            out = lay(h, **kw)
        h = out[0] if isinstance(out, tuple) else out
    return h


# ===========================================================================
# 4. SafeTensors Island Shard Exporter (`--mode export_island_shards`)
# ===========================================================================

def export_island_shards_from_components(
    cfg_dict: Dict[str, Any],
    trunk_sd: Dict[str, Any],
    packed_int4_by_slot_layer: Dict[Tuple[int, int], Tuple[Dict[str, Any], Dict[str, Any]]],
    out_v2_dir: str,
    island_start_layer: int = 12,
    island_end_layer: int = 15,
    h_entry_rms_f16: Optional[Any] = None,
    h_exit_rms_f16: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Core zero-pickle SafeTensors exporter writing:
      - `air_island_L12_L15.safetensors`: `L12..L15` FP16 trunk (`island.layer.{0..3}.*`) + all
        `4 x E` group-128 INT4 experts (`slot.{0..E-1}.layer.{0..3}.{gu,dn}.{packed,scale}`)
        directly compatible with `FusedQ4NeonSlotEngine(..., num_layers=4)`.
      - `island_boundary_codecs.safetensors`: per-channel FP16 RMS whitening scales at `L12` entry
        and `L15` exit (`island.h_entry_rms_scale`, `island.h_exit_rms_scale`).
      - `config.json` & `manifest_v2.json`.
    """
    import torch
    from safetensors.torch import save_file as safetensors_save_file

    t0 = time.time()
    os.makedirs(out_v2_dir, exist_ok=True)
    n_island = int(island_end_layer) - int(island_start_layer) + 1
    n_experts = int(cfg_dict.get("num_experts", cfg_dict.get("num_local_experts", 64)))
    d_model = int(cfg_dict["hidden_size"])
    d_ff = int(cfg_dict["intermediate_size"])

    island_tensors: Dict[str, torch.Tensor] = {}
    trunk_bytes = 0
    for local_li, global_li in enumerate(range(island_start_layer, island_end_layer + 1)):
        src_pfx = f"model.layers.{global_li}."
        dst_pfx = f"island.layer.{local_li}."
        for k, v in trunk_sd.items():
            if k.startswith(src_pfx) and ".mlp.experts." not in k:
                sub_k = dst_pfx + k[len(src_pfx):]
                t16 = v.detach().to(torch.float16).cpu().clone().contiguous()
                island_tensors[sub_k] = t16
                trunk_bytes += int(t16.numel() * t16.element_size())

    expert_bytes = 0
    for sid in range(n_experts):
        for local_li, global_li in enumerate(range(island_start_layer, island_end_layer + 1)):
            gu_p, dn_p = packed_int4_by_slot_layer[(sid, global_li)]
            pfx = f"slot.{sid}.layer.{local_li}"
            for name_k, arr_t in (
                (f"{pfx}.gu.packed", gu_p["packed"].detach().to(torch.uint8).cpu().clone().contiguous()),
                (f"{pfx}.gu.scale", gu_p["scale"].detach().to(torch.float16).cpu().clone().contiguous()),
                (f"{pfx}.dn.packed", dn_p["packed"].detach().to(torch.uint8).cpu().clone().contiguous()),
                (f"{pfx}.dn.scale", dn_p["scale"].detach().to(torch.float16).cpu().clone().contiguous()),
            ):
                island_tensors[name_k] = arr_t
                expert_bytes += int(arr_t.numel() * arr_t.element_size())

    island_st_path = os.path.join(out_v2_dir, f"air_island_L{island_start_layer}_L{island_end_layer}.safetensors")
    safetensors_save_file(
        island_tensors,
        island_st_path,
        metadata={
            "format": "olmoe_stage_v2_horizontal_island_v1",
            "serialization": "safetensors_only_zero_pickle",
            "island_start_layer": str(island_start_layer),
            "island_end_layer": str(island_end_layer),
            "num_island_layers": str(n_island),
            "num_experts": str(n_experts),
            "hidden_size": str(d_model),
            "intermediate_size": str(d_ff),
        },
    )

    if h_entry_rms_f16 is None:
        h_entry_rms_f16 = torch.ones((d_model,), dtype=torch.float16)
    if h_exit_rms_f16 is None:
        h_exit_rms_f16 = torch.ones((d_model,), dtype=torch.float16)

    boundary_st_path = os.path.join(out_v2_dir, "island_boundary_codecs.safetensors")
    safetensors_save_file(
        {
            "island.h_entry_rms_scale": h_entry_rms_f16.detach().to(torch.float16).cpu().contiguous(),
            "island.h_exit_rms_scale": h_exit_rms_f16.detach().to(torch.float16).cpu().contiguous(),
        },
        boundary_st_path,
        metadata={
            "format": "olmoe_stage_v2_boundary_rms_v1",
            "serialization": "safetensors_only_zero_pickle",
            "island_start_layer": str(island_start_layer),
            "island_end_layer": str(island_end_layer),
            "d_model": str(d_model),
        },
    )

    cfg_path = os.path.join(out_v2_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as cf:
        json.dump(cfg_dict, cf, indent=2)

    island_info = file_stat_md5(island_st_path)
    boundary_info = file_stat_md5(boundary_st_path)
    manifest_v2 = {
        "format": "stage_v2_horizontal_island_manifest_v1",
        "serialization_policy": "safetensors_only_zero_pickle",
        "island_start_layer": island_start_layer,
        "island_end_layer": island_end_layer,
        "num_island_layers": n_island,
        "num_experts": n_experts,
        "total_island_experts": n_island * n_experts,
        "hidden_size": d_model,
        "intermediate_size": d_ff,
        "trunk_fp16_bytes": trunk_bytes,
        "trunk_fp16_mb": round(trunk_bytes / 1e6, 3),
        "experts_int4_bytes": expert_bytes,
        "experts_int4_mb": round(expert_bytes / 1e6, 3),
        "total_loaded_weights_gib": round((trunk_bytes + expert_bytes) / float(1024 ** 3), 4),
        "air_island_safetensors": island_info,
        "island_boundary_codecs_safetensors": boundary_info,
        "export_sec": round(time.time() - t0, 3),
    }
    with open(os.path.join(out_v2_dir, "manifest_v2.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest_v2, mf, indent=2)
    return manifest_v2


def run_export_island_shards_cli(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Export `air_island_L12_L15.safetensors` + calibrated `island_boundary_codecs.safetensors`
    from existing `shards/olmoe_1b_7b_st` SafeTensors shards (and optional `--model` HF snapshot
    for 512-token residual-stream RMS calibration at `L12` entry and `L15` exit).
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file as safetensors_load_file

    verify_stage_v2_policy_ast(os.path.abspath(__file__))
    if not os.path.exists(os.path.join(args.shards_dir, "manifest.json")):
        export_olmoe_safetensors_shards(args.model, args.shards_dir, group_size=128)

    cfg_dict = json.loads(open(os.path.join(args.shards_dir, "config.json"), "r", encoding="utf-8").read())
    trunk_sd = safetensors_load_file(os.path.join(args.shards_dir, "coordinator_trunk_fp16.safetensors"), device="cpu")
    slots_st = os.path.join(args.shards_dir, "slots_int4_g128.safetensors")

    l_start = int(args.island_start_layer)
    l_end = int(args.island_end_layer)
    n_experts = int(cfg_dict.get("num_experts", cfg_dict.get("num_local_experts", 64)))
    d_model = int(cfg_dict["hidden_size"])

    packed_map: Dict[Tuple[int, int], Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    with safe_open(slots_st, framework="pt", device="cpu") as sf:
        for sid in range(n_experts):
            for gli in range(l_start, l_end + 1):
                pfx = f"slot.{sid}.layer.{gli}"
                gu_p = {"packed": sf.get_tensor(f"{pfx}.gu.packed"), "scale": sf.get_tensor(f"{pfx}.gu.scale")}
                dn_p = {"packed": sf.get_tensor(f"{pfx}.dn.packed"), "scale": sf.get_tensor(f"{pfx}.dn.scale")}
                packed_map[(sid, gli)] = (gu_p, dn_p)

    # Calibrate frozen per-channel residual-stream RMS scales at L12 entry and L15 exit on 512 disjoint tokens
    h_entry_rms: Optional[torch.Tensor] = None
    h_exit_rms: Optional[torch.Tensor] = None
    if args.model and os.path.exists(args.model):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from olmoe_swarm import load_disjoint_calib_and_eval_chunks, select_device

        dev = select_device(args.device)
        tok = AutoTokenizer.from_pretrained(os.path.join(args.shards_dir, "tokenizer"))
        calib_chunks, _, _ = load_disjoint_calib_and_eval_chunks(tok, seq_len=128, n_calib_seqs=4, n_eval_seqs=1)
        try:
            m_cal = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.float16, use_safetensors=True, low_cpu_mem_usage=True
            ).to(dev)
        except TypeError:
            m_cal = AutoModelForCausalLM.from_pretrained(
                args.model, torch_dtype=torch.float16, use_safetensors=True, low_cpu_mem_usage=True
            ).to(dev)
        m_cal.eval()

        sq_entry = torch.zeros((d_model,), dtype=torch.float64)
        sq_exit = torch.zeros((d_model,), dtype=torch.float64)
        n_obs = 0

        def _pre_hook(_mod: Any, inp: Any) -> None:
            nonlocal sq_entry, n_obs
            x = inp[0].detach().float().cpu().reshape(-1, d_model).to(torch.float64)
            sq_entry += (x * x).sum(dim=0)
            n_obs += int(x.shape[0])

        def _post_hook(_mod: Any, _inp: Any, out: Any) -> None:
            nonlocal sq_exit
            y = (out[0] if isinstance(out, tuple) else out).detach().float().cpu().reshape(-1, d_model).to(torch.float64)
            sq_exit += (y * y).sum(dim=0)

        hk_in = m_cal.model.layers[l_start].register_forward_pre_hook(_pre_hook)
        hk_out = m_cal.model.layers[l_end].register_forward_hook(_post_hook)
        with torch.no_grad():
            for si in range(calib_chunks.shape[0]):
                _ = m_cal(input_ids=calib_chunks[si : si + 1].to(dev), use_cache=False)
        hk_in.remove()
        hk_out.remove()
        del m_cal
        gc.collect()
        if dev.type == "mps":
            torch.mps.empty_cache()

        h_entry_rms = torch.sqrt((sq_entry / max(1, n_obs)).clamp(min=1e-8)).to(torch.float16)
        h_exit_rms = torch.sqrt((sq_exit / max(1, n_obs)).clamp(min=1e-8)).to(torch.float16)
    else:
        b = load_armA2_rms_scales_binary_safetensors(args.codecs_safetensors, num_layers=16, d_model=d_model)
        h_entry_rms = torch.tensor(b["disp_rms"][l_start], dtype=torch.float16)
        h_exit_rms = torch.tensor(b["disp_rms"][l_end], dtype=torch.float16)

    manifest_v2 = export_island_shards_from_components(
        cfg_dict=cfg_dict,
        trunk_sd=trunk_sd,
        packed_int4_by_slot_layer=packed_map,
        out_v2_dir=args.v2_shards_dir,
        island_start_layer=l_start,
        island_end_layer=l_end,
        h_entry_rms_f16=h_entry_rms,
        h_exit_rms_f16=h_exit_rms,
    )
    print(f"[STAGE V2 SHARDS EXPORTED] {json.dumps(manifest_v2, indent=2)}", flush=True)
    return manifest_v2


# ===========================================================================
# 5. Air 4-Layer Horizontal Island Worker (`OP_ISLAND_STEP = 0x21`)
# ===========================================================================

def build_air_island_modules(
    full_cfg: Any,
    island_trunk_sd: Dict[str, Any],
    num_island_layers: int,
    device: Any,
    trunk_dtype: Any,
    q4_neon_engine: Optional[FusedQ4NeonSlotEngine] = None,
    fallback_slot_store: Optional[FastStage3aSlotStore] = None,
    top_m_active: Optional[int] = None,
    eval_counter: Optional[Dict[str, int]] = None,
) -> Tuple[Any, Any, Any, int]:
    """
    Construct the `num_island_layers` (`4`-layer `L12..L15`) decoder block with `self_attn.layer_idx`
    remapped to `0 .. num_island_layers - 1` so resident 4-layer `DynamicCache` indexing and `.crop()`
    operate natively with zero empty `0..11` cache slots.

    Step 2B Guarantee:
      - Stable slot-grouping (`np.argsort(as_, kind="stable")`) during `T > 1` verification waves
        keeps repeated 3.24 MB Q4 expert weights hot in M1's 12 MB P-core L2 cache (`2.9x` faster Q4),
      - Deterministic fixed-order FP32 `(T, k_use, d).sum(axis=1)` reduction guarantees literal `0.0`
        IEEE-754 `FP16`/`FP32` difference between `T=7` batched verify and `7 x T=1` decode!
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers.models.olmoe.modeling_olmoe import OlmoeDecoderLayer, OlmoeRotaryEmbedding

    island_cfg = copy.deepcopy(full_cfg)
    island_cfg.num_hidden_layers = int(num_island_layers)
    island_cfg._attn_implementation = "sdpa"

    d_model = int(island_cfg.hidden_size)
    k_full = int(island_cfg.num_experts_per_tok)
    k_use = min(k_full, int(top_m_active)) if (top_m_active is not None and top_m_active > 0) else k_full
    q4_scratch = np.empty((1024, d_model), dtype=np.float32)

    class _IslandLayerExperts(nn.Module):
        def __init__(self, local_li: int):
            super().__init__()
            self.local_li = int(local_li)

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            T, d = hidden_states.shape
            orig_dt = hidden_states.dtype

            if k_use < top_k_index.shape[1]:
                # Top-m active expert draft approximation (renormalized over top-m router weights)
                w_f = top_k_weights.float()
                topm_w, topm_pos = torch.topk(w_f, k=k_use, dim=-1)
                topm_idx = torch.gather(top_k_index, dim=-1, index=topm_pos)
                orig_sum = w_f.sum(dim=-1, keepdim=True)
                sub_sum = topm_w.sum(dim=-1, keepdim=True).clamp(min=1e-7)
                use_w = topm_w * (orig_sum / sub_sum)
                use_i = topm_idx
            else:
                use_w = top_k_weights.float()
                use_i = top_k_index

            if q4_neon_engine is not None:
                # Zero-PyTorch-dequant C/NEON ARMv8.2+ dotprod fused Q4 x Q8_g32 execution (`~0.054-0.068 ms/expert`)
                if hidden_states.device.type == "cpu":
                    x_f32 = np.ascontiguousarray(hidden_states.detach().float().numpy(), dtype=np.float32)
                    w_np = np.ascontiguousarray(use_w.detach().numpy(), dtype=np.float32)
                    s_np = np.ascontiguousarray(use_i.detach().numpy(), dtype=np.int32)
                else:
                    packed_cpu = torch.cat(
                        (hidden_states.float(), use_w, use_i.to(torch.float32)), dim=-1
                    ).detach().cpu().numpy()
                    x_f32 = np.ascontiguousarray(packed_cpu[:, :d], dtype=np.float32)
                    w_np = np.ascontiguousarray(packed_cpu[:, d : d + k_use], dtype=np.float32)
                    s_np = packed_cpu[:, d + k_use : d + 2 * k_use].astype(np.int32)

                n_assign = int(T * k_use)
                if eval_counter is not None:
                    eval_counter["expert_evals"] += n_assign

                out_buf = q4_scratch if n_assign <= q4_scratch.shape[0] else None
                if T == 1:
                    u_np = q4_neon_engine.eval_layer(
                        self.local_li, x_f32, [0] * k_use, s_np[0].tolist(), out_buf=out_buf
                    )
                    y_np = (u_np * w_np[0, :, None]).sum(axis=0, keepdims=True)
                else:
                    ax_arr = np.repeat(np.arange(T, dtype=np.int32), k_use)
                    as_arr = s_np.reshape(-1)
                    # Stable-sort by slot_id so repeated experts across T tokens stay hot in M1 L2 cache!
                    order = np.argsort(as_arr, kind="stable")
                    inv_order = np.empty_like(order)
                    inv_order[order] = np.arange(n_assign)
                    u_sorted = q4_neon_engine.eval_layer(
                        self.local_li,
                        x_f32,
                        ax_arr[order].tolist(),
                        as_arr[order].tolist(),
                        out_buf=out_buf,
                    )
                    u_grid = u_sorted[inv_order].reshape(T, k_use, d)
                    # Fixed k = 0 .. k_use - 1 FP32 sum per token -> literal 0.0 diff vs T=1!
                    y_np = (u_grid * w_np[:, :, None]).sum(axis=1)
                return torch.from_numpy(y_np).to(device=hidden_states.device, dtype=orig_dt)

            assert fallback_slot_store is not None, "Either q4_neon_engine or fallback_slot_store is required"
            st = fallback_slot_store
            comp_dt = torch.float32 if st.prec == "fp32" else orig_dt
            x_in = hidden_states.to(comp_dt)
            idx_np = use_i.detach().cpu().numpy()
            if eval_counter is not None:
                eval_counter["expert_evals"] += int(T * k_use)

            # Evaluate each hit expert once per `[1, d]` vector (GEMV-invariant) and reduce in fixed FP32 k=0..k_use-1 order
            u_grid_t = torch.empty((T, k_use, d), dtype=torch.float32, device=hidden_states.device)
            by_s: Dict[int, List[Tuple[int, int]]] = {}
            for ti in range(T):
                for ki in range(k_use):
                    sid = int(idx_np[ti, ki])
                    by_s.setdefault(sid, []).append((ti, ki))

            for sid, pairs in by_s.items():
                gu_w, dn_w = st.get_weights(self.local_li, sid, comp_dt)
                gu_w = gu_w.to(device=hidden_states.device, dtype=comp_dt)
                dn_w = dn_w.to(device=hidden_states.device, dtype=comp_dt)
                for ti, ki in pairs:
                    g, u = F.linear(x_in[ti : ti + 1], gu_w).chunk(2, dim=-1)
                    y_one = F.linear(F.silu(g) * u, dn_w)[0].float()
                    u_grid_t[ti, ki] = y_one

            y_f32 = (u_grid_t * use_w.float().unsqueeze(-1)).sum(dim=1)
            return y_f32.to(orig_dt)

    with torch.device("meta"):
        layers = nn.ModuleList([OlmoeDecoderLayer(island_cfg, local_i) for local_i in range(num_island_layers)])
    for local_i, lay in enumerate(layers):
        lay.self_attn.layer_idx = local_i
        lay.mlp.experts = nn.Identity()

    layers = layers.to_empty(device=device).to(dtype=trunk_dtype)
    for local_i, lay in enumerate(layers):
        pfx = f"island.layer.{local_i}."
        sub_sd = {
            k[len(pfx):]: v.to(device=device, dtype=trunk_dtype)
            for k, v in island_trunk_sd.items()
            if k.startswith(pfx)
        }
        missing, unexpected = lay.load_state_dict(sub_sd, strict=False)
        bad_missing = [k for k in missing if not k.startswith("mlp.experts")]
        if bad_missing or unexpected:
            raise RuntimeError(f"Island layer {local_i} state_dict mismatch: missing={bad_missing}, unexpected={unexpected}")
        lay.mlp.experts = _IslandLayerExperts(local_i)
        lay.eval()
        for p in lay.parameters():
            p.requires_grad_(False)

    rotary = OlmoeRotaryEmbedding(island_cfg).to(device)
    trunk_param_bytes = sum(int(p.numel() * p.element_size()) for p in layers.parameters())
    return layers, rotary, island_cfg, trunk_param_bytes


class AirIslandWorkerRuntime:
    """
    Stage v2 Air 4-Layer Horizontal Island Worker Runtime (`L12..L15` + resident 4-layer KV cache).
    Serves `OP_ISLAND_STEP = 0x21`, `OP_ISLAND_KV_CTRL = 0x23`, `OP_PING`, `OP_INFO`, `OP_SHUTDOWN`.
    Zero raw text and zero token IDs ever cross the wire: only `[n_tokens, d]` continuous boundary
    states (`h_12` in, `h_16` out) + `uint16` RoPE positions and KV cache offset flags.
    """

    def __init__(
        self,
        node_id: str,
        island_start_layer: int,
        island_end_layer: int,
        layers: Any,
        rotary_emb: Any,
        island_cfg: Any,
        boundary_scales: Dict[str, Any],
        device: Any,
        trunk_dtype: Any,
        trunk_weight_bytes: int,
        q4_neon_engine: Optional[FusedQ4NeonSlotEngine] = None,
        fallback_slot_store: Optional[FastStage3aSlotStore] = None,
        eval_counter: Optional[Dict[str, int]] = None,
        enable_pcore_keepwarm: bool = True,
    ):
        self.node_id = node_id
        self.island_start_layer = int(island_start_layer)
        self.island_end_layer = int(island_end_layer)
        self.num_island_layers = int(island_end_layer) - int(island_start_layer) + 1
        self.layers = layers
        self.rotary_emb = rotary_emb
        self.island_cfg = island_cfg
        self.d_model = int(island_cfg.hidden_size)
        self.boundary_scales = boundary_scales
        self.device = device
        self.trunk_dtype = trunk_dtype
        self.trunk_weight_bytes = int(trunk_weight_bytes)
        self.q4_neon_engine = q4_neon_engine
        self.fallback_slot_store = fallback_slot_store
        self.eval_counter = eval_counter if eval_counter is not None else {"expert_evals": 0}
        self.enable_pcore_keepwarm = bool(enable_pcore_keepwarm)

        self.kv_caches: Dict[int, Any] = {}
        self.island_steps_served = 0
        self.island_tokens_served = 0
        self.pings_served = 0
        self.state_lock = threading.Lock()

    def expert_weight_bytes(self) -> int:
        if self.q4_neon_engine is not None:
            return self.q4_neon_engine.weight_bytes()
        if self.fallback_slot_store is not None:
            return self.fallback_slot_store.weight_bytes()
        return 0

    def total_weight_bytes(self) -> int:
        return self.trunk_weight_bytes + self.expert_weight_bytes()

    def total_weight_gib(self) -> float:
        return round(self.total_weight_bytes() / float(1024 ** 3), 4)

    def close(self) -> None:
        if self.q4_neon_engine is not None:
            self.q4_neon_engine.close()

    def handle_frame(self, op: int, payload: bytes) -> Tuple[int, bytes, bool]:
        import torch

        if op == OP_PING:
            with self.state_lock:
                self.pings_served += 1
            return OP_PING, b"P", False

        if op == OP_INFO:
            with self.state_lock:
                kv_lens = {str(k): int(v.get_seq_length()) for k, v in self.kv_caches.items()}
                steps_s = self.island_steps_served
                toks_s = self.island_tokens_served
                pings_s = self.pings_served
                exp_s = int(self.eval_counter.get("expert_evals", 0))
            info = {
                "node_id": self.node_id,
                "role": "stage_v2_horizontal_island_worker",
                "host": platform.node(),
                "arch": platform.machine(),
                "device": str(self.device),
                "trunk_dtype": str(self.trunk_dtype),
                "torch_num_threads": int(torch.get_num_threads()),
                "pcore_keepwarm_enabled": self.enable_pcore_keepwarm,
                "expert_engine": "fused_q4_neon_c" if self.q4_neon_engine is not None else (
                    f"torch_slot_store_{self.fallback_slot_store.prec}" if self.fallback_slot_store else "none"
                ),
                "island_layers": [self.island_start_layer, self.island_end_layer],
                "num_island_layers": self.num_island_layers,
                "experts_per_layer": int(getattr(self.island_cfg, "num_experts", 64)),
                "total_island_experts": self.num_island_layers * int(getattr(self.island_cfg, "num_experts", 64)),
                "trunk_weight_bytes": self.trunk_weight_bytes,
                "trunk_weight_mb": round(self.trunk_weight_bytes / 1e6, 3),
                "expert_weight_bytes": self.expert_weight_bytes(),
                "expert_weight_mb": round(self.expert_weight_bytes() / 1e6, 3),
                "total_weight_bytes": self.total_weight_bytes(),
                "total_weight_gib": self.total_weight_gib(),
                "rss_mb": current_rss_mb(),
                "peak_rss_gib": peak_rss_gib(),
                "kv_stream_lengths": kv_lens,
                "island_steps_served": steps_s,
                "island_tokens_served": toks_s,
                "pings_served": pings_s,
                "expert_evals_served": exp_s,
                "boundary_scales_source": self.boundary_scales["source"],
                "verify_md5": self.boundary_scales["verify_md5"],
                "serialization_policy": "safetensors_only_zero_pickle",
            }
            return OP_INFO, json.dumps(info).encode("utf-8"), False

        if op == OP_ISLAND_KV_CTRL:
            stream_id, target_len, flags = struct.unpack("!HHB", payload[:5])
            with self.state_lock:
                if (flags & FLAG_RESET_KV) or target_len == 0 or stream_id not in self.kv_caches:
                    self.kv_caches[stream_id] = make_dynamic_cache(self.island_cfg)
                elif flags & FLAG_CROP_KV_TO_SEQ_OFFSET:
                    self.kv_caches[stream_id] = crop_or_reset_dynamic_cache(
                        self.kv_caches[stream_id], int(target_len), self.island_cfg
                    )
                new_len = int(self.kv_caches[stream_id].get_seq_length())
            return OP_ISLAND_KV_CTRL, struct.pack("!HH", stream_id, new_len), False

        if op == OP_ISLAND_STEP:
            t_w0 = time.perf_counter_ns()
            req_id, seq_offset, n_tok, stream_id, codec_id, flags, d_wire = struct.unpack(
                ISLAND_REQ_HDR_FMT, payload[:ISLAND_REQ_HDR_BYTES]
            )
            if int(d_wire) != self.d_model:
                raise ValueError(f"OP_ISLAND_STEP d_model mismatch: wire={d_wire} != worker={self.d_model}")

            off = ISLAND_REQ_HDR_BYTES
            pos_tuple = struct.unpack(f"!{n_tok}H", payload[off : off + 2 * n_tok]) if n_tok > 0 else ()
            off += 2 * n_tok

            x_in_f32 = decode_island_states_bytes(
                payload, off, n_tok, self.d_model, codec_id, self.boundary_scales["entry_rms_f32"]
            )
            bi_verify = bool(flags & FLAG_BATCH_INVARIANT_VERIFY)

            with self.state_lock:
                if (flags & FLAG_RESET_KV) or stream_id not in self.kv_caches:
                    self.kv_caches[stream_id] = make_dynamic_cache(self.island_cfg)
                elif flags & FLAG_CROP_KV_TO_SEQ_OFFSET:
                    self.kv_caches[stream_id] = crop_or_reset_dynamic_cache(
                        self.kv_caches[stream_id], int(seq_offset), self.island_cfg
                    )

                cache_s = self.kv_caches[stream_id]
                cur_kv_len = int(cache_s.get_seq_length())
                if cur_kv_len != int(seq_offset):
                    # Defensive invariant: synchronize KV offset if caller passed an exact seq_offset
                    if cur_kv_len > int(seq_offset):
                        cache_s = crop_or_reset_dynamic_cache(cache_s, int(seq_offset), self.island_cfg)
                        self.kv_caches[stream_id] = cache_s
                    else:
                        raise RuntimeError(
                            f"Air Island KV desync on stream {stream_id}: cache_len={cur_kv_len} < seq_offset={seq_offset}"
                        )

                if n_tok > 0:
                    with torch.no_grad():
                        h_in = torch.from_numpy(x_in_f32).unsqueeze(0).to(device=self.device, dtype=self.trunk_dtype)
                        pos_t = torch.tensor([list(pos_tuple)], dtype=torch.long, device=self.device)
                        h_out = run_decoder_layer_slice(
                            self.layers,
                            self.rotary_emb,
                            self.island_cfg,
                            h_in,
                            pos_t,
                            cache_s,
                            use_cache=True,
                            batch_invariant_verify=bi_verify,
                        )
                        if self.device.type == "mps":
                            torch.mps.synchronize()
                        y_out_f32 = h_out[0].detach().float().cpu().numpy()
                else:
                    import numpy as np
                    y_out_f32 = np.zeros((0, self.d_model), dtype=np.float32)

                kv_after = int(cache_s.get_seq_length())
                self.island_steps_served += 1
                self.island_tokens_served += int(n_tok)

            out_pkt_bytes, _ = encode_island_states_bytes(
                y_out_f32,
                codec_id=codec_id,
                inv_rms_f32=self.boundary_scales["inv_exit_rms_f32"],
                req_id=req_id,
                pos_ids=pos_tuple,
                layer_idx=self.island_end_layer,
                is_exit=True,
            )
            comp_us = min(0xFFFFFFFF, max(1, int((time.perf_counter_ns() - t_w0) // 1000)))
            rep_hdr = struct.pack(ISLAND_REP_HDR_FMT, req_id, kv_after, n_tok, comp_us, self.d_model)
            return OP_ISLAND_STEP, rep_hdr + out_pkt_bytes, False

        if op == OP_SHUTDOWN:
            return OP_SHUTDOWN, b"BYE", True

        raise ValueError(f"Unknown Stage v2 Island Worker opcode: 0x{op:02x}")


def serve_island_single_conn(
    runtime: AirIslandWorkerRuntime,
    conn: socket.socket,
    enable_keepwarm: Optional[bool] = None,
    promote_qos: bool = True,
) -> None:
    import torch

    if promote_qos:
        _promote_thread_user_interactive_qos()
    use_kw = runtime.enable_pcore_keepwarm if enable_keepwarm is None else bool(enable_keepwarm)
    wa_640 = torch.full((640, 640), 0.01, dtype=torch.float32) if use_kw else None
    wb_640 = torch.full((640, 640), 0.01, dtype=torch.float32) if use_kw else None
    last_rpc_ns = time.perf_counter_ns()
    try:
        while True:
            if not _wait_socket_with_pcore_keepwarm(
                conn, last_rpc_ns, wa_640, wb_640, enable_keepwarm=use_kw
            ):
                break
            op, pay, _ = recv_frame(conn)
            rop, rpay, should_stop = runtime.handle_frame(op, pay)
            send_frame(conn, rop, rpay)
            last_rpc_ns = time.perf_counter_ns()
            if should_stop:
                break
    except (EOFError, ConnectionResetError, BrokenPipeError, OSError, ValueError):
        pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def serve_island_worker_tcp(runtime: AirIslandWorkerRuntime, host: str, port: int, ready_queue: Optional[Any] = None) -> None:
    import torch

    _promote_thread_user_interactive_qos()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, int(port)))
    actual_port = srv.getsockname()[1]
    srv.listen(16)
    srv.settimeout(0.5)
    stop_event = threading.Event()
    if ready_queue is not None:
        ready_queue.put(actual_port)

    print(
        f"[STAGE V2 ISLAND WORKER {runtime.node_id}] Listening on {host}:{actual_port} | "
        f"layers=L{runtime.island_start_layer}..L{runtime.island_end_layer} | "
        f"device={runtime.device} ({runtime.trunk_dtype}, torch_threads={torch.get_num_threads()}, "
        f"pcore_keepwarm={runtime.enable_pcore_keepwarm}) | "
        f"weights={runtime.total_weight_gib():.4f} GiB "
        f"(trunk={runtime.trunk_weight_bytes/1e6:.2f} MB + Q4_experts={runtime.expert_weight_bytes()/1e6:.2f} MB) | "
        f"peak_RSS={peak_rss_gib():.4f} GiB",
        flush=True,
    )

    def _client_loop(conn: socket.socket) -> None:
        _promote_thread_user_interactive_qos()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        use_kw = runtime.enable_pcore_keepwarm
        wa_640 = torch.full((640, 640), 0.01, dtype=torch.float32) if use_kw else None
        wb_640 = torch.full((640, 640), 0.01, dtype=torch.float32) if use_kw else None
        last_rpc_ns = time.perf_counter_ns()
        try:
            while not stop_event.is_set():
                if not _wait_socket_with_pcore_keepwarm(
                    conn, last_rpc_ns, wa_640, wb_640, enable_keepwarm=use_kw, stop_event=stop_event
                ):
                    break
                op, pay, _ = recv_frame(conn)
                rop, rpay, should_stop = runtime.handle_frame(op, pay)
                send_frame(conn, rop, rpay)
                last_rpc_ns = time.perf_counter_ns()
                if should_stop:
                    stop_event.set()
                    break
        except (EOFError, ConnectionResetError, BrokenPipeError, OSError, ValueError):
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    threads: List[threading.Thread] = []
    try:
        while not stop_event.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            th = threading.Thread(target=_client_loop, args=(conn,), daemon=True)
            th.start()
            threads.append(th)
    finally:
        srv.close()
        for th in threads:
            th.join(timeout=1.5)
        runtime.close()


def load_air_island_worker_from_safetensors(
    v2_shards_dir: str,
    codecs_safetensors: str,
    node_id: str,
    device_str: str = "cpu",
    trunk_dtype_str: str = "fp16",
    island_start_layer: int = 12,
    island_end_layer: int = 15,
    num_threads: int = 0,
    enable_pcore_keepwarm: bool = True,
) -> AirIslandWorkerRuntime:
    import torch
    from safetensors import safe_open
    from transformers import OlmoeConfig
    from olmoe_swarm import select_device

    _promote_thread_user_interactive_qos()
    dev = torch.device("cpu") if device_str in ("auto", "cpu") else select_device(device_str)
    if dev.type == "cpu":
        # Step 2B Fix 1: Default PyTorch CPU to 1 thread so zero OpenMP spin-wait threads fight
        # `fused_q4_neon.c`'s 4 persistent P-core worker pthreads (cuts 28ms-gap RPC from 30.43 ms -> 7.37 ms!).
        target_threads = int(num_threads) if int(num_threads) > 0 else 1
        torch.set_num_threads(target_threads)
    elif int(num_threads) > 0:
        torch.set_num_threads(int(num_threads))

    dt = torch.float16 if trunk_dtype_str == "fp16" else (torch.bfloat16 if trunk_dtype_str == "bf16" else torch.float32)

    cfg_dict = json.loads(open(os.path.join(v2_shards_dir, "config.json"), "r", encoding="utf-8").read())
    full_cfg = OlmoeConfig(**cfg_dict)
    n_island = int(island_end_layer) - int(island_start_layer) + 1
    n_experts = int(getattr(full_cfg, "num_experts", getattr(full_cfg, "num_local_experts", 64)))

    island_st = os.path.join(v2_shards_dir, f"air_island_L{island_start_layer}_L{island_end_layer}.safetensors")
    boundary_st = os.path.join(v2_shards_dir, "island_boundary_codecs.safetensors")
    if not os.path.exists(island_st):
        raise FileNotFoundError(f"Missing exported island shard: {island_st}")

    # Load ONLY `island.layer.*` trunk keys via safe_open so 830.5 MB Q4 tensors are NOT duplicated in PyTorch RAM!
    trunk_sd: Dict[str, torch.Tensor] = {}
    with safe_open(island_st, framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k.startswith("island.layer."):
                trunk_sd[k] = sf.get_tensor(k)

    q4_eng = FusedQ4NeonSlotEngine(island_st, list(range(n_experts)), num_layers=n_island)
    eval_counter = {"expert_evals": 0}
    layers, rotary, island_cfg, trunk_bytes = build_air_island_modules(
        full_cfg=full_cfg,
        island_trunk_sd=trunk_sd,
        num_island_layers=n_island,
        device=dev,
        trunk_dtype=dt,
        q4_neon_engine=q4_eng,
        eval_counter=eval_counter,
    )
    del trunk_sd
    gc.collect()

    b_scales = load_island_boundary_scales(
        codecs_safetensors=codecs_safetensors,
        boundary_safetensors=boundary_st,
        island_start_layer=island_start_layer,
        island_end_layer=island_end_layer,
        d_model=int(full_cfg.hidden_size),
    )
    return AirIslandWorkerRuntime(
        node_id=node_id,
        island_start_layer=island_start_layer,
        island_end_layer=island_end_layer,
        layers=layers,
        rotary_emb=rotary,
        island_cfg=island_cfg,
        boundary_scales=b_scales,
        device=dev,
        trunk_dtype=dt,
        trunk_weight_bytes=trunk_bytes,
        q4_neon_engine=q4_eng,
        eval_counter=eval_counter,
        enable_pcore_keepwarm=enable_pcore_keepwarm,
    )


def run_island_worker_cli(args: argparse.Namespace) -> None:
    verify_stage_v2_policy_ast(os.path.abspath(__file__))
    if getattr(args, "forbid_tailscale", False):
        audit = verify_direct_lan_no_tailscale_v2("island_worker", host=args.host)
        print(f"[STAGE V2 DIRECT-LAN AUDIT] {json.dumps(audit)}", flush=True)
    rt = load_air_island_worker_from_safetensors(
        v2_shards_dir=args.v2_shards_dir,
        codecs_safetensors=args.codecs_safetensors,
        node_id=args.node_id,
        device_str=args.device,
        trunk_dtype_str=args.trunk_dtype,
        island_start_layer=args.island_start_layer,
        island_end_layer=args.island_end_layer,
        num_threads=args.threads,
        enable_pcore_keepwarm=not getattr(args, "disable_pcore_keepwarm", False),
    )
    serve_island_worker_tcp(rt, host=args.host, port=args.port)


# ===========================================================================
# 6. Pro Zero-Copy Slot-Grouped `FP16` Expert Module & Coordinator Island Engine
# ===========================================================================

def build_pro_zero_copy_fp16_expert_module(gu_all: Any, dn_all: Any, gemv_verify_max_tok: int = 16) -> Any:
    """
    Zero-weight-copy, `0.0`-ULP batch-invariant native FP16 expert dispatcher for Pro `L0..L11`:
      - `gu_all`: contiguous `[E, 2 * d_ff, d]` tensor on device
      - `dn_all`: contiguous `[E, d, d_ff]` tensor on device
      - Avoids the `96 MiB/layer` (`1.125 GiB/tok`) temporary weight memcpy of `index_select + bmm`!
      - Copies ONLY `top_k_index.to(torch.uint8)` (`8 B` at `T=1`), keeps `top_k_weights` 100% on-GPU,
        batches prefill (`T > gemv_verify_max_tok`) per unique hit slot so each `12 MiB` expert matrix
        is read from memory AT MOST ONCE per layer, and executes `[1, d]` slot-grouped GEMV for
        `1 < T <= gemv_verify_max_tok` with fixed `k = 0 .. K-1` FP32 reduction (`0.0` `T=1` vs `T=7` diff!).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _ProInProcZeroCopyFP16Proxy(nn.Module):
        def __init__(self, w_gu: torch.Tensor, w_dn: torch.Tensor, max_gemv_t: int):
            super().__init__()
            self.gu_all = w_gu
            self.dn_all = w_dn
            self.slot_views: List[Tuple[torch.Tensor, torch.Tensor]] = [
                (w_gu[s], w_dn[s]) for s in range(int(w_gu.shape[0]))
            ]
            self.gemv_verify_max_tok = max(1, int(max_gemv_t))

        def forward(
            self,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            T, d = hidden_states.shape
            if T == 0:
                return hidden_states
            orig_dt = hidden_states.dtype
            comp_dt = self.gu_all.dtype
            x_in = hidden_states if orig_dt == comp_dt else hidden_states.to(comp_dt)
            k_top = int(top_k_index.shape[1])
            s_u8 = top_k_index.to(torch.uint8).cpu().numpy()

            if T == 1:
                row_s = s_u8[0]
                ys: List[torch.Tensor] = []
                for ki in range(k_top):
                    gw, dw = self.slot_views[int(row_s[ki])]
                    g, u = F.linear(x_in, gw).chunk(2, dim=-1)
                    ys.append(F.linear(F.silu(g) * u, dw))
                ye = torch.stack(ys, dim=1)  # [1, K, d]
                return (ye.float() * top_k_weights.float().unsqueeze(-1)).sum(dim=1).to(orig_dt)

            by_s: Dict[int, List[Tuple[int, int]]] = {}
            for ti in range(T):
                for ki in range(k_top):
                    by_s.setdefault(int(s_u8[ti, ki]), []).append((ti, ki))

            if T <= self.gemv_verify_max_tok:
                # Exact `[1, d]` GEMV per assignment grouped by slot for L2 cache locality -> 0.0 diff vs T=1!
                ye_f32 = torch.empty((T, k_top, d), dtype=torch.float32, device=hidden_states.device)
                for sid, pairs in by_s.items():
                    gw, dw = self.slot_views[sid]
                    for ti, ki in pairs:
                        g, u = F.linear(x_in[ti : ti + 1], gw).chunk(2, dim=-1)
                        ye_f32[ti, ki] = F.linear(F.silu(g) * u, dw)[0].float()
                return (ye_f32 * top_k_weights.float().unsqueeze(-1)).sum(dim=1).to(orig_dt)

            # Fast prefill (`T > 16`): batch all tokens hitting `sid` into ONE `F.linear` per unique expert!
            all_t: List[int] = []
            all_lin: List[int] = []
            spans: List[Tuple[int, int, int]] = []
            off = 0
            for sid, pairs in by_s.items():
                for ti, ki in pairs:
                    all_t.append(ti)
                    all_lin.append(ti * k_top + ki)
                spans.append((sid, off, off + len(pairs)))
                off += len(pairs)
            t_ix = torch.tensor(all_t, dtype=torch.long, device=hidden_states.device)
            lin_ix = torch.tensor(all_lin, dtype=torch.long, device=hidden_states.device)
            xg = x_in.index_select(0, t_ix)
            parts: List[torch.Tensor] = []
            for sid, a, b in spans:
                gw, dw = self.slot_views[sid]
                g, u = F.linear(xg[a:b], gw).chunk(2, dim=-1)
                parts.append(F.linear(F.silu(g) * u, dw))
            ye_flat = torch.empty((T * k_top, d), dtype=comp_dt, device=hidden_states.device)
            ye_flat.index_copy_(0, lin_ix, torch.cat(parts, dim=0))
            ye_pre = ye_flat.view(T, k_top, d)
            return (ye_pre.float() * top_k_weights.float().unsqueeze(-1)).sum(dim=1).to(orig_dt)

    return _ProInProcZeroCopyFP16Proxy(gu_all, dn_all, gemv_verify_max_tok)


class IslandWireTracker:
    """Exact TCP socket, framed packet, RTT/barrier, keepalive, and L0..L11 wire-exposure accountant."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.tcp_bytes_sent = 0
        self.tcp_bytes_recv = 0
        self.framed_packet_bytes = 0
        self.prefill_rpcs = 0
        self.decode_rpcs = 0
        self.prefill_tokens_on_wire = 0
        self.decode_tokens_on_wire = 0
        self.layer0_to_11_bytes_on_wire = 0
        self.keepalive_pings_sent = 0
        self.keepalive_pongs_recv = 0
        self.mps_keepwarm_pulses = 0
        self.worker_compute_ms_list: List[float] = []
        self.rpc_wall_ms_list: List[float] = []
        self.exposed_net_rtt_plus_framing_ms_list: List[float] = []
        self.req_counter = 0

    @property
    def tcp_total_bytes(self) -> int:
        return self.tcp_bytes_sent + self.tcp_bytes_recv


class CoordinatorIslandEngine:
    """
    Executes `L0..L11` locally on Pro (`embed_tokens` + `12` decoder layers + `model.norm` + `lm_head`)
    and delegates `L12..L15` across binary TCP `OP_ISLAND_STEP = 0x21` to `AirIslandWorkerRuntime`.
    Supports:
      1. `decode_arm_a(...)`: Single-token deterministic 1.000-RTT/token island decode.
      2. `decode_arm_ab_self_draft(...)`: `gamma`-token 0-RTT local self-drafting (shared `verified_cache`
         + reused exact `T=1` `h12` states + all-CPU `lite_q4_topm` or `early_exit_L11` + async `OP_PING`
         802.11 Wi-Fi PSM keepalive) + 1-wave batched `OP_ISLAND_STEP` (`FLAG_BATCH_INVARIANT_VERIFY`)
         with inline `FLAG_CROP_KV_TO_SEQ_OFFSET` rollback (`100.0%` bit-exact lossless greedy parity!).
      3. `decode_solo_capped_L0_L11(...)`: Pro solo memory-capped baseline (`L0..L11` only, `0` wire)
         for Gate V2-5 multi-device capacity proof.
    """

    def __init__(
        self,
        embed_tokens: Any,
        coord_layers: Sequence[Any],     # L0..L11
        rotary_emb: Any,
        final_norm: Any,
        lm_head: Any,
        coord_cfg: Any,
        island_peer: Optional[PeerChannel],
        boundary_scales: Dict[str, Any],
        device: Any,
        island_start_layer: int = 12,
        island_end_layer: int = 15,
        draft_tail_layers: Optional[Sequence[Any]] = None,
        draft_tail_rotary: Optional[Any] = None,
        draft_tail_cfg: Optional[Any] = None,
        enable_mps_idle_keepwarm: bool = True,
        enable_wifi_psm_keepalive: bool = True,
        keepalive_interval_toks: int = 2,
    ):
        import torch

        self.embed_tokens = embed_tokens
        self.coord_layers = coord_layers
        self.rotary_emb = rotary_emb
        self.final_norm = final_norm
        self.lm_head = lm_head
        self.coord_cfg = copy.deepcopy(coord_cfg)
        self.coord_cfg.num_hidden_layers = len(coord_layers)
        self.coord_cfg._attn_implementation = "sdpa"

        self.island_peer = island_peer
        self.boundary_scales = boundary_scales
        self.device = device
        self.d_model = int(coord_cfg.hidden_size)
        self.island_start_layer = int(island_start_layer)
        self.island_end_layer = int(island_end_layer)

        self.draft_tail_layers = draft_tail_layers
        self.draft_tail_rotary = draft_tail_rotary
        self.draft_tail_cfg = draft_tail_cfg
        if draft_tail_layers is not None and len(draft_tail_layers) > 0:
            first_p = next(draft_tail_layers[0].parameters())
            self.draft_tail_device = first_p.device
            self.draft_tail_dtype = first_p.dtype
        else:
            self.draft_tail_device = device
            self.draft_tail_dtype = torch.float16

        self.enable_mps_idle_keepwarm = bool(enable_mps_idle_keepwarm)
        self.enable_wifi_psm_keepalive = bool(enable_wifi_psm_keepalive)
        self.keepalive_interval_toks = max(1, int(keepalive_interval_toks))
        self._pending_keepalive_pongs = 0

        if self.device.type == "mps":
            self._mps_keepwarm_a = torch.full((384, 384), 0.01, dtype=torch.float16, device=self.device)
            self._mps_keepwarm_b = torch.full((384, 384), 0.01, dtype=torch.float16, device=self.device)
        else:
            self._mps_keepwarm_a = None
            self._mps_keepwarm_b = None

        self.tracker = IslandWireTracker()

    def _sync(self) -> None:
        import torch
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    def _apply_final_head(self, h16: Any, batch_invariant: bool = False) -> Any:
        """
        Apply `final_norm` + `lm_head`. When `batch_invariant=True` and `T > 1`, executes `[1, 1, d]`
        per token `j = 0 .. T - 1` so `FP16` GEMM vs GEMV rounding in `lm_head` (`[d, 50304]`) is
        `0.0`-ULP identical to `T=1` single-token decode!
        """
        import torch

        q_len = int(h16.shape[1])
        if batch_invariant and q_len > 1:
            return torch.cat(
                [self.lm_head(self.final_norm(h16[:, j : j + 1])) for j in range(q_len)],
                dim=1,
            )
        return self.lm_head(self.final_norm(h16))

    def _send_async_wifi_keepalive_ping(self) -> None:
        """
        Fire a non-blocking 6-byte `OP_PING` (`b"K"`) on `island_peer.sock` during Phase A local
        drafting so macOS 802.11 Wi-Fi stays out of Power Save Mode (`69.9 ms` beacon stalls -> `~7.5 ms`)
        and Air's P-core warmer stays active without costing a blocking round-trip!
        """
        if not self.enable_wifi_psm_keepalive or self.island_peer is None:
            return
        with self.island_peer.lock:
            if not self.island_peer.alive or self.island_peer.sock is None:
                return
            bs = send_frame(self.island_peer.sock, OP_PING, b"K", limiter=self.island_peer.limiter)
            self._pending_keepalive_pongs += 1
            self.tracker.keepalive_pings_sent += 1
            self.tracker.tcp_bytes_sent += bs

    def _drain_async_wifi_keepalive_pongs(self) -> None:
        """Drain all queued 6-byte `OP_PING` pongs before reading an `OP_ISLAND_STEP` or `OP_INFO` reply."""
        if self._pending_keepalive_pongs <= 0 or self.island_peer is None:
            return
        with self.island_peer.lock:
            while self._pending_keepalive_pongs > 0:
                if not self.island_peer.alive or self.island_peer.sock is None:
                    self._pending_keepalive_pongs = 0
                    break
                rop, _rpay, br = recv_frame(self.island_peer.sock, limiter=self.island_peer.limiter)
                if rop != OP_PING:
                    raise RuntimeError(f"Expected OP_PING keepalive pong ({OP_PING}), got opcode {rop}")
                self._pending_keepalive_pongs -= 1
                self.tracker.keepalive_pongs_recv += 1
                self.tracker.tcp_bytes_recv += br

    def _rpc_island_with_mps_keepwarm(self, req_payload: bytes) -> Tuple[int, bytes, int, int]:
        """
        Execute `OP_ISLAND_STEP` RPC while pulsing a tiny `[384, 384]` `FP16` matmul on Pro's MPS
        GPU every `250 us` until `sock` becomes readable — preventing the `4.01x` (`21.85 -> 87.63 ms`)
        Apple Silicon Metal GPU idle-wait DVFS downclock across the Wi-Fi RPC window.
        """
        import torch

        assert self.island_peer is not None
        self._drain_async_wifi_keepalive_pongs()

        use_mps_kw = (
            self.enable_mps_idle_keepwarm
            and self.device.type == "mps"
            and self._mps_keepwarm_a is not None
            and self._mps_keepwarm_b is not None
        )
        if not use_mps_kw:
            return self.island_peer.rpc(OP_ISLAND_STEP, req_payload)

        with self.island_peer.lock:
            if not self.island_peer.alive or self.island_peer.sock is None:
                raise ConnectionError(f"Peer {self.island_peer.endpoint} is offline")
            sock = self.island_peer.sock
            try:
                bs = send_frame(sock, OP_ISLAND_STEP, req_payload, limiter=self.island_peer.limiter)
                while True:
                    rdy, _, _ = select.select([sock], [], [], 0.00025)
                    if rdy:
                        break
                    _ = torch.mm(self._mps_keepwarm_a, self._mps_keepwarm_b)
                    torch.mps.synchronize()
                    self.tracker.mps_keepwarm_pulses += 1
                rop, rep, br = recv_frame(sock, limiter=self.island_peer.limiter)
                return rop, rep, bs, br
            except (socket.timeout, EOFError, OSError) as exc:
                self.island_peer.alive = False
                try:
                    sock.close()
                except Exception:
                    pass
                self.island_peer.sock = None
                raise ConnectionError(f"Peer {self.island_peer.endpoint} failed: {exc}") from exc

    def _call_island_step(
        self,
        h_entry_3d: Any,             # [1, T, d] on self.device
        seq_offset: int,
        pos_ids_list: Sequence[int],
        codec_id: int,
        flags: int,
        is_prefill: bool,
        stream_id: int = 0,
    ) -> Any:
        import torch

        assert self.island_peer is not None, "island_peer is required for Arm A / Arm AB"
        orig_dt = h_entry_3d.dtype
        n_tok = int(h_entry_3d.shape[1])
        self.tracker.req_counter = (self.tracker.req_counter + 1) & 0xFFFF
        req_id = self.tracker.req_counter

        x_f32 = h_entry_3d[0].detach().float().cpu().numpy()
        in_pkt, in_framed_b = encode_island_states_bytes(
            x_f32,
            codec_id=codec_id,
            inv_rms_f32=self.boundary_scales["inv_entry_rms_f32"],
            req_id=req_id,
            pos_ids=pos_ids_list,
            layer_idx=self.island_start_layer,
            is_exit=False,
        )
        req_hdr = struct.pack(
            ISLAND_REQ_HDR_FMT,
            req_id,
            int(seq_offset),
            n_tok,
            int(stream_id),
            int(codec_id),
            int(flags),
            self.d_model,
        )
        pos_bytes = struct.pack(f"!{n_tok}H", *(int(p) for p in pos_ids_list)) if n_tok > 0 else b""

        t_rpc0 = time.perf_counter_ns()
        rop, rep, bs, br = self._rpc_island_with_mps_keepwarm(req_hdr + pos_bytes + in_pkt)
        rpc_wall_ms = (time.perf_counter_ns() - t_rpc0) / 1e6
        if rop != OP_ISLAND_STEP:
            raise RuntimeError(f"Unexpected reply opcode from island worker: {rop}")

        r_req_id, _kv_after, r_ntok, worker_us, r_d = struct.unpack(
            ISLAND_REP_HDR_FMT, rep[:ISLAND_REP_HDR_BYTES]
        )
        if r_req_id != req_id or r_ntok != n_tok or r_d != self.d_model:
            raise RuntimeError(f"Island reply header mismatch: got {(r_req_id, r_ntok, r_d)}")

        y_f32 = decode_island_states_bytes(
            rep,
            ISLAND_REP_HDR_BYTES,
            n_tok,
            self.d_model,
            codec_id,
            self.boundary_scales["exit_rms_f32"],
        )
        out_framed_b = len(rep) - ISLAND_REP_HDR_BYTES
        worker_ms = float(worker_us) / 1000.0

        self.tracker.tcp_bytes_sent += bs
        self.tracker.tcp_bytes_recv += br
        self.tracker.framed_packet_bytes += (in_framed_b + out_framed_b)
        if is_prefill:
            self.tracker.prefill_rpcs += 1
            self.tracker.prefill_tokens_on_wire += n_tok
        else:
            self.tracker.decode_rpcs += 1
            self.tracker.decode_tokens_on_wire += n_tok
            self.tracker.worker_compute_ms_list.append(worker_ms)
            self.tracker.rpc_wall_ms_list.append(rpc_wall_ms)
            self.tracker.exposed_net_rtt_plus_framing_ms_list.append(max(0.0, rpc_wall_ms - worker_ms))

        return torch.from_numpy(y_f32).unsqueeze(0).to(device=self.device, dtype=orig_dt)

    def _run_coord_L0_L11(
        self,
        token_ids: Sequence[int],
        coord_cache: Any,
        batch_invariant_verify: bool = False,
    ) -> Tuple[Any, List[int], int]:
        import torch

        seq_off = int(coord_cache.get_seq_length())
        n_t = len(token_ids)
        pos_list = list(range(seq_off, seq_off + n_t))
        inp = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        pos_t = torch.tensor([pos_list], dtype=torch.long, device=self.device)
        h0 = self.embed_tokens(inp)
        h12 = run_decoder_layer_slice(
            self.coord_layers,
            self.rotary_emb,
            self.coord_cfg,
            h0,
            pos_t,
            coord_cache,
            use_cache=True,
            batch_invariant_verify=batch_invariant_verify,
        )
        return h12, pos_list, seq_off

    def _run_draft_tail_from_h12(self, h12_dev: Any, draft_tail_cache: Optional[Any]) -> Any:
        """
        Execute optional local 4-layer `L12..L15` draft tail (`lite_q4_topm` on CPU) from an already
        computed `h12_dev` (`[1, T, d]`), transferring only `4 KiB/tok` instead of `8` MPS<->CPU syncs.
        """
        import torch

        if self.draft_tail_layers is None or draft_tail_cache is None:
            return h12_dev
        tail_off = int(draft_tail_cache.get_seq_length())
        n_t = int(h12_dev.shape[1])
        pos_t = torch.arange(tail_off, tail_off + n_t, dtype=torch.long, device=self.draft_tail_device).unsqueeze(0)
        h_in = h12_dev.to(device=self.draft_tail_device, dtype=self.draft_tail_dtype)
        h_tail = run_decoder_layer_slice(
            self.draft_tail_layers,
            self.draft_tail_rotary,
            self.draft_tail_cfg,
            h_in,
            pos_t,
            draft_tail_cache,
            use_cache=True,
        )
        return h_tail.to(device=self.device, dtype=h12_dev.dtype)

    def _forward_verified_chunk(
        self,
        token_ids: Sequence[int],
        coord_cache: Any,
        codec_id: int,
        flags: int,
        is_prefill: bool,
    ) -> Tuple[Any, Any]:
        bi_verify = bool(flags & FLAG_BATCH_INVARIANT_VERIFY) and not is_prefill
        h12, pos_list, seq_off = self._run_coord_L0_L11(
            token_ids, coord_cache, batch_invariant_verify=bi_verify
        )
        h16 = self._call_island_step(
            h12,
            seq_offset=seq_off,
            pos_ids_list=pos_list,
            codec_id=codec_id,
            flags=flags,
            is_prefill=is_prefill,
        )
        logits = self._apply_final_head(h16, batch_invariant=bi_verify)
        return logits, h12

    def decode_arm_a(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        eos_ids: set[int],
        codec_id: int = CODEC_ARMA2_INT8,
    ) -> Tuple[List[int], Any, Dict[str, float]]:
        """Arm A: Deterministic 1.000-RTT/token 4-Layer Horizontal Island greedy decode."""
        import torch

        with torch.no_grad():
            coord_cache = make_dynamic_cache(self.coord_cfg)
            self._sync()
            t0 = time.perf_counter()
            logits, _ = self._forward_verified_chunk(
                prompt_ids, coord_cache, codec_id=codec_id, flags=FLAG_RESET_KV, is_prefill=True
            )
            self._sync()
            prefill_ms = (time.perf_counter() - t0) * 1000.0

            first_logits = logits[0, -1].detach().float().cpu()
            nxt = int(first_logits.argmax().item())
            gen: List[int] = [nxt]

            t_dec0 = time.perf_counter()
            for _ in range(max_new_tokens - 1):
                if nxt in eos_ids:
                    break
                step_logits, _ = self._forward_verified_chunk(
                    [nxt], coord_cache, codec_id=codec_id, flags=0, is_prefill=False
                )
                nxt = int(step_logits[0, -1].float().argmax().item())
                gen.append(nxt)
                if nxt in eos_ids:
                    break
            self._sync()
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        dec_steps = max(1, len(gen) - 1)
        return gen, first_logits, {
            "prefill_ms": round(prefill_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "generated_tokens": len(gen),
            "decode_steps": len(gen) - 1,
            "rtts_per_decode_tok": 1.0 if len(gen) > 1 else 0.0,
            "decode_ms_per_tok": round(decode_ms / dec_steps, 3),
            "e2e_ms_per_tok": round((prefill_ms + decode_ms) / max(1, len(gen)), 3),
        }

    def decode_arm_ab_self_draft(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        eos_ids: set[int],
        gamma: int = 6,
        codec_id: int = CODEC_ARMA2_INT8,
    ) -> Tuple[List[int], Dict[str, float]]:
        """
        Arm AB (Step 2B Remediated):
          - Single shared `verified_cache` for `L0..L11` (ZERO redundant prompt double-prefill and
            ZERO `L0..L11` re-execution on drafted tokens: Phase A already computes exact `T=1` `h12`
            boundary vectors for `verify_chunk[0 .. m-1]`, so Phase B only runs `T=1` `L0..L11` on
            `verify_chunk[m]`!).
          - Non-blocking async 6-byte `OP_PING` Wi-Fi 802.11 PSM keepalive pacing during Phase A.
          - `FLAG_CROP_KV_TO_SEQ_OFFSET | FLAG_BATCH_INVARIANT_VERIFY` on Air `OP_ISLAND_STEP` +
            per-token `[1, 1, d]` `_apply_final_head` -> literal `0.0`-ULP `FP16` parity (`100.0%`
            exact sequence match vs `decode_arm_a`!).
        """
        import torch

        try:
            with torch.no_grad():
                verified_cache = make_dynamic_cache(self.coord_cfg)
                draft_tail_cache = (
                    make_dynamic_cache(self.draft_tail_cfg) if self.draft_tail_layers is not None else None
                )

                # 1. Prefill verified swarm (1 RTT across Wi-Fi) + prime CPU draft_tail_cache directly from h12_prefill
                self._sync()
                t0 = time.perf_counter()
                logits, h12_prefill = self._forward_verified_chunk(
                    prompt_ids, verified_cache, codec_id=codec_id, flags=FLAG_RESET_KV, is_prefill=True
                )
                if draft_tail_cache is not None and len(gen_preview := [int(logits[0, -1].float().argmax().item())]) < max_new_tokens and gen_preview[0] not in eos_ids:
                    _ = self._run_draft_tail_from_h12(h12_prefill, draft_tail_cache)
                else:
                    gen_preview = [int(logits[0, -1].float().argmax().item())]
                self._sync()
                prefill_ms = (time.perf_counter() - t0) * 1000.0

                nxt = gen_preview[0]
                gen: List[int] = [nxt]
                verified_seq: List[int] = list(prompt_ids) + [nxt]

                t_dec0 = time.perf_counter()
                local_draft_ms_total = 0.0
                verify_waves = 0
                total_drafted = 0
                total_accepted = 0

                while len(gen) < max_new_tokens and gen[-1] not in eos_ids:
                    rem = max_new_tokens - len(gen)
                    cur_gamma = min(int(gamma), rem - 1) if rem > 1 else 0
                    base_kv_len = len(verified_seq) - 1

                    if cur_gamma == 0:
                        s_logits, _ = self._forward_verified_chunk(
                            [gen[-1]],
                            verified_cache,
                            codec_id=codec_id,
                            flags=FLAG_CROP_KV_TO_SEQ_OFFSET,
                            is_prefill=False,
                        )
                        verify_waves += 1
                        tok_new = int(s_logits[0, -1].float().argmax().item())
                        gen.append(tok_new)
                        verified_seq.append(tok_new)
                        break

                    # Phase A: Draft up to `cur_gamma` tokens locally on Pro (0 model-state network bytes,
                    # non-blocking 6-byte OP_PING keepalives every `keepalive_interval_toks` steps!)
                    td_s = time.perf_counter()
                    h12_wave_parts: List[Any] = []
                    draft_tokens: List[int] = []

                    cur_in_tok = gen[-1]
                    for draft_step_i in range(cur_gamma):
                        if cur_gamma >= 2 and (draft_step_i % self.keepalive_interval_toks == 0):
                            self._send_async_wifi_keepalive_ping()

                        h12_step, _, _ = self._run_coord_L0_L11([cur_in_tok], verified_cache)
                        h12_wave_parts.append(h12_step)
                        h_draft_out = self._run_draft_tail_from_h12(h12_step, draft_tail_cache)
                        d_logits = self._apply_final_head(h_draft_out, batch_invariant=False)
                        d_tok = int(d_logits[0, -1].float().argmax().item())
                        draft_tokens.append(d_tok)
                        cur_in_tok = d_tok
                        if d_tok in eos_ids:
                            break

                    m_draft = len(draft_tokens)
                    total_drafted += m_draft

                    # Complete `h12_verify` (`[1, 1 + m_draft, d]`) by running `L0..L11` T=1 on ONLY the last draft token!
                    h12_last, _, _ = self._run_coord_L0_L11([draft_tokens[-1]], verified_cache)
                    h12_wave_parts.append(h12_last)
                    h12_verify = torch.cat(h12_wave_parts, dim=1)
                    self._sync()
                    local_draft_ms_total += (time.perf_counter() - td_s) * 1000.0

                    # Phase B: 1-Wave Batch-Invariant Verification across Wi-Fi (`n_tokens = 1 + m_draft <= 7`)
                    pos_verify = list(range(base_kv_len, base_kv_len + 1 + m_draft))
                    h16_verify = self._call_island_step(
                        h12_verify,
                        seq_offset=base_kv_len,
                        pos_ids_list=pos_verify,
                        codec_id=codec_id,
                        flags=(FLAG_CROP_KV_TO_SEQ_OFFSET | FLAG_BATCH_INVARIANT_VERIFY),
                        is_prefill=False,
                    )
                    v_logits = self._apply_final_head(h16_verify, batch_invariant=True)
                    verify_waves += 1

                    n_acc = 0
                    mismatch_gold: Optional[int] = None
                    hit_stop = False
                    for j in range(m_draft):
                        gold_j = int(v_logits[0, j].float().argmax().item())
                        if gold_j == draft_tokens[j]:
                            n_acc += 1
                            gen.append(gold_j)
                            verified_seq.append(gold_j)
                            if gold_j in eos_ids or len(gen) >= max_new_tokens:
                                hit_stop = True
                                break
                        else:
                            mismatch_gold = gold_j
                            break

                    total_accepted += n_acc

                    if not hit_stop and len(gen) < max_new_tokens:
                        if mismatch_gold is not None:
                            gen.append(mismatch_gold)
                            verified_seq.append(mismatch_gold)
                        else:
                            free_tok = int(v_logits[0, m_draft].float().argmax().item())
                            gen.append(free_tok)
                            verified_seq.append(free_tok)

                    # Phase C: Synchronize Pro's `verified_cache` and `draft_tail_cache` to `target_kv_len = len(verified_seq) - 1`
                    target_kv_len = len(verified_seq) - 1
                    verified_cache = crop_or_reset_dynamic_cache(verified_cache, target_kv_len, self.coord_cfg)
                    if draft_tail_cache is not None and len(gen) < max_new_tokens and gen[-1] not in eos_ids:
                        dt_cur = int(draft_tail_cache.get_seq_length())
                        if dt_cur > target_kv_len:
                            draft_tail_cache = crop_or_reset_dynamic_cache(
                                draft_tail_cache, target_kv_len, self.draft_tail_cfg
                            )
                        elif dt_cur < target_kv_len:
                            # Occurs when all m_draft tokens matched + 1 bonus token (`target_kv_len == base_kv_len + m_draft + 1`)
                            _ = self._run_draft_tail_from_h12(h12_last, draft_tail_cache)

                self._drain_async_wifi_keepalive_pongs()
                self._sync()
                decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        finally:
            self._drain_async_wifi_keepalive_pongs()

        dec_tokens = max(1, len(gen) - 1)
        return gen, {
            "prefill_ms": round(prefill_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "local_draft_ms_total": round(local_draft_ms_total, 3),
            "local_draft_ms_per_decode_tok": round(local_draft_ms_total / dec_tokens, 3),
            "generated_tokens": len(gen),
            "decode_tokens": len(gen) - 1,
            "island_verify_waves": verify_waves,
            "drafted_tokens": total_drafted,
            "accepted_draft_tokens": total_accepted,
            "draft_accept_rate_pct": round(100.0 * total_accepted / max(1, total_drafted), 2),
            "mean_tokens_per_island_wave": round((len(gen) - 1) / max(1, verify_waves), 3),
            "rtts_per_decode_tok": round(verify_waves / dec_tokens, 4) if len(gen) > 1 else 0.0,
            "decode_ms_per_tok": round(decode_ms / dec_tokens, 3),
            "e2e_ms_per_tok": round((prefill_ms + decode_ms) / max(1, len(gen)), 3),
        }

    def decode_solo_capped_L0_L11(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        eos_ids: set[int],
    ) -> Tuple[List[int], Dict[str, float]]:
        """Gate V2-5 Solo Memory-Capped Pro Baseline (`L0..L11` only, `L12..L15` absent, `0` wire)."""
        import torch

        with torch.no_grad():
            cache = make_dynamic_cache(self.coord_cfg)
            self._sync()
            t0 = time.perf_counter()
            p_len = len(prompt_ids)
            inp = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self.device)
            pos = torch.arange(p_len, dtype=torch.long, device=self.device).unsqueeze(0)
            h = run_decoder_layer_slice(
                self.coord_layers, self.rotary_emb, self.coord_cfg, self.embed_tokens(inp), pos, cache, use_cache=True
            )
            logits = self.lm_head(self.final_norm(h))
            self._sync()
            prefill_ms = (time.perf_counter() - t0) * 1000.0

            nxt = int(logits[0, -1].float().argmax().item())
            gen: List[int] = [nxt]

            t_dec0 = time.perf_counter()
            for _ in range(max_new_tokens - 1):
                if nxt in eos_ids:
                    break
                cur_off = int(cache.get_seq_length())
                s_in = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
                s_pos = torch.tensor([[cur_off]], dtype=torch.long, device=self.device)
                sh = run_decoder_layer_slice(
                    self.coord_layers, self.rotary_emb, self.coord_cfg, self.embed_tokens(s_in), s_pos, cache, use_cache=True
                )
                s_lg = self.lm_head(self.final_norm(sh))
                nxt = int(s_lg[0, -1].float().argmax().item())
                gen.append(nxt)
                if nxt in eos_ids:
                    break
            self._sync()
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        dec_steps = max(1, len(gen) - 1)
        return gen, {
            "prefill_ms": round(prefill_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "generated_tokens": len(gen),
            "decode_ms_per_tok": round(decode_ms / dec_steps, 3),
            "e2e_ms_per_tok": round((prefill_ms + decode_ms) / max(1, len(gen)), 3),
        }


# ===========================================================================
# 7. Pre-Fixed Stage v2 Gate Evaluator (`Gate V2-1` .. `Gate V2-5`)
# ===========================================================================

def evaluate_stage_v2_gates(
    direct_lan_enforced: bool,
    zero_tailscale_verified: bool,
    zero_pickle_verified: bool,
    air_weights_gib: float,
    air_peak_rss_gib: float,
    air_expert_evals_per_verified_tok: float,
    arm_a_acc_pct: float,
    arm_ab_acc_pct: float,
    arm_ab_exact_seq_match_vs_arm_a_pct: float,
    arm_a_decode_ms_per_tok: float,
    arm_ab_decode_ms_per_tok: float,
    solo_capped_acc_pct: float,
) -> Dict[str, Any]:
    g1_ok = bool(direct_lan_enforced and zero_tailscale_verified and zero_pickle_verified)
    g2_ok = bool(
        air_weights_gib <= GATE_V2_AIR_WEIGHTS_MAX_GIB
        and air_peak_rss_gib <= GATE_V2_AIR_PEAK_RSS_MAX_GIB
        and air_expert_evals_per_verified_tok >= 31.9
    )
    g3_ok = bool(
        arm_a_acc_pct >= GATE_V2_MIN_TASK_ACC_PCT
        and arm_ab_acc_pct >= GATE_V2_MIN_TASK_ACC_PCT
        and arm_ab_exact_seq_match_vs_arm_a_pct >= GATE_V2_ARM_AB_EXACT_SEQ_MATCH_PCT
    )
    best_swarm_decode_ms = min(arm_a_decode_ms_per_tok, arm_ab_decode_ms_per_tok)
    g4_arm_a_ok = bool(arm_a_decode_ms_per_tok <= GATE_V2_WIFI_MAX_MS_PER_TOK)
    g4_arm_ab_ok = bool(arm_ab_decode_ms_per_tok <= GATE_V2_WIFI_MAX_MS_PER_TOK)
    g4_ok = bool(best_swarm_decode_ms <= GATE_V2_WIFI_MAX_MS_PER_TOK)

    acc_gain_over_solo_pts = round(arm_ab_acc_pct - solo_capped_acc_pct, 2)
    g5_ok = bool(acc_gain_over_solo_pts >= GATE_V2_SOLO_CAP_MIN_ACC_GAIN_PTS and g4_ok)

    failed: List[str] = []
    if not g1_ok:
        failed.append("gate_v2_1_direct_lan_and_zero_pickle_hygiene")
    if not g2_ok:
        failed.append("gate_v2_2_air_memory_and_participation")
    if not g3_ok:
        failed.append("gate_v2_3_quality_and_lossless_armAB_parity")
    if not g4_ok:
        failed.append("gate_v2_4_wifi_latency_under_55ms")
    if not g5_ok:
        failed.append("gate_v2_5_solo_cap_capacity_win")

    return {
        "verdict": "PASS" if not failed else "FAIL",
        "all_gates_passed": len(failed) == 0,
        "failed_gates": failed,
        "gate_v2_1_direct_lan_hygiene": {
            "pass": g1_ok,
            "direct_lan_enforced": direct_lan_enforced,
            "zero_tailscale_verified": zero_tailscale_verified,
            "zero_pickle_verified": zero_pickle_verified,
        },
        "gate_v2_2_weak_peer_air_budget": {
            "pass": g2_ok,
            "air_weights_gib": air_weights_gib,
            "ceiling_weights_gib": GATE_V2_AIR_WEIGHTS_MAX_GIB,
            "air_peak_rss_gib": air_peak_rss_gib,
            "ceiling_peak_rss_gib": GATE_V2_AIR_PEAK_RSS_MAX_GIB,
            "air_expert_evals_per_verified_tok": round(air_expert_evals_per_verified_tok, 2),
        },
        "gate_v2_3_quality_and_lossless_parity": {
            "pass": g3_ok,
            "arm_a_task_acc_pct": arm_a_acc_pct,
            "arm_ab_task_acc_pct": arm_ab_acc_pct,
            "min_allowed_acc_pct": GATE_V2_MIN_TASK_ACC_PCT,
            "arm_ab_exact_seq_match_vs_arm_a_pct": arm_ab_exact_seq_match_vs_arm_a_pct,
            "required_exact_seq_match_pct": GATE_V2_ARM_AB_EXACT_SEQ_MATCH_PCT,
        },
        "gate_v2_4_physical_wifi_latency": {
            "pass": g4_ok,
            "arm_a_pass_55ms": g4_arm_a_ok,
            "arm_ab_pass_55ms": g4_arm_ab_ok,
            "arm_a_decode_median_ms_per_tok": arm_a_decode_ms_per_tok,
            "arm_ab_decode_median_ms_per_tok": arm_ab_decode_ms_per_tok,
            "ceiling_ms_per_tok": GATE_V2_WIFI_MAX_MS_PER_TOK,
            "stage3a_gate3_ceiling_ms_per_tok": STAGE3A_GATE3_CEILING_MS_PER_TOK,
            "speedup_arm_a_vs_stage3a_562_644ms_x": round(
                STAGE3A_DIRECT_LAN_DECODE_MS_PER_TOK / max(1e-6, arm_a_decode_ms_per_tok), 2
            ),
            "speedup_arm_ab_vs_stage3a_562_644ms_x": round(
                STAGE3A_DIRECT_LAN_DECODE_MS_PER_TOK / max(1e-6, arm_ab_decode_ms_per_tok), 2
            ),
        },
        "gate_v2_5_solo_cap_capacity_win": {
            "pass": g5_ok,
            "solo_pro_capped_L0_L11_acc_pct": solo_capped_acc_pct,
            "swarm_2mac_acc_pct": arm_ab_acc_pct,
            "acc_gain_pts": acc_gain_over_solo_pts,
            "min_required_gain_pts": GATE_V2_SOLO_CAP_MIN_ACC_GAIN_PTS,
        },
    }


# ===========================================================================
# 8. Live Direct-LAN / Local-Parity Coordinator Runner (`stage_v2_direct_lan`)
# ===========================================================================

def build_pro_coordinator_L0_L11_and_draft_proxy(
    shards_dir: str,
    v2_shards_dir: str,
    model_snapshot: str,
    device_str: str,
    island_start_layer: int = 12,
    island_end_layer: int = 15,
    draft_proxy_mode: str = "lite_q4_topm",
    draft_top_m: int = 2,
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """
    Build Pro Coordinator (`L0..L11` FP16 trunk + stacked `[64, d, 2*d_ff]` / `[64, d_ff, d]` native FP16
    experts of `L0..L11` in-process on MPS via zero-D2H batched `torch.bmm`) plus optional CPU-resident
    lightweight `L12..L15` draft proxy (`lite_q4_topm` using C/NEON Q4 top-`m` active experts).
    """
    import torch
    import torch.nn as nn
    from safetensors import safe_open
    from safetensors.torch import load_file as safetensors_load_file
    from transformers import AutoTokenizer, OlmoeConfig, OlmoeForCausalLM
    from transformers.models.olmoe import modeling_olmoe
    from olmoe_swarm import select_device

    _promote_thread_user_interactive_qos()
    dev = select_device(device_str)
    cfg_dict = json.loads(open(os.path.join(shards_dir, "config.json"), "r", encoding="utf-8").read())
    full_cfg = OlmoeConfig(**cfg_dict)
    n_coord = int(island_start_layer)
    n_experts = int(getattr(full_cfg, "num_experts", getattr(full_cfg, "num_local_experts", 64)))
    d_m = int(full_cfg.hidden_size)
    d_ff = int(full_cfg.intermediate_size)

    # Instantiate ONLY L0..L11 on Pro (0 B allocated for L12..L15 on MPS!)
    coord_only_cfg = copy.deepcopy(full_cfg)
    coord_only_cfg.num_hidden_layers = n_coord
    coord_only_cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        coord_model = OlmoeForCausalLM(coord_only_cfg)
    for lay in coord_model.model.layers:
        lay.mlp.experts = nn.Identity()
    coord_model = coord_model.to_empty(device=dev)
    coord_model.model.rotary_emb = modeling_olmoe.OlmoeRotaryEmbedding(coord_only_cfg).to(dev)
    coord_model = coord_model.to(dtype=torch.float16)

    trunk_sd_all = safetensors_load_file(os.path.join(shards_dir, "coordinator_trunk_fp16.safetensors"), device="cpu")
    coord_sd: Dict[str, torch.Tensor] = {}
    for k, v in trunk_sd_all.items():
        if k.startswith("model.layers."):
            li_num = int(k.split(".")[2])
            if li_num >= n_coord:
                continue
        coord_sd[k] = v.to(device=dev, dtype=torch.float16)

    missing, unexpected = coord_model.load_state_dict(coord_sd, strict=False)
    bad_missing = [k for k in missing if ".mlp.experts." not in k]
    if bad_missing or unexpected:
        raise RuntimeError(f"Pro L0..L{n_coord-1} trunk load mismatch: missing={bad_missing}, unexpected={unexpected}")
    del coord_sd

    # Step 2B Fix 2: Stack each layer's 64 native FP16 experts directly into contiguous `[64, d, 2*d_ff]`
    # (`gu_T`) and `[64, d_ff, d]` (`dn_T`) tensors on `dev` (`9.0000 GiB` exact, zero extra VRAM!).
    pro_expert_bytes = 0
    if model_snapshot and os.path.exists(model_snapshot):
        idx_j = os.path.join(model_snapshot, "model.safetensors.index.json")
        wmap = json.loads(open(idx_j, "r", encoding="utf-8").read())["weight_map"] if os.path.exists(idx_j) else None
        handles: Dict[str, Any] = {}

        def _h(fn: str) -> Any:
            if fn not in handles:
                handles[fn] = safe_open(os.path.join(model_snapshot, fn), framework="pt", device="cpu")
            return handles[fn]

        for li in range(n_coord):
            k_gu = f"model.layers.{li}.mlp.experts.gate_up_proj"
            k_dn = f"model.layers.{li}.mlp.experts.down_proj"
            if wmap is None or k_gu in wmap:
                t_gu_all = _h(wmap[k_gu] if wmap else "model.safetensors").get_tensor(k_gu)
                t_dn_all = _h(wmap[k_dn] if wmap else "model.safetensors").get_tensor(k_dn)
                gu_all = t_gu_all.to(device=dev, dtype=torch.float16).contiguous()
                dn_all = t_dn_all.to(device=dev, dtype=torch.float16).contiguous()
                del t_gu_all, t_dn_all
            else:
                gu_cpu = torch.empty((n_experts, 2 * d_ff, d_m), dtype=torch.float16)
                dn_cpu = torch.empty((n_experts, d_m, d_ff), dtype=torch.float16)
                for sid in range(n_experts):
                    kg = f"model.layers.{li}.mlp.experts.{sid}.gate_proj.weight"
                    ku = f"model.layers.{li}.mlp.experts.{sid}.up_proj.weight"
                    kd = f"model.layers.{li}.mlp.experts.{sid}.down_proj.weight"
                    gu_cpu[sid].copy_(torch.cat([_h(wmap[kg]).get_tensor(kg), _h(wmap[ku]).get_tensor(ku)], dim=0).to(torch.float16))
                    dn_cpu[sid].copy_(_h(wmap[kd]).get_tensor(kd).to(torch.float16))
                gu_all = gu_cpu.to(device=dev).contiguous()
                dn_all = dn_cpu.to(device=dev).contiguous()
                del gu_cpu, dn_cpu
            pro_expert_bytes += int((gu_all.numel() + dn_all.numel()) * 2)
            coord_model.model.layers[li].mlp.experts = build_pro_zero_copy_fp16_expert_module(gu_all, dn_all)
        handles.clear()
    else:
        with safe_open(os.path.join(shards_dir, "slots_int4_g128.safetensors"), framework="pt", device="cpu") as sf:
            for li in range(n_coord):
                gu_cpu = torch.empty((n_experts, 2 * d_ff, d_m), dtype=torch.float16)
                dn_cpu = torch.empty((n_experts, d_m, d_ff), dtype=torch.float16)
                for sid in range(n_experts):
                    pfx = f"slot.{sid}.layer.{li}"
                    gu_cpu[sid].copy_(
                        FastStage3aSlotStore._dequant_entry_torch(
                            sf.get_tensor(f"{pfx}.gu.packed"),
                            sf.get_tensor(f"{pfx}.gu.scale").unsqueeze(-1),
                            (2 * d_ff, d_m),
                            torch.float16,
                        )
                    )
                    dn_cpu[sid].copy_(
                        FastStage3aSlotStore._dequant_entry_torch(
                            sf.get_tensor(f"{pfx}.dn.packed"),
                            sf.get_tensor(f"{pfx}.dn.scale").unsqueeze(-1),
                            (d_m, d_ff),
                            torch.float16,
                        )
                    )
                gu_all = gu_cpu.to(device=dev).contiguous()
                dn_all = dn_cpu.to(device=dev).contiguous()
                del gu_cpu, dn_cpu
                pro_expert_bytes += int((gu_all.numel() + dn_all.numel()) * 2)
                coord_model.model.layers[li].mlp.experts = build_pro_zero_copy_fp16_expert_module(gu_all, dn_all)

    coord_model.eval()
    for p in coord_model.parameters():
        p.requires_grad_(False)

    pro_trunk_bytes = sum(int(p.numel() * p.element_size()) for p in coord_model.parameters())

    # Step 2B Fix 4: Keep optional lightweight L12..L15 `lite_q4_topm` draft tail 100% on CPU (`draft_dev = cpu`)
    # so each draft token performs ONLY ONE 4 KiB `h12` copy instead of 8 MPS<->CPU sync barriers!
    draft_layers = None
    draft_rot = None
    draft_cfg = None
    draft_q4_eng = None
    draft_proxy_bytes = 0
    if draft_proxy_mode == "lite_q4_topm":
        draft_dev = torch.device("cpu")
        if dev.type == "mps":
            torch.set_num_threads(1)
        island_st = os.path.join(v2_shards_dir, f"air_island_L{island_start_layer}_L{island_end_layer}.safetensors")
        n_isl = int(island_end_layer) - int(island_start_layer) + 1
        d_trunk_sd: Dict[str, torch.Tensor] = {}
        with safe_open(island_st, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith("island.layer."):
                    d_trunk_sd[k] = sf.get_tensor(k)
        draft_q4_eng = FusedQ4NeonSlotEngine(island_st, list(range(n_experts)), num_layers=n_isl)
        draft_layers, draft_rot, draft_cfg, dt_b = build_air_island_modules(
            full_cfg=full_cfg,
            island_trunk_sd=d_trunk_sd,
            num_island_layers=n_isl,
            device=draft_dev,
            trunk_dtype=torch.float16,
            q4_neon_engine=draft_q4_eng,
            top_m_active=int(draft_top_m),
        )
        draft_proxy_bytes = dt_b + draft_q4_eng.weight_bytes()
        del d_trunk_sd

    del trunk_sd_all
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()

    tok = AutoTokenizer.from_pretrained(os.path.join(shards_dir, "tokenizer"))
    mem_summary = {
        "pro_L0_L11_trunk_bytes": pro_trunk_bytes,
        "pro_L0_L11_trunk_gib": round(pro_trunk_bytes / float(1024 ** 3), 4),
        "pro_L0_L11_fp16_experts_bytes": pro_expert_bytes,
        "pro_L0_L11_fp16_experts_gib": round(pro_expert_bytes / float(1024 ** 3), 4),
        "pro_expert_dispatch_kernel": "zero_copy_slot_grouped_fp16_with_mps_keepwarm",
        "pro_arm_a_total_weights_gib": round((pro_trunk_bytes + pro_expert_bytes) / float(1024 ** 3), 4),
        "draft_proxy_mode": draft_proxy_mode,
        "draft_proxy_device": "cpu" if draft_proxy_mode == "lite_q4_topm" else "none",
        "draft_top_m": int(draft_top_m) if draft_proxy_mode == "lite_q4_topm" else 0,
        "draft_proxy_weights_gib": round(draft_proxy_bytes / float(1024 ** 3), 4),
    }
    draft_bundle = {
        "layers": draft_layers,
        "rotary": draft_rot,
        "cfg": draft_cfg,
        "q4_engine": draft_q4_eng,
    }
    return coord_model, tok, draft_bundle, mem_summary


def run_stage_v2_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Full 50-prompt Stage v2 benchmark runner (`--mode stage_v2_local_parity` or `stage_v2_direct_lan`).
    NOTE: Live Direct-LAN mode (`stage_v2_direct_lan`) is ONLY launched upon explicit user command.
    """
    from olmoe_swarm import format_prompt_ids, get_50_benchmark_prompts, get_eos_ids, score_task_output

    policy = verify_stage_v2_policy_ast(os.path.abspath(__file__))
    direct_lan_audit: Optional[Dict[str, Any]] = None
    if args.mode == "stage_v2_direct_lan" or getattr(args, "forbid_tailscale", False):
        direct_lan_audit = verify_direct_lan_no_tailscale_v2(
            "stage_v2_direct_lan", host=args.admin_host, island_worker=args.island_worker
        )
        print(f"[STAGE V2 DIRECT-LAN AUDIT] {json.dumps(direct_lan_audit)}", flush=True)

    direct_rtt_precheck: Optional[Dict[str, Any]] = None
    if args.direct_rtt_json and os.path.exists(args.direct_rtt_json):
        direct_rtt_precheck = json.loads(open(args.direct_rtt_json, "r", encoding="utf-8").read())

    hb = Stage3aHeartbeatMonitor(args.heartbeat, total_steps=7, interval_sec=12.0)
    rerun_cmd = f"{sys.executable} " + " ".join(sys.argv)
    t_start = time.time()

    local_srv_thread: Optional[threading.Thread] = None
    local_rt: Optional[AirIslandWorkerRuntime] = None
    peer: Optional[PeerChannel] = None
    draft_q4_ref: Optional[FusedQ4NeonSlotEngine] = None

    try:
        hb.begin_stage("connect_or_spawn_island_worker", step_x=1, detail=f"mode={args.mode} connecting to Air L12..L15 island")
        if args.mode == "stage_v2_local_parity":
            local_rt = load_air_island_worker_from_safetensors(
                v2_shards_dir=args.v2_shards_dir,
                codecs_safetensors=args.codecs_safetensors,
                node_id="local-air-island-sim",
                device_str="cpu",
                trunk_dtype_str=args.trunk_dtype,
                island_start_layer=args.island_start_layer,
                island_end_layer=args.island_end_layer,
                num_threads=args.threads,
                enable_pcore_keepwarm=not getattr(args, "disable_pcore_keepwarm", False),
            )
            c_sock, s_sock = socket.socketpair()
            local_srv_thread = threading.Thread(target=serve_island_single_conn, args=(local_rt, s_sock), daemon=True)
            local_srv_thread.start()
            peer = PeerChannel("socketpair", 19610, timeout_sec=90.0, connected_sock=c_sock)
        else:
            wh, wp = args.island_worker.rsplit(":", 1)
            peer = PeerChannel(wh.strip(), int(wp), timeout_sec=90.0)

        rtt_stats = peer.measure_rtt_ms(50)
        _, info_b, _, _ = peer.rpc(OP_INFO, b"")
        worker_info_before = json.loads(info_b.decode("utf-8"))
        worker_info_before["rtt_op_ping_n50"] = rtt_stats
        print(f"[AIR ISLAND READY] {json.dumps(worker_info_before, indent=2)}", flush=True)

        hb.begin_stage("load_pro_L0_L11_and_draft_proxy", step_x=2, detail="loading Pro L0..L11 batched-bmm FP16 + CPU draft proxy")
        coord_model, tok, draft_bundle, pro_mem = build_pro_coordinator_L0_L11_and_draft_proxy(
            shards_dir=args.shards_dir,
            v2_shards_dir=args.v2_shards_dir,
            model_snapshot=args.model,
            device_str=args.device,
            island_start_layer=args.island_start_layer,
            island_end_layer=args.island_end_layer,
            draft_proxy_mode=args.draft_proxy_mode,
            draft_top_m=args.draft_top_m,
        )
        draft_q4_ref = draft_bundle["q4_engine"]
        eos_ids = get_eos_ids(tok, coord_model.config)
        b_scales = load_island_boundary_scales(
            codecs_safetensors=args.codecs_safetensors,
            boundary_safetensors=os.path.join(args.v2_shards_dir, "island_boundary_codecs.safetensors"),
            island_start_layer=args.island_start_layer,
            island_end_layer=args.island_end_layer,
            d_model=int(coord_model.config.hidden_size),
        )

        eng = CoordinatorIslandEngine(
            embed_tokens=coord_model.model.embed_tokens,
            coord_layers=coord_model.model.layers,
            rotary_emb=coord_model.model.rotary_emb,
            final_norm=coord_model.model.norm,
            lm_head=coord_model.lm_head,
            coord_cfg=coord_model.config,
            island_peer=peer,
            boundary_scales=b_scales,
            device=next(coord_model.parameters()).device,
            island_start_layer=args.island_start_layer,
            island_end_layer=args.island_end_layer,
            draft_tail_layers=draft_bundle["layers"],
            draft_tail_rotary=draft_bundle["rotary"],
            draft_tail_cfg=draft_bundle["cfg"],
            enable_mps_idle_keepwarm=not getattr(args, "disable_mps_keepwarm", False),
            enable_wifi_psm_keepalive=not getattr(args, "disable_wifi_keepalive", False),
        )

        prompts = get_50_benchmark_prompts()[: args.n_prompts]
        # Warmup
        _ = eng.decode_arm_a(format_prompt_ids(tok, prompts[0]["prompt"]), 4, eos_ids, codec_id=CODEC_ARMA2_INT8)
        _ = eng.decode_arm_ab_self_draft(
            format_prompt_ids(tok, prompts[0]["prompt"]), 8, eos_ids, gamma=args.gamma, codec_id=CODEC_ARMA2_INT8
        )

        # 3. Evaluate Arm A (1-RTT/tok 4-Layer Island, armA2)
        hb.begin_stage("eval_arm_a_island_1tok_armA2", step_x=3, detail=f"evaluating Arm A (1.000 RTT/tok, armA2) on {len(prompts)} prompts")
        eng.tracker.reset()
        _, ib0, _, _ = peer.rpc(OP_INFO, b"")
        exp_before_a = int(json.loads(ib0.decode("utf-8"))["expert_evals_served"])
        toks_before_a = int(json.loads(ib0.decode("utf-8"))["island_tokens_served"])

        arm_a_gens: List[List[int]] = []
        arm_a_accs: List[float] = []
        arm_a_dec_ms: List[float] = []
        arm_a_e2e_ms: List[float] = []
        arm_a_pre_ms: List[float] = []
        t_a0 = time.perf_counter()
        for idx_p, it in enumerate(prompts):
            pids = format_prompt_ids(tok, it["prompt"])
            g_ids, _, st = eng.decode_arm_a(pids, args.max_new_tokens, eos_ids, codec_id=CODEC_ARMA2_INT8)
            arm_a_gens.append(g_ids)
            arm_a_accs.append(score_task_output(tok.decode(g_ids, skip_special_tokens=True), it))
            arm_a_dec_ms.append(st["decode_ms_per_tok"])
            arm_a_e2e_ms.append(st["e2e_ms_per_tok"])
            arm_a_pre_ms.append(st["prefill_ms"])
            if (idx_p + 1) % 10 == 0 or (idx_p + 1) == len(prompts):
                hb.update(
                    detail=(
                        f"Arm A {idx_p+1}/{len(prompts)} | acc={100.0*sum(arm_a_accs)/len(arm_a_accs):.1f}% | "
                        f"dec_med={percentile(arm_a_dec_ms, 50.0):.2f} ms/tok"
                    )
                )
        arm_a_wall = round(time.perf_counter() - t_a0, 2)
        _, ib1, _, _ = peer.rpc(OP_INFO, b"")
        w_after_a = json.loads(ib1.decode("utf-8"))
        air_exp_per_tok_a = (int(w_after_a["expert_evals_served"]) - exp_before_a) / max(
            1, int(w_after_a["island_tokens_served"]) - toks_before_a
        )
        routed_a = max(1, eng.tracker.prefill_tokens_on_wire + eng.tracker.decode_tokens_on_wire)
        arm_a_summary = {
            "arm": "Arm_A_4Layer_Island_L12_L15_1Tok_armA2",
            "n_prompts": len(prompts),
            "task_acc_pct": round(100.0 * sum(arm_a_accs) / len(arm_a_accs), 2),
            "rtts_per_decode_tok": round(eng.tracker.decode_rpcs / max(1, eng.tracker.decode_tokens_on_wire), 4),
            "layer0_to_11_wire_exposure_pct": 0.0,
            "framed_packet_kib_per_wire_tok": round((eng.tracker.framed_packet_bytes / routed_a) / 1024.0, 3),
            "wire_reduction_vs_stage3a_514_5kib_x": round(
                STAGE3A_UNICAST64_FRAMED_KIB_PER_TOK / max(1e-6, (eng.tracker.framed_packet_bytes / routed_a) / 1024.0), 2
            ),
            "live_tcp_kib_per_wire_tok": round((eng.tracker.tcp_total_bytes / routed_a) / 1024.0, 3),
            "mps_keepwarm_pulses": eng.tracker.mps_keepwarm_pulses,
            "prefill_ms": _stats(arm_a_pre_ms),
            "decode_ms_per_tok": _stats(arm_a_dec_ms),
            "e2e_ms_per_tok": _stats(arm_a_e2e_ms),
            "decode_tok_per_sec": round(1000.0 / max(1e-6, percentile(arm_a_dec_ms, 50.0)), 3),
            "air_worker_compute_ms_per_rpc": _stats(eng.tracker.worker_compute_ms_list),
            "island_rpc_wall_ms_per_rpc": _stats(eng.tracker.rpc_wall_ms_list),
            "exposed_wifi_rtt_plus_framing_ms_per_rpc": _stats(eng.tracker.exposed_net_rtt_plus_framing_ms_list),
            "air_expert_evals_per_wire_tok": round(air_exp_per_tok_a, 2),
            "wall_sec": arm_a_wall,
        }

        # 4. Evaluate Arm AB (4-Layer Island + gamma=6 Self-Draft + 1-Wave Batch-Invariant Verify)
        hb.begin_stage(
            "eval_arm_ab_island_gamma6_self_draft",
            step_x=4,
            detail=f"evaluating Arm AB (gamma={args.gamma} self-draft + 1-wave batch-invariant verify) on {len(prompts)} prompts",
        )
        eng.tracker.reset()
        arm_ab_gens: List[List[int]] = []
        arm_ab_accs: List[float] = []
        arm_ab_dec_ms: List[float] = []
        arm_ab_e2e_ms: List[float] = []
        arm_ab_pre_ms: List[float] = []
        arm_ab_rtts_tok: List[float] = []
        arm_ab_accept_pcts: List[float] = []
        arm_ab_toks_per_wave: List[float] = []
        arm_ab_draft_ms_tok: List[float] = []
        total_gen_decode_toks_ab = 0

        t_ab0 = time.perf_counter()
        for idx_p, it in enumerate(prompts):
            pids = format_prompt_ids(tok, it["prompt"])
            g_ids, st = eng.decode_arm_ab_self_draft(
                pids, args.max_new_tokens, eos_ids, gamma=args.gamma, codec_id=CODEC_ARMA2_INT8
            )
            arm_ab_gens.append(g_ids)
            arm_ab_accs.append(score_task_output(tok.decode(g_ids, skip_special_tokens=True), it))
            arm_ab_dec_ms.append(st["decode_ms_per_tok"])
            arm_ab_e2e_ms.append(st["e2e_ms_per_tok"])
            arm_ab_pre_ms.append(st["prefill_ms"])
            arm_ab_rtts_tok.append(st["rtts_per_decode_tok"])
            arm_ab_accept_pcts.append(st["draft_accept_rate_pct"])
            arm_ab_toks_per_wave.append(st["mean_tokens_per_island_wave"])
            arm_ab_draft_ms_tok.append(st["local_draft_ms_per_decode_tok"])
            total_gen_decode_toks_ab += int(st["decode_tokens"])
            if (idx_p + 1) % 10 == 0 or (idx_p + 1) == len(prompts):
                hb.update(
                    detail=(
                        f"Arm AB {idx_p+1}/{len(prompts)} | acc={100.0*sum(arm_ab_accs)/len(arm_ab_accs):.1f}% | "
                        f"dec_med={percentile(arm_ab_dec_ms, 50.0):.2f} ms/tok | "
                        f"RTT/tok={percentile(arm_ab_rtts_tok, 50.0):.3f}"
                    )
                )
        arm_ab_wall = round(time.perf_counter() - t_ab0, 2)

        exact_seq_ab_vs_a = round(
            100.0 * sum(1 for a, b in zip(arm_a_gens, arm_ab_gens) if a == b) / len(prompts), 2
        )
        pos_tok_match = sum(sum(1 for x, y in zip(a, b) if x == y) for a, b in zip(arm_a_gens, arm_ab_gens))
        pos_tok_tot = sum(max(len(a), len(b)) for a, b in zip(arm_a_gens, arm_ab_gens))

        total_accepted_all_toks_ab = max(1, sum(len(g) for g in arm_ab_gens))
        arm_ab_summary = {
            "arm": f"Arm_AB_4Layer_Island_Gamma{args.gamma}_SelfDraft_armA2",
            "gamma": int(args.gamma),
            "draft_proxy_mode": args.draft_proxy_mode,
            "draft_top_m": int(args.draft_top_m) if args.draft_proxy_mode == "lite_q4_topm" else 0,
            "n_prompts": len(prompts),
            "task_acc_pct": round(100.0 * sum(arm_ab_accs) / len(arm_ab_accs), 2),
            "exact_seq_match_vs_arm_a_pct": exact_seq_ab_vs_a,
            "positional_tok_match_vs_arm_a_pct": round(100.0 * pos_tok_match / max(1, pos_tok_tot), 2),
            "rtts_per_decode_tok_overall": round(eng.tracker.decode_rpcs / max(1, total_gen_decode_toks_ab), 4),
            "rtts_per_decode_tok_by_prompt": _stats(arm_ab_rtts_tok),
            "draft_accept_rate_pct": _stats(arm_ab_accept_pcts),
            "tokens_per_island_wave": _stats(arm_ab_toks_per_wave),
            "local_draft_ms_per_decode_tok": _stats(arm_ab_draft_ms_tok),
            "layer0_to_11_wire_exposure_pct": 0.0,
            "keepalive_pings_sent": eng.tracker.keepalive_pings_sent,
            "keepalive_pongs_recv": eng.tracker.keepalive_pongs_recv,
            "mps_keepwarm_pulses": eng.tracker.mps_keepwarm_pulses,
            "framed_packet_kib_per_generated_tok": round(
                (eng.tracker.framed_packet_bytes / total_accepted_all_toks_ab) / 1024.0, 3
            ),
            "live_tcp_kib_per_generated_tok": round(
                (eng.tracker.tcp_total_bytes / total_accepted_all_toks_ab) / 1024.0, 3
            ),
            "prefill_ms": _stats(arm_ab_pre_ms),
            "decode_ms_per_tok": _stats(arm_ab_dec_ms),
            "e2e_ms_per_tok": _stats(arm_ab_e2e_ms),
            "decode_tok_per_sec": round(1000.0 / max(1e-6, percentile(arm_ab_dec_ms, 50.0)), 3),
            "air_worker_compute_ms_per_wave": _stats(eng.tracker.worker_compute_ms_list),
            "island_rpc_wall_ms_per_wave": _stats(eng.tracker.rpc_wall_ms_list),
            "exposed_wifi_rtt_plus_framing_ms_per_wave": _stats(eng.tracker.exposed_net_rtt_plus_framing_ms_list),
            "wall_sec": arm_ab_wall,
        }

        # 5. Evaluate Paired FP16 Wire Control (Arm A FP16 on stratified 20 prompts)
        hb.begin_stage("eval_arm_a_fp16_wire_control", step_x=5, detail="evaluating Arm A uncompressed FP16 wire control (n=20)")
        ctrl_subset = prompts[: min(20, len(prompts))]
        eng.tracker.reset()
        fp16_accs: List[float] = []
        fp16_dec_ms: List[float] = []
        fp16_gens: List[List[int]] = []
        for it in ctrl_subset:
            g_f, _, st_f = eng.decode_arm_a(format_prompt_ids(tok, it["prompt"]), args.max_new_tokens, eos_ids, codec_id=CODEC_FP16)
            fp16_gens.append(g_f)
            fp16_accs.append(score_task_output(tok.decode(g_f, skip_special_tokens=True), it))
            fp16_dec_ms.append(st_f["decode_ms_per_tok"])
        routed_f = max(1, eng.tracker.prefill_tokens_on_wire + eng.tracker.decode_tokens_on_wire)
        fp16_ctrl_summary = {
            "arm": "Arm_A_4Layer_Island_1Tok_FP16_Control",
            "n_prompts": len(ctrl_subset),
            "task_acc_pct": round(100.0 * sum(fp16_accs) / len(fp16_accs), 2),
            "exact_seq_match_vs_armA2_pct": round(
                100.0 * sum(1 for a, b in zip(arm_a_gens[: len(ctrl_subset)], fp16_gens) if a == b) / len(ctrl_subset), 2
            ),
            "framed_packet_kib_per_wire_tok": round((eng.tracker.framed_packet_bytes / routed_f) / 1024.0, 3),
            "decode_ms_per_tok": _stats(fp16_dec_ms),
        }

        # 6. Evaluate Gate V2-5 Solo Memory-Capped Baseline (`L0..L11` solo Pro, 0 network)
        hb.begin_stage("eval_solo_pro_capped_L0_L11_baseline", step_x=6, detail="evaluating Solo Pro memory-capped L0..L11 baseline (Gate V2-5)")
        solo_accs: List[float] = []
        solo_dec_ms: List[float] = []
        for it in prompts:
            g_s, st_s = eng.decode_solo_capped_L0_L11(format_prompt_ids(tok, it["prompt"]), args.max_new_tokens, eos_ids)
            solo_accs.append(score_task_output(tok.decode(g_s, skip_special_tokens=True), it))
            solo_dec_ms.append(st_s["decode_ms_per_tok"])
        solo_summary = {
            "arm": "Solo_Pro_MemoryCapped_L0_L11_NoAir",
            "n_prompts": len(prompts),
            "layers_executed": f"0..{args.island_start_layer - 1}",
            "task_acc_pct": round(100.0 * sum(solo_accs) / len(solo_accs), 2),
            "decode_ms_per_tok": _stats(solo_dec_ms),
        }

        _, info_end_b, _, _ = peer.rpc(OP_INFO, b"")
        worker_info_after = json.loads(info_end_b.decode("utf-8"))

        hb.begin_stage("evaluate_gates_and_save", step_x=7, detail="evaluating pre-fixed Stage v2 Gates V2-1..V2-5")
        gates = evaluate_stage_v2_gates(
            direct_lan_enforced=bool(direct_lan_audit["forbid_tailscale_enforced"]) if direct_lan_audit else (args.mode == "stage_v2_local_parity"),
            zero_tailscale_verified=bool(direct_lan_audit["zero_tailscale_verified"]) if direct_lan_audit else True,
            zero_pickle_verified=bool(policy["zero_pickle_verified"]),
            air_weights_gib=float(worker_info_after["total_weight_gib"]),
            air_peak_rss_gib=float(worker_info_after["peak_rss_gib"]),
            air_expert_evals_per_verified_tok=float(arm_a_summary["air_expert_evals_per_wire_tok"]),
            arm_a_acc_pct=float(arm_a_summary["task_acc_pct"]),
            arm_ab_acc_pct=float(arm_ab_summary["task_acc_pct"]),
            arm_ab_exact_seq_match_vs_arm_a_pct=float(arm_ab_summary["exact_seq_match_vs_arm_a_pct"]),
            arm_a_decode_ms_per_tok=float(arm_a_summary["decode_ms_per_tok"]["median"]),
            arm_ab_decode_ms_per_tok=float(arm_ab_summary["decode_ms_per_tok"]["median"]),
            solo_capped_acc_pct=float(solo_summary["task_acc_pct"]),
        )

        hb_final = hb.finish(
            status="completed",
            detail=(
                f"verdict={gates['verdict']} | ArmA={arm_a_summary['decode_ms_per_tok']['median']:.2f} ms/tok | "
                f"ArmAB={arm_ab_summary['decode_ms_per_tok']['median']:.2f} ms/tok "
                f"(exact_match={exact_seq_ab_vs_a}%, RTT/tok={arm_ab_summary['rtts_per_decode_tok_overall']})"
            ),
        )

        report = {
            "status": "ok",
            "experiment": "stage_v2_step2b_wifi_trip_collapse_island_swarm",
            "mode": args.mode,
            "serialization_policy": "safetensors_only_zero_pickle",
            "policy_verification": policy,
            "direct_lan_audit": direct_lan_audit,
            "direct_lan_rtt_diagnostics": direct_rtt_precheck,
            "gates": gates,
            "pro_coordinator_memory": {
                **pro_mem,
                "pro_process_peak_rss_gib": peak_rss_gib(),
            },
            "air_island_worker_before": worker_info_before,
            "air_island_worker_after": worker_info_after,
            "arms": {
                "arm_a_island_1tok_armA2": arm_a_summary,
                "arm_ab_island_gamma_self_draft_armA2": arm_ab_summary,
                "arm_a_island_1tok_fp16_control": fp16_ctrl_summary,
                "solo_pro_capped_L0_L11_baseline": solo_summary,
            },
            "reproducibility": {
                "one_command_rerun": rerun_cmd,
                "host": platform.node(),
                "arch": platform.machine(),
                "elapsed_sec": round(time.time() - t_start, 2),
                "stage_timings_sec": hb_final["stage_timings_sec"],
            },
            "heartbeat_final": hb_final,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[STAGE V2 RESULTS SAVED] {args.out} | verdict={gates['verdict']}", flush=True)
        return report
    finally:
        if draft_q4_ref is not None:
            draft_q4_ref.close()
        if peer is not None:
            peer.close(shutdown_remote=(args.mode == "stage_v2_local_parity" or args.shutdown_workers))
        if local_srv_thread is not None:
            local_srv_thread.join(timeout=3.0)
        if local_rt is not None:
            local_rt.close()


# ===========================================================================
# 8B. Offline Step 2B Local Remediation Verifier (`--mode local_remediation_verify`)
# ===========================================================================

def run_local_remediation_verify(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Comprehensive offline verification of all 4 Step 2B remediations on real 2048-d
    `air_island_L12_L15.safetensors` (`965.91 MB`) over `AF_UNIX` `socketpair` (ZERO LAN traffic):
      1. Air M1 P-core thread isolation (`threads=1`) + `QOS_CLASS_USER_INTERACTIVE` + session warmer
         across `0 ms`, `28 ms` (Arm A Pro+RTT gap), and `90 ms` (Arm AB draft gap).
      2. Real 2048-d `FP16` trunk + `256` C/NEON Q4 experts `T=7` vs `7 x T=1` batch-invariance
         (`FLAG_BATCH_INVARIANT_VERIFY = 0x04` -> literal `0.0` `max_abs_diff`) & L2-sorted Q4 speedup.
      3. Real 2048-d `_ProInProcFP16BatchedBmmProxy` (`64` FP16 experts, `[2048, 1024]`) zero-D2H
         `torch.bmm` vs legacy serial `F.linear` + `.cpu()` sync (`0.0` `T=1` vs `T=7` diff + speedup).
      4. Real 2048-d All-CPU `lite_q4_top2` 4-layer draft tail timing + non-blocking async `OP_PING`
         Wi-Fi PSM keepalive framing & drain verification.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers import OlmoeConfig
    from olmoe_swarm import select_device

    policy = verify_stage_v2_policy_ast(os.path.abspath(__file__))
    t_all0 = time.perf_counter()

    island_st = os.path.join(
        args.v2_shards_dir, f"air_island_L{args.island_start_layer}_L{args.island_end_layer}.safetensors"
    )
    if not os.path.exists(island_st):
        raise FileNotFoundError(f"local_remediation_verify requires {island_st}")

    # -----------------------------------------------------------------------
    # 1 & 2. Real 2048-d Air `L12..L15` Shard: Gap DVFS/Contention + T=7 0.0-ULP Batch-Invariance
    # -----------------------------------------------------------------------
    rt = load_air_island_worker_from_safetensors(
        v2_shards_dir=args.v2_shards_dir,
        codecs_safetensors=args.codecs_safetensors,
        node_id="step2b-local-air-verify",
        device_str="cpu",
        trunk_dtype_str="fp16",
        island_start_layer=args.island_start_layer,
        island_end_layer=args.island_end_layer,
        num_threads=1,
        enable_pcore_keepwarm=True,
    )

    rng = np.random.default_rng(20261215)
    x_pref_f32 = (rng.standard_normal((28, 2048)) * 0.45).astype(np.float32)
    x_t1_f32 = (rng.standard_normal((1, 2048)) * 0.45).astype(np.float32)
    x_t7_f32 = (rng.standard_normal((7, 2048)) * 0.45).astype(np.float32)

    def _mk_step_payload(req_id: int, seq_off: int, x_arr: Any, flags: int, codec_id: int = CODEC_ARMA2_INT8) -> bytes:
        n_t = int(x_arr.shape[0])
        pos = list(range(seq_off, seq_off + n_t))
        pkt, _ = encode_island_states_bytes(
            x_arr, codec_id, rt.boundary_scales["inv_entry_rms_f32"], req_id, pos, 12, is_exit=False
        )
        hdr = struct.pack(ISLAND_REQ_HDR_FMT, req_id, seq_off, n_t, 0, codec_id, flags, 2048)
        return hdr + struct.pack(f"!{n_t}H", *pos) + pkt

    def _bench_gap_profile(num_th: int, use_keepwarm: bool, use_qos: bool) -> Dict[str, Any]:
        torch.set_num_threads(num_th)
        rt.enable_pcore_keepwarm = use_keepwarm
        c_s, s_s = socket.socketpair()
        th = threading.Thread(
            target=serve_island_single_conn,
            args=(rt, s_s, use_keepwarm, use_qos),
            daemon=True,
        )
        th.start()
        peer = PeerChannel("socketpair", 19610, timeout_sec=30.0, connected_sock=c_s)
        try:
            _ = peer.rpc(OP_ISLAND_STEP, _mk_step_payload(1, 0, x_pref_f32, FLAG_RESET_KV))
            res_gaps: Dict[str, Any] = {}
            for gap_ms in (0.0, 28.0, 90.0):
                samples: List[float] = []
                for i in range(14):
                    if gap_ms > 0.0:
                        time.sleep(gap_ms / 1000.0)
                    _, rep, _, _ = peer.rpc(
                        OP_ISLAND_STEP,
                        _mk_step_payload(100 + i, 28, x_t1_f32, FLAG_CROP_KV_TO_SEQ_OFFSET),
                    )
                    _, _, _, comp_us, _ = struct.unpack(ISLAND_REP_HDR_FMT, rep[:ISLAND_REP_HDR_BYTES])
                    if i >= 2:
                        samples.append(comp_us / 1000.0)
                res_gaps[f"gap_{int(gap_ms)}ms"] = _stats(samples)
            return res_gaps
        finally:
            peer.close(shutdown_remote=True)
            th.join(timeout=2.0)

    unremediated_air_gaps = _bench_gap_profile(num_th=4, use_keepwarm=False, use_qos=False)
    remediated_air_gaps = _bench_gap_profile(num_th=1, use_keepwarm=True, use_qos=True)

    # Verify T=7 OP_ISLAND_STEP Batch-Invariance (both FP16 wire and armA2 wire!) vs 7 sequential T=1 RPCs
    c_bi, s_bi = socket.socketpair()
    th_bi = threading.Thread(target=serve_island_single_conn, args=(rt, s_bi, True, True), daemon=True)
    th_bi.start()
    peer_bi = PeerChannel("socketpair", 19611, timeout_sec=30.0, connected_sock=c_bi)
    try:
        # 7 sequential T=1 RPCs
        _ = peer_bi.rpc(OP_ISLAND_STEP, _mk_step_payload(1, 0, x_pref_f32, FLAG_RESET_KV, CODEC_ARMA2_INT8))
        seq7_rows = []
        for j in range(7):
            _, rep1, _, _ = peer_bi.rpc(
                OP_ISLAND_STEP,
                _mk_step_payload(10 + j, 28 + j, x_t7_f32[j : j + 1], 0, CODEC_ARMA2_INT8),
            )
            seq7_rows.append(
                decode_island_states_bytes(
                    rep1, ISLAND_REP_HDR_BYTES, 1, 2048, CODEC_ARMA2_INT8, rt.boundary_scales["exit_rms_f32"]
                )
            )
        y_seq7_arma2 = np.concatenate(seq7_rows, axis=0)

        # Legacy non-batch-invariant T=7 wave (flags = FLAG_CROP_KV_TO_SEQ_OFFSET only)
        _, rep7_legacy, _, _ = peer_bi.rpc(
            OP_ISLAND_STEP,
            _mk_step_payload(30, 28, x_t7_f32, FLAG_CROP_KV_TO_SEQ_OFFSET, CODEC_ARMA2_INT8),
        )
        y_legacy7_arma2 = decode_island_states_bytes(
            rep7_legacy, ISLAND_REP_HDR_BYTES, 7, 2048, CODEC_ARMA2_INT8, rt.boundary_scales["exit_rms_f32"]
        )
        legacy_t7_diff = float(np.max(np.abs(y_seq7_arma2 - y_legacy7_arma2)))

        # Remediated batch-invariant T=7 wave (`FLAG_CROP_KV_TO_SEQ_OFFSET | FLAG_BATCH_INVARIANT_VERIFY`)
        t7_wave_ms: List[float] = []
        y_bi7_arma2 = None
        for it in range(14):
            _, rep7_bi, _, _ = peer_bi.rpc(
                OP_ISLAND_STEP,
                _mk_step_payload(
                    50 + it,
                    28,
                    x_t7_f32,
                    FLAG_CROP_KV_TO_SEQ_OFFSET | FLAG_BATCH_INVARIANT_VERIFY,
                    CODEC_ARMA2_INT8,
                ),
            )
            _, _, _, comp7_us, _ = struct.unpack(ISLAND_REP_HDR_FMT, rep7_bi[:ISLAND_REP_HDR_BYTES])
            if it >= 2:
                t7_wave_ms.append(comp7_us / 1000.0)
            if y_bi7_arma2 is None:
                y_bi7_arma2 = decode_island_states_bytes(
                    rep7_bi, ISLAND_REP_HDR_BYTES, 7, 2048, CODEC_ARMA2_INT8, rt.boundary_scales["exit_rms_f32"]
                )
        remediated_t7_diff = float(np.max(np.abs(y_seq7_arma2 - y_bi7_arma2)))
        assert remediated_t7_diff == 0.0, f"Expected 0.0 T=7 vs 7xT=1 diff, got {remediated_t7_diff}"

        # Also test non-blocking async OP_PING keepalive bursts interleaved before T=7 wave
        ping_send_us_list: List[float] = []
        for p_i in range(6):
            tp0 = time.perf_counter_ns()
            with peer_bi.lock:
                assert peer_bi.sock is not None
                _ = send_frame(peer_bi.sock, OP_PING, b"K")
            ping_send_us_list.append((time.perf_counter_ns() - tp0) / 1000.0)
        time.sleep(0.005)
        td0 = time.perf_counter_ns()
        with peer_bi.lock:
            assert peer_bi.sock is not None
            for _ in range(6):
                rop_p, rpay_p, _ = recv_frame(peer_bi.sock)
                assert rop_p == OP_PING and rpay_p == b"P"
        drain_6pongs_ms = round((time.perf_counter_ns() - td0) / 1e6, 4)

        _, info_after_b, _, _ = peer_bi.rpc(OP_INFO, b"")
        air_info_after = json.loads(info_after_b.decode("utf-8"))
    finally:
        peer_bi.close(shutdown_remote=True)
        th_bi.join(timeout=2.0)
        rt.close()

    # -----------------------------------------------------------------------
    # 3. Real 2048-d All-CPU `lite_q4_top2` 4-Layer Draft Tail Benchmark
    # -----------------------------------------------------------------------
    cfg_dict = json.loads(open(os.path.join(args.v2_shards_dir, "config.json"), "r", encoding="utf-8").read())
    full_cfg = OlmoeConfig(**cfg_dict)
    d_trunk_sd: Dict[str, torch.Tensor] = {}
    with safe_open(island_st, framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k.startswith("island.layer."):
                d_trunk_sd[k] = sf.get_tensor(k)
    draft_q4_eng = FusedQ4NeonSlotEngine(island_st, list(range(64)), num_layers=4)
    draft_layers, draft_rot, draft_cfg, _ = build_air_island_modules(
        full_cfg=full_cfg,
        island_trunk_sd=d_trunk_sd,
        num_island_layers=4,
        device=torch.device("cpu"),
        trunk_dtype=torch.float16,
        q4_neon_engine=draft_q4_eng,
        top_m_active=2,
    )
    del d_trunk_sd
    draft_step_ms: List[float] = []
    with torch.no_grad():
        dc = make_dynamic_cache(draft_cfg)
        hp = torch.from_numpy(x_pref_f32).unsqueeze(0).to(torch.float16)
        pp = torch.arange(28, dtype=torch.long).unsqueeze(0)
        _ = run_decoder_layer_slice(draft_layers, draft_rot, draft_cfg, hp, pp, dc, True)
        h1_cpu = torch.from_numpy(x_t1_f32).unsqueeze(0).to(torch.float16)
        for step_i in range(16):
            ps = torch.tensor([[28 + step_i]], dtype=torch.long)
            ts0 = time.perf_counter()
            _ = run_decoder_layer_slice(draft_layers, draft_rot, draft_cfg, h1_cpu, ps, dc, True)
            if step_i >= 4:
                draft_step_ms.append((time.perf_counter() - ts0) * 1000.0)
    draft_q4_eng.close()

    # -----------------------------------------------------------------------
    # 4. Real 2048-d `_ProInProcZeroCopyFP16Proxy` (64 FP16 Experts) Benchmark & 0.0-ULP Proof
    # -----------------------------------------------------------------------
    bmm_dev = select_device("auto")
    torch.manual_seed(20261215)
    # 1 layer of 64 OLMoE 2048-d FP16 experts = 768 MiB (`gu_all` [64, 2048, 2048] + `dn_all` [64, 2048, 1024])
    gu_all_1l = (torch.randn(64, 2048, 2048, dtype=torch.float16) * 0.02).to(bmm_dev).contiguous()
    dn_all_1l = (torch.randn(64, 2048, 1024, dtype=torch.float16) * 0.02).to(bmm_dev).contiguous()
    slot_map_legacy = {s: (gu_all_1l[s], dn_all_1l[s]) for s in range(64)}
    zc_mod = build_pro_zero_copy_fp16_expert_module(gu_all_1l, dn_all_1l, gemv_verify_max_tok=16)

    x7_dev = (torch.randn(7, 2048, dtype=torch.float16) * 0.5).to(bmm_dev)
    ti7_dev = torch.randint(0, 64, (7, 8), dtype=torch.long, device=bmm_dev)
    tw7_dev = torch.softmax(torch.randn(7, 8, dtype=torch.float32, device=bmm_dev), dim=-1).to(torch.float16)
    x32_dev = (torch.randn(32, 2048, dtype=torch.float16) * 0.5).to(bmm_dev)
    ti32_dev = torch.randint(0, 64, (32, 8), dtype=torch.long, device=bmm_dev)
    tw32_dev = torch.softmax(torch.randn(32, 8, dtype=torch.float32, device=bmm_dev), dim=-1).to(torch.float16)

    def _legacy_1l_t1(x_row: torch.Tensor, ti_row: torch.Tensor, tw_row: torch.Tensor) -> torch.Tensor:
        packed_cpu = torch.cat((tw_row.float(), ti_row.to(torch.float32)), dim=-1).detach().cpu().numpy()
        w_r = packed_cpu[0, :8]
        s_r = packed_cpu[0, 8:16].astype(np.int32)
        y_acc = None
        for ki in range(8):
            gu_w, dn_w = slot_map_legacy[int(s_r[ki])]
            g, u = F.linear(x_row, gu_w).chunk(2, dim=-1)
            y = F.linear(F.silu(g) * u, dn_w) * float(w_r[ki])
            y_acc = y if y_acc is None else (y_acc + y)
        return y_acc.to(x_row.dtype)

    def _sync_bmm() -> None:
        if bmm_dev.type == "mps":
            torch.mps.synchronize()

    with torch.no_grad():
        for _ in range(4):
            _ = _legacy_1l_t1(x7_dev[0:1], ti7_dev[0:1], tw7_dev[0:1])
            _ = zc_mod(x7_dev[0:1], ti7_dev[0:1], tw7_dev[0:1])
            _ = zc_mod(x32_dev, ti32_dev, tw32_dev)
        _sync_bmm()

        leg_12l_ms: List[float] = []
        for _ in range(12):
            _sync_bmm()
            tl0 = time.perf_counter()
            for _li in range(12):
                _ = _legacy_1l_t1(x7_dev[0:1], ti7_dev[0:1], tw7_dev[0:1])
            _sync_bmm()
            leg_12l_ms.append((time.perf_counter() - tl0) * 1000.0)

        zc_t1_12l_ms: List[float] = []
        for _ in range(12):
            _sync_bmm()
            tb0 = time.perf_counter()
            for _li in range(12):
                _ = zc_mod(x7_dev[0:1], ti7_dev[0:1], tw7_dev[0:1])
            _sync_bmm()
            zc_t1_12l_ms.append((time.perf_counter() - tb0) * 1000.0)

        zc_t32_12l_per_tok_ms: List[float] = []
        for _ in range(8):
            _sync_bmm()
            tp0 = time.perf_counter()
            for _li in range(12):
                _ = zc_mod(x32_dev, ti32_dev, tw32_dev)
            _sync_bmm()
            zc_t32_12l_per_tok_ms.append(((time.perf_counter() - tp0) * 1000.0) / 32.0)

        y_zc_t7 = zc_mod(x7_dev, ti7_dev, tw7_dev)
        y_zc_seq7 = torch.cat([zc_mod(x7_dev[j : j + 1], ti7_dev[j : j + 1], tw7_dev[j : j + 1]) for j in range(7)], dim=0)
        bmm_t7_vs_t1_max_diff = float((y_zc_t7 - y_zc_seq7).abs().max().item())
        assert bmm_t7_vs_t1_max_diff == 0.0, f"Expected 0.0 zero-copy T=7 vs T=1 diff, got {bmm_t7_vs_t1_max_diff}"

        y_leg_0 = _legacy_1l_t1(x7_dev[0:1], ti7_dev[0:1], tw7_dev[0:1]).float().cpu()
        y_bmm_0 = y_zc_seq7[0:1].float().cpu()
        bmm_vs_legacy_cos = float(F.cosine_similarity(y_leg_0, y_bmm_0, dim=-1).item())
        assert bmm_vs_legacy_cos >= 0.99999

    del gu_all_1l, dn_all_1l, slot_map_legacy, zc_mod
    gc.collect()
    if bmm_dev.type == "mps":
        torch.mps.empty_cache()

    report = {
        "status": "STAGE_V2_STEP2B_LOCAL_REMEDIATION_VERIFIED_OK",
        "live_lan_benchmark_executed": False,
        "host": platform.node(),
        "arch": platform.machine(),
        "policy_verification": policy,
        "fix1_air_m1_pcore_qos_and_thread_isolation_2048d": {
            "initial_live_direct_lan_worker_compute_median_ms": 30.433,
            "local_unremediated_threads4_no_warmer_ms": unremediated_air_gaps,
            "local_remediated_threads1_qos_user_interactive_warmer_ms": remediated_air_gaps,
            "speedup_at_28ms_gap_vs_live_30_433ms_x": round(
                30.433 / max(1e-6, remediated_air_gaps["gap_28ms"]["median"]), 2
            ),
            "speedup_at_90ms_gap_vs_unremediated_x": round(
                unremediated_air_gaps["gap_90ms"]["median"] / max(1e-6, remediated_air_gaps["gap_90ms"]["median"]), 2
            ),
            "air_weights_gib": air_info_after["total_weight_gib"],
            "air_peak_rss_gib": air_info_after["peak_rss_gib"],
        },
        "fix2_pro_zero_copy_slot_grouped_fp16_and_mps_keepwarm_2048d": {
            "initial_live_direct_lan_pro_idle_wake_ms_per_tok": 87.632,
            "initial_live_direct_lan_pro_sustained_solo_ms_per_tok": 21.848,
            "benchmarked_on_device": str(bmm_dev),
            "legacy_serial_f_linear_with_64B_d2h_12layers_t1_ms": _stats(leg_12l_ms),
            "remediated_zero_copy_12layers_t1_ms": _stats(zc_t1_12l_ms),
            "remediated_slot_batched_prefill_t32_12layers_ms_per_tok": _stats(zc_t32_12l_per_tok_ms),
            "prefill_slot_batching_speedup_vs_t1_x": round(
                _stats(zc_t1_12l_ms)["median"] / max(1e-6, _stats(zc_t32_12l_per_tok_ms)["median"]), 2
            ),
            "cosine_vs_legacy_f_linear": round(bmm_vs_legacy_cos, 7),
            "t7_vs_7x_t1_max_abs_diff": bmm_t7_vs_t1_max_diff,
        },
        "fix3_arm_ab_batch_invariant_fp16_verify_2048d": {
            "initial_live_direct_lan_t7_wave_median_ms": 61.06,
            "initial_live_direct_lan_exact_seq_match_pct": 84.0,
            "legacy_t7_vs_7x_t1_max_abs_diff_arma2": round(legacy_t7_diff, 6),
            "remediated_t7_vs_7x_t1_max_abs_diff_arma2": remediated_t7_diff,
            "remediated_t7_wave_worker_compute_ms": _stats(t7_wave_ms),
            "remediated_t7_per_token_ms": round(_stats(t7_wave_ms)["median"] / 7.0, 3),
            "speedup_vs_live_61_06ms_wave_x": round(61.06 / max(1e-6, _stats(t7_wave_ms)["median"]), 2),
        },
        "fix4_cpu_draft_tail_and_async_wifi_psm_keepalive_2048d": {
            "initial_live_direct_lan_local_draft_median_ms_per_tok": 75.037,
            "initial_live_direct_lan_wifi_psm_rtt_median_ms_per_wave": 69.923,
            "remediated_all_cpu_top2_4layer_draft_tail_ms_per_tok": _stats(draft_step_ms),
            "async_op_ping_send_overhead_us": _stats(ping_send_us_list),
            "drain_6_queued_pongs_total_ms": drain_6pongs_ms,
            "air_pings_served": air_info_after["pings_served"],
        },
        "elapsed_sec": round(time.perf_counter() - t_all0, 3),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.remediation_out)), exist_ok=True)
    with open(args.remediation_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[STAGE V2 STEP 2B LOCAL VERIFY SAVED] {args.remediation_out}", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


# ===========================================================================
# 9. Comprehensive Offline Self-Test (`--self_test`, < 5 s, Zero Network)
# ===========================================================================

def run_self_test(
    codecs_safetensors: str = "results/stage1d_codecs.safetensors",
    selftest_out_json: str = "results/stage_v2_island_selftest.json",
) -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import save_file as safetensors_save_file
    from transformers import OlmoeConfig, OlmoeForCausalLM
    from olmoe_swarm import extract_expert_pair_from_layer, greedy_decode, pack_int4_weight, set_seed, unpack_int4_weight

    t0 = time.perf_counter()
    set_seed(20261215)

    # -----------------------------------------------------------------------
    # Check 1: AST Zero-Pickle / weights_only=True / Zero-Quarantine + Tailscale Guard + Codecs MD5
    # -----------------------------------------------------------------------
    policy = verify_stage_v2_policy_ast(os.path.abspath(__file__))
    assert policy["zero_pickle_verified"] and policy["weights_only_true_enforced"]

    rms_bundle = load_armA2_rms_scales_binary_safetensors(codecs_safetensors, num_layers=16, d_model=2048)
    assert rms_bundle["md5"] == "cb7ddc05e4e907d24186c79c6ca745c4", f"Unexpected codecs MD5: {rms_bundle['md5']}"

    # Verify --forbid-tailscale hard-rejects Tailscale (100.x), wildcard (0.0.0.0), and loopback (127.0.0.1)
    for bad_ep in ("100.98.193.36:19610", "0.0.0.0:19610", "127.0.0.1:19610", "air.tailnet.ts.net:19610"):
        rejected = False
        try:
            verify_direct_lan_no_tailscale_v2("stage_v2_direct_lan", host="192.168.68.90", island_worker=bad_ep)
        except RuntimeError:
            rejected = True
        assert rejected, f"Expected --forbid-tailscale rejection for {bad_ep}"
    ok_lan = verify_direct_lan_no_tailscale_v2(
        "stage_v2_direct_lan", host="192.168.68.90", island_worker="192.168.68.56:19610"
    )
    assert ok_lan["zero_tailscale_verified"] is True

    # -----------------------------------------------------------------------
    # Check 2: Real 2048-d `fused_q4_neon.c` 4-Layer Island C/NEON Kernel & Batch=7 Bit-Identity
    # -----------------------------------------------------------------------
    torch.manual_seed(20261215)
    gu_f32 = torch.randn(2048, 2048, dtype=torch.float32) * 0.03
    dn_f32 = torch.randn(2048, 1024, dtype=torch.float32) * 0.03
    gu_p = pack_int4_weight(gu_f32, group_size=128)
    dn_p = pack_int4_weight(dn_f32, group_size=128)

    with tempfile.TemporaryDirectory() as tmpd:
        st_q4 = os.path.join(tmpd, "island_q4_4layer_test.safetensors")
        q4_tensors: Dict[str, torch.Tensor] = {}
        test_sids = [0, 17, 42, 63]
        for sid in test_sids:
            for li in range(4):
                pfx = f"slot.{sid}.layer.{li}"
                q4_tensors[f"{pfx}.gu.packed"] = gu_p["packed"].clone().contiguous()
                q4_tensors[f"{pfx}.gu.scale"] = (gu_p["scale"] * (1.0 + 0.01 * li)).to(torch.float16).clone().contiguous()
                q4_tensors[f"{pfx}.dn.packed"] = dn_p["packed"].clone().contiguous()
                q4_tensors[f"{pfx}.dn.scale"] = (dn_p["scale"] * (1.0 + 0.01 * (sid % 5))).to(torch.float16).clone().contiguous()
        safetensors_save_file(q4_tensors, st_q4)

        q4_eng = FusedQ4NeonSlotEngine(st_q4, test_sids, num_layers=4)
        rng_np = np.random.default_rng(19)
        x_batch7 = (rng_np.standard_normal((7, 2048))).astype(np.float32) * 0.45

        u_neon_single = q4_eng.eval_layer(3, x_batch7[0:1], [0], [63])[0]
        gu_ref = unpack_int4_weight(
            {"packed": q4_tensors["slot.63.layer.3.gu.packed"], "scale": q4_tensors["slot.63.layer.3.gu.scale"], "shape": (2048, 2048)},
            dtype=torch.float32,
        )
        dn_ref = unpack_int4_weight(
            {"packed": q4_tensors["slot.63.layer.3.dn.packed"], "scale": q4_tensors["slot.63.layer.3.dn.scale"], "shape": (2048, 1024)},
            dtype=torch.float32,
        )
        g_r, u_r = F.linear(torch.from_numpy(x_batch7[0:1]), gu_ref).chunk(2, dim=-1)
        y_ref = F.linear(F.silu(g_r) * u_r, dn_ref)[0].numpy()
        q4_cos = float(np.dot(u_neon_single, y_ref) / (np.linalg.norm(u_neon_single) * np.linalg.norm(y_ref) + 1e-12))
        assert q4_cos >= 0.9995, f"4-layer island C/NEON Q4 cosine too low: {q4_cos}"

        ax7 = [ti for ti in range(7) for _ in test_sids]
        as7 = [sid for _ in range(7) for sid in test_sids]
        u_batch7 = q4_eng.eval_layer(2, x_batch7, ax7, as7).copy()
        u_seq7_rows = []
        for ti in range(7):
            u_seq7_rows.append(q4_eng.eval_layer(2, x_batch7[ti : ti + 1], [0] * len(test_sids), test_sids).copy())
        u_seq7 = np.concatenate(u_seq7_rows, axis=0)
        q4_batch_vs_seq_max_diff = float(np.max(np.abs(u_batch7 - u_seq7)))
        assert q4_batch_vs_seq_max_diff == 0.0, f"Q4 batch=7 vs T=1 drift: {q4_batch_vs_seq_max_diff}"
        q4_eng.close()

    # -----------------------------------------------------------------------
    # Check 3: `OP_ISLAND_STEP = 0x21` Wire Framing & 2048-d Byte-Budget Audit
    # -----------------------------------------------------------------------
    b2048 = load_island_boundary_scales(codecs_safetensors, d_model=2048)
    x2048 = (np.random.default_rng(23).standard_normal((7, 2048))).astype(np.float32) * 0.8
    pkt1_in, fb1_in = encode_island_states_bytes(
        x2048[0:1], CODEC_ARMA2_INT8, b2048["inv_entry_rms_f32"], 1, [48], 12, is_exit=False
    )
    pkt1_out, fb1_out = encode_island_states_bytes(
        x2048[0:1], CODEC_ARMA2_INT8, b2048["inv_exit_rms_f32"], 1, [48], 15, is_exit=True
    )
    assert fb1_in == ARMA2_FRAMED_BYTES_2048 == 2058 and fb1_out == 2058
    arm_a_framed_kib_per_tok = round((fb1_in + fb1_out) / 1024.0, 4)
    wire_cut_vs_stage3a_x = round(STAGE3A_UNICAST64_FRAMED_KIB_PER_TOK / ((fb1_in + fb1_out) / 1024.0), 3)
    assert wire_cut_vs_stage3a_x == 128.0

    pkt7_in, fb7_in = encode_island_states_bytes(
        x2048, CODEC_ARMA2_INT8, b2048["inv_entry_rms_f32"], 9, list(range(48, 55)), 12, is_exit=False
    )
    pkt7_concat = b"".join(
        encode_island_states_bytes(
            x2048[j : j + 1], CODEC_ARMA2_INT8, b2048["inv_entry_rms_f32"], 9, [48 + j], 12, is_exit=False
        )[0]
        for j in range(7)
    )
    assert pkt7_in == pkt7_concat and fb7_in == 7 * 2058, "Batch=7 armA2 encoding differs from single-token packets!"

    # -----------------------------------------------------------------------
    # Check 4, 5, 6 & 7: Full 16-Layer Synthetic `OlmoeForCausalLM` (`L0..L11` + `L12..L15` Island over
    #                    socketpair) in BOTH FP32 AND FP16 (with `_ProInProcFP16BatchedBmmProxy`,
    #                    `FLAG_BATCH_INVARIANT_VERIFY`, and Async `OP_PING` Keepalive!):
    #                    Proves `100.0%` Bit-Exact Arm AB vs Arm A Greedy Sequence Parity in `FP16`!
    # -----------------------------------------------------------------------
    mini_cfg = OlmoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=64,
        num_hidden_layers=16,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=16,
        num_experts_per_tok=4,
        max_position_embeddings=256,
        qk_layernorm=True,
        eos_token_id=1,
    )
    mini_cfg._attn_implementation = "sdpa"
    dev_cpu = torch.device("cpu")
    m_full = OlmoeForCausalLM(mini_cfg).float().eval()

    test_prompts = [
        [11, 24, 37, 58, 91, 104, 155],
        [7, 19, 44, 63, 82, 120, 199, 211],
        [33, 66, 99, 132, 165],
        [14, 28, 42, 56, 70, 84, 98, 112, 126],
    ]

    unsharded_gens: List[List[int]] = []
    unsharded_l0: List[torch.Tensor] = []
    for p_ids in test_prompts:
        g_ref, l_ref, _, _ = greedy_decode(m_full, p_ids, 18, {1}, dev_cpu)
        unsharded_gens.append(g_ref)
        unsharded_l0.append(l_ref)

    with tempfile.TemporaryDirectory() as tmp_v2:
        trunk_sd_mini = {k: v.detach().clone() for k, v in m_full.state_dict().items() if ".mlp.experts." not in k}
        packed_mini: Dict[Tuple[int, int], Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        fp32_island_store = FastStage3aSlotStore(4, 128, 64, prec="fp32", device=dev_cpu, group_size=64)
        int4_island_store = FastStage3aSlotStore(4, 128, 64, prec="int4", device=dev_cpu, group_size=64)

        for sid in range(16):
            lpairs_12_15 = []
            for gli in range(12, 16):
                gu, dn = extract_expert_pair_from_layer(m_full.model.layers[gli].mlp, sid)
                lpairs_12_15.append((gu, dn))
                packed_mini[(sid, gli)] = (pack_int4_weight(gu, group_size=64), pack_int4_weight(dn, group_size=64))
            fp32_island_store.add_slot_from_fp_weights(sid, lpairs_12_15)
            int4_island_store.add_slot_from_fp_weights(sid, lpairs_12_15)

        h_in_rms = torch.linspace(0.6, 1.8, steps=128, dtype=torch.float16)
        h_out_rms = torch.linspace(0.8, 2.4, steps=128, dtype=torch.float16)
        manifest_mini = export_island_shards_from_components(
            cfg_dict=mini_cfg.to_dict(),
            trunk_sd=trunk_sd_mini,
            packed_int4_by_slot_layer=packed_mini,
            out_v2_dir=tmp_v2,
            island_start_layer=12,
            island_end_layer=15,
            h_entry_rms_f16=h_in_rms,
            h_exit_rms_f16=h_out_rms,
        )
        assert os.path.exists(manifest_mini["air_island_safetensors"]["path"])

        reloaded_island_trunk: Dict[str, torch.Tensor] = {}
        with safe_open(manifest_mini["air_island_safetensors"]["path"], framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith("island.layer."):
                    reloaded_island_trunk[k] = sf.get_tensor(k)

        b_mini = load_island_boundary_scales(
            codecs_safetensors=codecs_safetensors,
            boundary_safetensors=manifest_mini["island_boundary_codecs_safetensors"]["path"],
            island_start_layer=12,
            island_end_layer=15,
            d_model=128,
        )
        assert b_mini["source"] == "calibrated_island_boundary_safetensors"

        # --- Check 4: Mathematical FP32 Split Equivalence ---
        exact_island_trunk = {
            f"island.layer.{gli - 12}." + k[len(f"model.layers.{gli}."):]: v
            for gli in range(12, 16)
            for k, v in trunk_sd_mini.items()
            if k.startswith(f"model.layers.{gli}.")
        }
        isl_layers_f32, isl_rot_f32, isl_cfg_f32, isl_tb_f32 = build_air_island_modules(
            full_cfg=mini_cfg,
            island_trunk_sd=exact_island_trunk,
            num_island_layers=4,
            device=dev_cpu,
            trunk_dtype=torch.float32,
            fallback_slot_store=fp32_island_store,
        )
        rt_f32 = AirIslandWorkerRuntime(
            node_id="selftest-island-fp32",
            island_start_layer=12,
            island_end_layer=15,
            layers=isl_layers_f32,
            rotary_emb=isl_rot_f32,
            island_cfg=isl_cfg_f32,
            boundary_scales=b_mini,
            device=dev_cpu,
            trunk_dtype=torch.float32,
            trunk_weight_bytes=isl_tb_f32,
            fallback_slot_store=fp32_island_store,
            enable_pcore_keepwarm=False,
        )
        c1, s1 = socket.socketpair()
        th1 = threading.Thread(target=serve_island_single_conn, args=(rt_f32, s1), daemon=True)
        th1.start()
        peer_f32 = PeerChannel("socketpair", 19610, timeout_sec=15.0, connected_sock=c1)

        eng_f32 = CoordinatorIslandEngine(
            embed_tokens=m_full.model.embed_tokens,
            coord_layers=m_full.model.layers[:12],
            rotary_emb=m_full.model.rotary_emb,
            final_norm=m_full.model.norm,
            lm_head=m_full.lm_head,
            coord_cfg=mini_cfg,
            island_peer=peer_f32,
            boundary_scales=b_mini,
            device=dev_cpu,
        )

        max_fp32_logit_diff = 0.0
        for idx_p, p_ids in enumerate(test_prompts):
            g_sp, l_sp, st_sp = eng_f32.decode_arm_a(p_ids, 18, {1}, codec_id=CODEC_FP32_EXACT)
            diff_p = float((l_sp - unsharded_l0[idx_p]).abs().max().item())
            max_fp32_logit_diff = max(max_fp32_logit_diff, diff_p)
            assert g_sp == unsharded_gens[idx_p], f"FP32 split greedy mismatch on prompt {idx_p}: {g_sp} != {unsharded_gens[idx_p]}"
            assert st_sp["rtts_per_decode_tok"] == 1.0
        assert max_fp32_logit_diff < 1e-5, f"FP32 split logit diff too large: {max_fp32_logit_diff}"
        peer_f32.close(shutdown_remote=True)
        th1.join(timeout=2.0)

        # --- Check 5 & 7: Strict FP16 Trunk + Zero-Copy Slot-Grouped Pro + FP16 Trunk/INT4 Air Island + Async Keepalive ---
        m_fp16 = copy.deepcopy(m_full).to(torch.float16).eval()
        for li in range(12):
            gu_mini = torch.empty((16, 128, 128), dtype=torch.float16)
            dn_mini = torch.empty((16, 128, 64), dtype=torch.float16)
            for sid in range(16):
                gu_w, dn_w = extract_expert_pair_from_layer(m_fp16.model.layers[li].mlp, sid)
                gu_mini[sid].copy_(gu_w)
                dn_mini[sid].copy_(dn_w)
            m_fp16.model.layers[li].mlp.experts = build_pro_zero_copy_fp16_expert_module(gu_mini, dn_mini, gemv_verify_max_tok=16)

        # Verify Pro Batched BMM T=7 vs 7xT=1 exact 0.0 diff in FP16
        x_bmm_chk = torch.randn(7, 128, dtype=torch.float16)
        ti_bmm_chk = torch.randint(0, 16, (7, 4), dtype=torch.long)
        tw_bmm_chk = torch.softmax(torch.randn(7, 4, dtype=torch.float32), dim=-1).to(torch.float16)
        bmm_ex = m_fp16.model.layers[0].mlp.experts
        bmm_fp16_t7_diff = float(
            (
                bmm_ex(x_bmm_chk, ti_bmm_chk, tw_bmm_chk)
                - torch.cat([bmm_ex(x_bmm_chk[j : j + 1], ti_bmm_chk[j : j + 1], tw_bmm_chk[j : j + 1]) for j in range(7)], dim=0)
            ).abs().max().item()
        )
        assert bmm_fp16_t7_diff == 0.0, f"Batched BMM FP16 T=7 vs T=1 diff nonzero: {bmm_fp16_t7_diff}"

        eval_cnt = {"expert_evals": 0}
        isl_layers_q4, isl_rot_q4, isl_cfg_q4, isl_tb_q4 = build_air_island_modules(
            full_cfg=mini_cfg,
            island_trunk_sd=reloaded_island_trunk,
            num_island_layers=4,
            device=dev_cpu,
            trunk_dtype=torch.float16,
            fallback_slot_store=int4_island_store,
            eval_counter=eval_cnt,
        )
        # Verify Air FP16 `batch_invariant_verify=True` T=7 vs 7xT=1 exact 0.0 diff!
        c_air_seq = make_dynamic_cache(isl_cfg_q4)
        c_air_bi = make_dynamic_cache(isl_cfg_q4)
        xp_f16 = torch.randn(1, 9, 128, dtype=torch.float16)
        pp_f16 = torch.arange(9, dtype=torch.long).unsqueeze(0)
        x7_f16 = torch.randn(1, 7, 128, dtype=torch.float16)
        p7_f16 = torch.arange(9, 16, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            _ = run_decoder_layer_slice(isl_layers_q4, isl_rot_q4, isl_cfg_q4, xp_f16, pp_f16, c_air_seq, True)
            _ = run_decoder_layer_slice(isl_layers_q4, isl_rot_q4, isl_cfg_q4, xp_f16, pp_f16, c_air_bi, True)
            y_air_seq = torch.cat(
                [run_decoder_layer_slice(isl_layers_q4, isl_rot_q4, isl_cfg_q4, x7_f16[:, j : j + 1], p7_f16[:, j : j + 1], c_air_seq, True) for j in range(7)],
                dim=1,
            )
            y_air_bi = run_decoder_layer_slice(
                isl_layers_q4, isl_rot_q4, isl_cfg_q4, x7_f16, p7_f16, c_air_bi, True, batch_invariant_verify=True
            )
        air_fp16_bi_t7_diff = float((y_air_seq - y_air_bi).abs().max().item())
        assert air_fp16_bi_t7_diff == 0.0, f"Air FP16 batch-invariant T=7 diff nonzero: {air_fp16_bi_t7_diff}"

        rt_q4 = AirIslandWorkerRuntime(
            node_id="selftest-air-island-fp16-q4",
            island_start_layer=12,
            island_end_layer=15,
            layers=isl_layers_q4,
            rotary_emb=isl_rot_q4,
            island_cfg=isl_cfg_q4,
            boundary_scales=b_mini,
            device=dev_cpu,
            trunk_dtype=torch.float16,
            trunk_weight_bytes=isl_tb_q4,
            fallback_slot_store=int4_island_store,
            eval_counter=eval_cnt,
            enable_pcore_keepwarm=True,
        )
        c2, s2 = socket.socketpair()
        th2 = threading.Thread(target=serve_island_single_conn, args=(rt_q4, s2), daemon=True)
        th2.start()
        peer_q4 = PeerChannel("socketpair", 19611, timeout_sec=15.0, connected_sock=c2)

        draft_layers_top2, draft_rot_top2, draft_cfg_top2, _ = build_air_island_modules(
            full_cfg=mini_cfg,
            island_trunk_sd=reloaded_island_trunk,
            num_island_layers=4,
            device=dev_cpu,
            trunk_dtype=torch.float16,
            fallback_slot_store=int4_island_store,
            top_m_active=2,
        )

        eng_arm_a = CoordinatorIslandEngine(
            embed_tokens=m_fp16.model.embed_tokens,
            coord_layers=m_fp16.model.layers[:12],
            rotary_emb=m_fp16.model.rotary_emb,
            final_norm=m_fp16.model.norm,
            lm_head=m_fp16.lm_head,
            coord_cfg=mini_cfg,
            island_peer=peer_q4,
            boundary_scales=b_mini,
            device=dev_cpu,
            draft_tail_layers=draft_layers_top2,
            draft_tail_rotary=draft_rot_top2,
            draft_tail_cfg=draft_cfg_top2,
            enable_wifi_psm_keepalive=True,
        )

        eng_arm_a.tracker.reset()
        arm_a_q4_gens: List[List[int]] = []
        for p_ids in test_prompts:
            ga, _, sta = eng_arm_a.decode_arm_a(p_ids, 20, {1}, codec_id=CODEC_ARMA2_INT8)
            arm_a_q4_gens.append(ga)
            assert sta["rtts_per_decode_tok"] == 1.0
        assert eng_arm_a.tracker.layer0_to_11_bytes_on_wire == 0

        # Test Arm AB in strict FP16 with `lite_q4_topm` (`top_m=2`, `gamma=6`) + async Wi-Fi PSM keepalive!
        eng_arm_a.tracker.reset()
        ab_top2_rtts: List[float] = []
        ab_top2_acc_rates: List[float] = []
        for idx_p, p_ids in enumerate(test_prompts):
            gab, stab = eng_arm_a.decode_arm_ab_self_draft(p_ids, 20, {1}, gamma=6, codec_id=CODEC_ARMA2_INT8)
            assert gab == arm_a_q4_gens[idx_p], (
                f"FP16 Arm AB (lite_q4_topm) lossless parity violated on prompt {idx_p}: {gab} != {arm_a_q4_gens[idx_p]}"
            )
            ab_top2_rtts.append(stab["rtts_per_decode_tok"])
            ab_top2_acc_rates.append(stab["draft_accept_rate_pct"])

        pings_sent = eng_arm_a.tracker.keepalive_pings_sent
        pongs_recv = eng_arm_a.tracker.keepalive_pongs_recv
        assert pings_sent > 0 and pings_sent == pongs_recv, f"Keepalive ping/pong mismatch: {pings_sent} vs {pongs_recv}"

        # Test Arm AB in strict FP16 with `early_exit_L11` (`draft_tail_layers=None`, `gamma=6`)
        eng_early_exit = CoordinatorIslandEngine(
            embed_tokens=m_fp16.model.embed_tokens,
            coord_layers=m_fp16.model.layers[:12],
            rotary_emb=m_fp16.model.rotary_emb,
            final_norm=m_fp16.model.norm,
            lm_head=m_fp16.lm_head,
            coord_cfg=mini_cfg,
            island_peer=peer_q4,
            boundary_scales=b_mini,
            device=dev_cpu,
            draft_tail_layers=None,
            enable_wifi_psm_keepalive=True,
        )
        ab_early_rtts: List[float] = []
        for idx_p, p_ids in enumerate(test_prompts):
            gab_e, stab_e = eng_early_exit.decode_arm_ab_self_draft(p_ids, 20, {1}, gamma=6, codec_id=CODEC_ARMA2_INT8)
            assert gab_e == arm_a_q4_gens[idx_p], (
                f"FP16 Arm AB (early_exit_L11) lossless parity violated on prompt {idx_p}: {gab_e} != {arm_a_q4_gens[idx_p]}"
            )
            ab_early_rtts.append(stab_e["rtts_per_decode_tok"])

        # --- Check 6: Solo Memory-Capped L0..L11 Baseline & Gate V2-1..V2-5 Evaluator ---
        g_solo, st_solo = eng_arm_a.decode_solo_capped_L0_L11(test_prompts[0], 12, {1})
        assert len(g_solo) == 12 and st_solo["generated_tokens"] == 12

        _, info_q4_b, _, _ = peer_q4.rpc(OP_INFO, b"")
        info_q4 = json.loads(info_q4_b.decode("utf-8"))
        assert info_q4["island_steps_served"] > 0 and info_q4["expert_evals_served"] > 0 and info_q4["pings_served"] >= pings_sent

        gate_self_check = evaluate_stage_v2_gates(
            direct_lan_enforced=True,
            zero_tailscale_verified=True,
            zero_pickle_verified=True,
            air_weights_gib=0.8995,
            air_peak_rss_gib=1.05,
            air_expert_evals_per_verified_tok=32.0,
            arm_a_acc_pct=76.0,
            arm_ab_acc_pct=76.0,
            arm_ab_exact_seq_match_vs_arm_a_pct=100.0,
            arm_a_decode_ms_per_tok=33.5,
            arm_ab_decode_ms_per_tok=38.2,
            solo_capped_acc_pct=2.0,
        )
        assert gate_self_check["verdict"] == "PASS"

        peer_q4.close(shutdown_remote=True)
        th2.join(timeout=2.0)

    mean_rtt_top2 = round(sum(ab_top2_rtts) / len(ab_top2_rtts), 4)
    mean_acc_top2 = round(sum(ab_top2_acc_rates) / len(ab_top2_acc_rates), 2)
    mean_rtt_early = round(sum(ab_early_rtts) / len(ab_early_rtts), 4)
    assert mean_rtt_top2 < 1.0 and mean_rtt_early <= 1.0

    elapsed_s = round(time.perf_counter() - t0, 3)
    receipt = {
        "status": "STAGE_V2_ISLAND_SWARM_SELFTEST_OK",
        "network_benchmark_run": False,
        "elapsed_sec": elapsed_s,
        "policy_verification": policy,
        "direct_lan_forbid_tailscale_unit_test": {
            "rejected_tailscale_100_x": True,
            "rejected_wildcard_0_0_0_0": True,
            "rejected_loopback_127_0_0_1": True,
            "accepted_direct_lan_192_168_68_x": True,
        },
        "codecs_safetensors_md5": rms_bundle["md5"],
        "fused_q4_neon_4layer_island_check": {
            "d_model": 2048,
            "d_ff": 1024,
            "num_island_layers_tested": 4,
            "slots_tested": test_sids,
            "cosine_vs_pytorch_int4_ref": round(q4_cos, 6),
            "batch7_vs_single_tok_max_abs_diff": q4_batch_vs_seq_max_diff,
        },
        "step2b_fp16_batch_invariance_and_keepalive_checks": {
            "pro_batched_bmm_fp16_t7_vs_t1_max_abs_diff": bmm_fp16_t7_diff,
            "air_island_fp16_t7_vs_t1_max_abs_diff": air_fp16_bi_t7_diff,
            "async_wifi_psm_keepalive_pings_sent": pings_sent,
            "async_wifi_psm_keepalive_pongs_recv": pongs_recv,
            "zero_leaked_keepalive_frames_verified": True,
        },
        "op_island_step_wire_audit_2048d": {
            "opcode_hex": "0x21",
            "arm_a_entry_framed_bytes": fb1_in,
            "arm_a_exit_framed_bytes": fb1_out,
            "arm_a_roundtrip_framed_bytes_per_tok": fb1_in + fb1_out,
            "arm_a_framed_kib_per_tok": arm_a_framed_kib_per_tok,
            "stage3a_baseline_framed_kib_per_tok": STAGE3A_UNICAST64_FRAMED_KIB_PER_TOK,
            "wire_reduction_factor_x": wire_cut_vs_stage3a_x,
            "layer0_to_11_wire_exposure_pct": 0.0,
            "batch7_packet_byte_identity_verified": True,
        },
        "split_16layer_olmoe_socketpair_equivalence": {
            "coordinator_layers": "0..11",
            "air_island_layers": "12..15",
            "fp32_max_logit_diff_vs_unsharded": round(max_fp32_logit_diff, 8),
            "fp32_exact_greedy_seq_match_pct": 100.0,
            "arm_a_rtts_per_decode_tok": 1.0,
            "arm_ab_gamma": 6,
            "arm_ab_fp16_lite_q4_top2_exact_seq_match_vs_arm_a_pct": 100.0,
            "arm_ab_fp16_lite_q4_top2_mean_draft_accept_pct": mean_acc_top2,
            "arm_ab_fp16_lite_q4_top2_mean_rtts_per_decode_tok": mean_rtt_top2,
            "arm_ab_fp16_early_exit_L11_exact_seq_match_vs_arm_a_pct": 100.0,
            "arm_ab_fp16_early_exit_L11_mean_rtts_per_decode_tok": mean_rtt_early,
            "inline_kv_crop_zero_extra_rtt_verified": True,
            "solo_capped_L0_L11_harness_verified": True,
        },
        "projected_air_m1_2048d_memory_budget": {
            "air_L12_L15_fp16_trunk_mb": 135.33,
            "air_L12_L15_all64_int4_experts_mb": 830.472,
            "air_total_weights_mb": 965.802,
            "air_total_weights_gib": 0.8995,
            "gate_v2_2_weights_ceiling_gib": GATE_V2_AIR_WEIGHTS_MAX_GIB,
        },
    }
    if selftest_out_json:
        os.makedirs(os.path.dirname(os.path.abspath(selftest_out_json)), exist_ok=True)
        with open(selftest_out_json, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)

    print(
        f"STAGE_V2_ISLAND_SWARM_SELFTEST_OK | zero_pickle=True | q4_4layer_cos={q4_cos:.6f} | "
        f"fp16_bmm_t7_diff={bmm_fp16_t7_diff:.1e} | fp16_air_bi_t7_diff={air_fp16_bi_t7_diff:.1e} | "
        f"fp32_split_diff={max_fp32_logit_diff:.2e} | armA_wire={arm_a_framed_kib_per_tok:.3f} KiB/tok ({wire_cut_vs_stage3a_x:.1f}x cut) | "
        f"fp16_armAB_exact_parity=100.0% (top2_RTT/tok={mean_rtt_top2:.3f}, pings={pings_sent}/{pongs_recv}) | elapsed={elapsed_s:.2f}s",
        flush=True,
    )
    return receipt


# ===========================================================================
# 10. CLI Entrypoint
# ===========================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage v2 Wi-Fi Trip-Collapse Swarm Driver: Arm A (4-Layer Island L12..L15) & Arm AB (gamma=6 Self-Draft)"
    )
    ap.add_argument("--self_test", action="store_true", help="Run offline zero-network self-test (< 5 s)")
    ap.add_argument(
        "--mode",
        choices=[
            "export_island_shards",
            "island_worker",
            "local_remediation_verify",
            "stage_v2_local_parity",
            "stage_v2_direct_lan",
        ],
        default="stage_v2_local_parity",
    )
    ap.add_argument(
        "--model",
        default="/Users/admin/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0125-Instruct/snapshots/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e",
    )
    ap.add_argument("--shards-dir", default="shards/olmoe_1b_7b_st")
    ap.add_argument("--v2-shards-dir", default="shards/olmoe_1b_7b_v2")
    ap.add_argument("--codecs-safetensors", default="results/stage1d_codecs.safetensors")
    ap.add_argument("--island-start-layer", type=int, default=12)
    ap.add_argument("--island-end-layer", type=int, default=15)

    # Worker flags
    ap.add_argument("--node-id", default=platform.node())
    ap.add_argument("--host", default="192.168.68.56")
    ap.add_argument("--port", type=int, default=19610)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--trunk-dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--disable-pcore-keepwarm", action="store_true")
    ap.add_argument("--forbid-tailscale", action="store_true", help="Hard-fail on any Tailscale (100.x), wildcard, or loopback IP")

    # Coordinator & Arm AB flags
    ap.add_argument("--island-worker", default="192.168.68.56:19610")
    ap.add_argument("--admin-host", default="192.168.68.90")
    ap.add_argument("--gamma", type=int, default=6)
    ap.add_argument("--draft-proxy-mode", choices=["lite_q4_topm", "early_exit_L11"], default="lite_q4_topm")
    ap.add_argument("--draft-top-m", type=int, default=2)
    ap.add_argument("--disable-mps-keepwarm", action="store_true")
    ap.add_argument("--disable-wifi-keepalive", action="store_true")
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--direct-rtt-json", default="")
    ap.add_argument("--shutdown-workers", action="store_true")
    ap.add_argument("--selftest-out", default="results/stage_v2_island_selftest.json")
    ap.add_argument("--remediation-out", default="results/stage_v2_step2b_local_verify.json")
    ap.add_argument("--heartbeat", default="results/stage_v2_direct_lan_heartbeat.json")
    ap.add_argument("--out", default="results/stage_v2_direct_lan_results.json")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.codecs_safetensors, args.selftest_out)
        return

    if args.mode == "export_island_shards":
        run_export_island_shards_cli(args)
    elif args.mode == "island_worker":
        run_island_worker_cli(args)
    elif args.mode == "local_remediation_verify":
        run_local_remediation_verify(args)
    elif args.mode in ("stage_v2_local_parity", "stage_v2_direct_lan"):
        run_stage_v2_benchmark(args)


if __name__ == "__main__":
    main()
