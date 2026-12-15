#!/usr/bin/env python3
"""
run_stage3a_step1_profiler.py — Adjudication 24 Step 1 Non-RTT Latency Profiler & 3a-0 Isolated Codec Timer.

Strictly obeys Adjudication 24:
  - Zero draft tokens, zero speculative decoding, zero adaptive packet, zero training, zero box hot-join.
  - Zero new cross-Mac network benchmark: profiles where the 398-467 ms/token non-RTT Stage 3a Direct-LAN
    latency goes using real OLMoE-1B-7B decode routing traces exported via SafeTensors and replayed locally
    against instrumented Pro (M5 MPS coordinator + slots 16-63 INT4 worker) and Air (M1 CPU slots 0-15 INT4 worker).
  - Breaks down per token AND per layer (0..15):
      1. Air INT4 expert compute (decomposed into INT4 group-128 nibble dequant, FP16 MLP linear+SiLU, tensor index/copy)
      2. Pro coordinator compute (decomposed into pre-MoE trunk attention/norms/router, MPS<->CPU host staging + combine, final norm + lm_head; plus overlapped Pro INT4 worker slots 16-63 compute)
      3. Serialization / framing (RPC frame headers, assignment tables, dead/alive headers, packet header peeks)
      4. Codec encode / decode (armA2 INT8+gain 2,058 B batch pack/unpack in-situ across routed assignments)
      5. Python / RPC overhead (route-lock, slot lookup, ThreadPoolExecutor submit/join, Python TCP socket syscalls/loopback outside worker handle_frame)
      6. Waiting / idle (Pro coordinator blocked at 16-layer MoE barrier, Pro worker waiting idle for Air straggler, Air idle on 0-hit layers and during Pro trunk)
  - Runs 3a-0 isolated codec timing (`--mode 3a0_codec`): armA2 INT8+gain (2,058 B) encode/decode isolated on
    Pro and on Air, median/p95 across explicit batch sizes N=[1, 2, 6, 8, 16, 32, 128] (plus stdlib N=1 and FP16
    4,104 B framing comparison), zero network involved.
  - SafeTensors + JSON only, zero pickle, weights_only=True policy programmatically enforced, built-in progress
    (`step x/y`), <= 15 s heartbeat JSON, and per-stage wall-clock timings.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
import subprocess
import platform
import random
import socket
import struct
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from run_stage3a_armA2_lan import (
    ARMA2_FRAMED_BYTES_2048,
    FP16_FRAMED_BYTES_2048,
    FRAME_HEADER_BYTES,
    FRAME_HEADER_FMT,
    OLMOE_D_MODEL,
    OP_INFO,
    OP_MOE_ARMA2,
    OP_SHUTDOWN,
    FastStage3aSlotStore,
    PeerChannel,
    Stage3aHeartbeatMonitor,
    Stage3aWorkerRuntime,
    build_coordinator_from_safetensors,
    current_rss_mb,
    file_stat_md5,
    load_armA2_rms_scales_binary_safetensors,
    load_safetensors_slot_store,
    pack_armA2_batch_numpy,
    pack_armA2_single_stdlib,
    pack_fp16_batch_numpy,
    percentile,
    recv_frame,
    send_frame,
    serve_worker_tcp,
    unpack_armA2_batch_numpy,
    unpack_armA2_single_stdlib,
    unpack_fp16_batch_numpy,
)

# Accepted Stage 3a Direct-LAN Reference Numbers (results/stage3a_armA2_direct_lan_results.json)
STAGE3A_DIRECT_LAN_E2E_MEDIAN_MS = 590.240
STAGE3A_DIRECT_LAN_DECODE_MEDIAN_MS = 562.644
STAGE3A_DIRECT_LAN_HANDSHAKE_RTT_MEDIAN_MS = 7.685
STAGE3A_DIRECT_LAN_PRECHECK_RTT_MEDIAN_MS = 6.515
STAGE3A_DIRECT_LAN_16LAYER_ZERO_COMPUTE_RTT_FLOOR_MS = 122.960  # 16 * 7.685 ms

# Internal Profiler Opcode returning JSON micro-timings alongside binary MoE response
OP_MOE_ARMA2_PROFILED = 71


# ===========================================================================
# 0. Strict Zero-Pickle & weights_only=True AST Policy Verifier
# ===========================================================================

def verify_zero_pickle_and_weights_only_ast(source_path: str) -> Dict[str, Any]:
    """Verify module imports zero pickle modules and never calls torch.save or torch.load without weights_only=True."""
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
    if violations:
        raise RuntimeError(f"Zero-pickle / weights_only=True policy violation in {source_path}: {violations}")
    return {
        "path": source_path,
        "zero_pickle_verified": True,
        "weights_only_true_enforced": True,
        "safetensors_only": True,
        "violations": [],
    }


def _stats(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"min": 0.0, "median": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0}
    arr = [float(v) for v in vals]
    return {
        "min": round(min(arr), 4),
        "median": round(percentile(arr, 50.0), 4),
        "mean": round(sum(arr) / len(arr), 4),
        "p95": round(percentile(arr, 95.0), 4),
        "max": round(max(arr), 4),
    }


def _sync_if_mps(dev: Any) -> None:
    if getattr(dev, "type", str(dev)) == "mps":
        import torch
        torch.mps.synchronize()


# ===========================================================================
# 1. 3a-0 Isolated Codec Timing (`--mode 3a0_codec`, Zero Network Involved)
# ===========================================================================

def run_3a0_isolated_codec_timing(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Measure isolated armA2 (INT8 + 2B FP16 packet gain + 8B !HHBBH header = 2,058 B, d=2048)
    encode and decode latency on the local machine (Pro or Air), zero network involved.
    """
    import numpy as np

    policy = verify_zero_pickle_and_weights_only_ast(os.path.abspath(__file__))
    hb = Stage3aHeartbeatMonitor(args.heartbeat, total_steps=4, interval_sec=10.0)
    t_wall0 = time.time()
    rerun_cmd = f"{sys.executable} " + " ".join(sys.argv)

    hb.begin_stage("load_calibrated_scales", step_x=1, detail=f"loading calibrated armA2 RMS scales from {args.codecs_safetensors}")
    rms_bundle = load_armA2_rms_scales_binary_safetensors(args.codecs_safetensors, num_layers=16, d_model=OLMOE_D_MODEL)
    d = rms_bundle["d_model"]
    assert d == 2048

    np_disp_rms = [np.asarray(r, dtype=np.float32) for r in rms_bundle["disp_rms"]]
    np_inv_disp_rms = [1.0 / r for r in np_disp_rms]
    np_comb_rms = [np.asarray(r, dtype=np.float32) for r in rms_bundle["comb_rms"]]
    np_inv_comb_rms = [1.0 / r for r in np_comb_rms]

    rng = np.random.default_rng(20261213)
    batch_sizes = [1, 2, 6, 8, 16, 32, 128]
    n_warmup = int(args.codec_warmup)
    n_trials = int(args.codec_trials)

    hb.begin_stage(
        "benchmark_armA2_batch_numpy",
        step_x=2,
        detail=f"timing vectorized NumPy armA2 (2,058 B) encode/decode across batch sizes {batch_sizes} ({n_trials} trials each, zero network)",
    )
    batch_results: Dict[str, Any] = {}
    for b_sz in batch_sizes:
        # Realistic heavy-tailed MoE activation distribution scaled by calibrated layer RMS
        li = 7
        vecs_f32 = (rng.standard_normal((b_sz, d), dtype=np.float32) * np_disp_rms[li][None, :]).astype(np.float32)
        # Inject realistic outlier channel (~12x RMS)
        vecs_f32[:, 77] = 12.5 * np_disp_rms[li][77]
        req_ids = [1] * b_sz
        tok_pos = list(range(b_sz))
        exp_ids = [(k * 7) % 64 for k in range(b_sz)]

        # Warmup
        pkt_buf = b""
        for _ in range(n_warmup):
            pkt_buf = pack_armA2_batch_numpy(vecs_f32, np_inv_disp_rms[li], req_ids, tok_pos, li, exp_ids, is_combine=False)
            _ = unpack_armA2_batch_numpy(pkt_buf, 0, b_sz, d, np_disp_rms[li])
        assert len(pkt_buf) == b_sz * ARMA2_FRAMED_BYTES_2048

        enc_ms_list: List[float] = []
        dec_ms_list: List[float] = []
        rt_ms_list: List[float] = []
        for tr in range(n_trials):
            li_t = tr & 15
            t0 = time.perf_counter_ns()
            pkt_b = pack_armA2_batch_numpy(vecs_f32, np_inv_disp_rms[li_t], req_ids, tok_pos, li_t, exp_ids, is_combine=False)
            t1 = time.perf_counter_ns()
            rec = unpack_armA2_batch_numpy(pkt_b, 0, b_sz, d, np_disp_rms[li_t])
            t2 = time.perf_counter_ns()
            _ = rec.shape
            e_ms = (t1 - t0) / 1e6
            d_ms = (t2 - t1) / 1e6
            enc_ms_list.append(e_ms)
            dec_ms_list.append(d_ms)
            rt_ms_list.append(e_ms + d_ms)

        enc_s = _stats(enc_ms_list)
        dec_s = _stats(dec_ms_list)
        rt_s = _stats(rt_ms_list)
        batch_results[f"N={b_sz}"] = {
            "batch_packets": b_sz,
            "framed_bytes_total": b_sz * ARMA2_FRAMED_BYTES_2048,
            "role_in_swarm": {
                1: "single packet (1 expert or peer_dedup 1-token dispatch to 1 peer)",
                2: "expected Air 1-token combine / unicast64 dispatch per layer (16/64 * 8 = 2.0 slots)",
                6: "expected Pro 1-token combine / unicast64 dispatch per layer (48/64 * 8 = 6.0 slots)",
                8: "full 1-token single-layer top-8 unicast64 dispatch or combine",
                16: "full 1-token single-layer 8 dispatch + 8 combine (or B=2 multi-stream top-8)",
                32: "B=4 multi-stream top-8 per layer",
                128: "full 1-token 16-layer one-way (16 layers x 8 packets)",
            }.get(b_sz, f"{b_sz} packets"),
            "encode_ms": enc_s,
            "decode_ms": dec_s,
            "encode_plus_decode_ms": rt_s,
            "encode_us_per_packet_median": round((enc_s["median"] * 1000.0) / b_sz, 3),
            "decode_us_per_packet_median": round((dec_s["median"] * 1000.0) / b_sz, 3),
        }

    hb.begin_stage(
        "benchmark_full_token_16layer_and_fp16_control",
        step_x=3,
        detail="timing full 16-layer 1-token unicast64 (16 x [N=8 disp + N=8 comb] = 256 pkts, 514.5 KiB) & FP16 control",
    )
    # Full 16-layer 1-token isolated codec loop (exact Stage 3a coordinator + worker codec operations for 1 token):
    # Coordinator packs N=8 disp, Worker unpacks N=2 (Air) + N=6 (Pro), Worker packs N=2 + N=6 comb, Coordinator unpacks N=2 + N=6 comb
    x8 = (rng.standard_normal((8, d), dtype=np.float32) * 0.4).astype(np.float32)
    x2 = x8[:2].copy()
    x6 = x8[2:].copy()
    r2, t2_l, e2 = [1] * 2, [0, 0], [3, 11]
    r6, t6_l, e6 = [1] * 6, [0] * 6, [19, 24, 33, 41, 52, 60]

    tok_coord_enc_ms: List[float] = []
    tok_coord_dec_ms: List[float] = []
    tok_air_worker_codec_ms: List[float] = []
    tok_pro_worker_codec_ms: List[float] = []
    tok_total_critical_codec_ms: List[float] = []

    for tr in range(max(200, n_trials // 2)):
        c_enc = 0.0
        c_dec = 0.0
        a_cod = 0.0
        p_cod = 0.0
        for li in range(16):
            # Coordinator encode (Air N=2 + Pro N=6)
            t0 = time.perf_counter_ns()
            b_disp_a = pack_armA2_batch_numpy(x2, np_inv_disp_rms[li], r2, t2_l, li, e2, is_combine=False)
            b_disp_p = pack_armA2_batch_numpy(x6, np_inv_disp_rms[li], r6, t6_l, li, e6, is_combine=False)
            t1 = time.perf_counter_ns()
            c_enc += (t1 - t0) / 1e6

            # Air worker decode N=2 + encode N=2
            t2 = time.perf_counter_ns()
            u_a = unpack_armA2_batch_numpy(b_disp_a, 0, 2, d, np_disp_rms[li])
            b_comb_a = pack_armA2_batch_numpy(u_a, np_inv_comb_rms[li], r2, t2_l, li, e2, is_combine=True)
            t3 = time.perf_counter_ns()
            a_cod += (t3 - t2) / 1e6

            # Pro worker decode N=6 + encode N=6
            t4 = time.perf_counter_ns()
            u_p = unpack_armA2_batch_numpy(b_disp_p, 0, 6, d, np_disp_rms[li])
            b_comb_p = pack_armA2_batch_numpy(u_p, np_inv_comb_rms[li], r6, t6_l, li, e6, is_combine=True)
            t5 = time.perf_counter_ns()
            p_cod += (t5 - t4) / 1e6

            # Coordinator decode (Air N=2 + Pro N=6)
            t6 = time.perf_counter_ns()
            _ = unpack_armA2_batch_numpy(b_comb_a, 0, 2, d, np_comb_rms[li])
            _ = unpack_armA2_batch_numpy(b_comb_p, 0, 6, d, np_comb_rms[li])
            t7 = time.perf_counter_ns()
            c_dec += (t7 - t6) / 1e6

        if tr >= 20:
            tok_coord_enc_ms.append(c_enc)
            tok_coord_dec_ms.append(c_dec)
            tok_air_worker_codec_ms.append(a_cod)
            tok_pro_worker_codec_ms.append(p_cod)
            # On critical path, Air and Pro workers run concurrently; Air branch has N=2, Pro branch has N=6
            tok_total_critical_codec_ms.append(c_enc + max(a_cod, p_cod) + c_dec)

    # Also measure FP16 (4,104 B) framing pack/unpack at N=8 for reference, and stdlib single-packet N=1
    x8_f16 = x8.astype(np.float16)
    r8, t8_l, e8 = [1] * 8, [0] * 8, [3, 11, 19, 24, 33, 41, 52, 60]
    fp16_enc_n8: List[float] = []
    fp16_dec_n8: List[float] = []
    for _ in range(200):
        t0 = time.perf_counter_ns()
        bf = pack_fp16_batch_numpy(x8_f16, r8, t8_l, 0, e8, is_combine=False)
        t1 = time.perf_counter_ns()
        _ = unpack_fp16_batch_numpy(bf, 0, 8, d)
        t2 = time.perf_counter_ns()
        fp16_enc_n8.append((t1 - t0) / 1e6)
        fp16_dec_n8.append((t2 - t1) / 1e6)

    v1_list = x8[0].tolist()
    inv_r0_list = (1.0 / np_disp_rms[0]).tolist()
    r0_list = np_disp_rms[0].tolist()
    std_enc_n1: List[float] = []
    std_dec_n1: List[float] = []
    for _ in range(100):
        t0 = time.perf_counter_ns()
        bs = pack_armA2_single_stdlib(v1_list, inv_r0_list, 1, 0, 0, 3, is_combine=False)
        t1 = time.perf_counter_ns()
        _ = unpack_armA2_single_stdlib(bs, r0_list)
        t2 = time.perf_counter_ns()
        std_enc_n1.append((t1 - t0) / 1e6)
        std_dec_n1.append((t2 - t1) / 1e6)

    hb.begin_stage("save_3a0_codec_json", step_x=4, detail=f"saving 3a-0 isolated codec timing JSON to {args.out}")
    hb_final = hb.finish(status="completed", detail="3a0_isolated_codec_timing_complete")

    out = {
        "status": "ok",
        "experiment": "3a-0_isolated_codec_timing",
        "host_tag": args.host_tag,
        "host_node": platform.node(),
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "network_involved": False,
        "codec_name": "armA2_int8_perchannel_pktgain",
        "packet_spec": {
            "d_model": d,
            "header_fmt": FRAME_HEADER_FMT,
            "header_bytes": FRAME_HEADER_BYTES,
            "gain_bytes": 2,
            "payload_int8_bytes": d,
            "framed_packet_bytes": ARMA2_FRAMED_BYTES_2048,
            "fp16_reference_framed_bytes": FP16_FRAMED_BYTES_2048,
            "unicast64_packets_per_token": 256,
            "unicast64_framed_kib_per_token": 514.5,
        },
        "codecs_safetensors": {
            "path": args.codecs_safetensors,
            "size_bytes": rms_bundle["size_bytes"],
            "md5": rms_bundle["md5"],
        },
        "policy_verification": policy,
        "reproducibility": {
            "one_command_rerun": rerun_cmd,
            "warmup_iters_per_batch": n_warmup,
            "timed_trials_per_batch": n_trials,
            "elapsed_sec": round(time.time() - t_wall0 if "t_wall0" in locals() else hb_final["elapsed_sec"], 3),
            "stage_timings_sec": hb_final["stage_timings_sec"],
        },
        "production_vectorized_numpy_by_batch": batch_results,
        "full_16layer_1token_unicast64_equivalent_ms": {
            "description": "16 layers x (Coordinator encode [N=2 Air + N=6 Pro] + Worker decode/encode [N=2 Air || N=6 Pro] + Coordinator decode [N=2 Air + N=6 Pro]) = 256 packets (514.500 KiB)",
            "coordinator_dispatch_encode_16layers_ms": _stats(tok_coord_enc_ms),
            "coordinator_combine_decode_16layers_ms": _stats(tok_coord_dec_ms),
            "worker_air_shape_N2_decode_plus_encode_16layers_ms": _stats(tok_air_worker_codec_ms),
            "worker_pro_shape_N6_decode_plus_encode_16layers_ms": _stats(tok_pro_worker_codec_ms),
            "total_critical_path_codec_16layers_ms": _stats(tok_total_critical_codec_ms),
        },
        "reference_comparisons": {
            "fp16_4104B_batch_numpy_N8": {
                "batch_packets": 8,
                "framed_bytes_total": 8 * FP16_FRAMED_BYTES_2048,
                "encode_ms": _stats(fp16_enc_n8),
                "decode_ms": _stats(fp16_dec_n8),
            },
            "pure_python_stdlib_fallback_armA2_N1_not_used_in_stage3a_torch": {
                "batch_packets": 1,
                "framed_bytes_total": ARMA2_FRAMED_BYTES_2048,
                "encode_ms": _stats(std_enc_n1),
                "decode_ms": _stats(std_dec_n1),
            },
        },
        "heartbeat_final": hb_final,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[3A-0 CODEC SAVED] {args.out} | host={args.host_tag} | N=8 enc_med={batch_results['N=8']['encode_ms']['median']:.4f} ms, dec_med={batch_results['N=8']['decode_ms']['median']:.4f} ms | 16L tok_med={out['full_16layer_1token_unicast64_equivalent_ms']['total_critical_path_codec_16layers_ms']['median']:.4f} ms", flush=True)
    return out


# ===========================================================================
# 2. Instrumented Stage 3a Worker Subprocess for Exact Per-Layer Micro-Timing
# ===========================================================================

class InstrumentedStage3aWorkerRuntime(Stage3aWorkerRuntime):
    """
    Identical tensor/codec/framing math to Stage3aWorkerRuntime in run_stage3a_armA2_lan.py,
    with high-resolution perf_counter_ns() probes around every sub-stage of handle_frame:
      - framing_parse_ms (request header, assignment table, packet header tok_pos peeks)
      - codec_decode_ms (unpack_armA2_batch_numpy)
      - expert_tensor_index_ms (from_numpy, index_select, u_out alloc)
      - expert_int4_dequant_ms (_dequant_entry_torch for gu_w [2048,2048] and dn_w [2048,1024])
      - expert_mlp_linear_silu_ms (F.linear gate/up + silu + F.linear down)
      - expert_output_copy_ms (index_copy_ + .detach().cpu().numpy())
      - codec_encode_ms (pack_armA2_batch_numpy)
      - framing_pack_ms (dead/alive headers + payload concatenation)
    """

    def handle_frame(self, op: int, payload: bytes) -> Tuple[int, bytes, bool]:
        if op != OP_MOE_ARMA2_PROFILED:
            return super().handle_frame(op, payload)

        import numpy as np
        import torch
        import torch.nn.functional as F

        t_f0 = time.perf_counter_ns()
        li, framing_flag, n_disp, n_a = struct.unpack("!BBHH", payload[:6])
        _ = framing_flag
        off = 6
        disp_ix_l: List[int] = []
        slot_ids: List[int] = []
        req_ids: List[int] = []
        for _ in range(n_a):
            d_ix, sid, rid = struct.unpack("!HBH", payload[off : off + 5])
            disp_ix_l.append(d_ix)
            slot_ids.append(sid)
            req_ids.append(rid)
            off += 5

        d = self.d_model
        pkt_len = FRAME_HEADER_BYTES + 2 + d
        tok_pos_by_disp: List[int] = []
        for p_i in range(n_disp):
            p_off = off + p_i * pkt_len
            _, t_pos, _, _, _ = struct.unpack(FRAME_HEADER_FMT, payload[p_off : p_off + FRAME_HEADER_BYTES])
            tok_pos_by_disp.append(t_pos)
        tok_pos_assign = [tok_pos_by_disp[ix] for ix in disp_ix_l]
        t_f1 = time.perf_counter_ns()

        # Dispatch Codec Decode
        x_hat = unpack_armA2_batch_numpy(payload, off, n_disp, d, self._np_disp_rms[li])
        t_c1 = time.perf_counter_ns()

        with self.state_lock:
            killed_snap = set(self.killed_slots)
            active_snap = set(self.active_slots)

        alive_pos_ix: List[int] = []
        dead_pos_ix: List[int] = []
        for a_i, sid in enumerate(slot_ids):
            if sid in killed_snap or sid not in active_snap:
                dead_pos_ix.append(a_i)
            else:
                alive_pos_ix.append(a_i)

        alive_req = [req_ids[i] for i in alive_pos_ix]
        alive_tokp = [tok_pos_assign[i] for i in alive_pos_ix]
        alive_sids = [slot_ids[i] for i in alive_pos_ix]

        t_idx_ns = 0
        t_deq_ns = 0
        t_mlp_ns = 0
        t_out_ns = 0

        st = self.torch_slot_store
        assert st is not None, "InstrumentedStage3aWorkerRuntime requires torch_slot_store"
        dev = st.device
        is_mps = (getattr(dev, "type", str(dev)) == "mps")

        if alive_pos_ix:
            t_e0 = time.perf_counter_ns()
            comp_dt = torch.float32 if st.prec == "fp32" else torch.float16
            x_t = torch.from_numpy(x_hat).to(device=dev, dtype=comp_dt)
            u_out = torch.empty((len(alive_pos_ix), d), dtype=torch.float32, device=dev)
            by_slot: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
            for out_row_i, orig_a_i in enumerate(alive_pos_ix):
                by_slot[slot_ids[orig_a_i]].append((out_row_i, disp_ix_l[orig_a_i]))
            t_idx_ns += time.perf_counter_ns() - t_e0

            if not is_mps:
                # CPU (air-m1): synchronous execution, so per-expert perf_counter_ns() has zero observer overhead
                with torch.no_grad():
                    for sid, pairs in by_slot.items():
                        ti0 = time.perf_counter_ns()
                        out_ix = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=dev)
                        in_ix = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=dev)
                        x_sub = x_t.index_select(0, in_ix)
                        ti1 = time.perf_counter_ns()
                        t_idx_ns += ti1 - ti0

                        gu_w, dn_w = st.get_weights(li, sid, comp_dt)
                        ti2 = time.perf_counter_ns()
                        t_deq_ns += ti2 - ti1

                        gate, up = F.linear(x_sub, gu_w).chunk(2, dim=-1)
                        u_sub = F.linear(F.silu(gate) * up, dn_w).float()
                        ti3 = time.perf_counter_ns()
                        t_mlp_ns += ti3 - ti2

                        u_out.index_copy_(0, out_ix, u_sub)
                        ti4 = time.perf_counter_ns()
                        t_out_ns += ti4 - ti3

                to0 = time.perf_counter_ns()
                u_np = u_out.detach().cpu().numpy()
                to1 = time.perf_counter_ns()
                t_out_ns += to1 - to0
            else:
                # MPS (pro-m5-w1): preserve production pipelined Metal command stream without artificial per-expert sync stalls;
                # u_out.detach().cpu().numpy() synchronizes once at the end of the layer identically to Stage3aWorkerRuntime!
                tm0 = time.perf_counter_ns()
                with torch.no_grad():
                    for sid, pairs in by_slot.items():
                        out_ix = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=dev)
                        in_ix = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=dev)
                        x_sub = x_t.index_select(0, in_ix)
                        gu_w, dn_w = st.get_weights(li, sid, comp_dt)
                        gate, up = F.linear(x_sub, gu_w).chunk(2, dim=-1)
                        u_sub = F.linear(F.silu(gate) * up, dn_w).float()
                        u_out.index_copy_(0, out_ix, u_sub)
                u_np = u_out.detach().cpu().numpy()
                tm1 = time.perf_counter_ns()
                # Attribute pipelined MPS expert execution cleanly without artificial sync inflation
                t_mlp_ns += (tm1 - tm0)
        else:
            u_np = np.zeros((0, d), dtype=np.float32)

        with self.state_lock:
            self.assignments_served += len(alive_pos_ix)

        # Combine Codec Encode
        tc2_0 = time.perf_counter_ns()
        if alive_pos_ix:
            comb_pkts = pack_armA2_batch_numpy(
                u_np, self._np_inv_comb_rms[li], alive_req, alive_tokp, li, alive_sids, is_combine=True
            )
        else:
            comb_pkts = b""
        tc2_1 = time.perf_counter_ns()

        # Reply Framing Pack
        tf2_0 = time.perf_counter_ns()
        dead_hdr = struct.pack("!HH", len(dead_pos_ix), len(alive_pos_ix))
        dead_bytes = struct.pack(f"!{len(dead_pos_ix)}H", *dead_pos_ix) if dead_pos_ix else b""
        alive_bytes = struct.pack(f"!{len(alive_pos_ix)}H", *alive_pos_ix) if alive_pos_ix else b""
        moe_rep = dead_hdr + dead_bytes + alive_bytes + comb_pkts
        tf2_1 = time.perf_counter_ns()

        prof = {
            "n_assigns": len(alive_pos_ix),
            "n_unique_slots": len(set(alive_sids)),
            "w_framing_parse_ms": (t_f1 - t_f0) / 1e6,
            "w_codec_decode_ms": (t_c1 - t_f1) / 1e6,
            "w_expert_index_ms": t_idx_ns / 1e6,
            "w_expert_int4_dequant_ms": t_deq_ns / 1e6,
            "w_expert_mlp_ms": t_mlp_ns / 1e6,
            "w_expert_output_copy_ms": t_out_ns / 1e6,
            "w_expert_total_ms": (t_idx_ns + t_deq_ns + t_mlp_ns + t_out_ns) / 1e6,
            "w_codec_encode_ms": (tc2_1 - tc2_0) / 1e6,
            "w_framing_pack_ms": (tf2_1 - tf2_0) / 1e6,
            "w_handle_frame_total_ms": (tf2_1 - t_f0) / 1e6,
        }
        prof_b = json.dumps(prof).encode("utf-8")
        wrapped = struct.pack("!I", len(prof_b)) + prof_b + moe_rep
        return OP_MOE_ARMA2_PROFILED, wrapped, False


class _JsonPortWriter:
    def __init__(self, path: str) -> None:
        self.path = path

    def put(self, actual_port: int) -> None:
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"port": int(actual_port)}, f)
        os.replace(tmp, self.path)


def run_instrumented_worker_cli(args: argparse.Namespace) -> None:
    from run_stage3a_armA2_lan import parse_slot_spec

    slot_ids = parse_slot_spec(args.worker_slots, num_experts=64)
    rms_bundle = load_armA2_rms_scales_binary_safetensors(args.codecs_safetensors)
    store = load_safetensors_slot_store(
        args.shards_dir, slot_ids, "int4", args.device, model_snapshot="", slots_subset_file=args.slots_file
    )
    rt = InstrumentedStage3aWorkerRuntime(
        node_id=args.host_tag,
        num_layers=rms_bundle["num_layers"],
        d_model=rms_bundle["d_model"],
        rms_bundle=rms_bundle,
        torch_slot_store=store,
        prec="int4",
        device_str=str(store.device),
    )
    serve_worker_tcp(rt, host="127.0.0.1", port=0, ready_queue=_JsonPortWriter(args.port_json))


def replay_trace_against_local_worker(
    slot_ids: Sequence[int],
    node_id: str,
    shards_dir: str,
    slots_file: str,
    codecs_safetensors: str,
    device_str: str,
    hidden_f32: Any,       # np.ndarray [N_tok, 16, 2048] float32
    topk_idx_i32: Any,     # np.ndarray [N_tok, 16, 8] int32
    topk_wt_f32: Any,      # np.ndarray [N_tok, 16, 8] float32
    hb: Stage3aHeartbeatMonitor,
    stage_name: str,
    step_x: int,
    inter_layer_sleep_ms: float = 0.0,
) -> List[List[Dict[str, float]]]:
    """
    Spawn an isolated localhost worker subprocess via subprocess.Popen (zero SemLock, zero pickle)
    holding `slot_ids` with default PyTorch threading identical to Stage 3a `run_worker_daemon`,
    replay all [N_tok, 16] layer calls over localhost TCP through a ThreadPoolExecutor, and shut
    down the subprocess cleanly via OP_SHUTDOWN before returning.
    """
    import numpy as np

    rms_bundle = load_armA2_rms_scales_binary_safetensors(codecs_safetensors)
    np_inv_disp_rms = [1.0 / np.asarray(r, dtype=np.float32) for r in rms_bundle["disp_rms"]]
    np_comb_rms = [np.asarray(r, dtype=np.float32) for r in rms_bundle["comb_rms"]]
    slot_set = set(int(s) for s in slot_ids)
    d = rms_bundle["d_model"]
    n_tok, n_layers, _ = hidden_f32.shape

    slot_spec = f"{min(slot_ids)}-{max(slot_ids)}"
    tmp_dir = tempfile.mkdtemp(prefix="s3a_step1_port_")
    port_json = os.path.join(tmp_dir, "worker_port.json")
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--mode", "instrumented_worker",
        "--host-tag", node_id,
        "--worker-slots", slot_spec,
        "--shards-dir", shards_dir,
        "--codecs-safetensors", codecs_safetensors,
        "--device", device_str,
        "--port-json", port_json,
    ]
    if slots_file:
        cmd.extend(["--slots-file", slots_file])

    proc = subprocess.Popen(cmd)
    pool = ThreadPoolExecutor(max_workers=4)
    pch: Optional[PeerChannel] = None
    try:
        t_w0 = time.time()
        port = 0
        while time.time() - t_w0 < 180.0:
            if proc.poll() is not None:
                raise RuntimeError(f"Instrumented worker {node_id} exited prematurely with rc={proc.returncode}")
            if os.path.exists(port_json):
                port = int(json.loads(open(port_json, "r", encoding="utf-8").read())["port"])
                break
            time.sleep(0.05)
        if port <= 0:
            raise TimeoutError(f"Timed out waiting for instrumented worker {node_id} port_json")
        pch = PeerChannel("127.0.0.1", port, timeout_sec=60.0)
        _, ib, _, _ = pch.rpc(OP_INFO, b"")
        w_info = json.loads(ib.decode("utf-8"))
        hb.begin_stage(
            stage_name,
            step_x=step_x,
            detail=f"profiling {node_id} ({w_info['device']}, {w_info['n_slots']} INT4 slots) across {n_tok} tokens x {n_layers} layers",
        )

        # Warmup 4 tokens x 16 layers so JIT/allocators settle
        for wt_i in range(min(4, n_tok)):
            for li in range(n_layers):
                s_row = [int(s) for s in topk_idx_i32[wt_i, li] if int(s) in slot_set]
                if not s_row:
                    continue
                n_d = len(s_row)
                x_sub = np.repeat(hidden_f32[wt_i, li : li + 1], n_d, axis=0)
                db = pack_armA2_batch_numpy(x_sub, np_inv_disp_rms[li], [1] * n_d, [0] * n_d, li, s_row, is_combine=False)
                hdr = struct.pack("!BBHH", li, 0, n_d, n_d)
                tbl = b"".join(struct.pack("!HBH", i, s_row[i], 1) for i in range(n_d))
                pch.rpc(OP_MOE_ARMA2_PROFILED, hdr + tbl + db)

        records: List[List[Dict[str, float]]] = []
        for ti in range(n_tok):
            tok_layers: List[Dict[str, float]] = []
            for li in range(n_layers):
                if inter_layer_sleep_ms > 0.0:
                    # Simulate Wi-Fi inter-layer idle pause strictly OUTSIDE all timers to measure real CPU/MPS DVFS state
                    time.sleep(inter_layer_sleep_ms / 1000.0)
                t_r0 = time.perf_counter_ns()
                r_slots = [int(s) for s in topk_idx_i32[ti, li]]
                r_wts = [float(w) for w in topk_wt_f32[ti, li]]
                hit_slots: List[int] = []
                hit_wts: List[float] = []
                for s, w in zip(r_slots, r_wts):
                    if s in slot_set:
                        hit_slots.append(s)
                        hit_wts.append(w)
                t_route_ns = time.perf_counter_ns() - t_r0

                if not hit_slots:
                    tok_layers.append({
                        "active_rpc": 0.0,
                        "n_assigns": 0.0,
                        "n_unique_slots": 0.0,
                        "c_route_lookup_ms": t_route_ns / 1e6,
                        "c_codec_encode_ms": 0.0,
                        "c_framing_pack_ms": 0.0,
                        "c_framing_unpack_ms": 0.0,
                        "c_codec_decode_ms": 0.0,
                        "python_rpc_overhead_ms": t_route_ns / 1e6,
                        "w_framing_parse_ms": 0.0,
                        "w_codec_decode_ms": 0.0,
                        "w_expert_index_ms": 0.0,
                        "w_expert_int4_dequant_ms": 0.0,
                        "w_expert_mlp_ms": 0.0,
                        "w_expert_output_copy_ms": 0.0,
                        "w_expert_total_ms": 0.0,
                        "w_codec_encode_ms": 0.0,
                        "w_framing_pack_ms": 0.0,
                        "w_handle_frame_total_ms": 0.0,
                        "branch_total_non_rtt_ms": t_route_ns / 1e6,
                    })
                    continue

                def _call_one() -> Dict[str, float]:
                    n_d = len(hit_slots)
                    tc0 = time.perf_counter_ns()
                    x_sub = np.repeat(hidden_f32[ti, li : li + 1], n_d, axis=0)
                    r_ids = [1] * n_d
                    d_tix = [0] * n_d
                    disp_b = pack_armA2_batch_numpy(
                        x_sub, np_inv_disp_rms[li], r_ids, d_tix, li, hit_slots, is_combine=False
                    )
                    tc1 = time.perf_counter_ns()

                    tf0 = tc1
                    hdr = struct.pack("!BBHH", li, 0, n_d, n_d)
                    tbl = b"".join(struct.pack("!HBH", ix, hit_slots[ix], 1) for ix in range(n_d))
                    req_payload = hdr + tbl + disp_b
                    tf1 = time.perf_counter_ns()

                    assert pch is not None
                    _, rep_wrapped, _, _ = pch.rpc(OP_MOE_ARMA2_PROFILED, req_payload)
                    trpc1 = time.perf_counter_ns()

                    # Unwrap profiler JSON header (subtracted from timing!)
                    j_len = struct.unpack("!I", rep_wrapped[:4])[0]
                    w_prof = json.loads(rep_wrapped[4 : 4 + j_len].decode("utf-8"))
                    rep = rep_wrapped[4 + j_len :]

                    tf2 = time.perf_counter_ns()
                    n_dead, n_alive = struct.unpack("!HH", rep[:4])
                    off_r = 4 + 2 * n_dead
                    alive_pos = struct.unpack(f"!{n_alive}H", rep[off_r : off_r + 2 * n_alive]) if n_alive > 0 else ()
                    off_r += 2 * n_alive
                    _ = [hit_wts[int(ix)] for ix in alive_pos]
                    tf3 = time.perf_counter_ns()

                    u_mat = unpack_armA2_batch_numpy(rep, off_r, n_alive, d, np_comb_rms[li])
                    _ = u_mat.shape
                    tc3 = time.perf_counter_ns()

                    rpc_wall_ms = (trpc1 - tf1) / 1e6
                    sock_only_ms = max(0.0, rpc_wall_ms - float(w_prof["w_handle_frame_total_ms"]))
                    return {
                        "c_codec_encode_ms": (tc1 - tc0) / 1e6,
                        "c_framing_pack_ms": (tf1 - tf0) / 1e6,
                        "c_framing_unpack_ms": (tf3 - tf2) / 1e6,
                        "c_codec_decode_ms": (tc3 - tf3) / 1e6,
                        "sock_rpc_ms": sock_only_ms,
                        **w_prof,
                    }

                t_sub0 = time.perf_counter_ns()
                fut = pool.submit(_call_one)
                res_d = fut.result()
                t_sub1 = time.perf_counter_ns()

                # ThreadPool submit/join overhead = outer wall - inner measured pieces - JSON unwrap (~negligible)
                inner_sum = (
                    res_d["c_codec_encode_ms"]
                    + res_d["c_framing_pack_ms"]
                    + res_d["sock_rpc_ms"]
                    + res_d["w_handle_frame_total_ms"]
                    + res_d["c_framing_unpack_ms"]
                    + res_d["c_codec_decode_ms"]
                )
                tp_ovh_ms = max(0.0, ((t_sub1 - t_sub0) / 1e6) - inner_sum)
                py_rpc_ms = (t_route_ns / 1e6) + tp_ovh_ms + res_d["sock_rpc_ms"]
                branch_tot_ms = (
                    res_d["c_codec_encode_ms"]
                    + res_d["c_framing_pack_ms"]
                    + py_rpc_ms
                    + res_d["w_handle_frame_total_ms"]
                    + res_d["c_framing_unpack_ms"]
                    + res_d["c_codec_decode_ms"]
                )
                tok_layers.append({
                    "active_rpc": 1.0,
                    "n_assigns": float(res_d["n_assigns"]),
                    "n_unique_slots": float(res_d["n_unique_slots"]),
                    "c_route_lookup_ms": t_route_ns / 1e6,
                    "c_codec_encode_ms": res_d["c_codec_encode_ms"],
                    "c_framing_pack_ms": res_d["c_framing_pack_ms"],
                    "c_framing_unpack_ms": res_d["c_framing_unpack_ms"],
                    "c_codec_decode_ms": res_d["c_codec_decode_ms"],
                    "python_rpc_overhead_ms": py_rpc_ms,
                    "w_framing_parse_ms": float(res_d["w_framing_parse_ms"]),
                    "w_codec_decode_ms": float(res_d["w_codec_decode_ms"]),
                    "w_expert_index_ms": float(res_d["w_expert_index_ms"]),
                    "w_expert_int4_dequant_ms": float(res_d["w_expert_int4_dequant_ms"]),
                    "w_expert_mlp_ms": float(res_d["w_expert_mlp_ms"]),
                    "w_expert_output_copy_ms": float(res_d["w_expert_output_copy_ms"]),
                    "w_expert_total_ms": float(res_d["w_expert_total_ms"]),
                    "w_codec_encode_ms": float(res_d["w_codec_encode_ms"]),
                    "w_framing_pack_ms": float(res_d["w_framing_pack_ms"]),
                    "w_handle_frame_total_ms": float(res_d["w_handle_frame_total_ms"]),
                    "branch_total_non_rtt_ms": branch_tot_ms,
                })
            records.append(tok_layers)
            if (ti + 1) % 16 == 0 or (ti + 1) == n_tok:
                med_b = percentile([sum(r["branch_total_non_rtt_ms"] for r in tl) for tl in records], 50.0)
                med_e = percentile([sum(r["w_expert_total_ms"] for r in tl) for tl in records], 50.0)
                hb.update(
                    detail=f"{node_id}: {ti + 1}/{n_tok} tokens | branch_med={med_b:.2f} ms/tok | expert_med={med_e:.2f} ms/tok"
                )
        return records
    finally:
        pool.shutdown(wait=True)
        if pch is not None:
            pch.close(shutdown_remote=True)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)
        try:
            if os.path.exists(port_json):
                os.remove(port_json)
            os.rmdir(tmp_dir)
        except Exception:
            pass


# ===========================================================================
# 3. Pro Step 1 Mode (`--mode step1_pro_trace_and_profile`)
# ===========================================================================

def run_step1_pro_trace_and_profile(args: argparse.Namespace) -> Dict[str, Any]:
    """
    On pro-m5 (M5 MPS):
      1. Load coordinator_trunk_fp16.safetensors (MPS) and all 64 INT4 slots locally (zero network).
      2. Run deterministic greedy decode across `n_prompts` x `decode_tokens_per_prompt` (= 64 decode tokens),
         explicitly synchronizing MPS around pre-MoE trunk (norms + attention + router), MPS<->CPU MoE host
         staging + weighted combine, and final norm + lm_head.
      3. Export exact [64, 16, 2048] hidden states + top-8 routing trace to SafeTensors (`--trace-safetensors`).
      4. Profile Pro's own worker branch (`slots 16-63`, `prec=int4`, `device=mps`) on localhost loopback
         across all 64 x 16 layer calls.
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import save_file as safetensors_save_file
    from transformers import DynamicCache
    from olmoe_swarm import (
        format_prompt_ids,
        get_50_benchmark_prompts,
        select_device,
    )

    policy = verify_zero_pickle_and_weights_only_ast(os.path.abspath(__file__))
    hb = Stage3aHeartbeatMonitor(args.heartbeat, total_steps=7, interval_sec=10.0)
    gap_ms = float(args.barrier_idle_gap_ms)
    rerun_cmd = f"{sys.executable} " + " ".join(sys.argv)

    hb.begin_stage("load_pro_coordinator_and_local_64slots", step_x=1, detail="loading coordinator trunk + 64 INT4 slots from safetensors on pro-m5")
    dev = select_device(args.device)
    coord_model, cfg, tok = build_coordinator_from_safetensors(args.shards_dir, args.device)
    all_slots_store = load_safetensors_slot_store(args.shards_dir, list(range(64)), "int4", args.device)
    rms_bundle = load_armA2_rms_scales_binary_safetensors(args.codecs_safetensors)
    np_inv_disp_rms = [1.0 / np.asarray(r, dtype=np.float32) for r in rms_bundle["disp_rms"]]
    np_comb_rms = [np.asarray(r, dtype=np.float32) for r in rms_bundle["comb_rms"]]
    np_inv_comb_rms = [1.0 / np.asarray(r, dtype=np.float32) for r in rms_bundle["comb_rms"]]

    n_layers = int(cfg.num_hidden_layers)
    d_model = int(cfg.hidden_size)

    # Current token instrumentation state
    recording_active = False
    cur_layer_pre_moe_ms: List[float] = [0.0] * n_layers
    cur_layer_d2h_ms: List[float] = [0.0] * n_layers
    cur_layer_combine_h2d_ms: List[float] = [0.0] * n_layers
    cur_hidden_rows: List[Any] = [None] * n_layers
    cur_topk_idx: List[Any] = [None] * n_layers
    cur_topk_wt: List[Any] = [None] * n_layers
    stage_ts = {"last_end_ns": 0}

    class _LocalTracingExpertsProxy(nn.Module):
        def __init__(self, li: int):
            super().__init__()
            self.li = li

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            li = self.li
            T_cur, d_cur = hidden_states.shape
            orig_dt = hidden_states.dtype

            if recording_active and T_cur == 1:
                _sync_if_mps(dev)
                t_pre_end = time.perf_counter_ns()
                cur_layer_pre_moe_ms[li] = (t_pre_end - stage_ts["last_end_ns"]) / 1e6

                # Exact Coordinator D2H staging performed by Stage3aArmA2Dispatcher.dispatch_layer_torch
                td0 = time.perf_counter_ns()
                idx_np = top_k_index.detach().cpu().numpy()
                wt_np = top_k_weights.detach().float().cpu().numpy()
                x_np_f32 = hidden_states.detach().float().cpu().numpy()
                td1 = time.perf_counter_ns()
                cur_layer_d2h_ms[li] = (td1 - td0) / 1e6

                cur_hidden_rows[li] = x_np_f32[0].copy()
                cur_topk_idx[li] = idx_np[0].astype(np.int32).copy()
                cur_topk_wt[li] = wt_np[0].astype(np.float32).copy()
            else:
                idx_np = top_k_index.detach().cpu().numpy()
                wt_np = top_k_weights.detach().float().cpu().numpy()
                x_np_f32 = hidden_states.detach().float().cpu().numpy()

            # Execute exact armA2 round-trip + INT4 expert math so trajectory matches Stage 3a armA2 INT4 swarm!
            r_ids = [1] * (T_cur * 8)
            t_ix = [ti_i for ti_i in range(T_cur) for _ in range(8)]
            e_ids = [int(s) for ti_i in range(T_cur) for s in idx_np[ti_i]]
            x_rep = np.repeat(x_np_f32, 8, axis=0)
            disp_b = pack_armA2_batch_numpy(x_rep, np_inv_disp_rms[li], r_ids, t_ix, li, e_ids, is_combine=False)
            x_hat = unpack_armA2_batch_numpy(disp_b, 0, T_cur * 8, d_cur, np.asarray(rms_bundle["disp_rms"][li], dtype=np.float32))

            comp_dt = torch.float16
            x_t = torch.from_numpy(x_hat).to(device=dev, dtype=comp_dt)
            u_out = torch.empty((T_cur * 8, d_cur), dtype=torch.float32, device=dev)
            by_s: Dict[int, List[int]] = defaultdict(list)
            for row_i, sid in enumerate(e_ids):
                by_s[sid].append(row_i)
            with torch.no_grad():
                for sid, r_list in by_s.items():
                    rix = torch.tensor(r_list, dtype=torch.long, device=dev)
                    gu_w, dn_w = all_slots_store.get_weights(li, sid, comp_dt)
                    gate, up = F.linear(x_t.index_select(0, rix), gu_w).chunk(2, dim=-1)
                    u_sub = F.linear(F.silu(gate) * up, dn_w).float()
                    u_out.index_copy_(0, rix, u_sub)
            u_np = u_out.detach().cpu().numpy()
            comb_b = pack_armA2_batch_numpy(u_np, np_inv_comb_rms[li], r_ids, t_ix, li, e_ids, is_combine=True)
            u_hat = unpack_armA2_batch_numpy(comb_b, 0, T_cur * 8, d_cur, np_comb_rms[li])

            if recording_active and T_cur == 1:
                if stage_ts.get("sleep_gap_ms", 0.0) > 0.0:
                    # Strictly outside both D2H and combine/H2D/pre-MoE timers!
                    time.sleep(float(stage_ts["sleep_gap_ms"]) / 1000.0)
                tc0 = time.perf_counter_ns()
                y_acc = np.zeros((T_cur, d_cur), dtype=np.float32)
                w_col = np.asarray([float(w) for w in wt_np[0]], dtype=np.float32)[:, None]
                np.add.at(y_acc, np.zeros(8, dtype=np.int64), u_hat * w_col)
                y_t = torch.from_numpy(y_acc).to(device=dev, dtype=orig_dt)
                _sync_if_mps(dev)
                tc1 = time.perf_counter_ns()
                cur_layer_combine_h2d_ms[li] = (tc1 - tc0) / 1e6
                stage_ts["last_end_ns"] = time.perf_counter_ns()
                return y_t

            y_acc = np.zeros((T_cur, d_cur), dtype=np.float32)
            w_flat = wt_np.reshape(-1).astype(np.float32)[:, None]
            np.add.at(y_acc, np.asarray(t_ix, dtype=np.int64), u_hat * w_flat)
            return torch.from_numpy(y_acc).to(device=dev, dtype=orig_dt)

    for li, lay in enumerate(coord_model.model.layers):
        lay.mlp.experts = _LocalTracingExpertsProxy(li)

    prompts = get_50_benchmark_prompts()
    n_p = int(args.n_prompts)
    toks_per_p = int(args.decode_tokens_per_prompt)
    total_target_toks = n_p * toks_per_p

    hb.begin_stage(
        "capture_pro_coordinator_compute_and_routing_trace",
        step_x=2,
        detail=f"capturing Pro coordinator compute & exact routing trace across {n_p} prompts x {toks_per_p} decode tokens = {total_target_toks} tokens",
    )

    # Warmup 2 short prompts
    for wp in prompts[:2]:
        pids = format_prompt_ids(tok, wp["prompt"])
        inp = torch.tensor([pids], dtype=torch.long, device=dev)
        cache = DynamicCache()
        with torch.no_grad():
            out = coord_model(input_ids=inp, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1:].argmax(dim=-1)
            for _ in range(3):
                out = coord_model(input_ids=nxt, past_key_values=cache, use_cache=True)
                nxt = out.logits[:, -1:].argmax(dim=-1)
        _sync_if_mps(dev)

    trace_hidden: List[Any] = []
    trace_idx: List[Any] = []
    trace_wt: List[Any] = []
    coord_pre_moe_by_tok: List[List[float]] = []
    coord_d2h_by_tok: List[List[float]] = []
    coord_comb_h2d_by_tok: List[List[float]] = []
    coord_final_head_ms_by_tok: List[float] = []
    prefill_ms_per_prompt: List[float] = []
    prompt_len_per_prompt: List[int] = []

    for pi in range(n_p):
        pids = format_prompt_ids(tok, prompts[pi]["prompt"])
        prompt_len_per_prompt.append(len(pids))
        inp = torch.tensor([pids], dtype=torch.long, device=dev)
        cache = DynamicCache()
        with torch.no_grad():
            recording_active = False
            _sync_if_mps(dev)
            tp0 = time.perf_counter_ns()
            out = coord_model(input_ids=inp, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1:].argmax(dim=-1)
            _sync_if_mps(dev)
            tp1 = time.perf_counter_ns()
            prefill_ms_per_prompt.append((tp1 - tp0) / 1e6)

            for di in range(toks_per_p):
                recording_active = True
                _sync_if_mps(dev)
                stage_ts["last_end_ns"] = time.perf_counter_ns()
                out = coord_model(input_ids=nxt, past_key_values=cache, use_cache=True)
                nxt = out.logits[:, -1:].argmax(dim=-1)
                _sync_if_mps(dev)
                t_end = time.perf_counter_ns()
                final_head_ms = (t_end - stage_ts["last_end_ns"]) / 1e6
                recording_active = False

                trace_hidden.append(np.stack(cur_hidden_rows, axis=0))
                trace_idx.append(np.stack(cur_topk_idx, axis=0))
                trace_wt.append(np.stack(cur_topk_wt, axis=0))
                coord_pre_moe_by_tok.append(list(cur_layer_pre_moe_ms))
                coord_d2h_by_tok.append(list(cur_layer_d2h_ms))
                coord_comb_h2d_by_tok.append(list(cur_layer_combine_h2d_ms))
                coord_final_head_ms_by_tok.append(final_head_ms)

        hb.update(
            detail=(
                f"prompt {pi + 1}/{n_p} ({len(trace_hidden)}/{total_target_toks} decode tokens) | "
                f"coord_med={percentile([sum(a)+sum(b)+sum(c)+fh for a,b,c,fh in zip(coord_pre_moe_by_tok, coord_d2h_by_tok, coord_comb_h2d_by_tok, coord_final_head_ms_by_tok)], 50.0):.2f} ms/tok"
            )
        )

    # Also measure Pro Coordinator trunk under barrier-paced idle gap (sleep strictly excluded from timers!)
    hb.begin_stage(
        "capture_pro_coordinator_barrier_paced",
        step_x=3,
        detail=f"measuring Pro coordinator trunk DVFS under {gap_ms:.1f} ms inter-layer barrier pause (sleep excluded)",
    )
    paced_coord_pre_moe: List[List[float]] = []
    paced_coord_d2h: List[List[float]] = []
    paced_coord_comb_h2d: List[List[float]] = []
    paced_coord_final_head: List[float] = []
    stage_ts["sleep_gap_ms"] = gap_ms
    for pi in range(n_p):
        pids = format_prompt_ids(tok, prompts[pi]["prompt"])
        inp = torch.tensor([pids], dtype=torch.long, device=dev)
        cache = DynamicCache()
        with torch.no_grad():
            recording_active = False
            out_p = coord_model(input_ids=inp, past_key_values=cache, use_cache=True)
            nxt = out_p.logits[:, -1:].argmax(dim=-1)
            _sync_if_mps(dev)
            for _ in range(toks_per_p):
                recording_active = True
                _sync_if_mps(dev)
                stage_ts["last_end_ns"] = time.perf_counter_ns()
                out_p = coord_model(input_ids=nxt, past_key_values=cache, use_cache=True)
                nxt = out_p.logits[:, -1:].argmax(dim=-1)
                _sync_if_mps(dev)
                t_end = time.perf_counter_ns()
                fh_ms = (t_end - stage_ts["last_end_ns"]) / 1e6
                recording_active = False
                paced_coord_pre_moe.append(list(cur_layer_pre_moe_ms))
                paced_coord_d2h.append(list(cur_layer_d2h_ms))
                paced_coord_comb_h2d.append(list(cur_layer_combine_h2d_ms))
                paced_coord_final_head.append(fh_ms)
    stage_ts["sleep_gap_ms"] = 0.0

    # Free trunk & full 64-slot store before spawning Pro slots 16-63 worker subprocess
    del coord_model, all_slots_store
    gc.collect()

    hidden_arr = np.stack(trace_hidden, axis=0).astype(np.float32)  # [N_tok, 16, 2048]
    idx_arr = np.stack(trace_idx, axis=0).astype(np.int32)          # [N_tok, 16, 8]
    wt_arr = np.stack(trace_wt, axis=0).astype(np.float32)          # [N_tok, 16, 8]

    hb.begin_stage("save_safetensors_routing_trace", step_x=4, detail=f"saving {hidden_arr.shape[0]}-token routing trace to {args.trace_safetensors}")
    os.makedirs(os.path.dirname(os.path.abspath(args.trace_safetensors)), exist_ok=True)
    safetensors_save_file(
        {
            "hidden_f32": torch.from_numpy(hidden_arr).contiguous(),
            "topk_idx_i32": torch.from_numpy(idx_arr).contiguous(),
            "topk_wt_f32": torch.from_numpy(wt_arr).contiguous(),
        },
        args.trace_safetensors,
        metadata={
            "format": "stage3a_step1_routing_trace_v1",
            "serialization": "safetensors_only_zero_pickle",
            "n_tokens": str(hidden_arr.shape[0]),
            "n_layers": str(n_layers),
            "d_model": str(d_model),
        },
    )
    trace_info = file_stat_md5(args.trace_safetensors)

    # 5. Profile Pro Worker (`slots 16-63`, `prec=int4`, `device=mps`) back-to-back (0 ms idle gap)
    pro_worker_records = replay_trace_against_local_worker(
        slot_ids=list(range(16, 64)),
        node_id="pro-m5-w1-0ms",
        shards_dir=args.shards_dir,
        slots_file="",
        codecs_safetensors=args.codecs_safetensors,
        device_str=args.device,
        hidden_f32=hidden_arr,
        topk_idx_i32=idx_arr,
        topk_wt_f32=wt_arr,
        hb=hb,
        stage_name="profile_pro_worker_slots_16_63_0ms_gap",
        step_x=5,
        inter_layer_sleep_ms=0.0,
    )

    # 6. Profile Pro Worker (`slots 16-63`, `prec=int4`, `device=mps`) under realistic Wi-Fi barrier idle gap
    pro_worker_paced_records = replay_trace_against_local_worker(
        slot_ids=list(range(16, 64)),
        node_id=f"pro-m5-w1-{int(gap_ms)}ms-paced",
        shards_dir=args.shards_dir,
        slots_file="",
        codecs_safetensors=args.codecs_safetensors,
        device_str=args.device,
        hidden_f32=hidden_arr,
        topk_idx_i32=idx_arr,
        topk_wt_f32=wt_arr,
        hb=hb,
        stage_name="profile_pro_worker_slots_16_63_barrier_paced",
        step_x=6,
        inter_layer_sleep_ms=gap_ms,
    )

    hb.begin_stage("save_pro_step1_json", step_x=7, detail=f"saving Pro coordinator + Pro worker profiler JSON to {args.out}")
    hb_final = hb.finish(status="completed", detail="pro_step1_trace_and_profile_complete")

    out = {
        "status": "ok",
        "phase": "step1_pro_trace_and_profile",
        "host_node": platform.node(),
        "arch": platform.machine(),
        "device": str(dev),
        "network_benchmark_run": False,
        "barrier_idle_gap_ms": gap_ms,
        "policy_verification": policy,
        "reproducibility": {
            "one_command_rerun": rerun_cmd,
            "n_prompts": n_p,
            "decode_tokens_per_prompt": toks_per_p,
            "n_decode_tokens_total": int(hidden_arr.shape[0]),
            "stage_timings_sec": hb_final["stage_timings_sec"],
            "elapsed_sec": hb_final["elapsed_sec"],
        },
        "trace_safetensors": trace_info,
        "prefill_diagnostics": {
            "prompt_token_lengths": prompt_len_per_prompt,
            "local_pro_prefill_ms": _stats(prefill_ms_per_prompt),
        },
        "coordinator_per_token_raw": {
            "pre_moe_ms_by_tok_layer": coord_pre_moe_by_tok,
            "d2h_ms_by_tok_layer": coord_d2h_by_tok,
            "combine_h2d_ms_by_tok_layer": coord_comb_h2d_by_tok,
            "final_norm_lm_head_ms_by_tok": coord_final_head_ms_by_tok,
        },
        "coordinator_paced_per_token_raw": {
            "pre_moe_ms_by_tok_layer": paced_coord_pre_moe,
            "d2h_ms_by_tok_layer": paced_coord_d2h,
            "combine_h2d_ms_by_tok_layer": paced_coord_comb_h2d,
            "final_norm_lm_head_ms_by_tok": paced_coord_final_head,
        },
        "pro_worker_slots_16_63_by_tok_layer": pro_worker_records,
        "pro_worker_slots_16_63_paced_by_tok_layer": pro_worker_paced_records,
        "heartbeat_final": hb_final,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[STEP1 PRO SAVED] {args.out} | trace_md5={trace_info['md5']}", flush=True)
    return out


# ===========================================================================
# 4. Air Step 1 Mode (`--mode step1_air_profile_and_merge`)
# ===========================================================================

def _measure_air_cpu_kernel_micro_ablation(
    shards_dir: str,
    slots_file: str,
    n_trials: int = 40,
) -> Dict[str, Any]:
    """
    Explanatory diagnostic on Air M1 CPU (read-only, 1 slot x 1 layer):
    Compare current Stage 3a on-the-fly INT4->FP16 dequant + FP16 CPU F.linear against:
      (a) on-the-fly INT4->FP32 dequant + FP32 CPU F.linear,
      (b) pre-dequantized FP16 CPU F.linear (no per-token dequant),
      (c) pre-dequantized FP32 CPU F.linear (AMX/NEON SGEMV, no per-token dequant).
    """
    import torch
    import torch.nn.functional as F

    store = load_safetensors_slot_store(shards_dir, [0], "int4", "cpu", slots_subset_file=slots_file)
    x_f16 = torch.randn(1, 2048, dtype=torch.float16)
    x_f32 = x_f16.float()

    # Warmup
    for _ in range(5):
        gu16, dn16 = store.get_weights(0, 0, torch.float16)
        g, u = F.linear(x_f16, gu16).chunk(2, dim=-1)
        _ = F.linear(F.silu(g) * u, dn16).float()

    deq_f16_ms, lin_f16_ms = [], []
    deq_f32_ms, lin_f32_ms = [], []
    for _ in range(n_trials):
        t0 = time.perf_counter_ns()
        gu16, dn16 = store.get_weights(0, 0, torch.float16)
        t1 = time.perf_counter_ns()
        g, u = F.linear(x_f16, gu16).chunk(2, dim=-1)
        _ = F.linear(F.silu(g) * u, dn16).float()
        t2 = time.perf_counter_ns()
        deq_f16_ms.append((t1 - t0) / 1e6)
        lin_f16_ms.append((t2 - t1) / 1e6)

        t3 = time.perf_counter_ns()
        gu32, dn32 = store.get_weights(0, 0, torch.float32)
        t4 = time.perf_counter_ns()
        g3, u3 = F.linear(x_f32, gu32).chunk(2, dim=-1)
        _ = F.linear(F.silu(g3) * u3, dn32)
        t5 = time.perf_counter_ns()
        deq_f32_ms.append((t4 - t3) / 1e6)
        lin_f32_ms.append((t5 - t4) / 1e6)

    gu16_cached, dn16_cached = store.get_weights(0, 0, torch.float16)
    gu32_cached, dn32_cached = store.get_weights(0, 0, torch.float32)
    cached_f16_ms, cached_f32_ms = [], []
    for _ in range(n_trials):
        t0 = time.perf_counter_ns()
        g, u = F.linear(x_f16, gu16_cached).chunk(2, dim=-1)
        _ = F.linear(F.silu(g) * u, dn16_cached).float()
        t1 = time.perf_counter_ns()
        cached_f16_ms.append((t1 - t0) / 1e6)

        t2 = time.perf_counter_ns()
        g3, u3 = F.linear(x_f32, gu32_cached).chunk(2, dim=-1)
        _ = F.linear(F.silu(g3) * u3, dn32_cached)
        t3 = time.perf_counter_ns()
        cached_f32_ms.append((t3 - t2) / 1e6)

    return {
        "torch_num_threads": torch.get_num_threads(),
        "single_expert_weight_params": 2048 * 2048 + 2048 * 1024,
        "current_stage3a_int4_to_fp16_dequant_ms_per_expert": _stats(deq_f16_ms),
        "current_stage3a_fp16_cpu_mlp_linear_ms_per_expert": _stats(lin_f16_ms),
        "current_stage3a_total_ms_per_expert": _stats([a + b for a, b in zip(deq_f16_ms, lin_f16_ms)]),
        "int4_to_fp32_dequant_ms_per_expert": _stats(deq_f32_ms),
        "fp32_cpu_mlp_linear_ms_per_expert": _stats(lin_f32_ms),
        "pre_dequantized_fp16_mlp_only_ms_per_expert": _stats(cached_f16_ms),
        "pre_dequantized_fp32_mlp_only_ms_per_expert": _stats(cached_f32_ms),
    }


def run_step1_air_profile_and_merge(args: argparse.Namespace) -> Dict[str, Any]:
    """
    On air-m1 (M1 CPU):
      1. Load SafeTensors routing trace (`--trace-safetensors`) & Pro Step 1 JSON (`--pro-step1-json`).
      2. Replay all 64 x 16 layer assignments for `slots 0-15` against Air's `air_slots_0_15_int4.safetensors`
         worker subprocess on localhost loopback (`127.0.0.1`), zero cross-Mac network traffic.
      3. Run single-expert Air M1 CPU kernel micro-ablation (explaining why on-the-fly Python/PyTorch INT4->FP16
         dequantization + CPU FP16 GEMV costs ~11-14 ms per hit expert).
      4. Merge paired (token, layer) timings from Pro and Air into the complete Step 1 Non-RTT Latency
         Profiler JSON (`results/stage3a_step1_profiler_results.json`) + unified 3a-0 codec JSON.
    """
    from safetensors import safe_open

    policy = verify_zero_pickle_and_weights_only_ast(os.path.abspath(__file__))
    hb = Stage3aHeartbeatMonitor(args.heartbeat, total_steps=6, interval_sec=10.0)
    rerun_cmd = f"{sys.executable} " + " ".join(sys.argv)
    gap_ms = float(args.barrier_idle_gap_ms)

    hb.begin_stage("load_trace_and_pro_profile", step_x=1, detail=f"loading SafeTensors routing trace {args.trace_safetensors} and Pro profile {args.pro_step1_json}")
    with safe_open(args.trace_safetensors, framework="pt", device="cpu") as f:
        hidden_arr = f.get_tensor("hidden_f32").numpy()
        idx_arr = f.get_tensor("topk_idx_i32").numpy()
        wt_arr = f.get_tensor("topk_wt_f32").numpy()

    pro_data = json.loads(open(args.pro_step1_json, "r", encoding="utf-8").read())
    n_tok, n_layers, d_model = hidden_arr.shape

    air_worker_0ms = replay_trace_against_local_worker(
        slot_ids=list(range(0, 16)),
        node_id="air-m1-0ms",
        shards_dir=args.shards_dir,
        slots_file=args.slots_file,
        codecs_safetensors=args.codecs_safetensors,
        device_str="cpu",
        hidden_f32=hidden_arr,
        topk_idx_i32=idx_arr,
        topk_wt_f32=wt_arr,
        hb=hb,
        stage_name="profile_air_worker_slots_0_15_0ms_gap",
        step_x=2,
        inter_layer_sleep_ms=0.0,
    )

    air_worker_paced = replay_trace_against_local_worker(
        slot_ids=list(range(0, 16)),
        node_id=f"air-m1-{int(gap_ms)}ms-paced",
        shards_dir=args.shards_dir,
        slots_file=args.slots_file,
        codecs_safetensors=args.codecs_safetensors,
        device_str="cpu",
        hidden_f32=hidden_arr,
        topk_idx_i32=idx_arr,
        topk_wt_f32=wt_arr,
        hb=hb,
        stage_name="profile_air_worker_slots_0_15_barrier_paced",
        step_x=3,
        inter_layer_sleep_ms=gap_ms,
    )

    hb.begin_stage("air_cpu_kernel_micro_ablation", step_x=4, detail="measuring single-expert Air M1 CPU INT4 dequant vs FP16/FP32 GEMV micro-ablation")
    air_kernel_ablation = _measure_air_cpu_kernel_micro_ablation(args.shards_dir, args.slots_file, n_trials=40)

    hb.begin_stage("merge_per_token_and_per_layer_breakdown", step_x=5, detail="computing paired (token, layer) breakdowns for both 0ms sustained and Wi-Fi-barrier-paced DVFS regimes")

    def _aggregate_regime(
        coord_raw: Dict[str, Any],
        pro_recs: List[List[Dict[str, float]]],
        air_recs: List[List[Dict[str, float]]],
        air_wifi_rtt_per_active_layer_ms: float = 0.0,
    ) -> Dict[str, Any]:
        c_pre = coord_raw["pre_moe_ms_by_tok_layer"]
        c_d2h = coord_raw["d2h_ms_by_tok_layer"]
        c_comb = coord_raw["combine_h2d_ms_by_tok_layer"]
        c_head = coord_raw["final_norm_lm_head_ms_by_tok"]

        # Standalone all-layer per-node totals (regardless of which branch wins max)
        node_air_expert_all_ms: List[float] = []
        node_air_dequant_all_ms: List[float] = []
        node_air_mlp_all_ms: List[float] = []
        node_air_idx_copy_all_ms: List[float] = []
        node_pro_worker_expert_all_ms: List[float] = []

        # Critical-path non-RTT additive buckets (governed by whichever peer finishes later on live LAN or localhost)
        tok_crit_air_expert_ms: List[float] = []
        tok_crit_pro_worker_expert_ms: List[float] = []
        tok_pro_coord_compute_ms: List[float] = []
        tok_pro_coord_pre_moe_ms: List[float] = []
        tok_pro_coord_host_combine_ms: List[float] = []
        tok_pro_coord_lm_head_ms: List[float] = []
        tok_crit_serialization_framing_ms: List[float] = []
        tok_crit_codec_encode_decode_ms: List[float] = []
        tok_crit_python_rpc_overhead_ms: List[float] = []
        tok_crit_non_rtt_total_ms: List[float] = []

        tok_all_peers_codec_ms: List[float] = []
        tok_all_peers_framing_ms: List[float] = []
        tok_coord_waiting_on_moe_barrier_ms: List[float] = []
        tok_pro_worker_waiting_on_air_ms: List[float] = []
        tok_air_waiting_on_pro_worker_ms: List[float] = []
        tok_air_active_rpc_layers: List[float] = []
        tok_air_assigned_slots: List[float] = []

        layer_buckets: List[Dict[str, List[float]]] = [defaultdict(list) for _ in range(n_layers)]

        for ti in range(n_tok):
            na_exp = na_deq = na_mlp = na_ic = npw_exp = 0.0
            c_air_exp = c_pro_exp = 0.0
            t_c_pre = t_c_hc = 0.0
            t_c_head = float(c_head[ti])
            t_crit_fram = t_crit_cod = t_crit_rpc = t_crit_tot = 0.0
            t_all_cod = t_all_fram = t_coord_wait = t_pro_w_wait = t_air_w_wait = 0.0
            t_air_rpc_cnt = t_air_ass = 0.0

            for li in range(n_layers):
                ar = air_recs[ti][li]
                pr = pro_recs[ti][li]

                pre_l = float(c_pre[ti][li])
                hc_l = float(c_d2h[ti][li]) + float(c_comb[ti][li])
                coord_l = pre_l + hc_l

                air_b_non_rtt = float(ar["branch_total_non_rtt_ms"])
                pro_b_non_rtt = float(pr["branch_total_non_rtt_ms"])
                air_wifi_add = air_wifi_rtt_per_active_layer_ms if float(ar["active_rpc"]) > 0.0 else 0.0
                air_b_effective = air_b_non_rtt + air_wifi_add

                air_cod_l = float(ar["c_codec_encode_ms"] + ar["w_codec_decode_ms"] + ar["w_codec_encode_ms"] + ar["c_codec_decode_ms"])
                pro_cod_l = float(pr["c_codec_encode_ms"] + pr["w_codec_decode_ms"] + pr["w_codec_encode_ms"] + pr["c_codec_decode_ms"])
                air_fram_l = float(ar["c_framing_pack_ms"] + ar["w_framing_parse_ms"] + ar["w_framing_pack_ms"] + ar["c_framing_unpack_ms"])
                pro_fram_l = float(pr["c_framing_pack_ms"] + pr["w_framing_parse_ms"] + pr["w_framing_pack_ms"] + pr["c_framing_unpack_ms"])

                na_exp += float(ar["w_expert_total_ms"])
                na_deq += float(ar["w_expert_int4_dequant_ms"])
                na_mlp += float(ar["w_expert_mlp_ms"])
                na_ic += float(ar["w_expert_index_ms"] + ar["w_expert_output_copy_ms"])
                npw_exp += float(pr["w_expert_total_ms"])

                if air_b_effective >= pro_b_non_rtt:
                    crit_air_l = float(ar["w_expert_total_ms"])
                    crit_pro_l = 0.0
                    crit_cod_l = air_cod_l
                    crit_fram_l = air_fram_l
                    crit_rpc_l = float(ar["python_rpc_overhead_ms"])
                    barrier_non_rtt_l = air_b_non_rtt
                    pro_wait_l = air_b_effective - pro_b_non_rtt
                    air_wait_l = 0.0
                else:
                    crit_air_l = 0.0
                    crit_pro_l = float(pr["w_expert_total_ms"])
                    crit_cod_l = pro_cod_l
                    crit_fram_l = pro_fram_l
                    crit_rpc_l = float(pr["python_rpc_overhead_ms"])
                    barrier_non_rtt_l = pro_b_non_rtt
                    pro_wait_l = 0.0
                    air_wait_l = pro_b_non_rtt - air_b_effective

                layer_non_rtt_l = coord_l + barrier_non_rtt_l
                c_air_exp += crit_air_l
                c_pro_exp += crit_pro_l
                t_c_pre += pre_l
                t_c_hc += hc_l
                t_crit_fram += crit_fram_l
                t_crit_cod += crit_cod_l
                t_crit_rpc += crit_rpc_l
                t_crit_tot += layer_non_rtt_l

                t_all_cod += (air_cod_l + pro_cod_l)
                t_all_fram += (air_fram_l + pro_fram_l)
                t_coord_wait += max(air_b_effective, pro_b_non_rtt)
                t_pro_w_wait += pro_wait_l
                t_air_w_wait += air_wait_l
                t_air_rpc_cnt += float(ar["active_rpc"])
                t_air_ass += float(ar["n_assigns"])

                lb = layer_buckets[li]
                lb["air_active_rpc"].append(float(ar["active_rpc"]))
                lb["air_assigned_slots"].append(float(ar["n_assigns"]))
                lb["pro_assigned_slots"].append(float(pr["n_assigns"]))
                lb["air_int4_expert_compute_ms"].append(float(ar["w_expert_total_ms"]))
                lb["air_int4_dequant_ms"].append(float(ar["w_expert_int4_dequant_ms"]))
                lb["air_mlp_ms"].append(float(ar["w_expert_mlp_ms"]))
                lb["pro_worker_int4_expert_compute_ms"].append(float(pr["w_expert_total_ms"]))
                lb["pro_coordinator_compute_ms"].append(coord_l)
                lb["serialization_framing_crit_ms"].append(crit_fram_l)
                lb["codec_encode_decode_crit_ms"].append(crit_cod_l)
                lb["python_rpc_overhead_crit_ms"].append(crit_rpc_l)
                lb["pro_worker_waiting_idle_on_air_ms"].append(pro_wait_l)
                lb["air_waiting_idle_on_pro_ms"].append(air_wait_l)
                lb["coord_waiting_on_moe_barrier_ms"].append(max(air_b_effective, pro_b_non_rtt))
                lb["layer_critical_path_non_rtt_ms"].append(layer_non_rtt_l)

            t_coord_full = t_c_pre + t_c_hc + t_c_head
            t_crit_tot += t_c_head

            node_air_expert_all_ms.append(na_exp)
            node_air_dequant_all_ms.append(na_deq)
            node_air_mlp_all_ms.append(na_mlp)
            node_air_idx_copy_all_ms.append(na_ic)
            node_pro_worker_expert_all_ms.append(npw_exp)

            tok_crit_air_expert_ms.append(c_air_exp)
            tok_crit_pro_worker_expert_ms.append(c_pro_exp)
            tok_pro_coord_compute_ms.append(t_coord_full)
            tok_pro_coord_pre_moe_ms.append(t_c_pre)
            tok_pro_coord_host_combine_ms.append(t_c_hc)
            tok_pro_coord_lm_head_ms.append(t_c_head)
            tok_crit_serialization_framing_ms.append(t_crit_fram)
            tok_crit_codec_encode_decode_ms.append(t_crit_cod)
            tok_crit_python_rpc_overhead_ms.append(t_crit_rpc)
            tok_crit_non_rtt_total_ms.append(t_crit_tot)

            tok_all_peers_codec_ms.append(t_all_cod)
            tok_all_peers_framing_ms.append(t_all_fram)
            tok_coord_waiting_on_moe_barrier_ms.append(t_coord_wait)
            tok_pro_worker_waiting_on_air_ms.append(t_pro_w_wait)
            tok_air_waiting_on_pro_worker_ms.append(t_air_w_wait)
            tok_air_active_rpc_layers.append(t_air_rpc_cnt)
            tok_air_assigned_slots.append(t_air_ass)

        mean_tot = sum(tok_crit_non_rtt_total_ms) / n_tok

        def _sh(vals: Sequence[float]) -> float:
            return round(100.0 * (sum(vals) / len(vals)) / max(1e-9, mean_tot), 2)

        per_layer = []
        for li in range(n_layers):
            lb = layer_buckets[li]
            per_layer.append({
                "layer_idx": li,
                "air_rpc_hit_rate_pct": round(100.0 * sum(lb["air_active_rpc"]) / n_tok, 2),
                "air_slots_mean": round(sum(lb["air_assigned_slots"]) / n_tok, 3),
                "pro_slots_mean": round(sum(lb["pro_assigned_slots"]) / n_tok, 3),
                "air_int4_expert_compute_ms": _stats(lb["air_int4_expert_compute_ms"]),
                "air_int4_dequant_ms": _stats(lb["air_int4_dequant_ms"]),
                "air_mlp_linear_silu_ms": _stats(lb["air_mlp_ms"]),
                "pro_coordinator_compute_ms": _stats(lb["pro_coordinator_compute_ms"]),
                "pro_worker_int4_expert_compute_ms": _stats(lb["pro_worker_int4_expert_compute_ms"]),
                "serialization_framing_ms": _stats(lb["serialization_framing_crit_ms"]),
                "codec_encode_decode_ms": _stats(lb["codec_encode_decode_crit_ms"]),
                "python_rpc_overhead_ms": _stats(lb["python_rpc_overhead_crit_ms"]),
                "pro_worker_waiting_idle_on_air_ms": _stats(lb["pro_worker_waiting_idle_on_air_ms"]),
                "air_waiting_idle_on_pro_ms": _stats(lb["air_waiting_idle_on_pro_ms"]),
                "coord_waiting_on_moe_barrier_ms": _stats(lb["coord_waiting_on_moe_barrier_ms"]),
                "layer_critical_path_non_rtt_ms": _stats(lb["layer_critical_path_non_rtt_ms"]),
            })

        return {
            "standalone_per_node_all_16layers_ms": {
                "air_int4_expert_compute_all_16layers_ms": {
                    **_stats(node_air_expert_all_ms),
                    "air_int4_group128_dequant_ms": _stats(node_air_dequant_all_ms),
                    "air_fp16_cpu_mlp_linear_silu_ms": _stats(node_air_mlp_all_ms),
                    "air_tensor_index_and_numpy_copy_ms": _stats(node_air_idx_copy_all_ms),
                },
                "pro_worker_int4_expert_compute_slots_16_63_all_16layers_ms": _stats(node_pro_worker_expert_all_ms),
                "pro_coordinator_compute_all_16layers_plus_lm_head_ms": {
                    **_stats(tok_pro_coord_compute_ms),
                    "pre_moe_trunk_norms_attn_router_ms": _stats(tok_pro_coord_pre_moe_ms),
                    "moe_mps_cpu_staging_and_combine_ms": _stats(tok_pro_coord_host_combine_ms),
                    "final_norm_and_lm_head_ms": _stats(tok_pro_coord_lm_head_ms),
                },
                "all_peers_codec_encode_decode_summed_ms": _stats(tok_all_peers_codec_ms),
                "all_peers_serialization_framing_summed_ms": _stats(tok_all_peers_framing_ms),
            },
            "critical_path_non_rtt_breakdown_ms": {
                "air_int4_expert_compute_on_crit_path_ms": {**_stats(tok_crit_air_expert_ms), "share_of_non_rtt_mean_pct": _sh(tok_crit_air_expert_ms)},
                "pro_worker_int4_expert_compute_on_crit_path_ms": {**_stats(tok_crit_pro_worker_expert_ms), "share_of_non_rtt_mean_pct": _sh(tok_crit_pro_worker_expert_ms)},
                "pro_coordinator_compute_ms": {**_stats(tok_pro_coord_compute_ms), "share_of_non_rtt_mean_pct": _sh(tok_pro_coord_compute_ms)},
                "serialization_framing_ms": {**_stats(tok_crit_serialization_framing_ms), "share_of_non_rtt_mean_pct": _sh(tok_crit_serialization_framing_ms)},
                "codec_encode_decode_ms": {**_stats(tok_crit_codec_encode_decode_ms), "share_of_non_rtt_mean_pct": _sh(tok_crit_codec_encode_decode_ms)},
                "python_rpc_overhead_ms": {**_stats(tok_crit_python_rpc_overhead_ms), "share_of_non_rtt_mean_pct": _sh(tok_crit_python_rpc_overhead_ms)},
                "total_critical_path_non_rtt_decode_ms": _stats(tok_crit_non_rtt_total_ms),
            },
            "waiting_idle_parallel_skew_ms": {
                "pro_coordinator_waiting_idle_at_16layer_moe_barrier_ms": _stats(tok_coord_waiting_on_moe_barrier_ms),
                "pro_worker_waiting_idle_for_air_branch_ms": _stats(tok_pro_worker_waiting_on_air_ms),
                "air_waiting_idle_for_pro_worker_branch_ms": _stats(tok_air_waiting_on_pro_worker_ms),
                "air_waiting_idle_during_pro_coordinator_trunk_ms": _stats(tok_pro_coord_compute_ms),
            },
            "routing_occupancy": {
                "air_active_rpc_layers_per_token": _stats(tok_air_active_rpc_layers),
                "air_active_rpc_layer_hit_rate_pct": round(100.0 * (sum(tok_air_active_rpc_layers) / n_tok) / n_layers, 2),
                "air_assigned_slots_per_token": _stats(tok_air_assigned_slots),
                "air_assigned_slots_per_layer_mean": round((sum(tok_air_assigned_slots) / n_tok) / n_layers, 3),
            },
            "per_layer_breakdown_0_to_15": per_layer,
        }

    sustained_0ms_regime = _aggregate_regime(
        pro_data["coordinator_per_token_raw"],
        pro_data["pro_worker_slots_16_63_by_tok_layer"],
        air_worker_0ms,
        air_wifi_rtt_per_active_layer_ms=0.0,
    )
    barrier_paced_lan_regime = _aggregate_regime(
        pro_data["coordinator_paced_per_token_raw"],
        pro_data["pro_worker_slots_16_63_paced_by_tok_layer"],
        air_worker_paced,
        air_wifi_rtt_per_active_layer_ms=STAGE3A_DIRECT_LAN_HANDSHAKE_RTT_MEDIAN_MS,
    )

    # Combine Pro & Air 3a-0 isolated codec JSONs if both provided
    combined_3a0: Optional[Dict[str, Any]] = None
    if args.pro_3a0_json and args.air_3a0_json and os.path.exists(args.pro_3a0_json) and os.path.exists(args.air_3a0_json):
        pro_c = json.loads(open(args.pro_3a0_json, "r", encoding="utf-8").read())
        air_c = json.loads(open(args.air_3a0_json, "r", encoding="utf-8").read())
        combined_3a0 = {
            "status": "ok",
            "experiment": "3a-0_isolated_codec_timing_pro_vs_air",
            "network_involved": False,
            "codec": "armA2_int8_perchannel_pktgain_2058B",
            "codecs_safetensors_md5": pro_c["codecs_safetensors"]["md5"],
            "pro_m5": pro_c,
            "air_m1": air_c,
        }
        if args.combined_3a0_out:
            with open(args.combined_3a0_out, "w", encoding="utf-8") as cf:
                json.dump(combined_3a0, cf, indent=2)

    med_0ms = sustained_0ms_regime["critical_path_non_rtt_breakdown_ms"]["total_critical_path_non_rtt_decode_ms"]["median"]
    med_paced = barrier_paced_lan_regime["critical_path_non_rtt_breakdown_ms"]["total_critical_path_non_rtt_decode_ms"]["median"]
    mean_paced = barrier_paced_lan_regime["critical_path_non_rtt_breakdown_ms"]["total_critical_path_non_rtt_decode_ms"]["mean"]
    air_rpc_layers_mean = barrier_paced_lan_regime["routing_occupancy"]["air_active_rpc_layers_per_token"]["mean"]
    est_empty_wifi_rtt_ms = round(air_rpc_layers_mean * STAGE3A_DIRECT_LAN_HANDSHAKE_RTT_MEDIAN_MS, 3)

    hb.begin_stage("save_unified_step1_profiler_json", step_x=6, detail=f"saving unified Step 1 Non-RTT Profiler JSON to {args.out}")
    hb_final = hb.finish(
        status="completed",
        detail=f"step1_profiler_done | 0ms_non_rtt_med={med_0ms:.2f} ms/tok | {int(gap_ms)}ms_paced_non_rtt_med={med_paced:.2f} ms/tok",
    )

    report = {
        "status": "ok",
        "experiment": "stage3a_step1_non_rtt_latency_profiler",
        "adjudication": "Adjudication 24 — Step 1 Non-RTT Profiler & 3a-0 Isolated Codec Timing (zero draft/speculative tokens, zero new network benchmark)",
        "network_benchmark_run": False,
        "policy_verification": policy,
        "method": {
            "summary": (
                f"Captured 64 authentic OLMoE-1B-7B greedy decode tokens (8 deterministic benchmark prompts x 8 decode tokens = 1,024 layer steps "
                f"after 2 warmup prompts) on pro-m5 (M5 MPS) with explicit torch.mps.synchronize() boundaries, exported exact [64, 16, 2048] "
                f"hidden states and top-8 routing via SafeTensors (zero pickle), and replayed paired layer assignments against localhost "
                f"instrumented worker subprocesses on pro-m5 (slots 16-63 INT4, MPS) and air-m1 (slots 0-15 INT4, M1 CPU) in two clock regimes: "
                f"(1) sustained 0 ms inter-layer gap (back-to-back localhost turbo clocks) and (2) barrier-paced {gap_ms:.1f} ms inter-layer idle "
                f"gap (matching real Wi-Fi stop-and-wait DVFS downclocking, with the {gap_ms:.1f} ms sleep strictly EXCLUDED from every timer)."
            ),
            "n_prompts": pro_data["reproducibility"]["n_prompts"],
            "decode_tokens_per_prompt": pro_data["reproducibility"]["decode_tokens_per_prompt"],
            "n_decode_tokens_measured": int(n_tok),
            "n_layer_steps_measured": int(n_tok * n_layers),
            "barrier_idle_gap_ms_excluded_from_timers": gap_ms,
            "air_torch_num_threads": air_kernel_ablation["torch_num_threads"],
        },
        "reproducibility": {
            "air_one_command_rerun": rerun_cmd,
            "pro_one_command_rerun": pro_data["reproducibility"]["one_command_rerun"],
            "top_level_one_command_rerun": "./run_stage3a_step1_profiler.sh",
            "air_stage_timings_sec": hb_final["stage_timings_sec"],
            "pro_stage_timings_sec": pro_data["reproducibility"]["stage_timings_sec"],
        },
        "regime_1_barrier_paced_wifi_dvfs_non_rtt": barrier_paced_lan_regime,
        "regime_2_sustained_0ms_gap_turbo_non_rtt": sustained_0ms_regime,
        "air_m1_cpu_kernel_micro_ablation": air_kernel_ablation,
        "reconciliation_with_stage3a_direct_lan": {
            "stage3a_direct_lan_e2e_median_ms_per_tok": STAGE3A_DIRECT_LAN_E2E_MEDIAN_MS,
            "stage3a_direct_lan_decode_median_ms_per_tok": STAGE3A_DIRECT_LAN_DECODE_MEDIAN_MS,
            "prefill_amortization_e2e_minus_decode_ms_per_tok": round(STAGE3A_DIRECT_LAN_E2E_MEDIAN_MS - STAGE3A_DIRECT_LAN_DECODE_MEDIAN_MS, 3),
            "target_unresolved_non_rtt_window_ms_per_tok": "398.0 - 467.3",
            "sustained_0ms_gap_non_rtt_median_ms_per_tok": med_0ms,
            "barrier_paced_dvfs_non_rtt_median_ms_per_tok": med_paced,
            "barrier_paced_dvfs_non_rtt_mean_ms_per_tok": round(mean_paced, 3),
            "dvfs_stop_and_wait_inflation_ms_per_tok": round(med_paced - med_0ms, 3),
            "estimated_empty_wifi_rtt_on_active_air_layers_ms_per_tok": est_empty_wifi_rtt_ms,
            "predicted_direct_lan_decode_from_paced_non_rtt_plus_wifi_rtt_ms": round(med_paced + est_empty_wifi_rtt_ms, 3),
            "residual_vs_measured_stage3a_562_644ms_decode": round(STAGE3A_DIRECT_LAN_DECODE_MEDIAN_MS - (med_paced + est_empty_wifi_rtt_ms), 3),
        },
        "heartbeat_final": hb_final,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(
        f"[STEP1 UNIFIED PROFILER SAVED] {args.out} | 0ms_non_rtt_med={med_0ms:.3f} ms/tok | "
        f"{int(gap_ms)}ms_paced_non_rtt_med={med_paced:.3f} ms/tok (mean={mean_paced:.3f}) | "
        f"predicted_lan_decode={med_paced + est_empty_wifi_rtt_ms:.3f} vs measured 562.644 ms/tok",
        flush=True,
    )
    return report


# ===========================================================================
# 5. Offline Self-Test (`--self_test`, < 3 s, Zero Network)
# ===========================================================================

def run_self_test(codecs_safetensors: str = "results/stage1d_codecs.safetensors") -> None:
    policy = verify_zero_pickle_and_weights_only_ast(os.path.abspath(__file__))
    assert policy["zero_pickle_verified"] and policy["weights_only_true_enforced"]
    rms = load_armA2_rms_scales_binary_safetensors(codecs_safetensors)
    assert rms["md5"] == "cb7ddc05e4e907d24186c79c6ca745c4"

    with tempfile.TemporaryDirectory() as tmpd:
        ns = argparse.Namespace(
            codecs_safetensors=codecs_safetensors,
            host_tag="selftest",
            codec_warmup=5,
            codec_trials=20,
            heartbeat=os.path.join(tmpd, "hb.json"),
            out=os.path.join(tmpd, "out.json"),
        )
        res = run_3a0_isolated_codec_timing(ns)
        assert res["network_involved"] is False
        assert res["production_vectorized_numpy_by_batch"]["N=8"]["framed_bytes_total"] == 8 * 2058
    print(
        f"STAGE3A_STEP1_PROFILER_SELFTEST_OK | zero_pickle=True | weights_only_true=True | codecs_md5={rms['md5']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Adjudication 24 Step 1 Non-RTT Profiler & 3a-0 Isolated Codec Timer")
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument(
        "--mode",
        choices=["3a0_codec", "step1_pro_trace_and_profile", "step1_air_profile_and_merge", "instrumented_worker"],
        default="3a0_codec",
    )
    ap.add_argument("--host-tag", default=platform.node())
    ap.add_argument("--worker-slots", default="0-15")
    ap.add_argument("--port-json", default="")
    ap.add_argument("--shards-dir", default="shards/olmoe_1b_7b_st")
    ap.add_argument("--slots-file", default="")
    ap.add_argument("--codecs-safetensors", default="results/stage1d_codecs.safetensors")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--barrier-idle-gap-ms", type=float, default=18.0)
    ap.add_argument("--codec-warmup", type=int, default=50)
    ap.add_argument("--codec-trials", type=int, default=500)
    ap.add_argument("--n-prompts", type=int, default=8)
    ap.add_argument("--decode-tokens-per-prompt", type=int, default=8)
    ap.add_argument("--trace-safetensors", default="results/stage3a_step1_routing_trace.safetensors")
    ap.add_argument("--pro-step1-json", default="results/stage3a_step1_pro_profile.json")
    ap.add_argument("--pro-3a0-json", default="results/stage3a0_codec_timing_pro.json")
    ap.add_argument("--air-3a0-json", default="results/stage3a0_codec_timing_air.json")
    ap.add_argument("--combined-3a0-out", default="results/stage3a0_codec_timing_results.json")
    ap.add_argument("--heartbeat", default="results/stage3a_step1_profiler_heartbeat.json")
    ap.add_argument("--out", default="results/stage3a_step1_profiler_results.json")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.codecs_safetensors)
        return
    if args.mode == "3a0_codec":
        run_3a0_isolated_codec_timing(args)
    elif args.mode == "instrumented_worker":
        run_instrumented_worker_cli(args)
    elif args.mode == "step1_pro_trace_and_profile":
        run_step1_pro_trace_and_profile(args)
    elif args.mode == "step1_air_profile_and_merge":
        run_step1_air_profile_and_merge(args)


if __name__ == "__main__":
    main()
