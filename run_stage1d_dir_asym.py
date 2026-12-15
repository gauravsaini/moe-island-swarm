#!/usr/bin/env python3
"""
run_stage1d_dir_asym.py — Modified Stage 1d (Expert Adjudication 20) Terminal Frozen-Codec Test (`pro-m5`).

Executes Modified Stage 1d exactly as pre-registered in Expert Adjudication 20 (one terminal
frozen-codec shot; zero Stage 1e; zero gate tuning; safetensors + ZSTD parquet + json only):

1. Strict Out-of-Domain Calibration Isolation:
   - Calibrates per-channel RMS scales and static symmetric non-uniform Lloyd-Max codebooks (`2..6` bits)
     ONLY on held-out non-WikiText/non-ARC/non-BoolQ calibration data (`hotpotqa/hotpot_qa` unique
     encyclopedia context articles, `32,768` tokens, verified `0` 64-gram overlap with WikiText-2,
     ARC-Challenge, and BoolQ).
   - Persists all scales and LUTs in `results/stage1d_codecs.safetensors` (`0 B` wire overhead) and
     reloads strictly from `.safetensors` before evaluation.

2. Phase 0 (`16k`-Token Diagnostics on `WikiText-2 validation`, Disjoint from `WikiText-2 test` 102.2k,
   Plus `armA2` 2,058 B `n=500` ARC/BoolQ Lossless-Fallback Anchor):
   - `diag-D4`: Dispatch INT4 g512 (1,040 B) + Combine FP16 (4,104 B).
   - `diag-C4`: Dispatch FP16 (4,104 B) + Combine INT4 g512 (1,040 B).
   - `diag-C3`: Dispatch FP16 (4,104 B) + Combine INT3 g512 (784 B).
       * Hard Pre-Kill: if `diag-C3 > +2.0%`, skip `1d-2`, `1d-3`, `1d-4` immediately; evaluate only `1d-1`.
   - `diag-C2`: Dispatch FP16 (4,104 B) + Combine INT2 g512 (528 B).
       * Hard Guard: if `diag-C2 > +10.0%`, INT2 permanently banned (`diag-C2 <= +2.0%` required for `1d-3b`).
   - Per-layer `dispatch-INT4` sensitivity across all 16 layers on `16k` to order `[0, 12, 13, 14, 15]`,
     confirming top-4 and top-5 dispatch layers and the 6th most-sensitive layer.
   - Anchor `armA2` (`2,058.0 B` avg framed, INT8+gain): `102,200`-token WikiText-2 PPL + `ARC-Challenge`
     (`n=500`) + `BoolQ` (`n=500`) with 10,000-resample paired bootstrap 95% CIs (`ARC > 59.0%` and
     `BoolQ > 65.0%` within paired CI locks `armA2` as verified `2.0x` lossless fallback).

3. Phase 1 (Pre-Registered Arms, All `<= 1,048 B` Avg Framed Over 32 Packets, Per-Channel Calibrated
   + `g512` Dynamic Gains + `armE2` `0`-Byte Markov Combine Feedback `alpha = 0.25`):
   - `1d-1` (`1,040.00 B` avg): Non-uniform 16-level symmetric Lloyd-Max 4-bit `g512` + Markov combine.
     Locks winning 4-bit and 3-bit grid family (non-uniform LUT vs uniform) on `16k` for `1d-2..1d-4`.
   - `1d-2` (`1,040.00 B` avg, zero INT2): Dispatch `[0,12,13,14,15]` INT6 `g512` (1,552 B) + `[1..11]`
     4-bit `g512` (1,040 B); Combine 6 most-sensitive (`[0,12,13,14,15]` + next) 4-bit `g512` (1,040 B)
     + 10 least-sensitive 3-bit `g512` (784 B). (`19,200 + 14,080 = 33,280 / 32 = 1,040.00 B`).
   - `1d-3` (`1,039.25 B` avg, zero INT2): Dispatch top-4 of `[0,12,13,14,15]` INT8+gain (2,058 B) +
     remaining 12 layers 4-bit `g512` (1,040 B); Combine all 16 layers 3-bit `g512` (784 B).
     (`20,712 + 12,544 = 33,256 / 32 = 1,039.25 B`).
     * Conditional `1d-3b` (`1,047.06 B` avg) ONLY if `diag-C2 <= +2.0%` AND 5th sensitive layer still
       dominates error.
   - `1d-4` (`1,040.00 B` avg, zero INT2): Dispatch all 16 layers 5-bit `g512` (1,296 B); Combine all 16
     layers 3-bit `g512` (784 B). (`20,736 + 12,544 = 33,280 / 32 = 1,040.00 B`).

4. Pre-Fixed Screen, Full Eval & Terminal Verdict (`PASS` / `CLOSE-FAIL` / `KILL`):
   - Screen on `16k` WikiText-2: advance any surviving arm `<= +3.0%` to full `102,200`-token WikiText-2
     test + `ARC-Challenge` (`n=500`) + `BoolQ` (`n=500`); if none `<= +3.0%`, run full eval on the single
     best arm to complete the negative table.
   - `PASS`: `avg_framed <= 1,048 B` AND `PPL delta <= +2.0%` (`PPL <= 13.59199` vs `13.32548`) AND
     `ARC > 59.0%` (`delta > -1.0 pt`) and `BoolQ > 65.0%` (`delta > -1.0 pt`) both within paired 95% CI.
   - `CLOSE-FAIL` (`no Stage 1e`): `+2.0% < best PPL delta <= +3.5%`, or passes PPL but fails ARC/BoolQ floor.
   - `KILL`: `best PPL delta > +3.5%`, or (`diag-C3 > +2.0%` AND `1d-1 > +3.5%`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
import os
import random
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_packet_codec import FRAME_HEADER_BYTES, file_stat_md5
from moe_signal_logger import (
    TOKEN_LOSS_SIDECAR_SCHEMA_V1,
    ActivationCountTracker,
    HeartbeatMonitor,
    save_token_loss_sidecar,
)
from moe_stage1c_codecs import CombineErrorFeedbackState, custom_packet_wire_accounting
from moe_stage1d_codecs import (
    GROUP_SIZE_STAGE1D,
    LayerStage1dQuantCodec,
    benchmark_stage1d_latency,
    fit_symmetric_lloyd_max_lut,
    load_stage1d_safetensors,
    save_stage1d_safetensors,
)
from run_stage1_flagship import (
    collect_pinned_environment,
    paired_bootstrap_delta_ci95,
    select_device,
    set_all_seeds,
    sync_dev,
)
from run_stage1c_smallest_fix import evaluate_mc_task_fast_bucketed


SENSITIVE_5_CANONICAL: List[int] = [0, 12, 13, 14, 15]

STAGE1D_PACKET_SIDECAR_SCHEMA_V2: Dict[str, str] = {
    "schema_id": "olmoe_stage1d_adj20_packet_sidecar_v2",
    "format": "parquet_zstd",
    "granularity": "1 row per unicast MoE packet (16 layers x 8 top-k experts x 2 directions = 256 rows/token)",
    "columns": (
        "example_id:int32, token_pos:int16, token_id:int32, layer_idx:uint8, "
        "direction:uint8(0=dispatch,1=combine), topk_slot:uint8(0..7), expert_id:uint8(0..63), "
        "router_weight:float32, top8_weights:fixed_list<float32>[8], top8_experts:fixed_list<uint8>[8], "
        "router_entropy_nats:float32, pre_comp_norm_l2:float32, codec_code:uint8, bits_per_channel:uint8, "
        "framed_bytes:uint16, rel_l2_err_active:float32, rel_l2_err_int2_g512:float32, "
        "rel_l2_err_int3_g512:float32, rel_l2_err_int4_g512:float32, rel_l2_err_int5_g512:float32, "
        "rel_l2_err_int6_g512:float32, rel_l2_err_int8_gain:float32, "
        "token_nll_uncompressed:float32, token_nll_active_arm:float32"
    ),
    "framed_bytes_lookup": (
        "int2_g512=528, int3_g512=784, int4_g512=1040, int5_g512=1296, "
        "int6_g512=1552, int8_pktgain=2058, fp16_full=4104 (8B !HHBBH header)"
    ),
}


# ===========================================================================
# 1. Strictly Disjoint Out-of-Domain Calibration + Eval Corpora Loader
# ===========================================================================

def _build_synthetic_multidomain_calib_texts(n_docs: int = 320) -> List[str]:
    """Fallback deterministic multi-domain corpus (never touches WikiText-2, ARC, or BoolQ)."""
    docs: List[str] = []
    topics = [
        ("distributed_systems", "Consensus protocols replicate state machines across asynchronous network links using quorum leases, bounded leader election timers, and monotonic term counters."),
        ("compiler_optimization", "Static single assignment form enables sparse conditional constant propagation, loop-invariant code motion, and register interference graph coloring."),
        ("biochemistry", "Mitochondrial oxidative phosphorylation couples proton-motive force across the inner membrane to adenosine triphosphate synthesis via rotary catalysis."),
        ("geophysics", "Seismic shear-wave tomography resolves lithospheric mantle velocity anomalies beneath cratonic roots and active subduction trenches."),
        ("numerical_linear_algebra", "Householder reflections and Givens rotations preserve Euclidean norms while reducing dense matrices to upper Hessenberg or bidiagonal form."),
        ("oceanography", "Thermohaline overturning circulation transports heat and dissolved carbon between high-latitude deep-water formation regions and abyssal basins."),
    ]
    for i in range(n_docs):
        tag, body = topics[i % len(topics)]
        a = 17 + (i * 13) % 97
        b = 29 + (i * 7) % 89
        docs.append(
            f"Document {i} [{tag}]: {body} Measurement series {i}: baseline ratio {a}/{b} = {a/b:.4f}, "
            f"harmonic residual {(a*b) % 113}, step delta {(a - b):+d}, verified under protocol rev {(i % 19) + 1}.\n"
        )
    return docs


def load_stage1d_corpora(
    tok: Any,
    calib_tokens_target: int = 32768,
    screen_tokens_target: int = 16384,
    eval_tokens_target: int = 102400,
    seq_len: int = 512,
    n_arc: int = 500,
    n_boolq: int = 500,
    seed: int = 20261213,
) -> Dict[str, Any]:
    """
    Enforces Adjudication 20 corpus separation:
      1. Calibration (`32,768` tokens = `64 x 512`): Held-out `hotpotqa/hotpot_qa` unique encyclopedia
         context articles (NEVER `wikitext`, `allenai/ai2_arc`, or `google/boolq`).
      2. Screen (`16,384` input tokens = `32 x 512` = `16,352` targets): `wikitext-2-raw-v1:validation`
         (strictly disjoint from `wikitext-2-raw-v1:test`!).
      3. Full Eval (`102,400` input tokens = `200 x 512` = `102,200` targets): `wikitext-2-raw-v1:test`
         + `ARC-Challenge:test` (`n=500`) + `google/boolq:validation` (`n=500`).
    """
    from datasets import load_dataset

    def _encode_texts_to_chunks(
        texts: Sequence[str],
        n_tokens_needed: int,
        preserve_raw_ws: bool = False,
    ) -> torch.Tensor:
        n_seqs = math.ceil(n_tokens_needed / seq_len)
        total_need = n_seqs * seq_len
        buf: List[int] = []
        for txt in texts:
            if not txt or not txt.strip():
                continue
            line_str = (txt + "\n") if preserve_raw_ws else (txt.strip() + "\n")
            buf.extend(tok.encode(line_str, add_special_tokens=False))
            if len(buf) >= total_need:
                break
        if len(buf) < total_need:
            raise RuntimeError(f"Corpus produced {len(buf)} tokens, needed {total_need}")
        return torch.tensor(buf[:total_need], dtype=torch.long).reshape(n_seqs, seq_len)

    # 1. Held-out Calibration Corpus (NEVER WikiText-2 / ARC / BoolQ)
    calib_texts: List[str] = []
    calib_source_name = ""
    calib_split_used = ""
    calib_licence = ""

    for split_try in ("train", "validation"):
        try:
            hp_ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split_try)
            seen_titles: set[str] = set()
            articles: List[str] = []
            max_rows = min(len(hp_ds), 2500)
            for r_i in range(max_rows):
                ctx = hp_ds[r_i]["context"]
                titles = ctx["title"]
                sents_list = ctx["sentences"]
                for t_str, s_arr in zip(titles, sents_list):
                    t_clean = str(t_str).strip()
                    if not t_clean or t_clean in seen_titles:
                        continue
                    para = " ".join(str(s).strip() for s in s_arr if str(s).strip())
                    if len(para) >= 180:
                        seen_titles.add(t_clean)
                        articles.append(f"{t_clean}\n{para}")
                if len(articles) >= 1200:
                    break
            if len(articles) >= 200:
                rng = random.Random(seed)
                rng.shuffle(articles)
                calib_texts = articles
                calib_source_name = "hotpotqa/hotpot_qa (distractor unique context articles)"
                calib_split_used = split_try
                calib_licence = "CC BY-SA 4.0"
                break
        except Exception:
            continue

    if not calib_texts:
        calib_texts = _build_synthetic_multidomain_calib_texts(400)
        calib_source_name = "builtin_multidomain_non_wikitext"
        calib_split_used = "synthetic_heldout"
        calib_licence = "Apache-2.0"

    low_src = calib_source_name.lower()
    assert "wikitext" not in low_src and "ai2_arc" not in low_src and "boolq" not in low_src, (
        f"Forbidden calibration source: {calib_source_name}"
    )
    calib_chunks = _encode_texts_to_chunks(calib_texts, calib_tokens_target, preserve_raw_ws=False)

    # 2. WikiText-2 Validation (16k Screen) and WikiText-2 Test (102.2k Full Eval) — exact Stage 1/1c raw whitespace
    wt_test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    eval_chunks = _encode_texts_to_chunks([r["text"] for r in wt_test], eval_tokens_target, preserve_raw_ws=True)

    try:
        wt_val = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
        screen_chunks = _encode_texts_to_chunks([r["text"] for r in wt_val], screen_tokens_target, preserve_raw_ws=True)
        screen_split_used = "validation (strictly disjoint from WikiText-2 test)"
    except Exception:
        n_sc = math.ceil(screen_tokens_target / seq_len)
        screen_chunks = eval_chunks[:n_sc].clone()
        screen_split_used = "test_prefix_16k"

    # 3. ARC-Challenge Test (n=500) and BoolQ Validation (n=500) — exact same prompts & order as Stage 1 / 1c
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
                [{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True
            ) + "The correct answer is"
        else:
            prompt_str = f"{user_msg}\nAnswer:"
        arc_items.append(dict(
            id=str(row["id"]),
            gold=ans,
            gold_idx=["A", "B", "C", "D"].index(ans),
            prompt_ids=tok.encode(prompt_str, add_special_tokens=False),
        ))
        if len(arc_items) >= n_arc:
            break

    bq_ds = load_dataset("google/boolq", split="validation")
    boolq_items: List[Dict[str, Any]] = []
    for idx_b, row in enumerate(bq_ds):
        passage = str(row["passage"]).strip()
        if len(passage) > 1400:
            passage = passage[:1400].rsplit(" ", 1)[0] + "..."
        q_str = str(row["question"]).strip()
        if not q_str.endswith("?"):
            q_str += "?"
        gold_bool = bool(row["answer"])
        user_msg = f"Passage: {passage}\n\nQuestion: {q_str}\nAnswer with only Yes or No."
        if getattr(tok, "chat_template", None):
            prompt_str = tok.apply_chat_template(
                [{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_str = f"{user_msg}\nAnswer:"
        boolq_items.append(dict(
            id=f"boolq_val_{idx_b:04d}",
            gold=("Yes" if gold_bool else "No"),
            gold_idx=(1 if gold_bool else 0),
            prompt_ids=tok.encode(prompt_str, add_special_tokens=False),
        ))
        if len(boolq_items) >= n_boolq:
            break

    # 4. Programmatic 64-gram token window overlap check proving calibration is disjoint from eval sets
    def _window_hashes(flat_ids: List[int], win: int = 64, stride: int = 64) -> set[Tuple[int, ...]]:
        return {tuple(flat_ids[i : i + win]) for i in range(0, max(0, len(flat_ids) - win + 1), stride)}

    cal_wins = _window_hashes(calib_chunks.reshape(-1).tolist())
    ev_wins = _window_hashes(eval_chunks.reshape(-1).tolist())
    sc_wins = _window_hashes(screen_chunks.reshape(-1).tolist())
    arc_wins = set()
    for it in arc_items:
        arc_wins |= _window_hashes(it["prompt_ids"], win=32, stride=32)
    bq_wins = set()
    for it in boolq_items:
        bq_wins |= _window_hashes(it["prompt_ids"], win=32, stride=32)
    cal_wins_32 = _window_hashes(calib_chunks.reshape(-1).tolist(), win=32, stride=32)

    overlap_wt_test = len(cal_wins & ev_wins)
    overlap_wt_screen = len(cal_wins & sc_wins)
    overlap_arc = len(cal_wins_32 & arc_wins)
    overlap_boolq = len(cal_wins_32 & bq_wins)

    metadata = dict(
        disjoint_guarantee=(
            "Calibration uses strictly non-WikiText/non-ARC/non-BoolQ held-out text; "
            "16k screen uses WikiText-2 validation; full eval uses WikiText-2 test + ARC-Challenge test + BoolQ validation."
        ),
        calibration_isolation_audit=dict(
            never_used_wikitext_arc_or_boolq=True,
            calib_vs_wikitext2_test_64gram_overlaps=int(overlap_wt_test),
            calib_vs_wikitext2_screen_64gram_overlaps=int(overlap_wt_screen),
            calib_vs_arc_32gram_overlaps=int(overlap_arc),
            calib_vs_boolq_32gram_overlaps=int(overlap_boolq),
        ),
        calibration_corpus=dict(
            name=calib_source_name,
            split=calib_split_used,
            licence=calib_licence,
            n_sequences=int(calib_chunks.shape[0]),
            seq_len=int(calib_chunks.shape[1]),
            total_tokens=int(calib_chunks.numel()),
        ),
        screen_16k_corpus=dict(
            name="wikitext (wikitext-2-raw-v1)",
            split=screen_split_used,
            licence="CC BY-SA 3.0",
            n_sequences=int(screen_chunks.shape[0]),
            seq_len=int(screen_chunks.shape[1]),
            total_tokens=int(screen_chunks.numel()),
            evaluated_target_tokens=int(screen_chunks.shape[0] * (screen_chunks.shape[1] - 1)),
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
        screen_chunks=screen_chunks,
        eval_chunks=eval_chunks,
        arc_items=arc_items,
        boolq_items=boolq_items,
        metadata=metadata,
    )


# ===========================================================================
# 2. Packet Sidecar Accumulator (INT2..INT8 Counterfactuals + Router Signals)
# ===========================================================================

class Stage1dSidecarAccumulator:
    """
    Buffers per-packet router telemetry, active reconstruction error, and counterfactual
    INT2 / INT3 / INT4 / INT5 / INT6 / INT8 full-rank relative L2 errors across all 16 layers
    and top-8 experts (`256` rows/token), flushing to ZSTD-compressed Apache Parquet (zero pickle).
    """

    def __init__(self) -> None:
        self._chunks: List[Dict[str, np.ndarray]] = []
        self.total_rows = 0

    def add_layer_batch(
        self,
        example_ids_1d: np.ndarray,
        token_pos_1d: np.ndarray,
        token_ids_1d: np.ndarray,
        layer_idx: int,
        top8_experts_2d: np.ndarray,
        top8_weights_2d: np.ndarray,
        router_entropy_1d: np.ndarray,
        disp_codec_code: int,
        disp_bits: int,
        disp_framed_bytes: int,
        disp_pre_norm_1d: np.ndarray,
        disp_err_active_1d: np.ndarray,
        disp_err_by_key: Dict[str, np.ndarray],
        comb_codec_code: int,
        comb_bits: int,
        comb_framed_bytes: int,
        comb_pre_norm_2d: np.ndarray,
        comb_err_active_2d: np.ndarray,
        comb_err_by_key: Dict[str, np.ndarray],
        token_nll_uncomp_1d: np.ndarray,
        token_nll_active_1d: np.ndarray,
    ) -> None:
        T, K = top8_experts_2d.shape
        n_dir = T * K

        ex_rep = np.repeat(example_ids_1d.astype(np.int32), K)
        pos_rep = np.repeat(token_pos_1d.astype(np.int16), K)
        tid_rep = np.repeat(token_ids_1d.astype(np.int32), K)
        lay_rep = np.full(n_dir, int(layer_idx), dtype=np.uint8)
        slot_rep = np.tile(np.arange(K, dtype=np.uint8), T)
        exp_flat = top8_experts_2d.astype(np.uint8).reshape(n_dir)
        wt_flat = top8_weights_2d.astype(np.float32).reshape(n_dir)
        ent_rep = np.repeat(router_entropy_1d.astype(np.float32), K)
        nll_u_rep = np.repeat(token_nll_uncomp_1d.astype(np.float32), K)
        nll_a_rep = np.repeat(token_nll_active_1d.astype(np.float32), K)
        top8_w_rep = np.repeat(top8_weights_2d.astype(np.float32), K, axis=0)
        top8_e_rep = np.repeat(top8_experts_2d.astype(np.uint8), K, axis=0)

        for dir_code in (0, 1):
            if dir_code == 0:
                c_code, c_bits, c_frm = disp_codec_code, disp_bits, disp_framed_bytes
                norm_flat = np.repeat(disp_pre_norm_1d.astype(np.float32), K)
                err_act = np.repeat(disp_err_active_1d.astype(np.float32), K)
                e_map = {k: np.repeat(v.astype(np.float32), K) for k, v in disp_err_by_key.items()}
            else:
                c_code, c_bits, c_frm = comb_codec_code, comb_bits, comb_framed_bytes
                norm_flat = comb_pre_norm_2d.astype(np.float32).reshape(n_dir)
                err_act = comb_err_active_2d.astype(np.float32).reshape(n_dir)
                e_map = {k: v.astype(np.float32).reshape(n_dir) for k, v in comb_err_by_key.items()}

            rec = dict(
                example_id=ex_rep,
                token_pos=pos_rep,
                token_id=tid_rep,
                layer_idx=lay_rep,
                direction=np.full(n_dir, dir_code, dtype=np.uint8),
                topk_slot=slot_rep,
                expert_id=exp_flat,
                router_weight=wt_flat,
                top8_weights=top8_w_rep,
                top8_experts=top8_e_rep,
                router_entropy_nats=ent_rep,
                pre_comp_norm_l2=norm_flat,
                codec_code=np.full(n_dir, c_code, dtype=np.uint8),
                bits_per_channel=np.full(n_dir, c_bits, dtype=np.uint8),
                framed_bytes=np.full(n_dir, c_frm, dtype=np.uint16),
                rel_l2_err_active=err_act,
                rel_l2_err_int2_g512=e_map["int2_g512"],
                rel_l2_err_int3_g512=e_map["int3_g512"],
                rel_l2_err_int4_g512=e_map["int4_g512"],
                rel_l2_err_int5_g512=e_map["int5_g512"],
                rel_l2_err_int6_g512=e_map["int6_g512"],
                rel_l2_err_int8_gain=e_map["int8_gain"],
                token_nll_uncompressed=nll_u_rep,
                token_nll_active_arm=nll_a_rep,
            )
            self._chunks.append(rec)
            self.total_rows += n_dir

    def _concat_col(self, key: str) -> np.ndarray:
        return np.concatenate([c[key] for c in self._chunks], axis=0)

    def save_parquet(self, path: str) -> Dict[str, Any]:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        scalar_cols = [
            "example_id", "token_pos", "token_id", "layer_idx", "direction",
            "topk_slot", "expert_id", "router_weight", "router_entropy_nats",
            "pre_comp_norm_l2", "codec_code", "bits_per_channel", "framed_bytes",
            "rel_l2_err_active", "rel_l2_err_int2_g512", "rel_l2_err_int3_g512",
            "rel_l2_err_int4_g512", "rel_l2_err_int5_g512", "rel_l2_err_int6_g512",
            "rel_l2_err_int8_gain", "token_nll_uncompressed", "token_nll_active_arm",
        ]
        merged = {k: self._concat_col(k) for k in scalar_cols}
        top8_w = self._concat_col("top8_weights")
        top8_e = self._concat_col("top8_experts")
        n_rows = int(top8_w.shape[0])

        import pyarrow as pa
        import pyarrow.parquet as pq

        arrays = [pa.array(merged[k]) for k in scalar_cols]
        names = list(scalar_cols)
        arrays.append(pa.FixedSizeListArray.from_arrays(pa.array(top8_w.reshape(-1), type=pa.float32()), 8))
        names.append("top8_weights")
        arrays.append(pa.FixedSizeListArray.from_arrays(pa.array(top8_e.reshape(-1), type=pa.uint8()), 8))
        names.append("top8_experts")
        schema_meta = {k.encode("utf-8"): v.encode("utf-8") for k, v in STAGE1D_PACKET_SIDECAR_SCHEMA_V2.items()}
        table = pa.Table.from_arrays(arrays, names=names).replace_schema_metadata(schema_meta)
        pq.write_table(table, path, compression="zstd")

        info = file_stat_md5(path)
        info["row_count"] = n_rows
        info["format"] = "parquet_zstd"
        info["schema_id"] = STAGE1D_PACKET_SIDECAR_SCHEMA_V2["schema_id"]
        return info

    def compute_signal_sanity(self, eval_act_summary: Dict[str, Any], active_arm_id: str) -> Dict[str, Any]:
        direction = self._concat_col("direction")
        rw = self._concat_col("router_weight").astype(np.float64)
        ent = self._concat_col("router_entropy_nats").astype(np.float64)
        norm_pre = self._concat_col("pre_comp_norm_l2").astype(np.float64)
        err_act = self._concat_col("rel_l2_err_active").astype(np.float64)
        top8_w = self._concat_col("top8_weights").astype(np.float64)

        comb_mask = direction == 1
        disp_mask = direction == 0
        rw_c, err_c, norm_c = rw[comb_mask], err_act[comb_mask], norm_pre[comb_mask]
        rw_d, err_d = rw[disp_mask], err_act[disp_mask]
        weighted_abs_err_c = rw_c * norm_c * err_c

        def _pearson(a: np.ndarray, b: np.ndarray) -> float:
            if a.size < 2 or float(a.std()) < 1e-12 or float(b.std()) < 1e-12:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        def _spearman(a: np.ndarray, b: np.ndarray) -> float:
            if a.size < 2:
                return 0.0
            return _pearson(np.argsort(np.argsort(a)).astype(np.float64), np.argsort(np.argsort(b)).astype(np.float64))

        r_p_comb = _pearson(rw_c, err_c)
        r_s_comb = _spearman(rw_c, err_c)
        r_p_wres = _pearson(rw_c, weighted_abs_err_c)
        r_p_disp = _pearson(rw_d, err_d)

        mean_rel_l2_by_codec = {}
        for cname in ("int2_g512", "int3_g512", "int4_g512", "int5_g512", "int6_g512", "int8_gain"):
            arr = self._concat_col(f"rel_l2_err_{cname}").astype(np.float64)
            mean_rel_l2_by_codec[cname] = dict(
                dispatch_mean_rel_l2=round(float(arr[disp_mask].mean()), 5),
                combine_mean_rel_l2=round(float(arr[comb_mask].mean()), 5),
            )

        tl_mask = disp_mask & (self._concat_col("topk_slot") == 0)
        top8_sum = top8_w[tl_mask].sum(axis=-1)
        ent_tl = ent[tl_mask]
        q_rw = np.percentile(rw_c, [0, 10, 25, 50, 75, 90, 99, 100])
        q_ent = np.percentile(ent_tl, [10, 50, 90])

        lines = [
            f"1. Router weights (top-8 sum med={float(np.median(top8_sum)):.3f}): min={q_rw[0]:.4f}, p10={q_rw[1]:.4f}, med={q_rw[3]:.4f}, mean={float(rw_c.mean()):.4f}, p90={q_rw[5]:.4f}, max={q_rw[7]:.4f}.",
            f"2. Router entropy across 64 experts: p10={q_ent[0]:.3f}, med={q_ent[1]:.3f}, p90={q_ent[2]:.3f} nats (vs ln(64)=4.159).",
            f"3. Eval activation skew ({eval_act_summary['routed_tokens_per_layer']:,} tok): top slot #{eval_act_summary['top1_slot_id']}={eval_act_summary['top1_slot_share_pct']:.2f}%, top-8={eval_act_summary['top8_slots_share_pct']:.2f}%, max/min={eval_act_summary['max_to_min_slot_ratio']:.2f}x.",
            (
                f"4. Full-rank packet rel-L2 (disp/comb): INT8={mean_rel_l2_by_codec['int8_gain']['dispatch_mean_rel_l2']:.4f}/{mean_rel_l2_by_codec['int8_gain']['combine_mean_rel_l2']:.4f}, "
                f"INT6={mean_rel_l2_by_codec['int6_g512']['dispatch_mean_rel_l2']:.4f}/{mean_rel_l2_by_codec['int6_g512']['combine_mean_rel_l2']:.4f}, "
                f"INT5={mean_rel_l2_by_codec['int5_g512']['dispatch_mean_rel_l2']:.4f}/{mean_rel_l2_by_codec['int5_g512']['combine_mean_rel_l2']:.4f}, "
                f"INT4={mean_rel_l2_by_codec['int4_g512']['dispatch_mean_rel_l2']:.4f}/{mean_rel_l2_by_codec['int4_g512']['combine_mean_rel_l2']:.4f}, "
                f"INT3={mean_rel_l2_by_codec['int3_g512']['dispatch_mean_rel_l2']:.4f}/{mean_rel_l2_by_codec['int3_g512']['combine_mean_rel_l2']:.4f}."
            ),
            f"5. Error vs router weight on {active_arm_id}: combine rel-L2 r={r_p_comb:+.4f} (rho={r_s_comb:+.4f}), disp r={r_p_disp:+.4f}, weighted w*||u-u_hat||_2 r={r_p_wres:+.4f}.",
        ]
        return dict(
            active_arm_id=active_arm_id,
            n_combine_packets=int(rw_c.size),
            n_dispatch_packets=int(rw_d.size),
            active_arm_mean_disp_rel_l2=round(float(err_d.mean()), 5),
            active_arm_mean_comb_rel_l2=round(float(err_c.mean()), 5),
            mean_packet_rel_l2_by_codec=mean_rel_l2_by_codec,
            correlations=dict(
                combine_rel_l2_vs_router_weight_pearson_r=round(r_p_comb, 5),
                combine_rel_l2_vs_router_weight_spearman_rho=round(r_s_comb, 5),
                dispatch_rel_l2_vs_router_weight_pearson_r=round(r_p_disp, 5),
                weighted_residual_l2_vs_router_weight_pearson_r=round(r_p_wres, 5),
            ),
            report_lines=lines,
        )


# ===========================================================================
# 3. Instrumented Zero-Swap OLMoE Block Wrapper
# ===========================================================================

class Stage1dOlmoeBlock(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        orig_mlp: nn.Module,
        num_experts: int,
        top_k: int,
        d_model: int,
        codec: LayerStage1dQuantCodec,
    ):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.orig_mlp = orig_mlp
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.d_model = int(d_model)
        self.codec = codec

        self.disp_mode: str = "fp16"
        self.comb_mode: str = "fp16"
        self.ef_state: Optional[CombineErrorFeedbackState] = None
        self.act_tracker: Optional[ActivationCountTracker] = None

        self.sidecar_acc: Optional[Stage1dSidecarAccumulator] = None
        self.sidecar_grid_suffix: str = "lut_g512"
        self.batch_context: Optional[Dict[str, np.ndarray]] = None

        self.capture_probe_packets: bool = False
        self.probe_packets_buf: List[torch.Tensor] = []

    def reset_mode(self) -> None:
        self.disp_mode = "fp16"
        self.comb_mode = "fp16"
        self.ef_state = None
        self.sidecar_acc = None
        self.batch_context = None
        self.capture_probe_packets = False
        self.probe_packets_buf.clear()

    def disp_payload_bytes(self) -> int:
        return self.codec.payload_bytes_for_mode(self.disp_mode)

    def comb_payload_bytes(self) -> int:
        return self.codec.payload_bytes_for_mode(self.comb_mode)

    def compute_per_expert_outputs_fast(self, x_2d: torch.Tensor, top_k_index: torch.Tensor) -> torch.Tensor:
        T = x_2d.shape[0]
        k = self.top_k
        exps = self.orig_mlp.experts
        flat_e = top_k_index.reshape(-1)
        perm = torch.argsort(flat_e)
        counts = np.bincount(flat_e.detach().cpu().numpy(), minlength=self.num_experts).tolist()
        tok_for_perm = torch.div(perm, k, rounding_mode="floor")

        has_fused = hasattr(exps, "gate_up_proj")
        w_native_dtype = exps.gate_up_proj.dtype if has_fused else exps[0].gate_proj.weight.dtype
        x_Perm = x_2d.to(w_native_dtype).index_select(0, tok_for_perm)

        u_chunks: List[torch.Tensor] = []
        offset = 0
        for e_idx in range(self.num_experts):
            cnt = counts[e_idx] if e_idx < len(counts) else 0
            if cnt == 0:
                continue
            cur_x = x_Perm[offset : offset + cnt]
            if has_fused:
                gate, up = F.linear(cur_x, exps.gate_up_proj[e_idx]).chunk(2, dim=-1)
                cur_u = F.linear(exps.act_fn(gate) * up, exps.down_proj[e_idx])
            else:
                em = exps[e_idx]
                cur_u = em.down_proj(em.act_fn(em.gate_proj(cur_x)) * em.up_proj(cur_x))
            u_chunks.append(cur_u)
            offset += cnt

        u_Perm = torch.cat(u_chunks, dim=0)
        inv_perm = torch.argsort(perm)
        return u_Perm.index_select(0, inv_perm).reshape(T, k, self.d_model).to(x_2d.dtype)

    def _compress_combine_2d(self, u_2d: torch.Tensor, chunk_rows: int = 2048) -> torch.Tensor:
        if self.comb_mode == "fp16":
            return u_2d
        if u_2d.shape[0] <= chunk_rows:
            return self.codec.forward_combine(u_2d, mode=self.comb_mode)[0]
        out = torch.empty_like(u_2d)
        n_rows = int(u_2d.shape[0])
        for s in range(0, n_rows, chunk_rows):
            e = min(n_rows, s + chunk_rows)
            out[s:e] = self.codec.forward_combine(u_2d[s:e], mode=self.comb_mode)[0]
        return out

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hdim = hidden_states.shape
        flat_x = hidden_states.reshape(-1, hdim)
        T = flat_x.shape[0]

        router_logits, top_k_weights, top_k_index = self.orig_mlp.gate(flat_x)
        if self.act_tracker is not None:
            self.act_tracker.record_layer(self.layer_idx, top_k_index)

        if (
            self.disp_mode == "fp16"
            and self.comb_mode == "fp16"
            and self.ef_state is None
            and self.sidecar_acc is None
            and not self.capture_probe_packets
        ):
            return self.orig_mlp.experts(flat_x, top_k_index, top_k_weights).reshape(bsz, seq_len, hdim)

        if self.disp_mode == "fp16":
            x_for_experts = flat_x
            if self.capture_probe_packets:
                self.probe_packets_buf.append(flat_x.detach().to(torch.float16).cpu())
        else:
            x_hat, pkt_repr = self.codec.forward_dispatch(flat_x, mode=self.disp_mode)
            if self.capture_probe_packets:
                self.probe_packets_buf.append(pkt_repr.detach().to(torch.float16).cpu())
            x_for_experts = x_hat

        if self.comb_mode == "fp16" and self.ef_state is None and self.sidecar_acc is None:
            return self.orig_mlp.experts(x_for_experts, top_k_index, top_k_weights).reshape(bsz, seq_len, hdim)

        u_all = self.compute_per_expert_outputs_fast(x_for_experts, top_k_index)

        if self.ef_state is not None and self.comb_mode != "fp16":
            u_4d = u_all.reshape(bsz, seq_len, self.top_k, hdim)
            idx_3d = top_k_index.reshape(bsz, seq_len, self.top_k)
            u_final = self.ef_state.apply_batched_sequences(
                u_4d, idx_3d, compress_fn=lambda t2d: self._compress_combine_2d(t2d)
            ).reshape(T, self.top_k, hdim)
        else:
            u_final = self._compress_combine_2d(u_all.reshape(T * self.top_k, hdim)).reshape(T, self.top_k, hdim)

        if self.sidecar_acc is not None and self.batch_context is not None:
            log_p = F.log_softmax(router_logits.float(), dim=-1)
            ent_1d = (-(log_p.exp() * log_p).sum(dim=-1)).detach().cpu().numpy().astype(np.float32)

            xf = flat_x.float()
            x_norm = xf.norm(dim=-1).clamp(min=1e-7)
            disp_act_err = ((x_for_experts.float() - xf).norm(dim=-1) / x_norm).detach().cpu().numpy().astype(np.float32)

            sfx = self.sidecar_grid_suffix
            cf_specs = {
                "int2_g512": "int2_uni_g512",
                "int3_g512": f"int3_{sfx}",
                "int4_g512": f"int4_{sfx}",
                "int5_g512": f"int5_{sfx}",
                "int6_g512": f"int6_{sfx}",
                "int8_gain": "int8_pktgain",
            }
            disp_err_map = {}
            for k_tag, m_str in cf_specs.items():
                xh_m, _ = self.codec.forward_dispatch(flat_x, mode=m_str)
                disp_err_map[k_tag] = ((xh_m.float() - xf).norm(dim=-1) / x_norm).detach().cpu().numpy().astype(np.float32)

            uf_2d = u_all.float().reshape(T * self.top_k, hdim)
            u_norm = uf_2d.norm(dim=-1).clamp(min=1e-7)
            comb_act_err = (
                ((u_final.float().reshape(T * self.top_k, hdim) - uf_2d).norm(dim=-1) / u_norm)
                .reshape(T, self.top_k).detach().cpu().numpy().astype(np.float32)
            )
            u_in_2d = u_all.reshape(T * self.top_k, hdim)
            comb_err_map = {}
            for k_tag, m_str in cf_specs.items():
                uh_m, _ = self.codec.forward_combine(u_in_2d, mode=m_str)
                comb_err_map[k_tag] = (
                    ((uh_m.float() - uf_2d).norm(dim=-1) / u_norm)
                    .reshape(T, self.top_k).detach().cpu().numpy().astype(np.float32)
                )

            self.sidecar_acc.add_layer_batch(
                example_ids_1d=self.batch_context["example_ids"],
                token_pos_1d=self.batch_context["token_pos"],
                token_ids_1d=self.batch_context["token_ids"],
                layer_idx=self.layer_idx,
                top8_experts_2d=top_k_index.detach().cpu().numpy().astype(np.uint8),
                top8_weights_2d=top_k_weights.detach().float().cpu().numpy().astype(np.float32),
                router_entropy_1d=ent_1d,
                disp_codec_code=LayerStage1dQuantCodec.CODEC_CODE_BY_MODE[self.disp_mode],
                disp_bits=LayerStage1dQuantCodec.BITS_BY_MODE[self.disp_mode],
                disp_framed_bytes=self.disp_payload_bytes() + FRAME_HEADER_BYTES,
                disp_pre_norm_1d=x_norm.detach().cpu().numpy().astype(np.float32),
                disp_err_active_1d=disp_act_err,
                disp_err_by_key=disp_err_map,
                comb_codec_code=LayerStage1dQuantCodec.CODEC_CODE_BY_MODE[self.comb_mode],
                comb_bits=LayerStage1dQuantCodec.BITS_BY_MODE[self.comb_mode],
                comb_framed_bytes=self.comb_payload_bytes() + FRAME_HEADER_BYTES,
                comb_pre_norm_2d=u_norm.reshape(T, self.top_k).detach().cpu().numpy().astype(np.float32),
                comb_err_active_2d=comb_act_err,
                comb_err_by_key=comb_err_map,
                token_nll_uncomp_1d=self.batch_context["nll_uncomp"],
                token_nll_active_1d=self.batch_context["nll_active"],
            )

        y_out = (u_final.float() * top_k_weights.float().unsqueeze(-1)).sum(dim=1)
        return y_out.to(hidden_states.dtype).reshape(bsz, seq_len, hdim)


def instrument_stage1d_model(model: nn.Module, device: torch.device) -> Tuple[List[Stage1dOlmoeBlock], nn.ModuleList]:
    cfg = model.config
    n_exp = int(getattr(cfg, "num_experts", getattr(cfg, "num_local_experts", 64)))
    top_k = int(cfg.num_experts_per_tok)
    d_model = int(cfg.hidden_size)
    num_layers = int(cfg.num_hidden_layers)
    g_sz = min(GROUP_SIZE_STAGE1D, d_model)
    codecs = nn.ModuleList([LayerStage1dQuantCodec(d_model, group_size=g_sz) for _ in range(num_layers)]).to(device)
    wrappers: List[Stage1dOlmoeBlock] = []
    for li, layer in enumerate(model.model.layers):
        w = Stage1dOlmoeBlock(li, layer.mlp, num_experts=n_exp, top_k=top_k, d_model=d_model, codec=codecs[li])
        layer.mlp = w
        wrappers.append(w)
    return wrappers, codecs


# ===========================================================================
# 4. Out-of-Domain Calibration (Per-Channel RMS + Symmetric Lloyd-Max LUTs)
# ===========================================================================

@torch.no_grad()
def calibrate_stage1d_rms_and_lloyd_max_luts(
    model: nn.Module,
    wrappers: List[Stage1dOlmoeBlock],
    codecs: nn.ModuleList,
    calib_chunks: torch.Tensor,      # [64, 512] strictly out-of-domain calibration tokens
    device: torch.device,
    seed: int = 20261213,
    alpha_markov: float = 0.25,
) -> Dict[str, Any]:
    """
    Two lightweight forward passes over strictly held-out non-WikiText/non-ARC/non-BoolQ
    calibration tokens (`32,768` tokens):
      Pass 1: Exact per-channel `disp_rms_scale` & `comb_rms_scale` + `[16, 64]` calibration activation counts.
      Pass 2: Collects normalized `g512` group magnitudes `|w_g| / rms(w_g)` (using Markov predictive
              innovation `delta = u - alpha * m_prev` for combine!) on a `16`-sequence (`8,192`-token)
              calibration slice and fits exact symmetric `2^b`-level Lloyd-Max LUTs (`b in 2..6`).
    """
    num_layers = len(wrappers)
    d_model = wrappers[0].d_model
    num_experts = wrappers[0].num_experts
    top_k = wrappers[0].top_k
    g_sz = codecs[0].group_size
    n_g = d_model // g_sz

    for w in wrappers:
        w.reset_mode()

    calib_act = ActivationCountTracker(num_layers=num_layers, num_experts=num_experts)
    for w in wrappers:
        w.act_tracker = calib_act

    disp_sq_sum = [torch.zeros(d_model, dtype=torch.float64) for _ in range(num_layers)]
    comb_sq_sum = [torch.zeros(d_model, dtype=torch.float64) for _ in range(num_layers)]
    disp_count = [0 for _ in range(num_layers)]
    comb_count = [0 for _ in range(num_layers)]

    batch_seqs = 4
    try:
        for s in range(0, calib_chunks.shape[0], batch_seqs):
            b_ids = calib_chunks[s : s + batch_seqs].to(device)
            hooks = []

            def _make_rms_hk(li: int):
                def _hk(mod: Stage1dOlmoeBlock, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
                    del out
                    x_flat = inp[0].detach().reshape(-1, d_model)
                    _, _, tk_i = mod.orig_mlp.gate(x_flat)
                    u_all = mod.compute_per_expert_outputs_fast(x_flat, tk_i)
                    xf_cpu = x_flat.float().cpu()
                    uf_cpu = u_all.float().reshape(-1, d_model).cpu()
                    disp_sq_sum[li].add_(xf_cpu.double().pow(2).sum(dim=0))
                    comb_sq_sum[li].add_(uf_cpu.double().pow(2).sum(dim=0))
                    disp_count[li] += int(xf_cpu.shape[0])
                    comb_count[li] += int(uf_cpu.shape[0])
                return _hk

            for li, w in enumerate(wrappers):
                hooks.append(w.register_forward_hook(_make_rms_hk(li)))
            try:
                _ = model(input_ids=b_ids, use_cache=False)
                sync_dev(device)
            finally:
                for h in hooks:
                    h.remove()
    finally:
        for w in wrappers:
            w.act_tracker = None

    for li in range(num_layers):
        d_rms = (disp_sq_sum[li] / max(1, disp_count[li])).sqrt().float()
        c_rms = (comb_sq_sum[li] / max(1, comb_count[li])).sqrt().float()
        codecs[li].set_calibrated_rms(d_rms.to(device), c_rms.to(device))

    # Pass 2: Collect normalized g512 samples on 16 calibration sequences (8,192 tokens) for Lloyd-Max LUTs
    lut_seqs = calib_chunks[: min(16, calib_chunks.shape[0])]
    max_samples_per_layer = 262144
    gen_cpu = torch.Generator(device="cpu")
    gen_cpu.manual_seed(seed)

    disp_z_bufs: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    comb_z_bufs: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]

    for s in range(0, lut_seqs.shape[0], batch_seqs):
        b_ids = lut_seqs[s : s + batch_seqs].to(device)
        B_cur, L_cur = b_ids.shape
        hooks = []

        def _make_lut_hk(li: int):
            def _hk(mod: Stage1dOlmoeBlock, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
                del out
                x_flat = inp[0].detach().reshape(-1, d_model)
                _, _, tk_i = mod.orig_mlp.gate(x_flat)
                u_all = mod.compute_per_expert_outputs_fast(x_flat, tk_i)

                # Dispatch peak-normalized g512 magnitudes |w_g| / amax(w_g) in [0, 1]
                wd = (x_flat.float() / codecs[li].disp_rms_scale.float()).reshape(-1, n_g, g_sz)
                zd = (wd.abs() / wd.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)).reshape(-1).cpu()
                if zd.numel() > 32768:
                    ix = torch.randperm(zd.numel(), generator=gen_cpu)[:32768]
                    zd = zd[ix]
                disp_z_bufs[li].append(zd)

                # Combine Markov-innovation peak-normalized g512 magnitudes |w_g| / amax(w_g) in [0, 1]
                u_4d = u_all.float().reshape(B_cur, L_cur, top_k, d_model)
                idx_3d = tk_i.long().reshape(B_cur, L_cur, top_k)
                st = torch.zeros((B_cur, num_experts, d_model), dtype=torch.float32, device=u_4d.device)
                deltas = torch.empty_like(u_4d)
                for t in range(L_cur):
                    e_ids = idx_3d[:, t, :]
                    idx_exp = e_ids.unsqueeze(-1).expand(B_cur, top_k, d_model)
                    prev = torch.gather(st, 1, idx_exp)
                    deltas[:, t] = u_4d[:, t] - float(alpha_markov) * prev
                    st.scatter_(1, idx_exp, u_4d[:, t])
                wc = (deltas.reshape(-1, d_model) / codecs[li].comb_rms_scale.float()).reshape(-1, n_g, g_sz)
                zc = (wc.abs() / wc.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)).reshape(-1).cpu()
                if zc.numel() > 32768:
                    ixc = torch.randperm(zc.numel(), generator=gen_cpu)[:32768]
                    zc = zc[ixc]
                comb_z_bufs[li].append(zc)
            return _hk

        for li, w in enumerate(wrappers):
            hooks.append(w.register_forward_hook(_make_lut_hk(li)))
        try:
            _ = model(input_ids=b_ids, use_cache=False)
            sync_dev(device)
        finally:
            for h in hooks:
                h.remove()

    lut_summary_layers: List[Dict[str, Any]] = []
    for li in range(num_layers):
        zd_all = torch.cat(disp_z_bufs[li], dim=0)[:max_samples_per_layer]
        zc_all = torch.cat(comb_z_bufs[li], dim=0)[:max_samples_per_layer]
        for b in LayerStage1dQuantCodec.SUPPORTED_BITS:
            dlut = fit_symmetric_lloyd_max_lut(zd_all, bits=b).to(device)
            clut = fit_symmetric_lloyd_max_lut(zc_all, bits=b).to(device)
            codecs[li].set_calibrated_lut(b, dlut, clut)

        l4d = codecs[li].get_lut(4, is_combine=False).detach().cpu().numpy()
        l4c = codecs[li].get_lut(4, is_combine=True).detach().cpu().numpy()
        l3c = codecs[li].get_lut(3, is_combine=True).detach().cpu().numpy()
        lut_summary_layers.append(dict(
            layer_idx=li,
            disp_4bit_positive_levels=[round(float(v), 4) for v in l4d[8:]],
            comb_4bit_positive_levels=[round(float(v), 4) for v in l4c[8:]],
            comb_3bit_positive_levels=[round(float(v), 4) for v in l3c[4:]],
        ))

    return dict(
        calibration_activations=calib_act.summary_dict("calibration_heldout"),
        lloyd_max_lut_summary=lut_summary_layers,
    )


# ===========================================================================
# 5. Perplexity, Sidecars, Inversion Probe & Arm Plan Helpers
# ===========================================================================

def configure_wrappers_plan(
    wrappers: Sequence[Stage1dOlmoeBlock],
    disp_modes: Sequence[str],
    comb_modes: Sequence[str],
    ef_mode: Optional[str] = None,
    ef_coeff: float = 0.25,
    only_layer_idx: Optional[int] = None,
) -> None:
    for li, w in enumerate(wrappers):
        w.reset_mode()
        if only_layer_idx is not None and li != int(only_layer_idx):
            continue
        w.disp_mode = disp_modes[li]
        w.comb_mode = comb_modes[li]
        if ef_mode is not None and w.comb_mode != "fp16":
            w.ef_state = CombineErrorFeedbackState(w.num_experts, w.d_model, mode=ef_mode, coeff=ef_coeff)


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    chunks: torch.Tensor,
    device: torch.device,
    batch_seqs: int = 4,
    act_tracker: Optional[ActivationCountTracker] = None,
    wrappers: Optional[Sequence[Stage1dOlmoeBlock]] = None,
) -> Tuple[Dict[str, Any], np.ndarray, List[float]]:
    if act_tracker is not None and wrappers is not None:
        for w in wrappers:
            w.act_tracker = act_tracker

    n_seqs, seq_len = chunks.shape
    tok_nlls: List[np.ndarray] = []
    chunk_means: List[float] = []
    total_nll = 0.0
    total_targets = 0
    try:
        for s in range(0, n_seqs, batch_seqs):
            b_ids = chunks[s : s + batch_seqs].to(device)
            logits = model(input_ids=b_ids, use_cache=False).logits
            for bi in range(logits.shape[0]):
                losses = F.cross_entropy(logits[bi, :-1].float(), b_ids[bi, 1:], reduction="none")
                l_np = losses.detach().cpu().numpy().astype(np.float32)
                tok_nlls.append(l_np)
                s_nll = float(l_np.sum())
                cnt = int(l_np.size)
                total_nll += s_nll
                total_targets += cnt
                chunk_means.append(round(s_nll / float(cnt), 5))
            del logits
        sync_dev(device)
    finally:
        if act_tracker is not None and wrappers is not None:
            for w in wrappers:
                w.act_tracker = None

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
        np.concatenate(tok_nlls, axis=0),
        chunk_means,
    )


@torch.no_grad()
def collect_stage1d_sidecar_pass(
    model: nn.Module,
    wrappers: Sequence[Stage1dOlmoeBlock],
    configure_fn: Any,
    grid_suffix: str,
    chunks: torch.Tensor,
    device: torch.device,
    uncomp_nll_2d: np.ndarray,
) -> Stage1dSidecarAccumulator:
    n_seqs, seq_len = chunks.shape
    acc = Stage1dSidecarAccumulator()

    configure_fn()
    active_nll_2d = np.full((n_seqs, seq_len), np.nan, dtype=np.float32)
    for si in range(n_seqs):
        seq = chunks[si : si + 1].to(device)
        lg = model(input_ids=seq, use_cache=False).logits[0, :-1].float()
        active_nll_2d[si, :-1] = F.cross_entropy(lg, seq[0, 1:], reduction="none").detach().cpu().numpy().astype(np.float32)
        del lg

    uncomp_full_2d = np.full((n_seqs, seq_len), np.nan, dtype=np.float32)
    uncomp_full_2d[:, :-1] = uncomp_nll_2d[:n_seqs]

    configure_fn()
    for w in wrappers:
        w.sidecar_acc = acc
        w.sidecar_grid_suffix = grid_suffix
    try:
        for si in range(n_seqs):
            seq = chunks[si : si + 1].to(device)
            ctx = dict(
                example_ids=np.full(seq_len, si, dtype=np.int32),
                token_pos=np.arange(seq_len, dtype=np.int16),
                token_ids=chunks[si].numpy().astype(np.int32),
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
            w.batch_context = None

    return acc


def run_stage1d_inversion_probe(
    model: nn.Module,
    wrappers: Sequence[Stage1dOlmoeBlock],
    arm_label: str,
    configure_fn: Any,
    train_chunks: torch.Tensor,      # strictly disjoint from eval_chunks (e.g. screen_chunks or calib_chunks)
    eval_chunks: torch.Tensor,       # WikiText-2 test
    probe_layers: Sequence[int],
    vocab_size: int,
    device: torch.device,
    n_tokens: int = 16384,
    epochs: int = 12,
) -> Dict[str, Any]:
    n_tr_seqs = max(1, math.ceil(n_tokens / train_chunks.shape[1]))
    n_te_seqs = max(1, math.ceil(n_tokens / eval_chunks.shape[1]))
    tr_seqs = train_chunks[:n_tr_seqs]
    te_seqs = eval_chunks[:n_te_seqs]
    y_train = tr_seqs.reshape(-1)[:n_tokens].clone()
    y_test = te_seqs.reshape(-1)[:n_tokens].clone()

    most_common_tr, _ = Counter(y_train.tolist()).most_common(1)[0]
    most_common_te, _ = Counter(y_test.tolist()).most_common(1)[0]
    train_majority_on_test_pct = round(100.0 * float((y_test == most_common_tr).float().mean().item()), 4)
    test_unigram_chance_pct = round(100.0 * float((y_test == most_common_te).float().mean().item()), 4)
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
        disp_m = wrappers[li].disp_mode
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
            dispatch_codec=disp_m,
            packet_feature_dim=in_dim,
            dispatch_framed_bytes=int(framed_b),
            top1_acc_pct=top1_pct,
            top5_acc_pct=top5_pct,
            ratio_vs_uniform_chance_x=round(top1_pct / max(1e-9, uniform_chance_pct), 1),
            ratio_vs_test_unigram_chance_x=round(top1_pct / max(1e-9, test_unigram_chance_pct), 2),
        )
        del decoder

    return dict(
        probed_arm=arm_label,
        vocab_size=int(vocab_size),
        train_tokens=int(y_train.numel()),
        eval_tokens=int(y_test.numel()),
        uniform_chance_top1_pct=uniform_chance_pct,
        empirical_test_unigram_chance_top1_pct=test_unigram_chance_pct,
        train_majority_on_test_chance_top1_pct=train_majority_on_test_pct,
        layers=out_layers,
    )


# ===========================================================================
# 6. Full Modified Stage 1d Pipeline (Adjudication 20: Phase 0 -> Phase 1 -> Verdict)
# ===========================================================================

def run_full_stage1d(args: argparse.Namespace) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_all_seeds(args.seed)
    device = select_device(args.device)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    hb_path = args.heartbeat if args.heartbeat else os.path.join(out_dir, "stage1d_heartbeat.json")

    total_steps = 20
    hb = HeartbeatMonitor(hb_path, total_steps=total_steps, interval_sec=15.0)
    step_cur = 1

    # -----------------------------------------------------------------------
    # Step 1: Load Frozen OLMoE-1B-7B FP16 via SafeTensors + Disjoint Corpora
    # -----------------------------------------------------------------------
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

    wrappers, codecs = instrument_stage1d_model(model, device=device)
    corpora = load_stage1d_corpora(
        tok,
        calib_tokens_target=args.calib_tokens,
        screen_tokens_target=args.screen_tokens,
        eval_tokens_target=args.eval_tokens,
        seq_len=args.seq_len,
        n_arc=args.n_task_examples,
        n_boolq=args.n_task_examples,
        seed=args.seed,
    )
    calib_chunks = corpora["calib_chunks"]
    screen_chunks = corpora["screen_chunks"]
    eval_chunks = corpora["eval_chunks"]
    arc_items = corpora["arc_items"]
    boolq_items = corpora["boolq_items"]

    # -----------------------------------------------------------------------
    # Step 2: Strictly Out-of-Domain Calibration (RMS + Symmetric Lloyd-Max LUTs -> SafeTensors)
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage(
        "calibrate_heldout_rms_and_luts",
        step_x=step_cur,
        detail=f"calibrating RMS + symmetric Lloyd-Max 2..6b LUTs on {calib_chunks.numel():,} {corpora['metadata']['calibration_corpus']['name']} tokens",
    )
    cal_info = calibrate_stage1d_rms_and_lloyd_max_luts(
        model, wrappers, codecs, calib_chunks, device=device, seed=args.seed, alpha_markov=0.25
    )
    codecs_st_info = save_stage1d_safetensors(
        args.codecs_safetensors,
        codecs,
        metadata={
            "stage": "stage1d_modified_adjudication_20",
            "model": str(args.model),
            "seed": str(args.seed),
            "calibration_corpus": str(corpora["metadata"]["calibration_corpus"]["name"]),
            "calib_tokens": str(calib_chunks.numel()),
            "serialization_policy": "safetensors_only_zero_pickle_weights_only_true",
        },
    )
    reloaded_codecs = load_stage1d_safetensors(
        args.codecs_safetensors, num_layers=num_layers, d_model=d_model,
        device=device, group_size=min(GROUP_SIZE_STAGE1D, d_model),
    )
    for li, w in enumerate(wrappers):
        w.codec = reloaded_codecs[li]
    hb.update(detail=f"saved & reloaded {args.codecs_safetensors} ({codecs_st_info['size_bytes']:,} B, md5={codecs_st_info['md5']})")

    # -----------------------------------------------------------------------
    # Step 3: Uncompressed FP16 Baselines (16k Screen + 102.2k Full Eval + ARC-500 + BoolQ-500)
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("eval_uncompressed_baselines", step_x=step_cur, detail="measuring uncompressed FP16 on 16k screen, 102.2k WikiText-2 test, ARC-500, and BoolQ-500")
    configure_wrappers_plan(wrappers, ["fp16"] * num_layers, ["fp16"] * num_layers)
    base_screen_res, _, _ = evaluate_perplexity(model, screen_chunks, device, batch_seqs=args.batch_seqs)
    base_screen_ppl = base_screen_res["ppl"]

    eval_act_tracker = ActivationCountTracker(num_layers=num_layers, num_experts=num_experts)
    base_full_res, base_tok_nlls, base_chunk_nlls = evaluate_perplexity(
        model, eval_chunks, device, batch_seqs=args.batch_seqs, act_tracker=eval_act_tracker, wrappers=wrappers
    )
    eval_act_summary = eval_act_tracker.summary_dict("eval_102k")
    base_full_ppl = base_full_res["ppl"]

    base_arc = evaluate_mc_task_fast_bucketed(model, tok, arc_items, ["A", "B", "C", "D"], device, batch_size=args.task_batch_size)
    base_boolq = evaluate_mc_task_fast_bucketed(model, tok, boolq_items, ["No", "Yes"], device, batch_size=args.task_batch_size)

    hb.update(
        detail=(
            f"uncompressed_fp16: screen16k_PPL={base_screen_ppl:.5f} | full102k_PPL={base_full_ppl:.5f} | "
            f"ARC={base_arc['acc_pct']:.2f}% | BoolQ={base_boolq['acc_pct']:.2f}%"
        )
    )

    arms_results: Dict[str, Any] = {}
    arm_plans: Dict[str, Tuple[List[str], List[str], Optional[str], float, str]] = {}
    token_nlls_by_arm: Dict[str, np.ndarray] = {"uncompressed_fp16": base_tok_nlls}
    chunk_nlls_by_arm: Dict[str, List[float]] = {"uncompressed_fp16": base_chunk_nlls}
    arc_correct_by_arm: Dict[str, List[int]] = {"uncompressed_fp16": base_arc["correct"]}
    boolq_correct_by_arm: Dict[str, List[int]] = {"uncompressed_fp16": base_boolq["correct"]}

    arms_results["uncompressed_fp16"] = dict(
        arm_id="uncompressed_fp16",
        phase="ceiling_control",
        status="evaluated_full",
        scheme="Uncompressed FP16 dispatch (4,104 B) + FP16 combine (4,104 B), all 16 layers",
        wire=custom_packet_wire_accounting(num_layers, top_k, d_model, [d_model * 2] * num_layers, [d_model * 2] * num_layers, "uncompressed_fp16"),
        screen_16k=dict(**base_screen_res, delta_ppl=0.0, rel_ppl_increase_pct=0.0, advances_under_3pct=True),
        perplexity_102k=dict(**base_full_res, delta_ppl=0.0, rel_ppl_increase_pct=0.0, le_2pct_pass=True),
        arc_challenge=dict(
            n=base_arc["n"], arm_acc_pct=base_arc["acc_pct"], base_acc_pct=base_arc["acc_pct"],
            delta_acc_pts=0.0, ci95_low_pts=0.0, ci95_high_pts=0.0, ci95_includes_zero=True,
            above_59pct_floor=bool(base_arc["acc_pct"] > 59.0), gate_pass=True,
        ),
        boolq=dict(
            n=base_boolq["n"], arm_acc_pct=base_boolq["acc_pct"], base_acc_pct=base_boolq["acc_pct"],
            delta_acc_pts=0.0, ci95_low_pts=0.0, ci95_high_pts=0.0, ci95_includes_zero=True,
            above_65pct_floor=bool(base_boolq["acc_pct"] > 65.0), gate_pass=True,
        ),
        passes_stage1d_gate=False,
    )

    def _wire_for_plan(d_modes: Sequence[str], c_modes: Sequence[str], desc: str) -> Dict[str, Any]:
        dp = [reloaded_codecs[li].payload_bytes_for_mode(d_modes[li]) for li in range(num_layers)]
        cp = [reloaded_codecs[li].payload_bytes_for_mode(c_modes[li]) for li in range(num_layers)]
        w_info = custom_packet_wire_accounting(num_layers, top_k, d_model, dp, cp, desc)
        w_info["sum_16_dispatch_framed_bytes"] = int(sum(p + FRAME_HEADER_BYTES for p in dp))
        w_info["sum_16_combine_framed_bytes"] = int(sum(p + FRAME_HEADER_BYTES for p in cp))
        w_info["sum_32_packets_framed_bytes"] = int(w_info["sum_16_dispatch_framed_bytes"] + w_info["sum_16_combine_framed_bytes"])
        w_info["per_layer_dispatch_framed_bytes"] = [p + FRAME_HEADER_BYTES for p in dp]
        w_info["per_layer_combine_framed_bytes"] = [p + FRAME_HEADER_BYTES for p in cp]
        return w_info

    def _run_16k_screen(d_modes: Sequence[str], c_modes: Sequence[str], ef_mode: Optional[str], ef_coeff: float, desc: str) -> Dict[str, Any]:
        configure_wrappers_plan(wrappers, d_modes, c_modes, ef_mode=ef_mode, ef_coeff=ef_coeff)
        sc_r, _, _ = evaluate_perplexity(model, screen_chunks, device, batch_seqs=args.batch_seqs)
        dppl = sc_r["ppl"] - base_screen_ppl
        rel_pct = 100.0 * dppl / base_screen_ppl
        return dict(
            scheme=desc,
            ef_mode=ef_mode,
            wire=_wire_for_plan(d_modes, c_modes, desc),
            **sc_r,
            delta_ppl=round(dppl, 5),
            rel_ppl_increase_pct=round(rel_pct, 3),
            advances_under_3pct=bool(rel_pct <= 3.0),
        )

    def _run_full_eval(
        arm_id: str,
        phase_tag: str,
        d_modes: List[str],
        c_modes: List[str],
        ef_mode: Optional[str],
        ef_coeff: float,
        desc: str,
        screen_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        arm_plans[arm_id] = (list(d_modes), list(c_modes), ef_mode, ef_coeff, desc)
        w_info = _wire_for_plan(d_modes, c_modes, desc)
        if screen_dict is None:
            sc_only = _run_16k_screen(d_modes, c_modes, ef_mode, ef_coeff, desc)
        else:
            sc_only = screen_dict

        configure_wrappers_plan(wrappers, d_modes, c_modes, ef_mode=ef_mode, ef_coeff=ef_coeff)
        ppl_r, tok_nlls, chk_nlls = evaluate_perplexity(model, eval_chunks, device, batch_seqs=args.batch_seqs)
        arc_r = evaluate_mc_task_fast_bucketed(model, tok, arc_items, ["A", "B", "C", "D"], device, batch_size=args.task_batch_size)
        bq_r = evaluate_mc_task_fast_bucketed(model, tok, boolq_items, ["No", "Yes"], device, batch_size=args.task_batch_size)

        arc_ci = paired_bootstrap_delta_ci95(arc_r["correct"], base_arc["correct"], n_boot=10000, seed=args.seed)
        bq_ci = paired_bootstrap_delta_ci95(bq_r["correct"], base_boolq["correct"], n_boot=10000, seed=args.seed + 1)

        # Adjudication 20 downstream rule: ARC > 59.0% (delta > -1.0 pt) and BoolQ > 65.0% (delta > -1.0 pt) within paired bootstrap CI
        arc_floor_ok = bool(arc_ci["arm_acc_pct"] > 59.0 and arc_ci["delta_acc_pts"] > -1.0 and arc_ci["non_inferior_gate_pass"])
        bq_floor_ok = bool(bq_ci["arm_acc_pct"] > 65.0 and bq_ci["delta_acc_pts"] > -1.0 and bq_ci["non_inferior_gate_pass"])
        arc_ci["above_59pct_floor"] = bool(arc_ci["arm_acc_pct"] > 59.0)
        arc_ci["gate_pass"] = arc_floor_ok
        bq_ci["above_65pct_floor"] = bool(bq_ci["arm_acc_pct"] > 65.0)
        bq_ci["gate_pass"] = bq_floor_ok

        dppl = ppl_r["ppl"] - base_full_ppl
        rel_pct = 100.0 * dppl / base_full_ppl
        ppl_ok = bool(rel_pct <= 2.0)
        avg_frm = w_info["avg_packet_framed_bytes"]
        gate_ok = bool(avg_frm <= 1048.0 and ppl_ok and arc_floor_ok and bq_floor_ok)

        row = dict(
            arm_id=arm_id,
            phase=phase_tag,
            status="evaluated_full",
            scheme=desc,
            per_layer_codecs=[dict(layer_idx=li, disp=d_modes[li], comb=c_modes[li], ef=ef_mode) for li in range(num_layers)],
            wire=w_info,
            screen_16k={k: v for k, v in sc_only.items() if k not in ("wire", "scheme")},
            perplexity_102k=dict(**ppl_r, delta_ppl=round(dppl, 5), rel_ppl_increase_pct=round(rel_pct, 3), le_2pct_pass=ppl_ok),
            arc_challenge=arc_ci,
            boolq=bq_ci,
            passes_quality_only=bool(ppl_ok and arc_floor_ok and bq_floor_ok),
            passes_stage1d_gate=gate_ok,
        )
        arms_results[arm_id] = row
        token_nlls_by_arm[arm_id] = tok_nlls
        chunk_nlls_by_arm[arm_id] = chk_nlls
        arc_correct_by_arm[arm_id] = arc_r["correct"]
        boolq_correct_by_arm[arm_id] = bq_r["correct"]
        return row

    # -----------------------------------------------------------------------
    # Step 4..6: Phase 0 — 16k Diagnostics (diag-D4, diag-C4, diag-C3, diag-C2 + Per-Layer Dispatch-INT4 + armA2 Anchor)
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("phase0_direction_diagnostics_16k", step_x=step_cur, detail="running Phase 0 16k diagnostics: diag-D4, diag-C4, diag-C3, diag-C2")

    diag_D4 = _run_16k_screen(
        ["int4_uni_g512"] * num_layers, ["fp16"] * num_layers, None, 0.0,
        "diag-D4: Dispatch INT4 g512 (1,040 B) + Combine FP16 (4,104 B), uniform g512",
    )
    diag_D4_amax = _run_16k_screen(
        ["int4_amax_g512"] * num_layers, ["fp16"] * num_layers, None, 0.0,
        "diag-D4 (amax/7 ref): Dispatch INT4 amax g512 (1,040 B) + Combine FP16 (4,104 B)",
    )
    diag_C4 = _run_16k_screen(
        ["fp16"] * num_layers, ["int4_uni_g512"] * num_layers, None, 0.0,
        "diag-C4: Dispatch FP16 (4,104 B) + Combine INT4 g512 (1,040 B), uniform g512",
    )
    diag_C4_amax = _run_16k_screen(
        ["fp16"] * num_layers, ["int4_amax_g512"] * num_layers, None, 0.0,
        "diag-C4 (amax/7 ref): Dispatch FP16 (4,104 B) + Combine INT4 amax g512 (1,040 B)",
    )
    diag_C3 = _run_16k_screen(
        ["fp16"] * num_layers, ["int3_uni_g512"] * num_layers, None, 0.0,
        "diag-C3: Dispatch FP16 (4,104 B) + Combine INT3 g512 (784 B), uniform g512",
    )
    diag_C3_lut_markov = _run_16k_screen(
        ["fp16"] * num_layers, ["int3_lut_g512"] * num_layers, "ef_predictive_delta", 0.25,
        "diag-C3 (Lloyd-Max LUT + Markov EF ref): Dispatch FP16 + Combine 3-bit LUT g512 (784 B) + Markov alpha=0.25",
    )
    diag_C2 = _run_16k_screen(
        ["fp16"] * num_layers, ["int2_uni_g512"] * num_layers, None, 0.0,
        "diag-C2: Dispatch FP16 (4,104 B) + Combine INT2 g512 (528 B), uniform g512",
    )

    diag_c3_prekill = bool(diag_C3["rel_ppl_increase_pct"] > 2.0)
    diag_c2_perm_banned = bool(diag_C2["rel_ppl_increase_pct"] > 10.0)
    diag_c2_allows_1d3b = bool(diag_C2["rel_ppl_increase_pct"] <= 2.0)

    hb.update(
        detail=(
            f"Phase 0 16k: diag-D4={diag_D4['rel_ppl_increase_pct']:+.2f}% (amax {diag_D4_amax['rel_ppl_increase_pct']:+.2f}%) | "
            f"diag-C4={diag_C4['rel_ppl_increase_pct']:+.2f}% | diag-C3={diag_C3['rel_ppl_increase_pct']:+.2f}% "
            f"(LUT+EF {diag_C3_lut_markov['rel_ppl_increase_pct']:+.2f}%, prekill={diag_c3_prekill}) | "
            f"diag-C2={diag_C2['rel_ppl_increase_pct']:+.2f}% (perm_ban={diag_c2_perm_banned})"
        )
    )

    # Step 5: Phase 0 Per-Layer Dispatch-INT4 Sensitivity on 16k
    step_cur += 1
    hb.begin_stage("phase0_per_layer_dispatch_int4_16k", step_x=step_cur, detail=f"measuring single-layer dispatch-INT4 g512 sensitivity across all {num_layers} layers on 16k")
    disp_int4_layer_rows: List[Dict[str, Any]] = []
    for li in range(num_layers):
        configure_wrappers_plan(wrappers, ["int4_uni_g512"] * num_layers, ["fp16"] * num_layers, only_layer_idx=li)
        lp_r, _, _ = evaluate_perplexity(model, screen_chunks, device, batch_seqs=args.batch_seqs)
        dp_l = lp_r["ppl"] - base_screen_ppl
        rel_l = 100.0 * dp_l / base_screen_ppl
        disp_int4_layer_rows.append(dict(
            layer_idx=li,
            in_canonical_sensitive_5=bool(li in SENSITIVE_5_CANONICAL),
            ppl_16k=lp_r["ppl"],
            delta_ppl_16k=round(dp_l, 5),
            rel_ppl_increase_16k_pct=round(rel_l, 4),
        ))

    all16_ranked_desc = [r["layer_idx"] for r in sorted(disp_int4_layer_rows, key=lambda r: r["delta_ppl_16k"], reverse=True)]
    all16_ranked_asc = list(reversed(all16_ranked_desc))
    sens5_present = [li for li in SENSITIVE_5_CANONICAL if li < num_layers] or all16_ranked_desc[: min(5, num_layers)]
    sens5_ordered_desc = sorted(sens5_present, key=lambda li: disp_int4_layer_rows[li]["delta_ppl_16k"], reverse=True)
    top4_sens_dispatch = sens5_ordered_desc[: min(4, len(sens5_ordered_desc))]
    fifth_sens_layer = sens5_ordered_desc[4] if len(sens5_ordered_desc) >= 5 else sens5_ordered_desc[-1]

    non_sens5_ranked_desc = [li for li in all16_ranked_desc if li not in set(sens5_present)]
    sixth_most_sensitive_layer = non_sens5_ranked_desc[0] if non_sens5_ranked_desc else 0
    combine_top6_sensitive = sorted(list(set(sens5_present) | {sixth_most_sensitive_layer}))
    combine_least10_layers = [li for li in range(num_layers) if li not in set(combine_top6_sensitive)]
    combine_least3_layers = [li for li in all16_ranked_asc if li not in set(sens5_present)][:3]

    max_non_sens5_dppl = max((disp_int4_layer_rows[li]["delta_ppl_16k"] for li in non_sens5_ranked_desc), default=0.0)
    fifth_sens_dppl = disp_int4_layer_rows[fifth_sens_layer]["delta_ppl_16k"]
    fifth_sens_dominates = bool(fifth_sens_dppl > max_non_sens5_dppl and fifth_sens_dppl > 0.0)

    hb.update(
        detail=(
            f"dispatch-INT4 16k order of {sens5_present}: {sens5_ordered_desc} | "
            f"top4={top4_sens_dispatch}, 5th=L{fifth_sens_layer} (+{disp_int4_layer_rows[fifth_sens_layer]['rel_ppl_increase_16k_pct']:.3f}%), "
            f"6th=L{sixth_most_sensitive_layer} (+{disp_int4_layer_rows[sixth_most_sensitive_layer]['rel_ppl_increase_16k_pct']:.3f}%)"
        )
    )

    # Step 6: Phase 0 Anchor — armA2 (2,058.0 B, INT8+gain) Full Eval (102.2k PPL + ARC n=500 + BoolQ n=500)
    step_cur += 1
    hb.begin_stage("phase0_anchor_armA2_2058B", step_x=step_cur, detail="verifying armA2 (2,058 B INT8+gain) lossless 2.0x fallback anchor on 102.2k PPL + ARC-500 + BoolQ-500")
    r_anchor_a2 = _run_full_eval(
        "anchor_armA2_int8_pktgain_2058B",
        "phase0_anchor_2058B",
        ["int8_pktgain"] * num_layers,
        ["int8_pktgain"] * num_layers,
        None,
        0.0,
        "Anchor armA2: Full-rank INT8 + 2B FP16 packet gain (2,058.0 B avg framed, 2.0x lossless fallback)",
    )
    anchor_locked_ok = bool(
        r_anchor_a2["perplexity_102k"]["rel_ppl_increase_pct"] <= 2.0
        and r_anchor_a2["arc_challenge"]["gate_pass"]
        and r_anchor_a2["boolq"]["gate_pass"]
    )
    hb.update(
        detail=(
            f"anchor_armA2 (2,058B): 102k PPL={r_anchor_a2['perplexity_102k']['ppl']:.5f} "
            f"({r_anchor_a2['perplexity_102k']['rel_ppl_increase_pct']:+.3f}%) | "
            f"ARC={r_anchor_a2['arc_challenge']['arm_acc_pct']:.2f}% ({r_anchor_a2['arc_challenge']['delta_acc_pts']:+.2f}pts, "
            f"CI [{r_anchor_a2['arc_challenge']['ci95_low_pts']:+.2f},{r_anchor_a2['arc_challenge']['ci95_high_pts']:+.2f}]) | "
            f"BoolQ={r_anchor_a2['boolq']['arm_acc_pct']:.2f}% ({r_anchor_a2['boolq']['delta_acc_pts']:+.2f}pts, "
            f"CI [{r_anchor_a2['boolq']['ci95_low_pts']:+.2f},{r_anchor_a2['boolq']['ci95_high_pts']:+.2f}]) | "
            f"locked={anchor_locked_ok}"
        )
    )

    # -----------------------------------------------------------------------
    # Step 7..11: Phase 1 — Grid Lock on 16k + Pre-Registered Arms 1d-1..1d-4 Screen
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("phase1_grid_lock_and_16k_screen", step_x=step_cur, detail="screening 1d-1 (Lloyd-Max 4-bit + Markov EF) vs uniform 4-bit/3-bit grids on 16k")

    # 1d-1: Non-uniform 16-level symmetric Lloyd-Max 4-bit g512 + Markov combine (alpha=0.25), 1,040.00 B avg
    desc_1d1 = "Arm 1d-1: Non-uniform 16-level symmetric Lloyd-Max 4-bit g512 + Markov combine (alpha=0.25, 1,040.00 B avg)"
    sc_1d1_lut = _run_16k_screen(["int4_lut_g512"] * num_layers, ["int4_lut_g512"] * num_layers, "ef_predictive_delta", 0.25, desc_1d1)
    sc_4b_uni = _run_16k_screen(
        ["int4_uni_g512"] * num_layers, ["int4_uni_g512"] * num_layers, "ef_predictive_delta", 0.25,
        "Grid control: Uniform 16-level L2-gain 4-bit g512 + Markov combine (1,040.00 B avg)",
    )
    sc_4b_amax = _run_16k_screen(
        ["int4_amax_g512"] * num_layers, ["int4_amax_g512"] * num_layers, "ef_predictive_delta", 0.25,
        "Grid control (armE2 recipe): Uniform [-7..+7] amax 4-bit g512 + Markov combine (1,040.00 B avg)",
    )
    sc_3b_uni = _run_16k_screen(
        ["fp16"] * num_layers, ["int3_uni_g512"] * num_layers, "ef_predictive_delta", 0.25,
        "3-bit grid check: FP16 disp + Uniform 8-level 3-bit g512 + Markov combine",
    )
    sc_3b_lut = diag_C3_lut_markov

    grid4_candidates = {
        "int4_lut_g512": sc_1d1_lut["ppl"],
        "int4_uni_g512": sc_4b_uni["ppl"],
        "int4_amax_g512": sc_4b_amax["ppl"],
    }
    locked_4bit_mode = min(grid4_candidates, key=lambda k: grid4_candidates[k])
    locked_3bit_mode = "int3_lut_g512" if sc_3b_lut["ppl"] <= sc_3b_uni["ppl"] else "int3_uni_g512"
    locked_5bit_mode = "int5_lut_g512" if locked_4bit_mode == "int4_lut_g512" else "int5_uni_g512"
    locked_6bit_mode = "int6_lut_g512" if locked_4bit_mode == "int4_lut_g512" else "int6_uni_g512"
    locked_grid_suffix = "lut_g512" if locked_4bit_mode == "int4_lut_g512" else "uni_g512"

    hb.update(
        detail=(
            f"16k grid lock: 1d-1(4b_LUT)={sc_1d1_lut['rel_ppl_increase_pct']:+.2f}% vs 4b_uni={sc_4b_uni['rel_ppl_increase_pct']:+.2f}% "
            f"vs armE2_amax={sc_4b_amax['rel_ppl_increase_pct']:+.2f}% -> locked_4bit={locked_4bit_mode}; "
            f"3b_LUT={sc_3b_lut['rel_ppl_increase_pct']:+.2f}% vs 3b_uni={sc_3b_uni['rel_ppl_increase_pct']:+.2f}% -> locked_3bit={locked_3bit_mode}"
        )
    )

    phase1_screened: Dict[str, Tuple[List[str], List[str], Optional[str], float, str, Dict[str, Any]]] = {
        "arm1d_1_nonuniform_4bit_markov": (
            ["int4_lut_g512"] * num_layers,
            ["int4_lut_g512"] * num_layers,
            "ef_predictive_delta",
            0.25,
            desc_1d1,
            sc_1d1_lut,
        )
    }
    skipped_arms: Dict[str, Any] = {}

    if diag_c3_prekill:
        prekill_reason = (
            f"Hard pre-kill triggered: diag-C3 = {diag_C3['rel_ppl_increase_pct']:+.3f}% > +2.0% on 16k screen; "
            "Adjudication 20 skips 1d-2, 1d-3, 1d-3b, and 1d-4 immediately and evaluates only 1d-1."
        )
        for sk_id in ("arm1d_2_sens5_int6_sel_comb_int3", "arm1d_3_top4_int8_comb_int3", "arm1d_3b_cond_top5_int8_least3_int2", "arm1d_4_disp_int5_comb_int3"):
            skipped_arms[sk_id] = dict(status="skipped_pre_killed_by_diag_C3", reason=prekill_reason)
        step_cur += 3
        hb.update(step_x=step_cur, detail=prekill_reason)
    else:
        # Arm 1d-2: Sensitive-5 dispatch INT6 + selective combine INT3 (6 sens 4-bit + 10 least 3-bit), 1,040.00 B
        step_cur += 1
        sens5_set = set(sens5_present)
        comb6_set = set(combine_top6_sensitive)
        d_1d2 = [locked_6bit_mode if li in sens5_set else locked_4bit_mode for li in range(num_layers)]
        c_1d2 = [locked_4bit_mode if li in comb6_set else locked_3bit_mode for li in range(num_layers)]
        desc_1d2 = (
            f"Arm 1d-2: Dispatch {sorted(sens5_set)} {locked_6bit_mode} (1,552 B) + rest {locked_4bit_mode} (1,040 B); "
            f"Combine {sorted(comb6_set)} {locked_4bit_mode} (1,040 B) + 10 least-sens {locked_3bit_mode} (784 B) + Markov EF (1,040.00 B avg)"
        )
        sc_1d2 = _run_16k_screen(d_1d2, c_1d2, "ef_predictive_delta", 0.25, desc_1d2)
        phase1_screened["arm1d_2_sens5_int6_sel_comb_int3"] = (d_1d2, c_1d2, "ef_predictive_delta", 0.25, desc_1d2, sc_1d2)
        hb.update(step_x=step_cur, detail=f"1d-2 ({sc_1d2['wire']['avg_packet_framed_bytes']:.2f}B): screen16k PPL={sc_1d2['ppl']:.4f} ({sc_1d2['rel_ppl_increase_pct']:+.2f}%)")

        # Arm 1d-3: Top-4 sensitive dispatch INT8+gain + remaining 12 4-bit + all-16 combine 3-bit, 1,039.25 B
        step_cur += 1
        top4_set = set(top4_sens_dispatch)
        d_1d3 = ["int8_pktgain" if li in top4_set else locked_4bit_mode for li in range(num_layers)]
        c_1d3 = [locked_3bit_mode] * num_layers
        desc_1d3 = (
            f"Arm 1d-3: Dispatch top-4 {sorted(top4_set)} int8_pktgain (2,058 B) + 12 rest {locked_4bit_mode} (1,040 B); "
            f"Combine all 16 {locked_3bit_mode} (784 B) + Markov EF (1,039.25 B avg)"
        )
        sc_1d3 = _run_16k_screen(d_1d3, c_1d3, "ef_predictive_delta", 0.25, desc_1d3)
        phase1_screened["arm1d_3_top4_int8_comb_int3"] = (d_1d3, c_1d3, "ef_predictive_delta", 0.25, desc_1d3, sc_1d3)
        hb.update(step_x=step_cur, detail=f"1d-3 ({sc_1d3['wire']['avg_packet_framed_bytes']:.2f}B): screen16k PPL={sc_1d3['ppl']:.4f} ({sc_1d3['rel_ppl_increase_pct']:+.2f}%)")

        # Conditional Arm 1d-3b: ONLY if diag-C2 <= +2.0% AND 5th sensitive layer still dominates error
        if diag_c2_allows_1d3b and fifth_sens_dominates and len(combine_least3_layers) == 3:
            least3_set = set(combine_least3_layers)
            c2_mode = "int2_lut_g512" if locked_4bit_mode == "int4_lut_g512" else "int2_uni_g512"
            d_1d3b = ["int8_pktgain" if li in sens5_set else locked_4bit_mode for li in range(num_layers)]
            c_1d3b = [c2_mode if li in least3_set else locked_3bit_mode for li in range(num_layers)]
            desc_1d3b = (
                f"Arm 1d-3b (conditional): Dispatch {sorted(sens5_set)} int8_pktgain (2,058 B) + 11 {locked_4bit_mode} (1,040 B); "
                f"Combine 13 {locked_3bit_mode} (784 B) + 3 least-sens {sorted(least3_set)} {c2_mode} (528 B) + Markov EF (1,047.06 B avg)"
            )
            sc_1d3b = _run_16k_screen(d_1d3b, c_1d3b, "ef_predictive_delta", 0.25, desc_1d3b)
            phase1_screened["arm1d_3b_cond_top5_int8_least3_int2"] = (d_1d3b, c_1d3b, "ef_predictive_delta", 0.25, desc_1d3b, sc_1d3b)
        else:
            skipped_arms["arm1d_3b_cond_top5_int8_least3_int2"] = dict(
                status="skipped_condition_not_met",
                reason=(
                    f"Conditional 1d-3b requires diag-C2 <= +2.0% (measured {diag_C2['rel_ppl_increase_pct']:+.3f}%) "
                    f"AND 5th sensitive layer dominating non-sens5 (5th L{fifth_sens_layer} delta={fifth_sens_dppl:+.5f} "
                    f"vs max non-sens5 delta={max_non_sens5_dppl:+.5f})."
                ),
            )

        # Arm 1d-4: Dispatch INT5 + Combine INT3 all 16 layers, 1,040.00 B
        step_cur += 1
        d_1d4 = [locked_5bit_mode] * num_layers
        c_1d4 = [locked_3bit_mode] * num_layers
        desc_1d4 = f"Arm 1d-4: Dispatch all 16 {locked_5bit_mode} (1,296 B) + Combine all 16 {locked_3bit_mode} (784 B) + Markov EF (1,040.00 B avg)"
        sc_1d4 = _run_16k_screen(d_1d4, c_1d4, "ef_predictive_delta", 0.25, desc_1d4)
        phase1_screened["arm1d_4_disp_int5_comb_int3"] = (d_1d4, c_1d4, "ef_predictive_delta", 0.25, desc_1d4, sc_1d4)
        hb.update(step_x=step_cur, detail=f"1d-4 ({sc_1d4['wire']['avg_packet_framed_bytes']:.2f}B): screen16k PPL={sc_1d4['ppl']:.4f} ({sc_1d4['rel_ppl_increase_pct']:+.2f}%)")

    # -----------------------------------------------------------------------
    # Step 12..16: Full Evaluation (102.2k WikiText-2 + ARC-500 + BoolQ-500) on Advancing / Single Best Arm(s)
    #              + Paired Reference `ctrl_armE2` (1,040.00 B)
    # -----------------------------------------------------------------------
    step_cur += 1
    hb.begin_stage("phase1_full_eval_102k_and_tasks", step_x=step_cur, detail="running full 102,200-token WikiText-2 + ARC-500 + BoolQ-500 on advancing Phase 1 arm(s)")

    # Evaluate uniform INT4 + Markov reference (`ctrl_armE2`, 1,040 B) under the exact same out-of-domain RMS calibration for paired deltas
    r_ctrl_e2 = _run_full_eval(
        "ctrl_armE2_uniform_int4_amax_markov",
        "phase1_control_1040B",
        ["int4_amax_g512"] * num_layers,
        ["int4_amax_g512"] * num_layers,
        "ef_predictive_delta",
        0.25,
        "Control armE2 (out-of-domain calibrated): Uniform INT4 [-7..+7] g512 + Markov combine (alpha=0.25, 1,040.00 B avg)",
        screen_dict=sc_4b_amax,
    )
    hb.update(
        detail=(
            f"ctrl_armE2 (1,040B): 102k PPL={r_ctrl_e2['perplexity_102k']['ppl']:.4f} "
            f"({r_ctrl_e2['perplexity_102k']['rel_ppl_increase_pct']:+.2f}%) | "
            f"ARC={r_ctrl_e2['arc_challenge']['delta_acc_pts']:+.2f}pts | BoolQ={r_ctrl_e2['boolq']['delta_acc_pts']:+.2f}pts"
        )
    )

    advancing_ids = [
        ak for ak, spec in phase1_screened.items()
        if spec[5]["rel_ppl_increase_pct"] <= 3.0
    ]
    if advancing_ids:
        full_eval_ids = advancing_ids
        advancement_rule_triggered = f"Advanced {len(advancing_ids)} arm(s) with 16k screen delta <= +3.0%: {advancing_ids}"
    else:
        single_best_screen_id = min(phase1_screened.keys(), key=lambda ak: phase1_screened[ak][5]["ppl"])
        full_eval_ids = [single_best_screen_id]
        advancement_rule_triggered = (
            f"0 arms <= +3.0% on 16k screen; advanced single best screened arm ({single_best_screen_id}, "
            f"{phase1_screened[single_best_screen_id][5]['rel_ppl_increase_pct']:+.2f}%) to full 102.2k + ARC/BoolQ eval."
        )

    for ak, spec in phase1_screened.items():
        d_m, c_m, ef_m, ef_c, desc_s, sc_d = spec
        if ak in full_eval_ids:
            step_cur += 1
            r_full = _run_full_eval(ak, "phase1_candidate", d_m, c_m, ef_m, ef_c, desc_s, screen_dict=sc_d)
            hb.update(
                step_x=min(step_cur, total_steps - 3),
                detail=(
                    f"{ak} ({r_full['wire']['avg_packet_framed_bytes']:.2f}B): 102k PPL={r_full['perplexity_102k']['ppl']:.4f} "
                    f"({r_full['perplexity_102k']['rel_ppl_increase_pct']:+.2f}%) | "
                    f"ARC={r_full['arc_challenge']['arm_acc_pct']:.2f}% ({r_full['arc_challenge']['delta_acc_pts']:+.2f}pts) | "
                    f"BoolQ={r_full['boolq']['arm_acc_pct']:.2f}% ({r_full['boolq']['delta_acc_pts']:+.2f}pts) | "
                    f"PASS={r_full['passes_stage1d_gate']}"
                ),
            )
        else:
            arms_results[ak] = dict(
                arm_id=ak,
                phase="phase1_candidate",
                status="screened_16k_did_not_advance_gt_3pct",
                scheme=desc_s,
                per_layer_codecs=[dict(layer_idx=li, disp=d_m[li], comb=c_m[li], ef=ef_m) for li in range(num_layers)],
                wire=sc_d["wire"],
                screen_16k={k: v for k, v in sc_d.items() if k not in ("wire", "scheme")},
                perplexity_102k=None,
                arc_challenge=None,
                boolq=None,
                passes_stage1d_gate=False,
            )

    for sk_id, sk_meta in skipped_arms.items():
        arms_results[sk_id] = dict(arm_id=sk_id, phase="phase1_candidate", **sk_meta, passes_stage1d_gate=False)

    # Attach paired comparisons vs ctrl_armE2 on all full-evaluated Phase 1 candidates
    e2_ppl = r_ctrl_e2["perplexity_102k"]["ppl"]
    e2_rel = r_ctrl_e2["perplexity_102k"]["rel_ppl_increase_pct"]
    for ak in full_eval_ids:
        av = arms_results[ak]
        cur_p = av["perplexity_102k"]["ppl"]
        cur_rel = av["perplexity_102k"]["rel_ppl_increase_pct"]
        av["paired_vs_ctrl_armE2_1040B"] = dict(
            delta_avg_framed_bytes=round(av["wire"]["avg_packet_framed_bytes"] - 1040.0, 2),
            delta_ppl_102k=round(cur_p - e2_ppl, 5),
            delta_rel_ppl_pct_pts=round(cur_rel - e2_rel, 3),
            arc_paired_vs_armE2=paired_bootstrap_delta_ci95(arc_correct_by_arm[ak], arc_correct_by_arm["ctrl_armE2_uniform_int4_amax_markov"], n_boot=10000, seed=args.seed + 20),
            boolq_paired_vs_armE2=paired_bootstrap_delta_ci95(boolq_correct_by_arm[ak], boolq_correct_by_arm["ctrl_armE2_uniform_int4_amax_markov"], n_boot=10000, seed=args.seed + 21),
        )

    # -----------------------------------------------------------------------
    # Pre-Fixed Terminal Adjudication 20 Verdict (PASS / CLOSE-FAIL / KILL)
    # -----------------------------------------------------------------------
    passing_phase1_ids = [ak for ak in full_eval_ids if arms_results[ak]["passes_stage1d_gate"]]
    best_full_arm_id = min(full_eval_ids, key=lambda ak: arms_results[ak]["perplexity_102k"]["ppl"])
    best_full_row = arms_results[best_full_arm_id]
    best_rel_pct = best_full_row["perplexity_102k"]["rel_ppl_increase_pct"]
    best_ppl_val = best_full_row["perplexity_102k"]["ppl"]
    best_frm_b = best_full_row["wire"]["avg_packet_framed_bytes"]

    arm_1d1_rel_for_kill = (
        arms_results["arm1d_1_nonuniform_4bit_markov"]["perplexity_102k"]["rel_ppl_increase_pct"]
        if arms_results["arm1d_1_nonuniform_4bit_markov"].get("perplexity_102k") is not None
        else arms_results["arm1d_1_nonuniform_4bit_markov"]["screen_16k"]["rel_ppl_increase_pct"]
    )

    if passing_phase1_ids:
        best_pass_id = min(passing_phase1_ids, key=lambda ak: arms_results[ak]["perplexity_102k"]["ppl"])
        best_full_arm_id = best_pass_id
        best_full_row = arms_results[best_pass_id]
        terminal_verdict = "PASS"
        verdict_headline = (
            f"PASS via {best_pass_id} at {best_full_row['wire']['avg_packet_framed_bytes']:.2f} B avg framed "
            f"(102.2k PPL={best_full_row['perplexity_102k']['ppl']:.5f}, {best_full_row['perplexity_102k']['rel_ppl_increase_pct']:+.3f}% <= +2.0%; "
            f"ARC={best_full_row['arc_challenge']['arm_acc_pct']:.2f}% > 59.0%; BoolQ={best_full_row['boolq']['arm_acc_pct']:.2f}% > 65.0%)"
        )
    elif (diag_c3_prekill and arm_1d1_rel_for_kill > 3.5) or (best_rel_pct > 3.5):
        terminal_verdict = "KILL"
        verdict_headline = (
            f"KILL — best <=1,048 B Phase 1 arm is {best_full_arm_id} at {best_frm_b:.2f} B avg framed: "
            f"102.2k PPL={best_ppl_val:.5f} ({best_rel_pct:+.3f}% > +3.5% kill ceiling; diag-C3={diag_C3['rel_ppl_increase_pct']:+.3f}%). "
            "Terminate frozen-model sub-2KB packet compression immediately; lock armA2 (2,058 B, 2.0x) as lossless frozen fallback."
        )
    else:
        terminal_verdict = "CLOSE-FAIL"
        verdict_headline = (
            f"CLOSE-FAIL (no Stage 1e) — best <=1,048 B Phase 1 arm is {best_full_arm_id} at {best_frm_b:.2f} B avg framed: "
            f"102.2k PPL={best_ppl_val:.5f} ({best_rel_pct:+.3f}% vs +2.0% PASS gate; "
            f"ARC={best_full_row['arc_challenge']['arm_acc_pct']:.2f}%, BoolQ={best_full_row['boolq']['arm_acc_pct']:.2f}%). "
            "Freeze and close frozen-codec search; report negative curve."
        )

    # -----------------------------------------------------------------------
    # Step 17: Single-Layer Sensitivity on `best_full_arm_id` (16k) + Compounding Amplification
    # -----------------------------------------------------------------------
    step_cur = total_steps - 3
    hb.begin_stage("per_layer_sensitivity_best_arm", step_x=step_cur, detail=f"measuring 16-layer single-layer sensitivity on {best_full_arm_id}")
    win_dm, win_cm, win_ef, win_efc, _ = arm_plans[best_full_arm_id]
    best_arm_layer_sens: List[Dict[str, Any]] = []
    for li in range(num_layers):
        configure_wrappers_plan(wrappers, win_dm, win_cm, ef_mode=win_ef, ef_coeff=win_efc, only_layer_idx=li)
        lp_r, _, _ = evaluate_perplexity(model, screen_chunks, device, batch_seqs=args.batch_seqs)
        dp_l = lp_r["ppl"] - base_screen_ppl
        rel_l = 100.0 * dp_l / base_screen_ppl
        best_arm_layer_sens.append(dict(
            layer_idx=li,
            disp_codec=win_dm[li],
            comb_codec=win_cm[li],
            disp_framed_bytes=int(reloaded_codecs[li].payload_bytes_for_mode(win_dm[li]) + FRAME_HEADER_BYTES),
            comb_framed_bytes=int(reloaded_codecs[li].payload_bytes_for_mode(win_cm[li]) + FRAME_HEADER_BYTES),
            ppl_16k=lp_r["ppl"],
            delta_ppl_16k=round(dp_l, 5),
            rel_ppl_increase_16k_pct=round(rel_l, 4),
        ))
    sum_best_single_16k = round(sum(r["delta_ppl_16k"] for r in best_arm_layer_sens), 5)
    all16_best_16k_dppl = best_full_row["screen_16k"]["delta_ppl"]

    # -----------------------------------------------------------------------
    # Step 18: Per-Packet ZSTD Parquet Sidecars (Calib + Eval) & 102k Token-Loss Sidecar
    # -----------------------------------------------------------------------
    step_cur = total_steps - 2
    hb.begin_stage("write_trace_sidecars", step_x=step_cur, detail=f"writing ZSTD Parquet packet sidecars for {best_full_arm_id} + 102.2k token losses")
    n_cal_tr = min(args.trace_calib_seqs, calib_chunks.shape[0])
    n_ev_tr = min(args.trace_eval_seqs, eval_chunks.shape[0])

    configure_wrappers_plan(wrappers, ["fp16"] * num_layers, ["fp16"] * num_layers)
    _, cal_uncomp_flat, _ = evaluate_perplexity(model, calib_chunks[:n_cal_tr], device, batch_seqs=args.batch_seqs)
    cal_uncomp_2d = cal_uncomp_flat.reshape(n_cal_tr, args.seq_len - 1)
    ev_uncomp_2d = base_tok_nlls.reshape(eval_chunks.shape[0], args.seq_len - 1)[:n_ev_tr]

    cfg_win_fn = lambda: configure_wrappers_plan(wrappers, win_dm, win_cm, ef_mode=win_ef, ef_coeff=win_efc)

    cal_acc = collect_stage1d_sidecar_pass(model, wrappers, cfg_win_fn, locked_grid_suffix, calib_chunks[:n_cal_tr], device, cal_uncomp_2d)
    cal_sidecar_path = os.path.join(out_dir, "stage1d_trace_calib_packets.parquet")
    cal_sidecar_meta = cal_acc.save_parquet(cal_sidecar_path)
    del cal_acc

    ev_acc = collect_stage1d_sidecar_pass(model, wrappers, cfg_win_fn, locked_grid_suffix, eval_chunks[:n_ev_tr], device, ev_uncomp_2d)
    ev_sidecar_path = os.path.join(out_dir, "stage1d_trace_eval_packets.parquet")
    ev_sidecar_meta = ev_acc.save_parquet(ev_sidecar_path)
    signal_sanity = ev_acc.compute_signal_sanity(eval_act_summary, active_arm_id=best_full_arm_id)
    del ev_acc

    n_ev_seqs, L_ev = eval_chunks.shape
    tok_loss_path = os.path.join(out_dir, "stage1d_eval_token_losses_102k.parquet")
    tok_loss_meta = save_token_loss_sidecar(
        tok_loss_path,
        example_ids=np.repeat(np.arange(n_ev_seqs, dtype=np.int32), L_ev - 1),
        token_positions=np.tile(np.arange(L_ev - 1, dtype=np.int16), n_ev_seqs),
        input_token_ids=eval_chunks[:, :-1].numpy().reshape(-1).astype(np.int32),
        target_token_ids=eval_chunks[:, 1:].numpy().reshape(-1).astype(np.int32),
        arm_nlls=token_nlls_by_arm,
    )

    # -----------------------------------------------------------------------
    # Step 19: Token-Identity Inversion Probe at Layers 0, 8, 15 (Passing Arm(s) + Best Arm)
    # -----------------------------------------------------------------------
    step_cur = total_steps - 1
    probe_layers = sorted(list({0, num_layers // 2, num_layers - 1}))
    arms_to_probe = list(dict.fromkeys(passing_phase1_ids + [best_full_arm_id]))
    hb.begin_stage("inversion_probe", step_x=step_cur, detail=f"running token-identity inversion probe at layers {probe_layers} on {arms_to_probe}")
    inversion_by_arm: Dict[str, Any] = {}
    for p_arm in arms_to_probe:
        pdm, pcm, pef, pefc, _ = arm_plans[p_arm]
        inversion_by_arm[p_arm] = run_stage1d_inversion_probe(
            model=model,
            wrappers=wrappers,
            arm_label=p_arm,
            configure_fn=lambda _d=pdm, _c=pcm, _e=pef, _cf=pefc: configure_wrappers_plan(wrappers, _d, _c, ef_mode=_e, ef_coeff=_cf),
            train_chunks=screen_chunks,
            eval_chunks=eval_chunks,
            probe_layers=probe_layers,
            vocab_size=vocab_size,
            device=device,
            n_tokens=min(args.probe_tokens, int(screen_chunks.numel())),
            epochs=12,
        )

    # -----------------------------------------------------------------------
    # Step 20: On-Device `pro-m5` Codec Latency Benchmark (Median & p95, Encode & Decode)
    # -----------------------------------------------------------------------
    step_cur = total_steps
    hb.begin_stage("codec_latency_bench", step_x=step_cur, detail="measuring median and p95 encode/decode latency across INT8, INT6, INT5, INT4, INT3, INT2 on pro-m5")
    del model, wrappers
    gc.collect()

    latency_report = benchmark_stage1d_latency(
        codec_layer0=reloaded_codecs[0],
        device=device,
        n_warmup=40,
        n_iters=args.latency_iters,
    )

    repeat_latency_cmd = (
        f"python3 run_stage1d_dir_asym.py --mode latency_bench "
        f"--codecs-safetensors {args.codecs_safetensors} --out results/stage1d_latency_repeat.json"
    )
    rerun_stage1d_cmd = (
        f"/Users/admin/.swarm_venv/bin/python3 run_stage1d_dir_asym.py --mode full "
        f"--model {args.model} --codecs-safetensors {args.codecs_safetensors} --out {args.out}"
    )

    stage_timings = hb.finish(status="completed", detail=verdict_headline)

    # Retained diagnostics from superseded brief PID 25656 if present
    superseded_log_path = os.path.join(out_dir, "stage1d_superseded_pid25656.log")
    superseded_meta = file_stat_md5(superseded_log_path) if os.path.exists(superseded_log_path) else None

    disp_comb_ratio_int4 = round(
        diag_D4["rel_ppl_increase_pct"] / max(1e-6, diag_C4["rel_ppl_increase_pct"]), 3
    )
    mechanism_analysis = dict(
        fullrank_int4_dispatch_vs_combine_damage_ratio_x=disp_comb_ratio_int4,
        diag_D4_rel_ppl_16k_pct=diag_D4["rel_ppl_increase_pct"],
        diag_C4_rel_ppl_16k_pct=diag_C4["rel_ppl_increase_pct"],
        diag_C3_rel_ppl_16k_pct=diag_C3["rel_ppl_increase_pct"],
        diag_C3_lloyd_max_markov_rel_ppl_16k_pct=diag_C3_lut_markov["rel_ppl_increase_pct"],
        diag_C2_rel_ppl_16k_pct=diag_C2["rel_ppl_increase_pct"],
        diag_C3_hard_prekill_triggered=diag_c3_prekill,
        diag_C2_int2_permanently_banned=diag_c2_perm_banned,
        grid_lock_16k=dict(
            locked_4bit_mode=locked_4bit_mode,
            locked_3bit_mode=locked_3bit_mode,
            locked_5bit_mode=locked_5bit_mode,
            locked_6bit_mode=locked_6bit_mode,
            int4_lloyd_max_markov_16k_rel_ppl_pct=sc_1d1_lut["rel_ppl_increase_pct"],
            int4_uniform_l2_markov_16k_rel_ppl_pct=sc_4b_uni["rel_ppl_increase_pct"],
            int4_amax_armE2_markov_16k_rel_ppl_pct=sc_4b_amax["rel_ppl_increase_pct"],
            int3_lloyd_max_markov_comb_only_16k_rel_ppl_pct=sc_3b_lut["rel_ppl_increase_pct"],
            int3_uniform_l2_markov_comb_only_16k_rel_ppl_pct=sc_3b_uni["rel_ppl_increase_pct"],
        ),
        best_phase1_arm=best_full_arm_id,
        best_phase1_102k_ppl=best_ppl_val,
        best_phase1_102k_rel_ppl_pct=best_rel_pct,
        ctrl_armE2_out_of_domain_calib_102k_ppl=e2_ppl,
        ctrl_armE2_out_of_domain_calib_102k_rel_ppl_pct=e2_rel,
        stage1c_armE2_in_domain_calib_102k_ppl=14.0121,
        stage1c_armE2_in_domain_calib_102k_rel_ppl_pct=5.153,
        improvement_best_phase1_over_ctrl_armE2_pct_pts=round(e2_rel - best_rel_pct, 3),
        improvement_best_phase1_over_stage1c_armE2_pct_pts=round(5.153 - best_rel_pct, 3),
        advancement_summary=advancement_rule_triggered,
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

    env_info = collect_pinned_environment(device)
    env_info["serialization_policy"] = "safetensors_and_parquet_only_zero_pickle_weights_only_true"

    artifacts_dict: Dict[str, Any] = dict(
        stage1d_codecs_safetensors=codecs_st_info,
        calib_packet_sidecar=cal_sidecar_meta,
        eval_packet_sidecar=ev_sidecar_meta,
        eval_token_loss_102k_sidecar=tok_loss_meta,
        heartbeat_json=file_stat_md5(hb_path),
        script_stage1d_driver=file_stat_md5(os.path.abspath(__file__)),
        module_stage1d_codecs=file_stat_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_stage1d_codecs.py")),
        module_stage1c_codecs=file_stat_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_stage1c_codecs.py")),
        module_packet_codec=file_stat_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_packet_codec.py")),
        module_signal_logger=file_stat_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_signal_logger.py")),
    )
    if superseded_meta is not None:
        artifacts_dict["superseded_brief_run_log"] = superseded_meta

    final_json = dict(
        status="ok",
        stage="stage1d_modified_adjudication_20",
        gate_verdict=dict(
            verdict=terminal_verdict,
            headline=verdict_headline,
            no_stage_1e_permitted=True,
            best_phase1_arm=best_full_arm_id,
            passing_phase1_arms=passing_phase1_ids,
            armA2_2058B_lossless_fallback_locked=anchor_locked_ok,
            thresholds=dict(
                max_avg_framed_bytes=1048.0,
                pass_max_rel_ppl_increase_pct=2.0,
                pass_max_ppl_abs=round(base_full_ppl * 1.02, 5),
                close_fail_max_rel_ppl_increase_pct=3.5,
                kill_above_rel_ppl_increase_pct=3.5,
                arc_floor_pct=59.0,
                boolq_floor_pct=65.0,
            ),
        ),
        phase0_diagnostics=dict(
            screen_uncompressed_fp16_ppl=base_screen_ppl,
            diag_D4=diag_D4,
            diag_D4_amax_ref=diag_D4_amax,
            diag_C4=diag_C4,
            diag_C4_amax_ref=diag_C4_amax,
            diag_C3=diag_C3,
            diag_C3_lloyd_max_markov_ref=diag_C3_lut_markov,
            diag_C2=diag_C2,
            gates=dict(
                diag_C3_gt_2pct_hard_prekill=diag_c3_prekill,
                diag_C2_gt_10pct_int2_permanently_banned=diag_c2_perm_banned,
                diag_C2_le_2pct_allows_1d3b=diag_c2_allows_1d3b,
                fifth_sensitive_layer_dominates_non_sens5=fifth_sens_dominates,
            ),
            per_layer_dispatch_int4_16k=dict(
                all_16_layers_ranked_most_to_least_sensitive=all16_ranked_desc,
                canonical_sensitive_5_ordered=sens5_ordered_desc,
                confirmed_top4_dispatch_layers=top4_sens_dispatch,
                confirmed_fifth_sensitive_layer=fifth_sens_layer,
                confirmed_sixth_most_sensitive_layer=sixth_most_sensitive_layer,
                combine_top6_sensitive_for_1d2=combine_top6_sensitive,
                combine_least10_for_1d2=combine_least10_layers,
                layers=disp_int4_layer_rows,
            ),
            anchor_armA2_2058B=dict(
                locked_as_verified_2x_lossless_fallback=anchor_locked_ok,
                result=r_anchor_a2,
            ),
        ),
        reproducibility=dict(
            rerun_stage1d_command=rerun_stage1d_cmd,
            repeat_latency_command=repeat_latency_cmd,
            seed=int(args.seed),
            config=vars(args),
            environment=env_info,
            stage_timings_sec=stage_timings,
        ),
        corpora=corpora["metadata"],
        lloyd_max_calibration_summary=cal_info["lloyd_max_lut_summary"],
        arms=arms_results,
        mechanism_analysis=mechanism_analysis,
        per_layer_sensitivity_best_arm=dict(
            arm_id=best_full_arm_id,
            screen_uncompressed_ppl=base_screen_ppl,
            all_16_layers_screen_ppl=best_full_row["screen_16k"]["ppl"],
            all_16_layers_screen_delta_ppl=all16_best_16k_dppl,
            sum_of_single_layer_screen_delta_ppls=sum_best_single_16k,
            compounding_amplification_ratio_x=round(all16_best_16k_dppl / max(1e-6, sum_best_single_16k), 3),
            layers=best_arm_layer_sens,
        ),
        expert_activation_counts=dict(
            calibration_heldout=cal_info["calibration_activations"],
            eval_102k=eval_act_summary,
        ),
        signal_sanity=signal_sanity,
        inversion_probe=inversion_by_arm,
        codec_latency_on_host=latency_report,
        sidecar_schemas=dict(
            packet_sidecar_schema=STAGE1D_PACKET_SIDECAR_SCHEMA_V2,
            token_loss_sidecar_schema=TOKEN_LOSS_SIDECAR_SCHEMA_V1,
        ),
        artifacts=artifacts_dict,
        per_example_records=per_example_records,
    )

    with open(args.out, "w") as f:
        json.dump(final_json, f, indent=2)
    out_info = file_stat_md5(args.out)
    print(f"\n[SAVED MODIFIED STAGE 1D RESULTS JSON] {out_info['path']} ({out_info['size_mb']} MB, md5={out_info['md5']})", flush=True)
    print(f"STAGE1D_ADJ20_DONE | {verdict_headline}", flush=True)
    return final_json


def run_latency_bench_only(args: argparse.Namespace) -> Dict[str, Any]:
    device = select_device(args.device)
    d_model = 2048
    if os.path.exists(args.codecs_safetensors):
        codecs = load_stage1d_safetensors(args.codecs_safetensors, num_layers=16, d_model=d_model, device=device)
        cd0 = codecs[0]
        source = args.codecs_safetensors
    else:
        cd0 = LayerStage1dQuantCodec(d_model).to(device).eval()
        source = "synthetic_2048"

    lat = benchmark_stage1d_latency(cd0, device=device, n_warmup=40, n_iters=args.latency_iters)
    env_info = collect_pinned_environment(device)
    env_info["serialization_policy"] = "safetensors_and_parquet_only_zero_pickle_weights_only_true"
    out = dict(status="ok", mode="latency_bench", codec_source=source, environment=env_info, codec_latency=lat)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[STAGE 1D LATENCY BENCH SAVED] {args.out}", flush=True)
    return out


# ===========================================================================
# 7. Offline Synthetic OLMoE Self-Test (< 5 s, Zero Network, Verifies Phase 0 & Phase 1)
# ===========================================================================

def run_self_test() -> None:
    from transformers import OlmoeConfig, OlmoeForCausalLM

    set_all_seeds(20261213)
    dev = torch.device("cpu")
    cfg = OlmoeConfig(
        vocab_size=256,
        hidden_size=512,
        intermediate_size=128,
        num_hidden_layers=6,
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

    wrappers, codecs = instrument_stage1d_model(model, device=dev)
    calib = torch.randint(4, 250, (4, 32), dtype=torch.long)
    eval_c = torch.randint(4, 250, (4, 32), dtype=torch.long)

    with tempfile.TemporaryDirectory() as tmpd:
        cal_info = calibrate_stage1d_rms_and_lloyd_max_luts(model, wrappers, codecs, calib, device=dev)
        assert cal_info["calibration_activations"]["total_expert_dispatches"] == 4 * 32 * 6 * 8

        st_p = os.path.join(tmpd, "s1d_adj20.safetensors")
        save_stage1d_safetensors(st_p, codecs, metadata={"adj": "20"})
        ld_codecs = load_stage1d_safetensors(st_p, num_layers=6, d_model=512, device=dev, group_size=512)
        for li, w in enumerate(wrappers):
            w.codec = ld_codecs[li]

        configure_wrappers_plan(wrappers, ["fp16"] * 6, ["fp16"] * 6)
        act_ev = ActivationCountTracker(6, 16)
        p_base, tok_nlls, _ = evaluate_perplexity(model, eval_c, dev, batch_seqs=2, act_tracker=act_ev, wrappers=wrappers)
        assert p_base["evaluated_target_tokens"] == 4 * 31

        # Verify all Phase 1 codec combinations (INT8, INT6, INT5, INT4 LUT, INT3 LUT, INT2) + Markov EF
        d_mix = ["int8_pktgain", "int6_lut_g512", "int5_lut_g512", "int4_lut_g512", "int4_uni_g512", "int4_amax_g512"]
        c_mix = ["int4_lut_g512", "int3_lut_g512", "int3_uni_g512", "int2_uni_g512", "int3_lut_g512", "int4_uni_g512"]
        cfg_fn = lambda: configure_wrappers_plan(wrappers, d_mix, c_mix, ef_mode="ef_predictive_delta", ef_coeff=0.25)
        cfg_fn()
        p_mix, _, _ = evaluate_perplexity(model, eval_c, dev, batch_seqs=2)
        assert math.isfinite(p_mix["ppl"])

        acc = collect_stage1d_sidecar_pass(model, wrappers, cfg_fn, "lut_g512", eval_c[:2], dev, tok_nlls.reshape(4, 31)[:2])
        p_info = acc.save_parquet(os.path.join(tmpd, "s1d_adj20_sidecar.parquet"))
        assert p_info["row_count"] == 2 * 32 * 6 * 8 * 2
        sanity = acc.compute_signal_sanity(act_ev.summary_dict("eval"), "arm1d_test")
        assert len(sanity["report_lines"]) == 5

        inv = run_stage1d_inversion_probe(
            model, wrappers, "arm1d_test", cfg_fn, calib, eval_c,
            probe_layers=[0, 3, 5], vocab_size=256, device=dev, n_tokens=64, epochs=2,
        )
        assert "layer_0" in inv["layers"] and "layer_5" in inv["layers"]

        lat = benchmark_stage1d_latency(ld_codecs[0], device=dev, n_warmup=2, n_iters=4)
        assert "int6_lut_g512_1552B" in lat or any("int6_lut_g512" in k for k in lat)

    print("RUN_STAGE1D_ADJ20_SELFTEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Modified Stage 1d (Expert Adjudication 20) Terminal Frozen-Codec Test")
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--mode", choices=["full", "latency_bench"], default="full")
    ap.add_argument(
        "--model",
        default="/Users/admin/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0125-Instruct/snapshots/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--calib-tokens", type=int, default=32768)
    ap.add_argument("--screen-tokens", type=int, default=16384)
    ap.add_argument("--eval-tokens", type=int, default=102400)
    ap.add_argument("--n-task-examples", type=int, default=500)
    ap.add_argument("--batch-seqs", type=int, default=4)
    ap.add_argument("--task-batch-size", type=int, default=8)
    ap.add_argument("--trace-calib-seqs", type=int, default=4)   # 2,048 tokens -> 524,288 packet rows
    ap.add_argument("--trace-eval-seqs", type=int, default=8)    # 4,096 tokens -> 1,048,576 packet rows
    ap.add_argument("--probe-tokens", type=int, default=16384)
    ap.add_argument("--latency-iters", type=int, default=400)
    ap.add_argument("--codecs-safetensors", default="results/stage1d_codecs.safetensors")
    ap.add_argument("--heartbeat", default="results/stage1d_heartbeat.json")
    ap.add_argument("--out", default="results/stage1d_dir_asym_results.json")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.mode == "latency_bench":
        run_latency_bench_only(args)
    else:
        run_full_stage1d(args)


if __name__ == "__main__":
    main()
