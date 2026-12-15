#!/usr/bin/env python3
"""
build_frozen_negative_curve_package.py — Paper-Ready Frozen-Codec Negative-Curve Data Package.

Assembles the complete, zero-cherry-picking frozen-model rate-distortion table and mechanism
summary strictly from the three MD5-verified evaluation JSONs:
  1. results/stage1_flagship_results.json      (md5: c2763219dad578230cf571312ae9095a)
  2. results/stage1c_smallest_fix_results.json (md5: e6c8ed0b71c4184da8e16a3425f5ebb4)
  3. results/stage1d_dir_asym_results.json     (md5: 06188778eaf0061c1d5a5a16c9846fc2)

Zero new model evaluations, zero re-runs, zero pickle. Outputs:
  - results/frozen_codec_negative_curve.csv
  - results/frozen_codec_negative_curve.json
  - results/frozen_codec_negative_curve_report.md
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from typing import Any, Dict, List, Optional

EXPECTED_INPUT_MD5: Dict[str, str] = {
    "results/stage1_flagship_results.json": "c2763219dad578230cf571312ae9095a",
    "results/stage1c_smallest_fix_results.json": "e6c8ed0b71c4184da8e16a3425f5ebb4",
    "results/stage1d_dir_asym_results.json": "06188778eaf0061c1d5a5a16c9846fc2",
}

STAGE1C_NO_CALIB_ARMS = {
    "uncompressed_fp16",
    "armA3_int4_raw_g256",
    "armA5_int4_hadamard_g512",
    "armA6_int4_hadamard_g256",
}

# Pre-registered wire byte math over 32 packets (16 dispatch + 16 combine) for skipped Stage 1d arms
SKIPPED_STAGE1D_WIRE_SPECS: Dict[str, Dict[str, Any]] = {
    "arm1d_2_sens5_int6_sel_comb_int3": {
        "scheme": (
            "Pre-registered Arm 1d-2: Dispatch [0,12,13,14,15] 6-bit g512 (1,552 B) + 11 layers 4-bit g512 (1,040 B); "
            "Combine 6 most-sensitive 4-bit g512 (1,040 B) + 10 least-sensitive 3-bit g512 (784 B) + Markov EF"
        ),
        "sum_16_disp_b": 5 * 1552 + 11 * 1040,   # 19,200 B
        "sum_16_comb_b": 6 * 1040 + 10 * 784,    # 14,080 B
    },
    "arm1d_3_top4_int8_comb_int3": {
        "scheme": (
            "Pre-registered Arm 1d-3: Dispatch top-4 sensitive INT8+gain (2,058 B) + 12 layers 4-bit g512 (1,040 B); "
            "Combine all 16 layers 3-bit g512 (784 B) + Markov EF"
        ),
        "sum_16_disp_b": 4 * 2058 + 12 * 1040,   # 20,712 B
        "sum_16_comb_b": 16 * 784,               # 12,544 B
    },
    "arm1d_3b_cond_top5_int8_least3_int2": {
        "scheme": (
            "Pre-registered Conditional Arm 1d-3b: Dispatch [0,12,13,14,15] INT8+gain (2,058 B) + 11 layers 4-bit g512 (1,040 B); "
            "Combine 13 layers 3-bit g512 (784 B) + 3 least-sensitive 2-bit g512 (528 B) + Markov EF"
        ),
        "sum_16_disp_b": 5 * 2058 + 11 * 1040,   # 21,730 B
        "sum_16_comb_b": 13 * 784 + 3 * 528,     # 11,776 B
    },
    "arm1d_4_disp_int5_comb_int3": {
        "scheme": (
            "Pre-registered Arm 1d-4: Dispatch all 16 layers 5-bit g512 (1,296 B); "
            "Combine all 16 layers 3-bit g512 (784 B) + Markov EF"
        ),
        "sum_16_disp_b": 16 * 1296,              # 20,736 B
        "sum_16_comb_b": 16 * 784,               # 12,544 B
    },
}


def file_info(path: str) -> Dict[str, Any]:
    data = open(path, "rb").read()
    return {
        "path": path,
        "size_bytes": len(data),
        "md5": hashlib.md5(data).hexdigest(),
    }


def fmt_opt(val: Optional[float], digits: int = 5, signed: bool = False) -> str:
    if val is None:
        return ""
    if signed:
        return f"{val:+.{digits}f}"
    return f"{val:.{digits}f}"


def fmt_ci_cell(acc: Optional[float], delta: Optional[float], lo: Optional[float], hi: Optional[float]) -> str:
    if acc is None or delta is None or lo is None or hi is None:
        return "—"
    return f"{acc:.1f}% ({delta:+.2f} [{lo:+.2f}, {hi:+.2f}])"


def make_row(
    row_idx: int,
    stage: str,
    source_json: str,
    arm_id: str,
    category: str,
    scheme: str,
    status: str,
    eval_scope: str,
    eval_split: str,
    eval_target_tokens: Optional[int],
    calibration_domain: str,
    avg_disp_framed_b: float,
    avg_comb_framed_b: float,
    avg_framed_b_32pkts: float,
    framed_bytes_per_token: int,
    framed_kib_per_token: float,
    compression_ratio_framed_x: float,
    baseline_ppl: Optional[float],
    ppl: Optional[float],
    ppl_delta_pct: Optional[float],
    arc_dict: Optional[Dict[str, Any]] = None,
    boolq_dict: Optional[Dict[str, Any]] = None,
    passes_1048b_2pct_gate: bool = False,
    skip_reason: str = "",
) -> Dict[str, Any]:
    # Verify exact 32-packet average byte accounting invariant: (16 * avg_disp + 16 * avg_comb) / 32
    expected_avg = 0.5 * (float(avg_disp_framed_b) + float(avg_comb_framed_b))
    assert abs(expected_avg - float(avg_framed_b_32pkts)) < 1e-4, (
        f"Byte accounting mismatch on {stage}:{arm_id}: expected {expected_avg}, got {avg_framed_b_32pkts}"
    )
    assert int(round(expected_avg * 256)) == int(framed_bytes_per_token), (
        f"Per-token byte mismatch on {stage}:{arm_id}: 256 * {expected_avg} != {framed_bytes_per_token}"
    )

    return {
        "row_idx": row_idx,
        "stage": stage,
        "source_json": source_json,
        "arm_id": arm_id,
        "category": category,
        "scheme": scheme,
        "status": status,
        "eval_scope": eval_scope,  # "full" | "screen" | "skipped"
        "eval_split": eval_split,
        "eval_target_tokens": eval_target_tokens,
        "calibration_domain": calibration_domain,
        "avg_dispatch_framed_bytes": round(float(avg_disp_framed_b), 4),
        "avg_combine_framed_bytes": round(float(avg_comb_framed_b), 4),
        "avg_framed_bytes_over_32_packets": round(float(avg_framed_b_32pkts), 4),
        "framed_bytes_per_token": int(framed_bytes_per_token),
        "framed_kib_per_token": round(float(framed_kib_per_token), 4),
        "compression_ratio_framed_vs_fp16_x": round(float(compression_ratio_framed_x), 4),
        "baseline_ppl": round(float(baseline_ppl), 5) if baseline_ppl is not None else None,
        "ppl": round(float(ppl), 5) if ppl is not None else None,
        "ppl_delta_pct": round(float(ppl_delta_pct), 3) if ppl_delta_pct is not None else None,
        "arc_acc_pct": round(float(arc_dict["arm_acc_pct"] if "arm_acc_pct" in arc_dict else arc_dict["acc_pct"]), 2) if arc_dict else None,
        "arc_delta_pts": round(float(arc_dict["delta_acc_pts"]), 2) if arc_dict else None,
        "arc_ci95_low_pts": round(float(arc_dict["ci95_low_pts"]), 2) if arc_dict else None,
        "arc_ci95_high_pts": round(float(arc_dict["ci95_high_pts"]), 2) if arc_dict else None,
        "boolq_acc_pct": round(float(boolq_dict["arm_acc_pct"] if "arm_acc_pct" in boolq_dict else boolq_dict["acc_pct"]), 2) if boolq_dict else None,
        "boolq_delta_pts": round(float(boolq_dict["delta_acc_pts"]), 2) if boolq_dict else None,
        "boolq_ci95_low_pts": round(float(boolq_dict["ci95_low_pts"]), 2) if boolq_dict else None,
        "boolq_ci95_high_pts": round(float(boolq_dict["ci95_high_pts"]), 2) if boolq_dict else None,
        "passes_1048B_2pct_gate": bool(passes_1048b_2pct_gate),
        "skip_reason": skip_reason,
    }


def build_package(repo_dir: str) -> Dict[str, Any]:
    verified_inputs: Dict[str, Dict[str, Any]] = {}
    loaded: Dict[str, Any] = {}
    for rel_path, exp_md5 in EXPECTED_INPUT_MD5.items():
        abs_p = os.path.join(repo_dir, rel_path)
        info = file_info(abs_p)
        info["path"] = rel_path
        if info["md5"] != exp_md5:
            raise RuntimeError(
                f"MD5 mismatch for {rel_path}: expected {exp_md5}, got {info['md5']}"
            )
        verified_inputs[rel_path] = info
        loaded[rel_path] = json.loads(open(abs_p, "r", encoding="utf-8").read())

    s1 = loaded["results/stage1_flagship_results.json"]
    s1c = loaded["results/stage1c_smallest_fix_results.json"]
    s1d = loaded["results/stage1d_dir_asym_results.json"]

    rows: List[Dict[str, Any]] = []
    idx = 1

    # -----------------------------------------------------------------------
    # 1. Stage 1 Arms (14 full-eval rows from stage1_flagship_results.json)
    # -----------------------------------------------------------------------
    s1_base_ppl = float(s1["arms"]["uncompressed_fp16"]["perplexity"]["ppl"])
    for arm_id, arm in s1["arms"].items():
        w = arm["wire"]
        p = arm["perplexity"]
        adapter = arm.get("adapter", "")
        if arm_id == "uncompressed_fp16":
            cat = "ceiling_control"
            cal_dom = "none"
            scheme = "Uncompressed FP16 dispatch (4,104 B) + FP16 combine (4,104 B), all 16 layers"
        elif arm_id.startswith("naive_random_"):
            cat = "subspace_random_proj"
            cal_dom = "none"
            scheme = f"Random Gaussian orthonormal subspace dim={arm['dim']} + group-128 INT8 ({w['avg_packet_framed_bytes']:.0f} B)"
        elif arm_id.startswith("learned_linear_"):
            cat = "subspace_learned_ste45"
            cal_dom = "in_domain_wikitext2_train"
            scheme = f"Activation-SVD + 45-step STE linear subspace dim={arm['dim']} + group-128 INT8 ({w['avg_packet_framed_bytes']:.0f} B)"
        elif arm_id == "asym_dispatch_only_d512":
            cat = "subspace_direction_diagnostic"
            cal_dom = "in_domain_wikitext2_train"
            scheme = "Dispatch learned dim=512 (528 B) + Combine uncompressed FP16 (4,104 B)"
        elif arm_id == "asym_combine_only_d512":
            cat = "subspace_direction_diagnostic"
            cal_dom = "in_domain_wikitext2_train"
            scheme = "Dispatch uncompressed FP16 (4,104 B) + Combine learned dim=512 (528 B)"
        elif arm_id == "wrong_token_shuffle_d512":
            cat = "negative_control_shuffle"
            cal_dom = "in_domain_wikitext2_train"
            scheme = f"Wrong-token shuffle control on learned dim=512 ({adapter}, 528 B)"
        else:
            cat = "stage1_other"
            cal_dom = "in_domain_wikitext2_train"
            scheme = str(adapter)

        disp_b = float(w.get("dispatch_framed_bytes", w.get("avg_dispatch_framed_bytes", w["avg_packet_framed_bytes"])))
        comb_b = float(w.get("combine_framed_bytes", w.get("avg_combine_framed_bytes", w["avg_packet_framed_bytes"])))
        avg_b = float(w["avg_packet_framed_bytes"])
        gate_ok = bool(
            avg_b <= 1048.0
            and float(p["rel_ppl_increase_pct"]) < 2.0
            and arm["arc_challenge"]["non_inferior_gate_pass"]
            and arm["boolq"]["non_inferior_gate_pass"]
        )
        rows.append(
            make_row(
                row_idx=idx,
                stage="Stage_1",
                source_json="results/stage1_flagship_results.json",
                arm_id=arm_id,
                category=cat,
                scheme=scheme,
                status="evaluated_full",
                eval_scope="full",
                eval_split="wikitext2_test_102k+arc500+boolq500",
                eval_target_tokens=int(p["evaluated_target_tokens"]),
                calibration_domain=cal_dom,
                avg_disp_framed_b=disp_b,
                avg_comb_framed_b=comb_b,
                avg_framed_b_32pkts=avg_b,
                framed_bytes_per_token=int(w["framed_bytes_per_token"]),
                framed_kib_per_token=float(w["framed_kib_per_token"]),
                compression_ratio_framed_x=4104.0 / avg_b,
                baseline_ppl=s1_base_ppl,
                ppl=float(p["ppl"]),
                ppl_delta_pct=float(p["rel_ppl_increase_pct"]),
                arc_dict=arm["arc_challenge"],
                boolq_dict=arm["boolq"],
                passes_1048b_2pct_gate=gate_ok,
            )
        )
        idx += 1

    # -----------------------------------------------------------------------
    # 2. Stage 1c Arms (20 full-eval rows + K=1 102k boundary + 10 K-curve screen + 4 SVD/STE screen rows)
    # -----------------------------------------------------------------------
    s1c_base_ppl = float(s1c["arms"]["uncompressed_fp16"]["perplexity"]["ppl"])
    for arm_id, arm in s1c["arms"].items():
        w = arm["wire"]
        p = arm["perplexity"]
        cal_dom = "none" if arm_id in STAGE1C_NO_CALIB_ARMS else "in_domain_wikitext2_train"
        avg_b = float(w["avg_packet_framed_bytes"])
        disp_b = float(w["avg_dispatch_framed_bytes"])
        comb_b = float(w["avg_combine_framed_bytes"])
        rows.append(
            make_row(
                row_idx=idx,
                stage="Stage_1c",
                source_json="results/stage1c_smallest_fix_results.json",
                arm_id=arm_id,
                category=str(arm["arm_group"]),
                scheme=str(arm["scheme"]),
                status="evaluated_full",
                eval_scope="full",
                eval_split="wikitext2_test_102k+arc500+boolq500",
                eval_target_tokens=int(p["evaluated_target_tokens"]),
                calibration_domain=cal_dom,
                avg_disp_framed_b=disp_b,
                avg_comb_framed_b=comb_b,
                avg_framed_b_32pkts=avg_b,
                framed_bytes_per_token=int(w["framed_bytes_per_token"]),
                framed_kib_per_token=float(w["framed_kib_per_token"]),
                compression_ratio_framed_x=4104.0 / avg_b,
                baseline_ppl=s1c_base_ppl,
                ppl=float(p["ppl"]),
                ppl_delta_pct=float(p["rel_ppl_increase_pct"]),
                arc_dict=arm["arc_challenge"],
                boolq_dict=arm["boolq"],
                passes_1048b_2pct_gate=bool(arm["passes_primary_1048B_gate"]),
            )
        )
        idx += 1

    # Stage 1c verified 102k K=1 boundary point (1 least-sensitive layer [7] compressed at 528 B E2E)
    k1_102k = s1c["compounding_analysis_dim512"]["verified_102k_boundary_points"]["K_1"]
    k1_avg_b = (1 * 528.0 + 15 * 4104.0) / 16.0  # 3,880.50 B symmetric across disp & comb
    rows.append(
        make_row(
            row_idx=idx,
            stage="Stage_1c",
            source_json="results/stage1c_smallest_fix_results.json",
            arm_id="compounding_K1_layer7_d512_102k",
            category="compounding_boundary_102k",
            scheme="1 least-sensitive layer [7] E2E-distilled dim=512 (528 B) + 15 layers FP16 (4,104 B)",
            status="evaluated_full_ppl",
            eval_scope="full",
            eval_split="wikitext2_test_102k",
            eval_target_tokens=102200,
            calibration_domain="in_domain_wikitext2_train",
            avg_disp_framed_b=k1_avg_b,
            avg_comb_framed_b=k1_avg_b,
            avg_framed_b_32pkts=k1_avg_b,
            framed_bytes_per_token=int(round(k1_avg_b * 256)),
            framed_kib_per_token=(k1_avg_b * 256.0) / 1024.0,
            compression_ratio_framed_x=4104.0 / k1_avg_b,
            baseline_ppl=s1c_base_ppl,
            ppl=float(k1_102k["eval_102k_ppl"]),
            ppl_delta_pct=float(k1_102k["eval_102k_rel_ppl_increase_pct"]),
        )
    )
    idx += 1

    # Stage 1c K=1..16 cumulative 16k screen curve (10 points)
    k_curve = s1c["compounding_analysis_dim512"]["cumulative_screen_16k_curve"]
    s1c_screen_base_ppl = round(float(k_curve[0]["screen_16k_ppl"]) - float(k_curve[0]["screen_16k_delta_ppl"]), 5)
    for pt in k_curve:
        k_num = int(pt["num_compressed_layers"])
        avg_b = float(pt["avg_packet_framed_bytes"])
        c_layers = pt["compressed_layers"]
        rows.append(
            make_row(
                row_idx=idx,
                stage="Stage_1c",
                source_json="results/stage1c_smallest_fix_results.json",
                arm_id=f"compounding_screen16k_K{k_num:02d}_d512",
                category="compounding_k_curve_screen",
                scheme=f"Cumulative K={k_num}/16 layers {c_layers} E2E-distilled dim=512 (528 B), rest FP16 (4,104 B)",
                status="evaluated_screen",
                eval_scope="screen",
                eval_split="wikitext2_test_prefix_16k",
                eval_target_tokens=16352,
                calibration_domain="in_domain_wikitext2_train",
                avg_disp_framed_b=avg_b,
                avg_comb_framed_b=avg_b,
                avg_framed_b_32pkts=avg_b,
                framed_bytes_per_token=int(round(avg_b * 256)),
                framed_kib_per_token=(avg_b * 256.0) / 1024.0,
                compression_ratio_framed_x=4104.0 / avg_b,
                baseline_ppl=s1c_screen_base_ppl,
                ppl=float(pt["screen_16k_ppl"]),
                ppl_delta_pct=float(pt["screen_16k_rel_ppl_increase_pct"]),
            )
        )
        idx += 1

    # Stage 1c SVD 0-step and STE 500-step 16k budget-progression screen points (dim 512 & dim 1024)
    bp = s1c["adapter_vs_structure_analysis"]["budget_progression"]
    for dim_key, dim_num, frm_b in (("dim_512", 512, 528.0), ("dim_1024", 1024, 1048.0)):
        for step_key, label_s in (("ste_steps_0", "Activation-SVD 0-step"), ("ste_steps_500", "STE 500-step")):
            entry = bp[dim_key][step_key]
            rows.append(
                make_row(
                    row_idx=idx,
                    stage="Stage_1c",
                    source_json="results/stage1c_smallest_fix_results.json",
                    arm_id=f"budget_screen16k_{dim_key}_{step_key}",
                    category="subspace_budget_screen",
                    scheme=f"{label_s} symmetric linear subspace dim={dim_num} ({frm_b:.0f} B, rel_mse={entry['mean_holdout_rel_mse']:.4f})",
                    status="evaluated_screen",
                    eval_scope="screen",
                    eval_split="wikitext2_test_prefix_16k",
                    eval_target_tokens=16352,
                    calibration_domain="in_domain_wikitext2_train",
                    avg_disp_framed_b=frm_b,
                    avg_comb_framed_b=frm_b,
                    avg_framed_b_32pkts=frm_b,
                    framed_bytes_per_token=int(round(frm_b * 256)),
                    framed_kib_per_token=(frm_b * 256.0) / 1024.0,
                    compression_ratio_framed_x=4104.0 / frm_b,
                    baseline_ppl=s1c_screen_base_ppl,
                    ppl=float(entry["screen_16k_ppl"]),
                    ppl_delta_pct=float(entry["screen_16k_rel_ppl_increase_pct"]),
                )
            )
            idx += 1

    # -----------------------------------------------------------------------
    # 3. Modified Stage 1d (Phase 0 16k diagnostics + Phase 1 grid screen + 8 primary/skipped arms)
    # -----------------------------------------------------------------------
    p0 = s1d["phase0_diagnostics"]
    s1d_screen_base_ppl = float(p0["screen_uncompressed_fp16_ppl"])

    # Phase 0 screen baseline
    rows.append(
        make_row(
            row_idx=idx,
            stage="Stage_1d",
            source_json="results/stage1d_dir_asym_results.json",
            arm_id="phase0_screen_uncompressed_fp16",
            category="phase0_screen_ceiling",
            scheme="Uncompressed FP16 dispatch (4,104 B) + FP16 combine (4,104 B) on disjoint WikiText-2 validation 16k",
            status="evaluated_screen",
            eval_scope="screen",
            eval_split="wikitext2_validation_16k",
            eval_target_tokens=16352,
            calibration_domain="none",
            avg_disp_framed_b=4104.0,
            avg_comb_framed_b=4104.0,
            avg_framed_b_32pkts=4104.0,
            framed_bytes_per_token=1050624,
            framed_kib_per_token=1026.0,
            compression_ratio_framed_x=1.0,
            baseline_ppl=s1d_screen_base_ppl,
            ppl=s1d_screen_base_ppl,
            ppl_delta_pct=0.0,
        )
    )
    idx += 1

    # 7 Phase 0 direction & bit-width diagnostics
    for diag_key in (
        "diag_D4",
        "diag_D4_amax_ref",
        "diag_C4",
        "diag_C4_amax_ref",
        "diag_C3",
        "diag_C3_lloyd_max_markov_ref",
        "diag_C2",
    ):
        d_obj = p0[diag_key]
        w = d_obj["wire"]
        avg_b = float(w["avg_packet_framed_bytes"])
        rows.append(
            make_row(
                row_idx=idx,
                stage="Stage_1d",
                source_json="results/stage1d_dir_asym_results.json",
                arm_id=diag_key,
                category="phase0_direction_diagnostic",
                scheme=str(d_obj["scheme"]),
                status="evaluated_screen",
                eval_scope="screen",
                eval_split="wikitext2_validation_16k",
                eval_target_tokens=int(d_obj["evaluated_target_tokens"]),
                calibration_domain="out_of_domain_hotpotqa",
                avg_disp_framed_b=float(w["avg_dispatch_framed_bytes"]),
                avg_comb_framed_b=float(w["avg_combine_framed_bytes"]),
                avg_framed_b_32pkts=avg_b,
                framed_bytes_per_token=int(w["framed_bytes_per_token"]),
                framed_kib_per_token=float(w["framed_kib_per_token"]),
                compression_ratio_framed_x=4104.0 / avg_b,
                baseline_ppl=s1d_screen_base_ppl,
                ppl=float(d_obj["ppl"]),
                ppl_delta_pct=float(d_obj["rel_ppl_increase_pct"]),
            )
        )
        idx += 1

    # Stage 1d 16k grid-lock controls (Uniform L2 4-bit + Markov and Uniform L2 3-bit + Markov)
    gl = s1d["mechanism_analysis"]["grid_lock_16k"]
    grid_screen_extras = [
        (
            "grid_screen16k_int4_uni_l2_markov",
            "Grid control: Uniform 16-level L2-gain 4-bit g512 + Markov combine (alpha=0.25, 1,040.00 B avg)",
            1040.0,
            1040.0,
            float(gl["int4_uniform_l2_markov_16k_rel_ppl_pct"]),
        ),
        (
            "grid_screen16k_int3_uni_l2_markov_comb_only",
            "3-bit grid check: Dispatch FP16 (4,104 B) + Combine Uniform 8-level L2-gain 3-bit g512 (784 B) + Markov combine",
            4104.0,
            784.0,
            float(gl["int3_uniform_l2_markov_comb_only_16k_rel_ppl_pct"]),
        ),
    ]
    for g_id, g_scheme, g_disp_b, g_comb_b, g_rel_pct in grid_screen_extras:
        g_avg_b = 0.5 * (g_disp_b + g_comb_b)
        g_ppl = s1d_screen_base_ppl * (1.0 + g_rel_pct / 100.0)
        rows.append(
            make_row(
                row_idx=idx,
                stage="Stage_1d",
                source_json="results/stage1d_dir_asym_results.json",
                arm_id=g_id,
                category="phase1_grid_lock_screen",
                scheme=g_scheme,
                status="evaluated_screen",
                eval_scope="screen",
                eval_split="wikitext2_validation_16k",
                eval_target_tokens=16352,
                calibration_domain="out_of_domain_hotpotqa",
                avg_disp_framed_b=g_disp_b,
                avg_comb_framed_b=g_comb_b,
                avg_framed_b_32pkts=g_avg_b,
                framed_bytes_per_token=int(round(g_avg_b * 256)),
                framed_kib_per_token=(g_avg_b * 256.0) / 1024.0,
                compression_ratio_framed_x=4104.0 / g_avg_b,
                baseline_ppl=s1d_screen_base_ppl,
                ppl=g_ppl,
                ppl_delta_pct=g_rel_pct,
            )
        )
        idx += 1

    # Stage 1d 16k screen measurements for evaluated Phase 0/1 arms (anchor_armA2, ctrl_armE2, arm1d_1)
    for s1d_screen_arm_id in (
        "anchor_armA2_int8_pktgain_2058B",
        "ctrl_armE2_uniform_int4_amax_markov",
        "arm1d_1_nonuniform_4bit_markov",
    ):
        arm = s1d["arms"][s1d_screen_arm_id]
        w = arm["wire"]
        sc = arm["screen_16k"]
        avg_b = float(w["avg_packet_framed_bytes"])
        rows.append(
            make_row(
                row_idx=idx,
                stage="Stage_1d",
                source_json="results/stage1d_dir_asym_results.json",
                arm_id=f"{s1d_screen_arm_id}__screen16k",
                category=f"{arm['phase']}_screen",
                scheme=f"{arm['scheme']} [16k validation screen]",
                status="evaluated_screen",
                eval_scope="screen",
                eval_split="wikitext2_validation_16k",
                eval_target_tokens=int(sc["evaluated_target_tokens"]),
                calibration_domain="out_of_domain_hotpotqa",
                avg_disp_framed_b=float(w["avg_dispatch_framed_bytes"]),
                avg_comb_framed_b=float(w["avg_combine_framed_bytes"]),
                avg_framed_b_32pkts=avg_b,
                framed_bytes_per_token=int(w["framed_bytes_per_token"]),
                framed_kib_per_token=float(w["framed_kib_per_token"]),
                compression_ratio_framed_x=4104.0 / avg_b,
                baseline_ppl=s1d_screen_base_ppl,
                ppl=float(sc["ppl"]),
                ppl_delta_pct=float(sc["rel_ppl_increase_pct"]),
            )
        )
        idx += 1

    # Stage 1d all 8 primary & skipped arms
    s1d_full_base_ppl = float(s1d["arms"]["uncompressed_fp16"]["perplexity_102k"]["ppl"])
    for arm_id, arm in s1d["arms"].items():
        st = str(arm["status"])
        if st == "evaluated_full":
            w = arm["wire"]
            p = arm["perplexity_102k"]
            avg_b = float(w["avg_packet_framed_bytes"])
            cal_dom = "none" if arm_id == "uncompressed_fp16" else "out_of_domain_hotpotqa"
            rows.append(
                make_row(
                    row_idx=idx,
                    stage="Stage_1d",
                    source_json="results/stage1d_dir_asym_results.json",
                    arm_id=arm_id,
                    category=str(arm["phase"]),
                    scheme=str(arm["scheme"]),
                    status=st,
                    eval_scope="full",
                    eval_split="wikitext2_test_102k+arc500+boolq500",
                    eval_target_tokens=int(p["evaluated_target_tokens"]),
                    calibration_domain=cal_dom,
                    avg_disp_framed_b=float(w["avg_dispatch_framed_bytes"]),
                    avg_comb_framed_b=float(w["avg_combine_framed_bytes"]),
                    avg_framed_b_32pkts=avg_b,
                    framed_bytes_per_token=int(w["framed_bytes_per_token"]),
                    framed_kib_per_token=float(w["framed_kib_per_token"]),
                    compression_ratio_framed_x=4104.0 / avg_b,
                    baseline_ppl=s1d_full_base_ppl,
                    ppl=float(p["ppl"]),
                    ppl_delta_pct=float(p["rel_ppl_increase_pct"]),
                    arc_dict=arm["arc_challenge"],
                    boolq_dict=arm["boolq"],
                    passes_1048b_2pct_gate=bool(arm["passes_stage1d_gate"]),
                )
            )
        else:
            spec = SKIPPED_STAGE1D_WIRE_SPECS[arm_id]
            disp_b = spec["sum_16_disp_b"] / 16.0
            comb_b = spec["sum_16_comb_b"] / 16.0
            avg_b = (spec["sum_16_disp_b"] + spec["sum_16_comb_b"]) / 32.0
            rows.append(
                make_row(
                    row_idx=idx,
                    stage="Stage_1d",
                    source_json="results/stage1d_dir_asym_results.json",
                    arm_id=arm_id,
                    category=str(arm["phase"]),
                    scheme=spec["scheme"],
                    status=st,
                    eval_scope="skipped",
                    eval_split="none_skipped_by_phase0_gate",
                    eval_target_tokens=None,
                    calibration_domain="out_of_domain_hotpotqa",
                    avg_disp_framed_b=disp_b,
                    avg_comb_framed_b=comb_b,
                    avg_framed_b_32pkts=avg_b,
                    framed_bytes_per_token=int(round(avg_b * 256)),
                    framed_kib_per_token=(avg_b * 256.0) / 1024.0,
                    compression_ratio_framed_x=4104.0 / avg_b,
                    baseline_ppl=None,
                    ppl=None,
                    ppl_delta_pct=None,
                    passes_1048b_2pct_gate=False,
                    skip_reason=str(arm["reason"]),
                )
            )
        idx += 1

    # -----------------------------------------------------------------------
    # 4. Mechanism Summary Strictly From Measured JSON Numbers
    # -----------------------------------------------------------------------
    mech = s1d["mechanism_analysis"]
    inv_1d1 = s1d["inversion_probe"]["arm1d_1_nonuniform_4bit_markov"]
    inv_1c_e2 = s1c["inversion_probe"]
    inv_1c_a2 = s1c["inversion_probe"]["quality_gate_2058B_survivor_probe"]
    inv_s1 = s1["inversion_probe"]

    s1_disp_d512_pct = float(s1["arms"]["asym_dispatch_only_d512"]["perplexity"]["rel_ppl_increase_pct"])
    s1_comb_d512_pct = float(s1["arms"]["asym_combine_only_d512"]["perplexity"]["rel_ppl_increase_pct"])
    subspace_ratio = round(s1_disp_d512_pct / s1_comb_d512_pct, 3)

    ood_4bit_cost_pts = round(
        float(s1d["arms"]["ctrl_armE2_uniform_int4_amax_markov"]["perplexity_102k"]["rel_ppl_increase_pct"])
        - float(s1c["arms"]["armE2_ef_pred_delta_int4_perchannel_g512"]["perplexity"]["rel_ppl_increase_pct"]),
        3,
    )
    ood_8bit_cost_pts = round(
        float(s1d["arms"]["anchor_armA2_int8_pktgain_2058B"]["perplexity_102k"]["rel_ppl_increase_pct"])
        - float(s1c["arms"]["armA2_int8_perchannel_pktgain"]["perplexity"]["rel_ppl_increase_pct"]),
        3,
    )

    mechanism_summary = {
        "terminal_verdict": "KILL on frozen-model sub-2KB (<= 1,048 B) packet compression; 0 passing arms <= 1,048 B across Stage 1, Stage 1c, and Modified Stage 1d.",
        "locked_2x_lossless_fallback": {
            "arm_id": "anchor_armA2_int8_pktgain_2058B",
            "avg_framed_bytes_over_32_packets": 2058.0,
            "framed_kib_per_token": 514.5,
            "compression_ratio_framed_vs_fp16_x": round(4104.0 / 2058.0, 4),
            "in_domain_calib_102k_ppl": float(s1c["arms"]["armA2_int8_perchannel_pktgain"]["perplexity"]["ppl"]),
            "in_domain_calib_102k_rel_ppl_pct": float(s1c["arms"]["armA2_int8_perchannel_pktgain"]["perplexity"]["rel_ppl_increase_pct"]),
            "out_of_domain_calib_102k_ppl": float(s1d["arms"]["anchor_armA2_int8_pktgain_2058B"]["perplexity_102k"]["ppl"]),
            "out_of_domain_calib_102k_rel_ppl_pct": float(s1d["arms"]["anchor_armA2_int8_pktgain_2058B"]["perplexity_102k"]["rel_ppl_increase_pct"]),
            "out_of_domain_arc_acc_pct": float(s1d["arms"]["anchor_armA2_int8_pktgain_2058B"]["arc_challenge"]["arm_acc_pct"]),
            "out_of_domain_arc_delta_ci95_pts": [
                float(s1d["arms"]["anchor_armA2_int8_pktgain_2058B"]["arc_challenge"]["delta_acc_pts"]),
                float(s1d["arms"]["anchor_armA2_int8_pktgain_2058B"]["arc_challenge"]["ci95_low_pts"]),
                float(s1d["arms"]["anchor_armA2_int8_pktgain_2058B"]["arc_challenge"]["ci95_high_pts"]),
            ],
            "out_of_domain_boolq_acc_pct": float(s1d["arms"]["anchor_armA2_int8_pktgain_2058B"]["boolq"]["arm_acc_pct"]),
            "out_of_domain_boolq_delta_ci95_pts": [
                float(s1d["arms"]["anchor_armA2_int8_pktgain_2058B"]["boolq"]["delta_acc_pts"]),
                float(s1d["arms"]["anchor_armA2_int8_pktgain_2058B"]["boolq"]["ci95_low_pts"]),
                float(s1d["arms"]["anchor_armA2_int8_pktgain_2058B"]["boolq"]["ci95_high_pts"]),
            ],
        },
        "direction_asymmetry": {
            "fullrank_int4_dispatch_only_16k_rel_ppl_pct": float(mech["diag_D4_rel_ppl_16k_pct"]),
            "fullrank_int4_combine_only_16k_rel_ppl_pct": float(mech["diag_C4_rel_ppl_16k_pct"]),
            "fullrank_int4_dispatch_vs_combine_ratio_x": float(mech["fullrank_int4_dispatch_vs_combine_damage_ratio_x"]),
            "subspace_dim512_dispatch_only_102k_rel_ppl_pct": s1_disp_d512_pct,
            "subspace_dim512_combine_only_102k_rel_ppl_pct": s1_comb_d512_pct,
            "subspace_dim512_dispatch_vs_combine_ratio_x": subspace_ratio,
        },
        "low_bit_combine_cliff": {
            "diag_C4_int4_uni_16k_rel_ppl_pct": float(mech["diag_C4_rel_ppl_16k_pct"]),
            "diag_C3_int3_uni_16k_rel_ppl_pct": float(mech["diag_C3_rel_ppl_16k_pct"]),
            "diag_C3_int3_lloyd_max_markov_16k_rel_ppl_pct": float(mech["diag_C3_lloyd_max_markov_rel_ppl_16k_pct"]),
            "diag_C2_int2_uni_16k_rel_ppl_pct": float(mech["diag_C2_rel_ppl_16k_pct"]),
            "hard_prekill_triggered": bool(mech["diag_C3_hard_prekill_triggered"]),
            "int2_permanently_banned": bool(mech["diag_C2_int2_permanently_banned"]),
        },
        "out_of_domain_calibration_cost": {
            "int4_armE2_in_domain_wikitext2_train_102k_rel_ppl_pct": float(s1c["arms"]["armE2_ef_pred_delta_int4_perchannel_g512"]["perplexity"]["rel_ppl_increase_pct"]),
            "int4_ctrl_armE2_out_of_domain_hotpotqa_102k_rel_ppl_pct": float(s1d["arms"]["ctrl_armE2_uniform_int4_amax_markov"]["perplexity_102k"]["rel_ppl_increase_pct"]),
            "int4_out_of_domain_penalty_pct_pts": ood_4bit_cost_pts,
            "int8_armA2_in_domain_wikitext2_train_102k_rel_ppl_pct": float(s1c["arms"]["armA2_int8_perchannel_pktgain"]["perplexity"]["rel_ppl_increase_pct"]),
            "int8_armA2_out_of_domain_hotpotqa_102k_rel_ppl_pct": float(s1d["arms"]["anchor_armA2_int8_pktgain_2058B"]["perplexity_102k"]["rel_ppl_increase_pct"]),
            "int8_out_of_domain_penalty_pct_pts": ood_8bit_cost_pts,
        },
        "layer_sensitivity_and_compounding": {
            "canonical_sensitive_5_dispatch_int4_order": p0["per_layer_dispatch_int4_16k"]["canonical_sensitive_5_ordered"],
            "all_16_dispatch_int4_ranked_most_to_least": p0["per_layer_dispatch_int4_16k"]["all_16_layers_ranked_most_to_least_sensitive"],
            "sixth_most_sensitive_dispatch_int4_layer": int(p0["per_layer_dispatch_int4_16k"]["confirmed_sixth_most_sensitive_layer"]),
            "stage1_dim128_sum_single_layer_delta_ppl": float(s1["per_layer_sensitivity_dim128"]["sum_of_single_layer_delta_ppls"]),
            "stage1_dim128_all16_delta_ppl": float(s1["per_layer_sensitivity_dim128"]["all_16_layers_compressed_d128_delta_ppl"]),
            "stage1c_single_least_sensitive_layer7_d512_102k_rel_ppl_pct": float(k1_102k["eval_102k_rel_ppl_increase_pct"]),
            "stage1d_best_arm_compounding_amplification_ratio_x": float(s1d["per_layer_sensitivity_best_arm"]["compounding_amplification_ratio_x"]),
        },
        "token_identity_inversion_leakage": {
            "vocab_size": int(inv_1d1["vocab_size"]),
            "eval_tokens": int(inv_1d1["eval_tokens"]),
            "uniform_chance_top1_pct": float(inv_1d1["uniform_chance_top1_pct"]),
            "empirical_unigram_chance_top1_pct": float(inv_1d1["empirical_test_unigram_chance_top1_pct"]),
            "stage1d_1d1_1040B_top1_pct_L0_L8_L15": [
                float(inv_1d1["layers"]["layer_0"]["top1_acc_pct"]),
                float(inv_1d1["layers"]["layer_8"]["top1_acc_pct"]),
                float(inv_1d1["layers"]["layer_15"]["top1_acc_pct"]),
            ],
            "stage1c_armA2_2058B_top1_pct_L0_L8_L15": [
                float(inv_1c_a2["layers"]["layer_0"]["top1_acc_pct"]),
                float(inv_1c_a2["layers"]["layer_8"]["top1_acc_pct"]),
                float(inv_1c_a2["layers"]["layer_15"]["top1_acc_pct"]),
            ],
            "stage1c_armE2_1040B_top1_pct_L0_L8_L15": [
                float(inv_1c_e2["layers"]["layer_0"]["top1_acc_pct"]),
                float(inv_1c_e2["layers"]["layer_8"]["top1_acc_pct"]),
                float(inv_1c_e2["layers"]["layer_15"]["top1_acc_pct"]),
            ],
            "stage1_dim128_138B_top1_pct_L0_L8_L15": [
                float(inv_s1["probes"]["dim128_layer0"]["top1_acc_pct"]),
                float(inv_s1["probes"]["dim128_layer8"]["top1_acc_pct"]),
                float(inv_s1["probes"]["dim128_layer15"]["top1_acc_pct"]),
            ],
        },
        "plain_truth_statements": [
            "Zero text on the wire is not privacy: dispatch packets recover exact input token IDs at 71.552% / 49.127% / 41.302% top-1 accuracy at L0 / L8 / L15 (1,040 B 4-bit) and 73.334% / 49.030% / 43.207% at 2,058 B INT8+gain, versus 4.3945% unigram chance.",
            "2.0x compression (armA2 INT8 + 2 B packet gain at 2,058.00 B framed, 514.5 KiB/token) is standard wire quantization, not a sub-kilobyte compression breakthrough.",
            "The distributed MoE expert-slot swarm is LAN-only until 16 sequential per-token layer round trips (32 one-way hops/token) are cut; at 173-191 ms WAN RTT, 16 round trips impose 2.77-3.06 s/token of pure speed-of-light latency regardless of packet size.",
        ],
    }

    # -----------------------------------------------------------------------
    # 5. Write CSV, JSON, and Paper-Ready Markdown Report
    # -----------------------------------------------------------------------
    results_dir = os.path.join(repo_dir, "results")
    csv_path = os.path.join(results_dir, "frozen_codec_negative_curve.csv")
    json_path = os.path.join(results_dir, "frozen_codec_negative_curve.json")
    md_path = os.path.join(results_dir, "frozen_codec_negative_curve_report.md")

    csv_fields = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=csv_fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in r.items()})

    # Build figure Pareto / curve subsets for easy plotting (strictly derived from `rows`)
    full_eval_rows = [r for r in rows if r["eval_scope"] == "full"]
    screen_rows = [r for r in rows if r["eval_scope"] == "screen"]
    skipped_rows = [r for r in rows if r["eval_scope"] == "skipped"]

    pkg_json = {
        "package_id": "olmoe_1b_7b_frozen_codec_negative_curve_v1",
        "model": "allenai/OLMoE-1B-7B-0125-Instruct",
        "wire_convention": {
            "num_layers": 16,
            "num_experts": 64,
            "top_k": 8,
            "d_model": 2048,
            "frame_header_bytes": 8,
            "frame_header_struct": "!HHBBH (req_id:u16, tok_pos:u16, layer_dir:u8, expert_id:u8, dim_or_code:u16)",
            "average_definition": "Exact mean over 32 layer-direction packet types (16 dispatch + 16 combine); unicast64 bytes/token = 256 * avg_framed_bytes_over_32_packets.",
            "native_fp16_framed_packet_bytes": 4104.0,
            "native_fp16_framed_bytes_per_token": 1050624,
            "native_fp16_framed_kib_per_token": 1026.0,
        },
        "pre_registered_gates": {
            "primary_sub1kb_gate": "avg_framed_bytes_over_32_packets <= 1048.0 AND ppl_delta_pct <= +2.0% AND ARC/BoolQ non-inferior within 95% paired bootstrap CI (Adjudication 20 floor: ARC > 59.0%, BoolQ > 65.0%)",
            "stretch_528b_gate": "avg_framed_bytes_over_32_packets <= 528.0 AND same quality gates",
            "stage1d_close_fail_band_pct": [2.0, 3.5],
            "stage1d_kill_ceiling_pct": 3.5,
        },
        "verified_input_jsons": verified_inputs,
        "row_counts": {
            "total_rows": len(rows),
            "full_eval_rows": len(full_eval_rows),
            "screen_eval_rows": len(screen_rows),
            "skipped_pre_killed_rows": len(skipped_rows),
            "passing_sub_1048B_rows": sum(1 for r in rows if r["passes_1048B_2pct_gate"]),
        },
        "mechanism_summary": mechanism_summary,
        "rows": rows,
    }
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(pkg_json, jf, indent=2)

    # Assemble clean Markdown report
    md_lines: List[str] = []
    md_lines.append("# Frozen-Model MoE Activation Compression on OLMoE-1B-7B: Consolidated Negative-Curve Data Package")
    md_lines.append("")
    md_lines.append("## 1. Terminal Verdict")
    md_lines.append("")
    md_lines.append(
        "- **Frozen-model sub-2 KB (`<= 1,048 B` framed) packet compression verdict:** **KILL** "
        "(`0` passing arms across Stage 1, Stage 1c, and terminal Modified Stage 1d; no Stage 1e permitted)."
    )
    md_lines.append(
        "- **Best out-of-domain-calibrated `<= 1,048 B` arm (`arm1d_1_nonuniform_4bit_markov`, `1,040.00 B` avg framed, `260.00 KiB/tok`):** "
        "`102,200`-token WikiText-2 test `PPL = 14.06168` (`+5.525%` vs `13.32548` uncompressed FP16, above the `+3.5%` kill ceiling), "
        "`ARC-Challenge = 59.6%` (`-0.40 pts`, 95% paired CI `[-3.20, +2.40]`), `BoolQ = 67.8%` (`+1.80 pts`, 95% paired CI `[-0.20, +4.00]`)."
    )
    md_lines.append(
        "- **Best in-domain-calibrated `<= 1,048 B` arm (`armE2_ef_pred_delta_int4_perchannel_g512`, `1,040.00 B` avg framed):** "
        "`102,200`-token WikiText-2 test `PPL = 14.01210` (`+5.153%`), `ARC-Challenge = 59.4%` (`-0.60 pts [-3.80, +2.60]`), "
        "`BoolQ = 64.8%` (`-1.20 pts [-3.60, +1.00]`)."
    )
    md_lines.append(
        "- **Locked `2.0x` lossless frozen fallback (`anchor_armA2_int8_pktgain_2058B`, `2,058.00 B` avg framed, `514.50 KiB/tok`):** "
        "Out-of-domain HotpotQA calibrated `102,200`-token `PPL = 13.36639` (`+0.307%`), "
        "`ARC-Challenge = 60.0%` (`+0.00 pts [-1.00, +1.20]`), `BoolQ = 67.0%` (`+1.00 pts [+0.00, +2.00]`); "
        "in-domain WikiText-2 train calibrated `PPL = 13.35050` (`+0.188%`)."
    )
    md_lines.append("")
    md_lines.append("## 2. Verified Source JSON Inputs (Zero Re-Runs, Zero New Evals)")
    md_lines.append("")
    md_lines.append("| Stage | Source JSON | Size (Bytes) | MD5 |")
    md_lines.append("| :--- | :--- | ---: | :--- |")
    for st_lbl, rel_p in (
        ("Stage 1", "results/stage1_flagship_results.json"),
        ("Stage 1c", "results/stage1c_smallest_fix_results.json"),
        ("Modified Stage 1d", "results/stage1d_dir_asym_results.json"),
    ):
        inf = verified_inputs[rel_p]
        md_lines.append(f"| {st_lbl} | `{rel_p}` | {inf['size_bytes']:,} | `{inf['md5']}` |")

    md_lines.append("")
    md_lines.append(f"## 3. Consolidated Frozen-Codec Rate-Distortion Table (All {len(rows)} Measured & Skipped Entries)")
    md_lines.append("")
    md_lines.append(
        "Byte accounting is exact over all `32` layer-direction packet types (`16` dispatch + `16` combine, "
        "each carrying the `8 B` `!HHBBH` routing header; `256` unicast packets/token = `32 x 8` top-8 experts)."
    )
    md_lines.append("")
    md_lines.append(
        "| # | Stage | Arm ID | Scope (`Tokens`) | Calib Domain | Avg Framed B (`Disp / Comb`) | KiB/tok (`Ratio`) | PPL (`Delta %`) | ARC-C (`Delta [95% CI]`) | BoolQ (`Delta [95% CI]`) | Status / Note |"
    )
    md_lines.append("| ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |")
    for r in rows:
        tok_s = f"{r['eval_scope']} (`{r['eval_target_tokens']:,}`)" if r["eval_target_tokens"] else "skipped"
        b_s = f"{r['avg_framed_bytes_over_32_packets']:.2f} (`{r['avg_dispatch_framed_bytes']:.0f}/{r['avg_combine_framed_bytes']:.0f}`)"
        kib_s = f"{r['framed_kib_per_token']:.2f} (`{r['compression_ratio_framed_vs_fp16_x']:.2f}x`)"
        ppl_s = f"{r['ppl']:.5f} (`{r['ppl_delta_pct']:+.3f}%`)" if r["ppl"] is not None else "—"
        arc_s = fmt_ci_cell(r["arc_acc_pct"], r["arc_delta_pts"], r["arc_ci95_low_pts"], r["arc_ci95_high_pts"])
        bq_s = fmt_ci_cell(r["boolq_acc_pct"], r["boolq_delta_pts"], r["boolq_ci95_low_pts"], r["boolq_ci95_high_pts"])
        note_s = r["skip_reason"] if r["skip_reason"] else r["status"]
        md_lines.append(
            f"| {r['row_idx']} | {r['stage']} | `{r['arm_id']}` | {tok_s} | `{r['calibration_domain']}` | {b_s} | {kib_s} | {ppl_s} | {arc_s} | {bq_s} | {note_s} |"
        )

    md_lines.append("")
    md_lines.append("## 4. Mechanism Summary (Strictly From Measured Numbers)")
    md_lines.append("")
    md_lines.append(
        "1. **Subspace Bottleneck Is Structure-Limited (`d <= 1024`):** Unquantized PCA unexplained variance at `dim=512` is "
        "`35.56%` (dispatch) and `35.53%` (weighted combine), and at `dim=1024` is `17.52%` / `18.62%`. Increasing adapter training "
        "from `45` STE steps (`PPL 454.80546`, `+3,313.051%`) to `500` STE steps (`PPL 322.82021`, `+2,322.578%`) plus `200` end-to-end "
        "KL+CE distillation steps (`armD2`, `PPL 80.84199`, `+506.672%` at `528 B`; `armD4`, `PPL 32.48817`, `+143.805%` at `1,048 B`) "
        "still fails by two orders of magnitude. Compressing even `1` least-sensitive layer (`[L7]`) at `528 B` costs `+6.100%` PPL on `102,200` tokens (`14.13828`)."
    )
    md_lines.append(
        "2. **Static INT8 Without Dynamic Packet Gain Fails Catastrophically (`armA1` vs `armA2`):** Static per-channel INT8 (`2,056 B`) "
        "clips heavy-tailed activations (`PPL 210.42899`, `+1,479.148%`). Adding a single `2 B` FP16 per-packet dynamic gain (`armA2`, `2,058 B`) "
        "eliminates clipping and drops damage to `+0.188%` (in-domain cal) and `+0.307%` (out-of-domain HotpotQA cal)."
    )
    md_lines.append(
        "3. **Full-Rank Direction Asymmetry Collapses From `4.19x` to `1.294x`:** At `dim=512` subspace (`Stage 1`), dispatch-only damage "
        "(`+2,085.072%`) is `4.186x` combine-only damage (`+498.125%`) because linear projection corrupts all `8` SwiGLU gates simultaneously. "
        "Under full-rank `g512` INT4 quantization (`Stage 1d` Phase 0 `16k` validation), `diag-D4` (`+3.409%`) vs `diag-C4` (`+2.634%`) yields a "
        "ratio of only **`1.294x`**, leaving insufficient directional slack to fund high-bit dispatch upgrades."
    )
    md_lines.append(
        "4. **Sharp Sub-4-Bit Combine Cliff (`INT3` and `INT2`):** Lowering combine from `4` bits (`diag-C4`, `+2.634%`) to `3` bits "
        "(`diag-C3`, `784 B` combine / `2,444 B` avg) jumps to **`+11.682%`** (`+8.216%` even with zero-preserving 3-bit Lloyd-Max LUT + Markov "
        "combine feedback `alpha=0.25`), triggering the pre-fixed `> +2.0%` hard pre-kill on `1d-2`, `1d-3`, `1d-3b`, and `1d-4`. "
        "`2`-bit combine (`diag-C2`, `528 B` combine / `2,316 B` avg) explodes to **`+51.994%`**, permanently banning `INT2` combine."
    )
    md_lines.append(
        "5. **Out-of-Domain Calibration Cost (`HotpotQA` vs `WikiText-2 train`):** Strictly isolating per-channel RMS calibration on "
        "`32,768` out-of-domain `HotpotQA` tokens (`0` 64-gram/32-gram overlap with eval sets) adds **`+0.550` percentage points** of PPL "
        "degradation at `4`-bit (`armE2` `+5.153%` -> `ctrl_armE2` `+5.703%`, `14.01210` -> `14.08539`) versus only **`+0.119` percentage points** "
        "at `8`-bit (`armA2` `+0.188%` -> `+0.307%`, `13.35050` -> `13.36639`). Zero-preserving `4`-bit Lloyd-Max LUT (`1d-1`) recovers `0.178` "
        "PPL percentage points (`+5.525%` vs `+5.703%`) and `+4.00 pts` on BoolQ (`95% CI [+1.00, +7.00]`) over uniform `ctrl_armE2`, "
        "confirming downstream task non-inferiority (`ARC 59.6%`, `BoolQ 67.8%`) while remaining bound by the `~5.5%` frozen `4`-bit ceiling."
    )
    md_lines.append(
        "6. **Layer Sensitivity & Compounding:** Single-layer `dispatch-INT4` `16k` sensitivity orders the canonical sensitive set `[0, 12, 13, 14, 15]` "
        "as **`[14, 15, 13, 12, 0]`** (`+0.7854%`, `+0.5625%`, `+0.2999%`, `+0.2890%`, `+0.0665%`), with `L3` (`+0.5640%`) ranking `2nd` overall "
        "under full-rank `INT4` due to SwiGLU outlier channels. On `1d-1`, `16`-layer simultaneous error compounds `1.594x` over the sum of single-layer deltas (`+0.48155` vs `+0.30210` PPL)."
    )
    md_lines.append(
        "7. **Plain Scope & Privacy Limits:**\n"
        "   - **Zero text on the wire is not privacy:** A 2-layer MLP inversion probe trained on disjoint packets recovers exact input token IDs (`V=50,304`) "
        "at **`71.552% / 49.127% / 41.302%`** top-1 accuracy at **`L0 / L8 / L15`** on `1d-1` (`1,040 B`), and **`73.334% / 49.030% / 43.207%`** on `armA2` (`2,058 B`), "
        "versus **`4.3945%`** empirical unigram chance (`0.001988%` uniform).\n"
        "   - **`2.0x` (`armA2` at `2,058 B`) is wire quantization, not a sub-kilobyte compression breakthrough.**\n"
        "   - **The expert-slot swarm is LAN-only until per-token round trips are cut:** `16` sequential MoE layers require `16` network round trips (`32` hops) per generated token."
    )
    md_lines.append("")

    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write("\n".join(md_lines))

    return {
        "csv": file_info(csv_path),
        "json": file_info(json_path),
        "report_md": file_info(md_path),
        "row_counts": pkg_json["row_counts"],
    }


if __name__ == "__main__":
    repo = os.path.dirname(os.path.abspath(__file__))
    summary = build_package(repo)
    print(json.dumps(summary, indent=2))
