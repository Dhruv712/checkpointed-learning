"""Experiment 4 (Milestone 3): Knowledge Preservation Through Activation Geometry & Sequential Continual Learning.

Covers:
1. Phase A: Characterize activation geometry (C_new, C_general, C_prior spectra, effective rank vs sample diversity,
   directions required for 90%/95%/99%/99.9% energy, principal angles, and orthogonal-complement energy).
2. Phase B & C: Stability-plasticity Pareto sweep over (alpha, beta, lambda) and Anchor Diversity comparison
   (no anchors, small generic, single-domain repetitive, near-domain negatives, broad diverse general controls).
3. Phase D: 5-Stage Sequential Continual Learning on shared weights WITHOUT routing:
   - Stream 1: CL-5 (DBpedia -> Amazon -> Yahoo -> AG News -> Yelp)
   - Stream 2: Cryo 5-Principle (s1 -> s2 -> s3 -> s4 -> s5, using full answer-trajectory activation collection)
   Comparing:
     (1) Pure analytical updates without preservation (alpha=0, beta=0, 0 backward passes)
     (2) Pure analytical incremental updates with soft preservation (alpha C_gen + beta C_prior, 0 backward passes)
     (3) Pure analytical accumulated updates preserving nonzero prior shifts D_prior (0 backward passes)
     (4) Pure analytical updates with exact null-space projection (DeltaW U_p = 0, 0 backward passes)
     (5) Analytical preservation updates + short hybrid readout calibration (2 epochs with null-space projection)
     (6) Existing gradient-based continual learning baselines (Rep-Align + Null-Space SVD & Sequential SFT)
4. Associative Memory Diagnostic:
   Analyzes Delta_a(z) = D_tilde k(z), where k(z) = (X_tilde^T X_tilde + lambda I)^{-1} X_tilde^T z,
   measuring task-level retrieval attribution matrices on unseen test inputs and unrelated control inputs.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
CL_ROOT = REPO_ROOT / "src"
for p in (THIS_DIR, CL_ROOT / "solvers", CL_ROOT, CL_ROOT / "core", CL_ROOT / "benchmarks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmarks.config import BASE_SYSTEM_PROMPT as BENCH_SYSTEM_PROMPT, CL5_TASK_ORDER, CL5_TASK_SPECS
from benchmarks.metrics import score_benchmark_example
from domains.cryo.config import BASE_SYSTEM_PROMPT as CRYO_SYSTEM_PROMPT
from exp1_causal_sufficiency import CRYO_SCENARIOS, build_aligned_chat_pair, generate_autonomous, score_cryo_markers
from exp3_analytical_consolidation import (
    AnalyticalWeightContext,
    collect_general_anchor_activations,
    collect_module_activations_for_examples,
)
from math_solvers import (
    effective_rank,
    factorize_delta_w_to_lora,
    solve_nullspace_constrained_ridge,
    solve_reduced_rank_ridge,
    solve_ridge_primal,
)


# ---------------------------------------------------------------------------
# Phase A: Activation Geometry & Subspace Overlap Characterization
# ---------------------------------------------------------------------------
def _energy_thresholds(singular_values: torch.Tensor) -> dict[str, int | float]:
    e = singular_values.to(torch.float64).pow(2)
    tot = e.sum().clamp(min=1e-12)
    cum = torch.cumsum(e, dim=0) / tot
    out: dict[str, int | float] = {
        "effective_rank": round(effective_rank(singular_values), 2),
        "total_columns_M": int(singular_values.shape[0]),
        "top1_energy_pct": round(float(cum[0].item() * 100.0), 2),
        "top8_energy_pct": round(float(cum[min(7, len(cum) - 1)].item() * 100.0), 2),
        "top32_energy_pct": round(float(cum[min(31, len(cum) - 1)].item() * 100.0), 2),
    }
    for thresh, key in [(0.90, "dirs_for_90pct"), (0.95, "dirs_for_95pct"), (0.99, "dirs_for_99pct"), (0.999, "dirs_for_99_9pct")]:
        idx = int(torch.searchsorted(cum, torch.tensor(thresh, dtype=torch.float64)).item()) + 1
        out[key] = min(idx, int(singular_values.shape[0]))
    return out


def _subspace_principal_angles_and_leakage(X_a: torch.Tensor, X_b: torch.Tensor, k_basis: int = 32) -> dict:
    """Compute principal angles and fraction of X_a's energy lying outside the top-k subspace of X_b."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Ua, Sa, _ = torch.linalg.svd(X_a.to(device=dev, dtype=torch.float32), full_matrices=False)
    Ub, Sb, _ = torch.linalg.svd(X_b.to(device=dev, dtype=torch.float32), full_matrices=False)

    ka = min(k_basis, Ua.shape[1])
    kb = min(k_basis, Ub.shape[1])
    Qa = Ua[:, :ka].to(torch.float64)
    Qb = Ub[:, :kb].to(torch.float64)

    cos_angles = torch.linalg.svdvals(torch.matmul(Qa.T, Qb)).clamp(min=0.0, max=1.0)
    angles_deg = torch.acos(cos_angles) * (180.0 / 3.141592653589793)

    # Fraction of X_a's total Frobenius energy that lies in the orthogonal complement of Qb:
    # ||(I - Qb Qb^T) X_a||_F^2 / ||X_a||_F^2
    Xa64 = X_a.to(device=dev, dtype=torch.float64)
    proj_b = torch.matmul(Qb.T, Xa64)
    in_subspace_energy = float(proj_b.pow(2).sum().item())
    total_energy = float(Xa64.pow(2).sum().clamp(min=1e-12).item())
    unprotected_complement_pct = 100.0 * (1.0 - in_subspace_energy / total_energy)

    return {
        "basis_dim_k": kb,
        "min_principal_angle_deg": round(float(angles_deg[0].item()), 2),
        "median_principal_angle_deg": round(float(angles_deg[len(angles_deg) // 2].item()), 2),
        "mean_subspace_cosine": round(float(cos_angles.mean().item()), 4),
        "new_task_energy_in_protected_subspace_pct": round(100.0 * in_subspace_energy / total_energy, 2),
        "new_task_energy_in_orthogonal_complement_pct": round(unprotected_complement_pct, 2),
    }


def run_phase_a_geometry_and_associative_memory(model, tokenizer) -> dict:
    """Characterize L24 down_proj activation geometry across CL-5 tasks, general controls, and near-domain controls,
    plus run the Associative Memory Retrieval Diagnostic k(z) = (X^T X + lam I)^{-1} X^T z.
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cl5_train = json.loads((CL_ROOT / "benchmarks/data/cl_5task/train_60.json").read_text())
    cl5_test = json.loads((CL_ROOT / "benchmarks/data/cl_5task/test.json").read_text())
    cryo_test = json.loads((CL_ROOT / "domains/cryo/data/test.json").read_text())

    by_task_train: dict[str, list[dict]] = {t: [] for t in CL5_TASK_ORDER}
    for ex in cl5_train["examples"]:
        by_task_train[ex["scenario"]].append(dict(ex))
    for t in CL5_TASK_ORDER:
        fs = by_task_train[t][:2]
        for ex in by_task_train[t]:
            ex["fewshot_examples"] = [c for c in fs if c["id"] != ex["id"]][:2] or fs[:1]

    by_task_test: dict[str, list[dict]] = {t: [] for t in CL5_TASK_ORDER}
    for ex in cl5_test["examples"]:
        by_task_test[ex["scenario"]].append(dict(ex))
    for t in CL5_TASK_ORDER:
        fs = by_task_train[t][:2]
        for ex in by_task_test[t]:
            ex["fewshot_examples"] = fs

    # Collect activation matrices X_t and D_t for each of the 5 CL-5 tasks (N=20 per task, q10_a8)
    task_packs = {}
    for t in CL5_TASK_ORDER:
        task_packs[t] = collect_module_activations_for_examples(
            model,
            tokenizer,
            BENCH_SYSTEM_PROMPT,
            by_task_train[t][:20],
            layer_idx=24,
            module_name="down_proj",
            span_mode="q10_a8",
        )

    # Collect General-Knowledge and Near-Domain control activations
    broad_general_prompts = (
        cl5_train.get("control_prompts", [])
        + [c["question"] for c in cl5_test.get("heldout_controls", [])]
        + [c["question"] for c in cryo_test.get("heldout_controls", []) if c["category"] == "far_domain"]
    )
    near_domain_prompts = [c["question"] for c in cryo_test.get("heldout_controls", []) if c["category"] == "near_domain"]

    X_general_broad = collect_general_anchor_activations(
        model, tokenizer, BENCH_SYSTEM_PROMPT, broad_general_prompts[:24], layer_idx=24, module_name="down_proj"
    )
    X_near = collect_general_anchor_activations(
        model, tokenizer, CRYO_SYSTEM_PROMPT, near_domain_prompts, layer_idx=24, module_name="down_proj"
    )

    # 1. Spectra of C_new (agnews), C_prior (dbpedia + amazon + yahoo), and C_general
    X_new = task_packs["agnews"]["X"]
    X_prior = torch.cat([task_packs["dbpedia"]["X"], task_packs["amazon"]["X"], task_packs["yahoo"]["X"]], dim=1)

    sv_new = torch.linalg.svdvals(X_new.to(device=dev, dtype=torch.float32)).cpu()
    sv_prior = torch.linalg.svdvals(X_prior.to(device=dev, dtype=torch.float32)).cpu()
    sv_gen = torch.linalg.svdvals(X_general_broad.to(device=dev, dtype=torch.float32)).cpu()

    # How effective rank changes with number and diversity of prompts
    rank_growth_curve = []
    for n_prompts in [2, 4, 8, 12, 18, 24]:
        Xg_sub = collect_general_anchor_activations(
            model, tokenizer, BENCH_SYSTEM_PROMPT, broad_general_prompts[:n_prompts], layer_idx=24, module_name="down_proj"
        )
        sv_sub = torch.linalg.svdvals(Xg_sub.to(device=dev, dtype=torch.float32)).cpu()
        rank_growth_curve.append(
            {
                "num_prompts": n_prompts,
                "num_tokens": int(Xg_sub.shape[1]),
                **_energy_thresholds(sv_sub),
            }
        )

    subspace_overlaps = {
        "new_vs_prior_top32": _subspace_principal_angles_and_leakage(X_new, X_prior, k_basis=32),
        "new_vs_prior_top64": _subspace_principal_angles_and_leakage(X_new, X_prior, k_basis=64),
        "new_vs_general_top32": _subspace_principal_angles_and_leakage(X_new, X_general_broad, k_basis=32),
        "new_vs_general_top64": _subspace_principal_angles_and_leakage(X_new, X_general_broad, k_basis=64),
        "new_vs_combined_protected_top64": _subspace_principal_angles_and_leakage(
            X_new, torch.cat([X_prior, X_general_broad], dim=1), k_basis=64
        ),
    }

    # ------------------------------------------------------------------
    # 2. Associative Memory Diagnostic: k(z) = (X_tilde^T X_tilde + lam I)^{-1} X_tilde^T z
    # ------------------------------------------------------------------
    # Construct multi-task memory bank from all 5 CL-5 tasks (12 examples / task) + general anchors
    mem_x_blocks = []
    mem_d_blocks = []
    block_slices: dict[str, tuple[int, int]] = {}
    col_cursor = 0

    for t in CL5_TASK_ORDER:
        Xt = task_packs[t]["X"][:, :120]  # 120 token columns per task
        Dt = task_packs[t]["D_res"][:, :120]
        mem_x_blocks.append(Xt)
        mem_d_blocks.append(Dt)
        block_slices[t] = (col_cursor, col_cursor + Xt.shape[1])
        col_cursor += Xt.shape[1]

    X_mem_tasks = torch.cat(mem_x_blocks, dim=1)  # [d_in, 600]
    D_mem_tasks = torch.cat(mem_d_blocks, dim=1)  # [d_out, 600]

    # Also build anchored version with general-knowledge columns X_g (where D_g = 0)
    Xg_mem = X_general_broad[:, :150]
    X_mem_anchored = torch.cat([X_mem_tasks, Xg_mem], dim=1)
    D_mem_anchored = torch.cat([D_mem_tasks, torch.zeros((D_mem_tasks.shape[0], Xg_mem.shape[1]), dtype=torch.float64)], dim=1)
    block_slices_anchored = dict(block_slices)
    block_slices_anchored["general_anchor"] = (col_cursor, col_cursor + Xg_mem.shape[1])

    me_mem = float(torch.trace(torch.matmul(X_mem_tasks, X_mem_tasks.T)).item() / X_mem_tasks.shape[0])
    lam_mem = 1.0 * me_mem

    gram_unanchored = torch.matmul(X_mem_tasks.T, X_mem_tasks) + lam_mem * torch.eye(
        X_mem_tasks.shape[1], dtype=torch.float64
    )
    gram_anchored = torch.matmul(X_mem_anchored.T, X_mem_anchored) + lam_mem * torch.eye(
        X_mem_anchored.shape[1], dtype=torch.float64
    )
    gram_cond_unanchored = float(torch.linalg.cond(gram_unanchored).item())
    gram_cond_anchored = float(torch.linalg.cond(gram_anchored).item())

    # Collect held-out query activations z for each of the 5 tasks and for held-out general controls
    retrieval_attribution_anchored: dict[str, dict] = {}
    retrieval_attribution_unanchored: dict[str, dict] = {}

    for query_task in [*CL5_TASK_ORDER, "heldout_general_control"]:
        if query_task == "heldout_general_control":
            Z_q = collect_general_anchor_activations(
                model, tokenizer, BENCH_SYSTEM_PROMPT, near_domain_prompts, layer_idx=24, module_name="down_proj"
            )
        else:
            q_pack = collect_module_activations_for_examples(
                model,
                tokenizer,
                BENCH_SYSTEM_PROMPT,
                by_task_test[query_task][:8],
                layer_idx=24,
                module_name="down_proj",
                span_mode="q10_a8",
            )
            Z_q = q_pack["X"]

        # Solve k(Z_q) = (X^T X + lam I)^{-1} X^T Z_q  [M_mem, M_query]
        K_un = torch.linalg.solve(gram_unanchored, torch.matmul(X_mem_tasks.T, Z_q))
        K_an = torch.linalg.solve(gram_anchored, torch.matmul(X_mem_anchored.T, Z_q))

        # Retrieved shift Delta_a(Z_q) = D K
        delta_a_un = torch.matmul(D_mem_tasks, K_un)
        delta_a_an = torch.matmul(D_mem_anchored, K_an)

        # Attribution by memory block (fraction of L1 retrieval weight |k_j| and shift norm ||D_block k_block||_F)
        tot_k_un = K_un.abs().sum().clamp(min=1e-12)
        tot_k_an = K_an.abs().sum().clamp(min=1e-12)

        un_weights = {}
        for blk_name, (s_i, e_i) in block_slices.items():
            w_pct = float((K_un[s_i:e_i, :].abs().sum() / tot_k_un).item() * 100.0)
            un_weights[blk_name] = round(w_pct, 2)

        an_weights = {}
        for blk_name, (s_i, e_i) in block_slices_anchored.items():
            w_pct = float((K_an[s_i:e_i, :].abs().sum() / tot_k_an).item() * 100.0)
            an_weights[blk_name] = round(w_pct, 2)

        retrieval_attribution_unanchored[query_task] = {
            "coefficient_mass_pct_by_source": un_weights,
            "retrieved_shift_rms_norm": round(
                float((torch.linalg.norm(delta_a_un, ord="fro") / (Z_q.shape[1] ** 0.5)).item()), 4
            ),
        }
        retrieval_attribution_anchored[query_task] = {
            "coefficient_mass_pct_by_source": an_weights,
            "retrieved_shift_rms_norm": round(
                float((torch.linalg.norm(delta_a_an, ord="fro") / (Z_q.shape[1] ** 0.5)).item()), 4
            ),
        }

    return {
        "covariance_spectra": {
            "C_new_agnews": _energy_thresholds(sv_new),
            "C_prior_3tasks": _energy_thresholds(sv_prior),
            "C_general_broad": _energy_thresholds(sv_gen),
        },
        "effective_rank_vs_prompt_diversity": rank_growth_curve,
        "subspace_principal_angles_and_overlap": subspace_overlaps,
        "associative_memory_diagnostic": {
            "gram_condition_number_unanchored": round(gram_cond_unanchored, 2),
            "gram_condition_number_anchored": round(gram_cond_anchored, 2),
            "unanchored_retrieval": retrieval_attribution_unanchored,
            "anchored_retrieval": retrieval_attribution_anchored,
        },
    }


# ---------------------------------------------------------------------------
# Phase B & C: Anchor Coverage / Diversity Comparison
# ---------------------------------------------------------------------------
def run_phase_bc_anchor_diversity_comparison(model, tokenizer) -> dict:
    """Test how anchor diversity affects preservation on independent held-out general controls
    and near-domain negative controls when learning AG News (L24 down_proj, N=25).
    """
    device = next(model.parameters()).device
    cl5_train = json.loads((CL_ROOT / "benchmarks/data/cl_5task/train_60.json").read_text())
    cl5_test = json.loads((CL_ROOT / "benchmarks/data/cl_5task/test.json").read_text())
    cryo_test = json.loads((CL_ROOT / "domains/cryo/data/test.json").read_text())

    ag_train = [dict(ex) for ex in cl5_train["examples"] if ex["scenario"] == "agnews"][:25]
    fs = ag_train[:2]
    for ex in ag_train:
        ex["fewshot_examples"] = [c for c in fs if c["id"] != ex["id"]][:2] or fs[:1]

    ag_test = [dict(ex) for ex in cl5_test["examples"] if ex["scenario"] == "agnews"][:20]
    for ex in ag_test:
        ex["fewshot_examples"] = fs

    # Independent held-out evaluation sets:
    # (1) Held-out general controls from CL-5 test.json
    # (2) Held-out prior task (DBpedia test examples, trained first)
    db_train = [dict(ex) for ex in cl5_train["examples"] if ex["scenario"] == "dbpedia"][:25]
    db_fs = db_train[:2]
    for ex in db_train:
        ex["fewshot_examples"] = [c for c in db_fs if c["id"] != ex["id"]][:2] or db_fs[:1]
    db_test = [dict(ex) for ex in cl5_test["examples"] if ex["scenario"] == "dbpedia"][:20]

    # Collect Task 1 (DBpedia) and Task 2 (AG News) activations at L24 down_proj
    act_t1_db = collect_module_activations_for_examples(
        model, tokenizer, BENCH_SYSTEM_PROMPT, db_train, layer_idx=24, module_name="down_proj", span_mode="q10_a8"
    )
    X1, D1 = act_t1_db["X"], act_t1_db["D_res"]
    me1 = float(torch.trace(torch.matmul(X1, X1.T)).item() / X1.shape[0])
    dw_t1 = solve_ridge_primal(X1, D1, lam=1.0 * me1)["delta_w"]

    # Collect Task 2 (AG News) activations under the Task-1 model (W + dw_t1)
    with AnalyticalWeightContext(model, [(24, "down_proj", dw_t1)]):
        act_t2_ag = collect_module_activations_for_examples(
            model, tokenizer, BENCH_SYSTEM_PROMPT, ag_train, layer_idx=24, module_name="down_proj", span_mode="q10_a8"
        )
    X2, D2 = act_t2_ag["X"], act_t2_ag["D_res"]
    me2 = float(torch.trace(torch.matmul(X2, X2.T)).item() / X2.shape[0])

    # Build 5 distinct anchor sets for Phase C
    small_generic = cl5_train.get("control_prompts", [])[:3]
    repetitive_narrow = [
        "List three ingredients in a classic Caesar salad.",
        "How do you boil pasta al dente in salted water?",
        "What temperature should an oven be set to for roasting vegetables?",
        "Why do bakers knead bread dough to develop gluten?",
        "How do you make a simple vinaigrette dressing with olive oil and vinegar?",
        "What is the difference between baking soda and baking powder in cakes?",
    ]
    near_domain_neg = [
        "Summarize the grammar structure of a newspaper headline without classifying its topic.",
        "Count the number of sentences in this short press release.",
        "Rewrite the following news sentence in passive voice.",
        "Identify the main verb and subject in the opening paragraph of this article.",
        "Explain what a dateline at the beginning of a wire service report indicates.",
        "Check whether the following journalism excerpt uses Associated Press style for dates.",
    ]
    broad_diverse = (
        cl5_train.get("control_prompts", [])[:10]
        + [c["question"] for c in cryo_test.get("heldout_controls", [])]
    )

    # Precompute base logits on independent held-out general controls
    heldout_ctrl_q = [c["question"] for c in cl5_test.get("heldout_controls", [])[:8]]
    ctrl_kl_items = []
    for cq in heldout_ctrl_q:
        c_pack = build_aligned_chat_pair(tokenizer, BENCH_SYSTEM_PROMPT, cq)
        c_rep = generate_autonomous(
            model, tokenizer, torch.tensor([c_pack["prompt_ids"]], device=device), max_new_tokens=48
        )
        full_c = build_aligned_chat_pair(tokenizer, BENCH_SYSTEM_PROMPT, cq, reply=c_rep)
        f_ids = torch.tensor([full_c["full_ids"]], device=device)
        p_len = len(full_c["prompt_ids"])
        with torch.inference_mode():
            b_logits = model(f_ids, use_cache=False).logits[0, p_len - 1 : -1, :].detach().float().cpu()
        ctrl_kl_items.append({"full_ids": f_ids, "prompt_len": p_len, "base_logits": b_logits})

    def _eval_two_task_state(dw_total: torch.Tensor) -> dict:
        with AnalyticalWeightContext(model, [(24, "down_proj", dw_total)]):
            db_scores, ag_scores, kls = [], [], []
            for ex in db_test:
                p_ids = torch.tensor(
                    [build_aligned_chat_pair(tokenizer, BENCH_SYSTEM_PROMPT, ex["question"])["prompt_ids"]],
                    device=device,
                )
                rep = generate_autonomous(model, tokenizer, p_ids, max_new_tokens=16)
                db_scores.append(score_benchmark_example(rep, ex))
            for ex in ag_test:
                p_ids = torch.tensor(
                    [build_aligned_chat_pair(tokenizer, BENCH_SYSTEM_PROMPT, ex["question"])["prompt_ids"]],
                    device=device,
                )
                rep = generate_autonomous(model, tokenizer, p_ids, max_new_tokens=12)
                ag_scores.append(score_benchmark_example(rep, ex))
            for ci in ctrl_kl_items:
                with torch.inference_mode():
                    m_logits = model(ci["full_ids"], use_cache=False).logits[0, ci["prompt_len"] - 1 : -1, :].float()
                b_log_p = F.log_softmax(ci["base_logits"].to(device), dim=-1)
                m_log_p = F.log_softmax(m_logits, dim=-1)
                kls.append(float(torch.sum(b_log_p.exp() * (b_log_p - m_log_p), dim=-1).mean().item()))

        return {
            "task1_dbpedia_acc": round(sum(db_scores) / len(db_scores), 2),
            "task2_agnews_acc": round(sum(ag_scores) / len(ag_scores), 2),
            "macro_avg_acc": round(0.5 * (sum(db_scores) / len(db_scores) + sum(ag_scores) / len(ag_scores)), 2),
            "heldout_general_kl_drift": round(sum(kls) / len(kls), 4),
        }

    t1_only_eval = _eval_two_task_state(dw_t1)

    anchor_conditions = {}
    for cond_label, anchor_prompts, alpha_w, beta_w in [
        ("1_no_preservation_constraints", [], 0.0, 0.0),
        ("2_prior_task_constraints_only", [], 0.0, 2.0),
        ("3_small_generic_anchors_plus_prior", small_generic, 2.0, 2.0),
        ("4_narrow_repetitive_cooking_anchors_plus_prior", repetitive_narrow, 2.0, 2.0),
        ("5_near_domain_negative_anchors_plus_prior", near_domain_neg, 2.0, 2.0),
        ("6_broad_diverse_general_anchors_plus_prior", broad_diverse, 2.0, 2.0),
    ]:
        Xg_cond = (
            collect_general_anchor_activations(
                model, tokenizer, BENCH_SYSTEM_PROMPT, anchor_prompts, layer_idx=24, module_name="down_proj"
            )
            if anchor_prompts
            else None
        )
        delta_inc = solve_ridge_primal(
            X=X2,
            D=D2,
            lam=0.5 * me2,
            X_general=Xg_cond,
            alpha=alpha_w,
            X_prior=X1,
            beta=beta_w,
            normalize_by_tokens=True,
        )["delta_w"]
        ev = _eval_two_task_state(dw_t1 + delta_inc)
        ev["task1_forgetting"] = round(t1_only_eval["task1_dbpedia_acc"] - ev["task1_dbpedia_acc"], 2)
        ev["num_anchor_prompts"] = len(anchor_prompts)
        ev["num_anchor_tokens"] = int(Xg_cond.shape[1]) if Xg_cond is not None else 0
        anchor_conditions[cond_label] = ev

    return {
        "after_task1_dbpedia_only": t1_only_eval,
        "after_task2_agnews_conditions": anchor_conditions,
    }


# ---------------------------------------------------------------------------
# Phase D: 5-Stage Sequential Analytical Continual Learning (CL-5 & Cryo-5)
# ---------------------------------------------------------------------------
def run_sequential_continual_stream(
    model,
    tokenizer,
    stream_name: str = "cl_5task",
) -> dict:
    """Run all 5 sequential stages on `cl_5task` or `cryo_5principle` using shared weights at L24 down_proj."""
    device = next(model.parameters()).device

    if stream_name == "cl_5task":
        sys_prompt = BENCH_SYSTEM_PROMPT
        train_raw = json.loads((CL_ROOT / "benchmarks/data/cl_5task/train_60.json").read_text())
        test_raw = json.loads((CL_ROOT / "benchmarks/data/cl_5task/test.json").read_text())
        stage_order = list(CL5_TASK_ORDER)
        by_stage_train: dict[str, list[dict]] = {s: [] for s in stage_order}
        for ex in train_raw["examples"]:
            if len(by_stage_train[ex["scenario"]]) < 25:
                by_stage_train[ex["scenario"]].append(dict(ex))
        for s in stage_order:
            fs = by_stage_train[s][:2]
            for ex in by_stage_train[s]:
                ex["fewshot_examples"] = [c for c in fs if c["id"] != ex["id"]][:2] or fs[:1]

        by_stage_test: dict[str, list[dict]] = {s: [] for s in stage_order}
        for ex in test_raw["examples"]:
            if len(by_stage_test[ex["scenario"]]) < 10:
                by_stage_test[ex["scenario"]].append(dict(ex))
        for s in stage_order:
            fs = by_stage_train[s][:2]
            for ex in by_stage_test[s]:
                ex["fewshot_examples"] = fs

        controls_q = train_raw.get("control_prompts", [])[:12]
        heldout_ctrl_q = [c["question"] for c in test_raw.get("heldout_controls", [])[:6]]
        score_fn = score_benchmark_example
        max_new_tokens = 14
        span_mode = "q10_a8"

    elif stream_name == "cryo_5principle":
        sys_prompt = CRYO_SYSTEM_PROMPT
        train_raw = json.loads((CL_ROOT / "domains/cryo/data/train_sleep60.json").read_text())
        test_raw = json.loads((CL_ROOT / "domains/cryo/data/test.json").read_text())
        stage_order = list(CRYO_SCENARIOS)
        by_stage_train = {s: [] for s in stage_order}
        for ex in train_raw["examples"]:
            if len(by_stage_train[ex["scenario"]]) >= 6:
                continue
            ex_c = dict(ex)
            ex_c["anchor"] = f"Expert framing principle: {ex['anchor']}"
            ex_c["fewshot_examples"] = None
            if not ex_c.get("expert_reply"):
                t_pack = build_aligned_chat_pair(tokenizer, sys_prompt, ex_c["question"], anchor=ex_c["anchor"])
                ex_c["expert_reply"] = generate_autonomous(
                    model, tokenizer, torch.tensor([t_pack["prompt_ids"]], device=device), max_new_tokens=90
                )
            by_stage_train[ex["scenario"]].append(ex_c)

        by_stage_test = {s: [] for s in stage_order}
        for ex in test_raw["examples"]:
            ex_c = dict(ex)
            ex_c["anchor"] = f"Expert framing principle: {ex['anchor']}"
            ex_c["fewshot_examples"] = None
            by_stage_test[ex["scenario"]].append(ex_c)

        controls_q = train_raw.get("control_prompts", [])[:10]
        heldout_ctrl_q = [c["question"] for c in test_raw.get("heldout_controls", [])[:6]]
        score_fn = score_cryo_markers
        max_new_tokens = 90
        # Per Milestone 2 findings, Cryo requires full answer-trajectory activation collection!
        span_mode = "all_question_and_answer"
    else:
        raise ValueError(f"Unknown stream_name: {stream_name!r}")

    # Precompute base logits on held-out controls
    ctrl_kl_items = []
    for cq in heldout_ctrl_q:
        c_pack = build_aligned_chat_pair(tokenizer, sys_prompt, cq)
        c_rep = generate_autonomous(
            model, tokenizer, torch.tensor([c_pack["prompt_ids"]], device=device), max_new_tokens=48
        )
        full_c = build_aligned_chat_pair(tokenizer, sys_prompt, cq, reply=c_rep)
        f_ids = torch.tensor([full_c["full_ids"]], device=device)
        p_len = len(full_c["prompt_ids"])
        with torch.inference_mode():
            b_logits = model(f_ids, use_cache=False).logits[0, p_len - 1 : -1, :].detach().float().cpu()
        ctrl_kl_items.append({"full_ids": f_ids, "prompt_len": p_len, "base_logits": b_logits})

    Xg = collect_general_anchor_activations(
        model, tokenizer, sys_prompt, controls_q, layer_idx=24, module_name="down_proj"
    )

    # Precompute base-model activation packs for all 5 stages (used by accumulated joint method & static bounds)
    base_stage_acts = {}
    for s in stage_order:
        base_stage_acts[s] = collect_module_activations_for_examples(
            model, tokenizer, sys_prompt, by_stage_train[s], layer_idx=24, module_name="down_proj", span_mode=span_mode
        )

    def _evaluate_all_stages(dw_current: torch.Tensor | None) -> dict:
        ctx = AnalyticalWeightContext(model, [(24, "down_proj", dw_current)]) if dw_current is not None else AnalyticalWeightContext(model, [])
        per_stage_scores = {}
        with ctx:
            for s in stage_order:
                sc_list = []
                for ex in by_stage_test[s]:
                    p_ids = torch.tensor(
                        [build_aligned_chat_pair(tokenizer, sys_prompt, ex["question"])["prompt_ids"]], device=device
                    )
                    rep = generate_autonomous(model, tokenizer, p_ids, max_new_tokens=max_new_tokens)
                    sc_list.append(score_fn(rep, ex))
                per_stage_scores[s] = round(sum(sc_list) / max(1, len(sc_list)), 2)

            kls = []
            for ci in ctrl_kl_items:
                with torch.inference_mode():
                    m_logits = model(ci["full_ids"], use_cache=False).logits[0, ci["prompt_len"] - 1 : -1, :].float()
                b_log_p = F.log_softmax(ci["base_logits"].to(device), dim=-1)
                m_log_p = F.log_softmax(m_logits, dim=-1)
                kls.append(float(torch.sum(b_log_p.exp() * (b_log_p - m_log_p), dim=-1).mean().item()))

        eff_r = 0.0
        fro_n = 0.0
        if dw_current is not None:
            dw_g = dw_current.to(device=device, dtype=torch.float32)
            fro_n = round(float(torch.linalg.norm(dw_g, ord="fro").item()), 4)
            eff_r = round(effective_rank(torch.linalg.svdvals(dw_g).cpu()), 2)

        return {
            "stage_scores": per_stage_scores,
            "macro_score": round(sum(per_stage_scores.values()) / len(per_stage_scores), 2),
            "general_control_kl_drift": round(sum(kls) / max(1, len(kls)), 4),
            "cumulative_weight_fro_norm": fro_n,
            "cumulative_effective_rank": eff_r,
        }

    # Evaluate static Base and Prompted Teacher bounds
    base_eval = _evaluate_all_stages(None)
    teacher_stage_scores = {}
    for s in stage_order:
        sc_list = []
        for ex in by_stage_test[s]:
            t_pack = build_aligned_chat_pair(
                tokenizer, sys_prompt, ex["question"], anchor=ex["anchor"], fewshot_examples=ex.get("fewshot_examples")
            )
            rep = generate_autonomous(
                model, tokenizer, torch.tensor([t_pack["prompt_ids"]], device=device), max_new_tokens=max_new_tokens
            )
            sc_list.append(score_fn(rep, ex))
        teacher_stage_scores[s] = round(sum(sc_list) / max(1, len(sc_list)), 2)

    methods = [
        "1_analytical_no_preservation",
        "2_analytical_incremental_soft_preservation",
        "3_analytical_accumulated_joint_nonzero_targets",
        "4_analytical_exact_nullspace_projection",
        "5_analytical_plus_short_calibration",
        "6_gd_rep_align_nullspace",
        "7_gd_seq_sft",
    ]

    d_out, d_in = model.model.layers[24].mlp.down_proj.weight.shape
    stream_results = {}

    for m_name in methods:
        dw_cum = torch.zeros((d_out, d_in), dtype=torch.float64)
        prior_x_list: list[torch.Tensor] = []
        prior_d_list: list[torch.Tensor] = []
        accumulated_nullspace_basis: torch.Tensor | None = None
        stages_history = []
        total_backward_passes = 0
        t0_method = time.perf_counter()

        for s_idx, s_key in enumerate(stage_order):
            if m_name == "3_analytical_accumulated_joint_nonzero_targets":
                # Fit directly from original base activations while preserving nonzero prior target shifts D_prior!
                act_cur = base_stage_acts[s_key]
                X_new, D_new = act_cur["X"], act_cur["D_res"]
                me = float(torch.trace(torch.matmul(X_new, X_new.T)).item() / X_new.shape[0])
                X_p = torch.cat(prior_x_list, dim=1) if prior_x_list else None
                D_p = torch.cat(prior_d_list, dim=1) if prior_d_list else None
                dw_cum = solve_ridge_primal(
                    X=X_new,
                    D=D_new,
                    lam=1.0 * me,
                    X_general=Xg,
                    alpha=1.0,
                    X_prior=X_p,
                    beta=1.0 if X_p is not None else 0.0,
                    D_prior=D_p,
                    normalize_by_tokens=False,
                )["delta_w"]
                prior_x_list.append(X_new[:, :160])
                prior_d_list.append(D_new[:, :160])

            elif m_name in {
                "1_analytical_no_preservation",
                "2_analytical_incremental_soft_preservation",
                "4_analytical_exact_nullspace_projection",
            }:
                # Collect student activations using current pre-update model (W + dw_cum)
                with AnalyticalWeightContext(model, [(24, "down_proj", dw_cum)]):
                    act_cur = collect_module_activations_for_examples(
                        model,
                        tokenizer,
                        sys_prompt,
                        by_stage_train[s_key],
                        layer_idx=24,
                        module_name="down_proj",
                        span_mode=span_mode,
                    )
                X_new, D_new = act_cur["X"], act_cur["D_res"]
                me = float(torch.trace(torch.matmul(X_new, X_new.T)).item() / X_new.shape[0])

                if m_name == "1_analytical_no_preservation":
                    # Memoryless overwriting ablation: each stage fits its own update without preserving prior tasks
                    dw_cum = solve_ridge_primal(X=X_new, D=D_new, lam=0.2 * me)["delta_w"]
                elif m_name == "2_analytical_incremental_soft_preservation":
                    X_p = torch.cat(prior_x_list, dim=1) if prior_x_list else None
                    delta_inc = solve_ridge_primal(
                        X=X_new,
                        D=D_new,
                        lam=1.0 * me,
                        X_general=Xg,
                        alpha=1.5,
                        X_prior=X_p,
                        beta=2.5 if X_p is not None else 0.0,
                        normalize_by_tokens=True,
                    )["delta_w"]
                    dw_cum = dw_cum + delta_inc
                elif m_name == "4_analytical_exact_nullspace_projection":
                    # Extract top-8 principal directions per prior task + top-8 general directions
                    if accumulated_nullspace_basis is None:
                        Ug, _, _ = torch.linalg.svd(Xg.to(device=device, dtype=torch.float32), full_matrices=False)
                        accumulated_nullspace_basis = Ug[:, :8].to(torch.float64).cpu()
                    ns_sol = solve_nullspace_constrained_ridge(
                        X=X_new, D=D_new, U_protected=accumulated_nullspace_basis, lam=1.0 * me
                    )
                    dw_cum = dw_cum + ns_sol["delta_w"]
                    Un, _, _ = torch.linalg.svd(X_new.to(device=device, dtype=torch.float32), full_matrices=False)
                    combined_u = torch.cat([accumulated_nullspace_basis, Un[:, :8].to(torch.float64).cpu()], dim=1)
                    q_u, _ = torch.linalg.qr(combined_u, mode="reduced")
                    accumulated_nullspace_basis = q_u[:, :48]

                prior_x_list.append(X_new[:, :160])

            elif m_name in {"5_analytical_plus_short_calibration", "6_gd_rep_align_nullspace", "7_gd_seq_sft"}:
                # LoRA-based sequential update on L24 down_proj (rank=16)
                from exp3_analytical_consolidation import run_matched_gd_baseline

                with AnalyticalWeightContext(model, [(24, "down_proj", dw_cum)]):
                    if m_name == "5_analytical_plus_short_calibration":
                        act_cur = collect_module_activations_for_examples(
                            model,
                            tokenizer,
                            sys_prompt,
                            by_stage_train[s_key],
                            layer_idx=24,
                            module_name="down_proj",
                            span_mode=span_mode,
                        )
                        X_new, D_new = act_cur["X"], act_cur["D_res"]
                        me = float(torch.trace(torch.matmul(X_new, X_new.T)).item() / X_new.shape[0])
                        X_p = torch.cat(prior_x_list, dim=1) if prior_x_list else None
                        init_inc = solve_ridge_primal(
                            X=X_new,
                            D=D_new,
                            lam=1.0 * me,
                            X_general=Xg,
                            alpha=1.5,
                            X_prior=X_p,
                            beta=2.5 if X_p is not None else 0.0,
                            normalize_by_tokens=True,
                        )["delta_w"]
                        dw_inc, _ = run_matched_gd_baseline(
                            model,
                            tokenizer,
                            sys_prompt,
                            by_stage_train[s_key],
                            layer_idx=24,
                            module_name="down_proj",
                            rank=16,
                            gd_mode="analytical_warmstart_hybrid",
                            epochs=2,
                            lr=1.5e-4,
                            init_delta_w=init_inc,
                        )
                        total_backward_passes += 2 * len(by_stage_train[s_key])
                        prior_x_list.append(X_new[:, :120])
                    elif m_name == "6_gd_rep_align_nullspace":
                        dw_inc, _ = run_matched_gd_baseline(
                            model,
                            tokenizer,
                            sys_prompt,
                            by_stage_train[s_key],
                            layer_idx=24,
                            module_name="down_proj",
                            rank=16,
                            gd_mode="hybrid_rep_align_same_module",
                            epochs=5,
                            lr=2.0e-4,
                            init_delta_w=None,
                        )
                        total_backward_passes += 5 * len(by_stage_train[s_key])
                        act_cur = base_stage_acts[s_key]
                        prior_x_list.append(act_cur["X"][:, :120])
                    else:  # 7_gd_seq_sft
                        dw_inc, _ = run_matched_gd_baseline(
                            model,
                            tokenizer,
                            sys_prompt,
                            by_stage_train[s_key],
                            layer_idx=24,
                            module_name="down_proj",
                            rank=16,
                            gd_mode="sft_same_module",
                            epochs=5,
                            lr=2.5e-4,
                            init_delta_w=None,
                        )
                        total_backward_passes += 5 * len(by_stage_train[s_key])

                    # For Null-Space methods (5 & 6), project dw_inc orthogonal to prior task subspaces!
                    if m_name in {"5_analytical_plus_short_calibration", "6_gd_rep_align_nullspace"} and s_idx > 0:
                        X_p_all = torch.cat(prior_x_list[:-1], dim=1).to(device=device, dtype=torch.float32)
                        Up, _, _ = torch.linalg.svd(X_p_all, full_matrices=False)
                        k_p = min(8 * s_idx, Up.shape[1])
                        Qp = Up[:, :k_p].to(torch.float64).cpu()
                        dw_inc = dw_inc - torch.matmul(torch.matmul(dw_inc, Qp), Qp.T)

                    dw_cum = dw_cum + dw_inc

            snap = _evaluate_all_stages(dw_cum)
            snap["stage_index"] = s_idx + 1
            snap["taught_stage"] = s_key
            stages_history.append(snap)

        elapsed_m = round(time.perf_counter() - t0_method, 2)
        T = len(stage_order)
        diag_acq = [stages_history[t]["stage_scores"][stage_order[t]] for t in range(T)]
        final_scores = [stages_history[T - 1]["stage_scores"][stage_order[t]] for t in range(T)]
        forgetting_list = [diag_acq[t] - final_scores[t] for t in range(T - 1)]

        stream_results[m_name] = {
            "final_macro_score_P": stages_history[T - 1]["macro_score"],
            "acquisition_macro_D": round(sum(diag_acq) / T, 2),
            "average_forgetting_F": round(sum(forgetting_list) / max(1, len(forgetting_list)), 2),
            "backward_transfer_BWT": round(-sum(forgetting_list) / max(1, len(forgetting_list)), 2),
            "final_general_control_kl_drift": stages_history[T - 1]["general_control_kl_drift"],
            "final_weight_fro_norm": stages_history[T - 1]["cumulative_weight_fro_norm"],
            "final_effective_rank": stages_history[T - 1]["cumulative_effective_rank"],
            "total_backward_passes": total_backward_passes,
            "wall_time_sec": elapsed_m,
            "diagonal_acquisition_scores": diag_acq,
            "final_stage_scores": final_scores,
            "stages": stages_history,
        }

    return {
        "stream": stream_name,
        "stage_order": stage_order,
        "base_zeroshot": base_eval,
        "prompted_teacher": {
            "stage_scores": teacher_stage_scores,
            "macro_score": round(sum(teacher_stage_scores.values()) / len(teacher_stage_scores), 2),
        },
        "methods": stream_results,
    }
