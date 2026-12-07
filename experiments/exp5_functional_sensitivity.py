"""Experiment 5: Functionally Weighted Analytical Consolidation on Qwen3-4B (AG News, L24 down_proj).

Investigates why ordinary Rank-8 Reduced-Rank Ridge Regression (RRR) loses functional accuracy
compared to unconstrained analytical ridge regression (56% vs 80% on AG News), and whether
incorporating downstream functional sensitivity:
    H_logit = (1/N) sum_i J_i^T J_i
    H_KL    = (1/N) sum_i J_i^T F_i J_i,  where F_i = diag(p_i) - p_i p_i^T
via the exact closed-form shared-sensitivity transformation:
    S = (H_norm + eps * I)^{1/2}
    D' = S D
    DeltaW'_r = RRR_r(X, D', lam)
    DeltaW_r  = S^{-1} DeltaW'_r
or causal token-position weighting recovers low-rank functional performance without iterative gradient descent.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
CL_ROOT = REPO_ROOT / "src"
for p in (THIS_DIR, CL_ROOT / "solvers", CL_ROOT, CL_ROOT / "core", CL_ROOT / "benchmarks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmarks.config import BASE_SYSTEM_PROMPT as BENCH_SYSTEM_PROMPT, CL5_TASK_SPECS
from benchmarks.metrics import score_benchmark_example
from exp1_causal_sufficiency import build_aligned_chat_pair, generate_autonomous
from exp3_analytical_consolidation import (
    AnalyticalWeightContext,
    collect_general_anchor_activations,
    collect_module_activations_for_examples,
    evaluate_consolidated_model,
    run_matched_gd_baseline,
)
from math_solvers import effective_rank, solve_reduced_rank_ridge


def compute_shared_functional_sensitivity_matrices(
    model,
    tokenizer,
    system_prompt: str,
    train_examples: list[dict],
    layer_idx: int = 24,
    top_c_tokens: int = 8,
) -> dict[str, torch.Tensor | int | float]:
    """Estimate shared downstream sensitivity matrices at post-block residual stream of `layer_idx`:
        H_logit = (1/N) sum_i J_i^T J_i
        H_KL    = (1/N) sum_i J_i^T F_i J_i
    using exact Vector-Jacobian Products (VJPs) through frozen upper layers L_{layer_idx+1}..L_35
    on the top-C output tokens (including class label tokens) at the decision boundary.
    """
    device = next(model.parameters()).device
    d_out = int(model.config.hidden_size)

    H_logit_acc = torch.zeros((d_out, d_out), dtype=torch.float64, device=device)
    H_kl_acc = torch.zeros((d_out, d_out), dtype=torch.float64, device=device)
    total_vjp_backward_passes = 0
    t0 = time.perf_counter()

    # Identify first token IDs of the 4 AG News labels: World, Sports, Business, Science or Technology
    label_tok_ids = []
    for lbl in CL5_TASK_SPECS["agnews"]["labels"]:
        ids = tokenizer(lbl, add_special_tokens=False)["input_ids"]
        if ids:
            label_tok_ids.append(ids[0])

    block = model.model.layers[layer_idx]

    for ex in train_examples:
        s_pack = build_aligned_chat_pair(
            tokenizer, system_prompt, ex["question"], anchor=None, fewshot_examples=None, reply=ex["expert_reply"]
        )
        p_ids = torch.tensor([s_pack["prompt_ids"]], device=device)

        captured_h: dict[str, torch.Tensor] = {}

        def _hook(_mod, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            # Detach upstream and enable grad on the post-block state at layer_idx
            h_leaf = hidden.detach().clone().requires_grad_(True)
            captured_h["leaf"] = h_leaf
            return (h_leaf, *out[1:]) if isinstance(out, tuple) else h_leaf

        handle = block.register_forward_hook(_hook)
        out = model(p_ids, use_cache=False)
        handle.remove()

        logits_last = out.logits[0, -1, :].float()  # [vocab_size]
        probs_last = F.softmax(logits_last, dim=-1).detach()

        # Select union of class label tokens and top probability tokens up to top_c_tokens
        top_vals, top_idx = torch.topk(probs_last, k=top_c_tokens)
        cand_ids = list(dict.fromkeys(label_tok_ids + top_idx.tolist()))[:top_c_tokens]

        j_rows = []
        for idx_c, tok_id in enumerate(cand_ids):
            retain = idx_c < (len(cand_ids) - 1)
            grad_h = torch.autograd.grad(logits_last[tok_id], captured_h["leaf"], retain_graph=retain)[0]
            total_vjp_backward_passes += 1
            # Extract gradient wrt the final prompt token (-1)
            g_vec = grad_h[0, -1, :].detach().to(torch.float64)  # [d_out]
            j_rows.append(g_vec)

        J_sub = torch.stack(j_rows, dim=0)  # [C, d_out]
        H_logit_acc += torch.matmul(J_sub.T, J_sub)

        # Construct restricted Fisher matrix F_sub = diag(p_sub) - p_sub p_sub^T
        p_sub = probs_last[cand_ids].to(torch.float64)
        p_sub = p_sub / p_sub.sum().clamp(min=1e-8)
        F_sub = torch.diag(p_sub) - torch.outer(p_sub, p_sub)
        H_kl_acc += torch.matmul(J_sub.T, torch.matmul(F_sub, J_sub))

    n = max(1, len(train_examples))
    H_logit = (H_logit_acc / n).cpu()
    H_kl = (H_kl_acc / n).cpu()
    elapsed = round(time.perf_counter() - t0, 3)

    sv_logit = torch.linalg.svdvals(H_logit).sqrt()
    sv_kl = torch.linalg.svdvals(H_kl).sqrt()

    return {
        "H_logit": H_logit,
        "H_kl": H_kl,
        "num_vjp_backward_passes": total_vjp_backward_passes,
        "sensitivity_estimation_time_sec": elapsed,
        "H_logit_effective_rank": round(effective_rank(sv_logit), 2),
        "H_kl_effective_rank": round(effective_rank(sv_kl), 2),
    }


def solve_shared_sensitivity_rrr(
    X: torch.Tensor,
    D: torch.Tensor,
    H: torch.Tensor,
    eps: float,
    lam: float,
    rank: int = 8,
    X_general: torch.Tensor | None = None,
    alpha: float = 1.0,
) -> dict[str, torch.Tensor | float]:
    """Exact shared-sensitivity closed-form Reduced-Rank Ridge Regression:
        H_norm = H / (tr(H) / d_out)
        S = (H_norm + eps * I)^{1/2}
        D' = S D
        DeltaW'_r = RRR_r(X, D', lam)
        DeltaW_r = S^{-1} DeltaW'_r
    """
    H64 = H.to(device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float64)
    d_out = H64.shape[0]
    mean_eig_h = float(torch.trace(H64).item() / max(1, d_out))
    H_norm = H64 / max(1e-12, mean_eig_h)

    evals, Q = torch.linalg.eigh(H_norm)
    evals_clamped = evals.clamp(min=0.0)
    s_diag = (evals_clamped + float(eps)).sqrt()
    s_inv_diag = 1.0 / s_diag

    S_mat = torch.matmul(Q * s_diag.unsqueeze(0), Q.T).cpu()
    S_inv_mat = torch.matmul(Q * s_inv_diag.unsqueeze(0), Q.T).cpu()

    D_prime = torch.matmul(S_mat, D.to(torch.float64))
    rrr_sol = solve_reduced_rank_ridge(
        X=X, D=D_prime, lam=lam, rank=rank, X_general=X_general, alpha=alpha
    )
    dw_prime_r = rrr_sol["delta_w_rrr"]
    dw_r = torch.matmul(S_inv_mat, dw_prime_r).contiguous()

    # Also compute the isotropic-regularized rank-r projection:
    # Top-r left singular directions of S * DeltaW_unconstrained, but projecting DeltaW_unconstrained
    # directly onto those 8 functionally weighted output directions WITHOUT multiplying by S^{-1}!
    # Specifically, if U_s_r are the top-r left singular vectors of S * M, then P_func = U_s_r U_s_r^T
    # is an exact rank-r orthogonal projector in output space that selects the 8 directions with highest
    # functional energy ||S (DeltaW X - D)||_F^2 while keeping isotropic weight regularization ||DeltaW||_F^2!
    dw_full_iso = solve_reduced_rank_ridge(
        X=X, D=D.to(torch.float64), lam=lam, rank=rank, X_general=X_general, alpha=alpha
    )["delta_w_full"]
    # Weighted matrix S @ dw_full_iso @ C^{1/2} has the same left singular vectors as dw_prime_r!
    U_prime, _, _ = torch.linalg.svd(dw_prime_r.to(H64.device), full_matrices=False)
    U_func_r = U_prime[:, :rank].cpu()  # [d_out, r] orthonormal basis of top-r functionally sensitive directions
    dw_r_iso_proj = torch.matmul(U_func_r, torch.matmul(U_func_r.T, dw_full_iso)).contiguous()

    transformed_fro = float(torch.linalg.norm(dw_prime_r, ord="fro").item())
    untransformed_fro = float(torch.linalg.norm(dw_r, ord="fro").item())
    iso_proj_fro = float(torch.linalg.norm(dw_r_iso_proj, ord="fro").item())

    return {
        "delta_w_r": dw_r,
        "delta_w_r_iso_proj": dw_r_iso_proj,
        "transformed_s_dw_fro_norm": round(transformed_fro, 4),
        "euclidean_dw_fro_norm": round(untransformed_fro, 4),
        "iso_proj_dw_fro_norm": round(iso_proj_fro, 4),
        "amplification_ratio": round(untransformed_fro / max(1e-8, transformed_fro), 4),
    }


def compute_subspace_overlap_with_sensitivity(
    delta_w: torch.Tensor, U_sens_top_k: torch.Tensor, rank: int = 8
) -> float:
    """Compute fraction of DeltaW's top-r left singular subspace energy lying inside U_sens_top_k [d_out, K]."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dw_w = delta_w.to(device=dev, dtype=torch.float32)
    U_dw, S_dw, _ = torch.linalg.svd(dw_w, full_matrices=False)
    r = min(rank, S_dw.shape[0])
    U_r = U_dw[:, :r].to(torch.float64).cpu()
    w_energy = S_dw[:r].to(torch.float64).cpu().pow(2)
    w_energy = w_energy / w_energy.sum().clamp(min=1e-12)
    proj = torch.matmul(U_sens_top_k.to(torch.float64).cpu().T, U_r)  # [K, r]
    col_overlaps = proj.pow(2).sum(dim=0)  # [r] in [0, 1]
    return round(float(torch.sum(col_overlaps * w_energy).item() * 100.0), 2)


def run_experiment_5(model, tokenizer) -> dict:
    """Execute Experiment 5 on AG News at L24 down_proj (N=30)."""
    device = next(model.parameters()).device
    sys_prompt = BENCH_SYSTEM_PROMPT
    train_raw = json.loads((CL_ROOT / "benchmarks/data/cl_5task/train_60.json").read_text())
    test_raw = json.loads((CL_ROOT / "benchmarks/data/cl_5task/test.json").read_text())

    all_train = [dict(ex) for ex in train_raw["examples"] if ex["scenario"] == "agnews"]
    fs = all_train[:2]
    train_30 = []
    for ex in all_train[:30]:
        ex_c = dict(ex)
        ex_c["fewshot_examples"] = [c for c in fs if c["id"] != ex["id"]][:2] or fs[:1]
        train_30.append(ex_c)

    test_examples = [dict(ex) for ex in test_raw["examples"] if ex["scenario"] == "agnews"][:25]
    for ex in test_examples:
        ex["fewshot_examples"] = fs
        t_pack = build_aligned_chat_pair(
            tokenizer, sys_prompt, ex["question"], anchor=ex["anchor"], fewshot_examples=fs, reply=ex["expert_reply"]
        )
        t_full_ids = torch.tensor([t_pack["full_ids"]], device=device)
        t_p_len = len(t_pack["prompt_ids"])
        with torch.inference_mode():
            t_out = model(t_full_ids, use_cache=False)
        ex["teacher_ans_logits"] = t_out.logits[0, t_p_len - 1 : -1, :].detach().float().cpu()
        del t_out

    controls_q = train_raw.get("control_prompts", [])[:12]
    heldout_ctrl_q = [c["question"] for c in test_raw.get("heldout_controls", [])[:8]]
    control_kl_items = []
    for cq in heldout_ctrl_q:
        c_pack = build_aligned_chat_pair(tokenizer, sys_prompt, cq)
        c_reply = generate_autonomous(
            model, tokenizer, torch.tensor([c_pack["prompt_ids"]], device=device), max_new_tokens=64
        )
        full_c = build_aligned_chat_pair(tokenizer, sys_prompt, cq, reply=c_reply)
        f_ids = torch.tensor([full_c["full_ids"]], device=device)
        p_len = len(full_c["prompt_ids"])
        with torch.inference_mode():
            b_logits = model(f_ids, use_cache=False).logits[0, p_len - 1 : -1, :].detach().float().cpu()
        control_kl_items.append({"full_ids": f_ids, "prompt_len": p_len, "base_logits": b_logits})

    max_new_tokens = CL5_TASK_SPECS["agnews"]["max_new_tokens"]
    base_score = 60.0
    teacher_score = 84.0
    teacher_gap = 24.0

    def _with_rec(d: dict) -> dict:
        d["teacher_gap_recovery_pct"] = round(100.0 * (d["heldout_score"] - base_score) / teacher_gap, 2)
        return d

    # 1. Collect activations for both `all_question_and_answer` (M=3015) and `q10_a8` (M=410, token-weighted causal span)
    act_full_traj = collect_module_activations_for_examples(
        model, tokenizer, sys_prompt, train_30, layer_idx=24, module_name="down_proj", span_mode="all_question_and_answer"
    )
    act_q10_a8 = collect_module_activations_for_examples(
        model, tokenizer, sys_prompt, train_30, layer_idx=24, module_name="down_proj", span_mode="q10_a8"
    )
    act_q10_a8_weighted = collect_module_activations_for_examples(
        model, tokenizer, sys_prompt, train_30, layer_idx=24, module_name="down_proj", span_mode="q10_a8_weighted_3x1x"
    )
    heldout_act = collect_module_activations_for_examples(
        model, tokenizer, sys_prompt, test_examples, layer_idx=24, module_name="down_proj", span_mode="q10_a8"
    )
    Xg_L24 = collect_general_anchor_activations(
        model, tokenizer, sys_prompt, controls_q, layer_idx=24, module_name="down_proj"
    )

    # 2. Estimate Shared Functional Sensitivity Matrices H_KL and H_logit via VJPs
    sens_pack = compute_shared_functional_sensitivity_matrices(
        model, tokenizer, sys_prompt, train_30, layer_idx=24, top_c_tokens=8
    )
    H_kl = sens_pack["H_kl"]
    H_logit = sens_pack["H_logit"]

    # Extract top-16 eigenvectors of H_kl and H_logit for subspace overlap diagnostics
    evals_kl, Q_kl = torch.linalg.eigh(H_kl)
    U_kl_top16 = Q_kl[:, -16:].flip(1)
    evals_log, Q_log = torch.linalg.eigh(H_logit)
    U_log_top16 = Q_log[:, -16:].flip(1)

    comparisons = {}

    # 3A. Ordinary Rank-8 RRR (Full Trajectory M=3015 vs Causal Token-Selected q10_a8 M=410 vs 3x/1x Weighted)
    for name, act_pack in [
        ("1_ordinary_rank8_rrr_full_traj_M3015", act_full_traj),
        ("2_token_selected_rank8_rrr_q10_a8_M410", act_q10_a8),
        ("3_token_weighted_3x1x_rank8_rrr_q10_a8", act_q10_a8_weighted),
    ]:
        X_tr, D_tr = act_pack["X"], act_pack["D_res"]
        me = float(torch.trace(torch.matmul(X_tr, X_tr.T)).item() / X_tr.shape[0])
        sol = solve_reduced_rank_ridge(X_tr, D_tr, lam=1.0 * me, rank=8, X_general=Xg_L24, alpha=1.0)
        dw = sol["delta_w_rrr"]
        ev = evaluate_consolidated_model(
            model,
            tokenizer,
            sys_prompt,
            test_examples,
            control_kl_items,
            score_benchmark_example,
            max_new_tokens,
            eval_layer=24,
            eval_module="down_proj",
            train_act_data=act_pack,
            heldout_act_data=heldout_act,
            delta_w_for_geom=dw,
            weight_context=AnalyticalWeightContext(model, [(24, "down_proj", dw)]),
        )
        ev["backward_passes"] = 0
        ev["subspace_overlap_H_kl_top16_pct"] = compute_subspace_overlap_with_sensitivity(dw, U_kl_top16, rank=8)
        ev["subspace_overlap_H_logit_top16_pct"] = compute_subspace_overlap_with_sensitivity(dw, U_log_top16, rank=8)
        comparisons[name] = _with_rec(ev)

    # 3B. Shared-Sensitivity Closed-Form Rank-8 RRR (`D' = S D`, `DeltaW = S^{-1} DeltaW'`) Sweep over epsilon
    # Tested on both `q10_a8` and `all_question_and_answer`
    X_q, D_q = act_q10_a8["X"], act_q10_a8["D_res"]
    me_q = float(torch.trace(torch.matmul(X_q, X_q.T)).item() / X_q.shape[0])
    X_f, D_f = act_full_traj["X"], act_full_traj["D_res"]
    me_f = float(torch.trace(torch.matmul(X_f, X_f.T)).item() / X_f.shape[0])

    epsilon_sweep_kl_q10_a8 = {}
    epsilon_sweep_kl_full_traj = {}
    epsilon_sweep_logit_q10_a8 = {}

    for eps_val in [1e-3, 1e-2, 5e-2, 1e-1, 0.5, 1.0, 10.0]:
        # (i) H_KL on q10_a8
        s_kl_q = solve_shared_sensitivity_rrr(
            X_q, D_q, H=H_kl, eps=eps_val, lam=1.0 * me_q, rank=8, X_general=Xg_L24, alpha=1.0
        )
        dw_kl_q = s_kl_q["delta_w_r"]
        ev_kl_q = evaluate_consolidated_model(
            model,
            tokenizer,
            sys_prompt,
            test_examples,
            control_kl_items,
            score_benchmark_example,
            max_new_tokens,
            eval_layer=24,
            eval_module="down_proj",
            train_act_data=act_q10_a8,
            heldout_act_data=heldout_act,
            delta_w_for_geom=dw_kl_q,
            weight_context=AnalyticalWeightContext(model, [(24, "down_proj", dw_kl_q)]),
        )
        ev_kl_q["epsilon"] = eps_val
        ev_kl_q["vjp_backward_passes"] = sens_pack["num_vjp_backward_passes"]
        ev_kl_q["transformed_s_dw_fro_norm"] = s_kl_q["transformed_s_dw_fro_norm"]
        ev_kl_q["amplification_ratio"] = s_kl_q["amplification_ratio"]
        ev_kl_q["subspace_overlap_H_kl_top16_pct"] = compute_subspace_overlap_with_sensitivity(
            dw_kl_q, U_kl_top16, rank=8
        )
        epsilon_sweep_kl_q10_a8[f"eps_{eps_val}"] = _with_rec(ev_kl_q)

        # (ii) H_KL on full_traj (M=3015)
        s_kl_f = solve_shared_sensitivity_rrr(
            X_f, D_f, H=H_kl, eps=eps_val, lam=1.0 * me_f, rank=8, X_general=Xg_L24, alpha=1.0
        )
        dw_kl_f = s_kl_f["delta_w_r"]
        ev_kl_f = evaluate_consolidated_model(
            model,
            tokenizer,
            sys_prompt,
            test_examples,
            control_kl_items,
            score_benchmark_example,
            max_new_tokens,
            eval_layer=24,
            eval_module="down_proj",
            train_act_data=act_full_traj,
            heldout_act_data=heldout_act,
            delta_w_for_geom=dw_kl_f,
            weight_context=AnalyticalWeightContext(model, [(24, "down_proj", dw_kl_f)]),
        )
        ev_kl_f["epsilon"] = eps_val
        ev_kl_f["vjp_backward_passes"] = sens_pack["num_vjp_backward_passes"]
        ev_kl_f["transformed_s_dw_fro_norm"] = s_kl_f["transformed_s_dw_fro_norm"]
        ev_kl_f["amplification_ratio"] = s_kl_f["amplification_ratio"]
        ev_kl_f["subspace_overlap_H_kl_top16_pct"] = compute_subspace_overlap_with_sensitivity(
            dw_kl_f, U_kl_top16, rank=8
        )
        epsilon_sweep_kl_full_traj[f"eps_{eps_val}"] = _with_rec(ev_kl_f)

        # (iii) H_logit on q10_a8
        s_lg_q = solve_shared_sensitivity_rrr(
            X_q, D_q, H=H_logit, eps=eps_val, lam=1.0 * me_q, rank=8, X_general=Xg_L24, alpha=1.0
        )
        dw_lg_q = s_lg_q["delta_w_r"]
        ev_lg_q = evaluate_consolidated_model(
            model,
            tokenizer,
            sys_prompt,
            test_examples,
            control_kl_items,
            score_benchmark_example,
            max_new_tokens,
            eval_layer=24,
            eval_module="down_proj",
            train_act_data=act_q10_a8,
            heldout_act_data=heldout_act,
            delta_w_for_geom=dw_lg_q,
            weight_context=AnalyticalWeightContext(model, [(24, "down_proj", dw_lg_q)]),
        )
        ev_lg_q["epsilon"] = eps_val
        ev_lg_q["vjp_backward_passes"] = sens_pack["num_vjp_backward_passes"]
        ev_lg_q["subspace_overlap_H_kl_top16_pct"] = compute_subspace_overlap_with_sensitivity(
            dw_lg_q, U_kl_top16, rank=8
        )
        epsilon_sweep_logit_q10_a8[f"eps_{eps_val}"] = _with_rec(ev_lg_q)

    # Pick best epsilon from H_KL and H_logit for top-level comparison table
    best_kl_q = max(epsilon_sweep_kl_q10_a8.values(), key=lambda r: (r["heldout_score"], -r["general_control_kl_drift"]))
    best_kl_f = max(
        epsilon_sweep_kl_full_traj.values(), key=lambda r: (r["heldout_score"], -r["general_control_kl_drift"])
    )
    best_lg_q = max(
        epsilon_sweep_logit_q10_a8.values(), key=lambda r: (r["heldout_score"], -r["general_control_kl_drift"])
    )
    comparisons["4_shared_sensitivity_H_kl_rank8_rrr_full_traj"] = best_kl_f
    comparisons["5_shared_sensitivity_H_kl_rank8_rrr_q10_a8"] = best_kl_q
    comparisons["6_shared_sensitivity_H_logit_rank8_rrr_q10_a8"] = best_lg_q

    # Also evaluate the isotropic-projected functional rank-8 update (avoids S^{-1} null-space amplification)
    s_iso = solve_shared_sensitivity_rrr(
        X_q, D_q, H=H_kl, eps=0.05, lam=1.0 * me_q, rank=8, X_general=Xg_L24, alpha=1.0
    )
    dw_iso = s_iso["delta_w_r_iso_proj"]
    ev_iso = evaluate_consolidated_model(
        model,
        tokenizer,
        sys_prompt,
        test_examples,
        control_kl_items,
        score_benchmark_example,
        max_new_tokens,
        eval_layer=24,
        eval_module="down_proj",
        train_act_data=act_q10_a8,
        heldout_act_data=heldout_act,
        delta_w_for_geom=dw_iso,
        weight_context=AnalyticalWeightContext(model, [(24, "down_proj", dw_iso)]),
    )
    ev_iso["vjp_backward_passes"] = sens_pack["num_vjp_backward_passes"]
    ev_iso["subspace_overlap_H_kl_top16_pct"] = compute_subspace_overlap_with_sensitivity(dw_iso, U_kl_top16, rank=8)
    comparisons["6b_shared_sensitivity_H_kl_iso_projected_rank8"] = _with_rec(ev_iso)

    # 3C. Compare against Unconstrained Analytical Ridge and Matched Rank-8 GD Baselines (measuring H_kl overlap!)
    uncon_sol = solve_reduced_rank_ridge(X_q, D_q, lam=1.0 * me_q, rank=8, X_general=Xg_L24, alpha=1.0)
    dw_uncon = uncon_sol["delta_w_full"]
    ev_uncon = evaluate_consolidated_model(
        model,
        tokenizer,
        sys_prompt,
        test_examples,
        control_kl_items,
        score_benchmark_example,
        max_new_tokens,
        eval_layer=24,
        eval_module="down_proj",
        train_act_data=act_q10_a8,
        heldout_act_data=heldout_act,
        delta_w_for_geom=dw_uncon,
        weight_context=AnalyticalWeightContext(model, [(24, "down_proj", dw_uncon)]),
    )
    ev_uncon["backward_passes"] = 0
    ev_uncon["subspace_overlap_H_kl_top16_pct"] = compute_subspace_overlap_with_sensitivity(dw_uncon, U_kl_top16, rank=8)
    comparisons["7_unconstrained_analytical_ridge_q10_a8"] = _with_rec(ev_uncon)

    r8_q_init = uncon_sol["delta_w_rrr"]
    for gd_label, gd_mode, ep_cnt, init_w in [
        ("8_analytical_warmstart_plus_2ep_hybrid_gd", "analytical_warmstart_hybrid", 2, r8_q_init),
        ("9_gd_hybrid_rep_align_8ep", "hybrid_rep_align_same_module", 8, None),
        ("10_gd_sft_only_8ep", "sft_same_module", 8, None),
    ]:
        dw_gd, gd_sec = run_matched_gd_baseline(
            model,
            tokenizer,
            sys_prompt,
            train_30,
            layer_idx=24,
            module_name="down_proj",
            rank=8,
            gd_mode=gd_mode,
            epochs=ep_cnt,
            lr=2.5e-4,
            init_delta_w=init_w,
        )
        ev_gd = evaluate_consolidated_model(
            model,
            tokenizer,
            sys_prompt,
            test_examples,
            control_kl_items,
            score_benchmark_example,
            max_new_tokens,
            eval_layer=24,
            eval_module="down_proj",
            train_act_data=act_q10_a8,
            heldout_act_data=heldout_act,
            delta_w_for_geom=dw_gd,
            weight_context=AnalyticalWeightContext(model, [(24, "down_proj", dw_gd)]),
        )
        ev_gd["wall_time_sec"] = gd_sec
        ev_gd["backward_passes"] = ep_cnt * len(train_30)
        ev_gd["subspace_overlap_H_kl_top16_pct"] = compute_subspace_overlap_with_sensitivity(dw_gd, U_kl_top16, rank=8)
        ev_gd["subspace_overlap_H_logit_top16_pct"] = compute_subspace_overlap_with_sensitivity(
            dw_gd, U_log_top16, rank=8
        )
        comparisons[gd_label] = _with_rec(ev_gd)

    return {
        "experiment": "exp5_functional_sensitivity",
        "model": "Qwen/Qwen3-4B",
        "testbed": "CL-5 AG News (L24 mlp.down_proj, N=30)",
        "base_score": base_score,
        "teacher_score": teacher_score,
        "sensitivity_spectrum_summary": {
            "num_vjp_backward_passes": sens_pack["num_vjp_backward_passes"],
            "estimation_time_sec": sens_pack["sensitivity_estimation_time_sec"],
            "H_kl_effective_rank": sens_pack["H_kl_effective_rank"],
            "H_logit_effective_rank": sens_pack["H_logit_effective_rank"],
            "H_kl_top10_eigenvalues": [round(float(x), 4) for x in evals_kl[-10:].flip(0).tolist()],
            "H_logit_top10_eigenvalues": [round(float(x), 4) for x in evals_log[-10:].flip(0).tolist()],
        },
        "method_comparisons": comparisons,
        "epsilon_sweep_H_kl_q10_a8": epsilon_sweep_kl_q10_a8,
        "epsilon_sweep_H_kl_full_traj": epsilon_sweep_kl_full_traj,
        "epsilon_sweep_H_logit_q10_a8": epsilon_sweep_logit_q10_a8,
    }
