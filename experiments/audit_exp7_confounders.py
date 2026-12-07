"""Phase 0.A Deep-Dive Audit: Experiment 7 Confounder Isolation & Verification Script.

Tests Experiment 7's exact setup (`analytical-consolidation/exp7_outer_vs_ridge_meta.py`)
across all 3 seeds (42, 137, 2026) and isolates three intertwined confounders:

Confounder 1: Access to Zero-Target Anchor Information (`X_anc`)
  In Exp 7, `X_c = [X_supp, X_anc]` and `D_c = [D_supp, 0]` are passed to both solvers.
  However:
  - Plain Outer-Product computes `DeltaW = (eta / (n_supp * d_in)) * D_c @ X_c^T = (eta / (n_supp * d_in)) * D_supp @ X_supp^T`,
    meaning `D_anc = 0` contributes EXACTLY ZERO to `D_c @ X_c^T`! Plain Outer-Product is mathematically blind
    to zero-target anchors (`X_anc`).
  - Ridge Regression computes `DeltaW = D_supp @ X_supp^T @ (X_supp X_supp^T + X_anc X_anc^T + lam I)^{-1}`,
    so `X_anc X_anc^T` actively suppresses weight updates along the anchor subspace!

Confounder 2: Support-Example Covariance / Overlap Correction (`(X_supp X_supp^T + lam I)^{-1}`)
  Even without anchors, does inverting the support Gram/covariance matrix improve multi-example and sequential
  consolidation over Hebbian outer-product? And conversely, if we equip Outer-Product with explicit anchor
  null-space projection `DeltaW_outer @ (I - P_anc)` — tested in THREE variants:
    (b1) `outer_anc_proj_raw`: unrescaled `DeltaW_outer @ (I - P_anc)` (where `P_anc = Q_anc Q_anc^T` spans all 8 anchors)
    (b2) `outer_anc_proj_normed`: energy-renormalized `(eta / ||X_perp||_F^2) * D_supp @ X_perp^T` (full k=8 anchor null-space)
    (b3) `outer_anc_pc1_normed`: energy-renormalized projection orthogonal to the top-1 anchor common-mode PC1 `u_1 u_1^T`
  how much of the gap between Condition A and Condition B/D closes?

Confounder 3: Meta-Training Regime vs. Test-Time Solver Choice (and Stop-Gradient Through Solver Inverse)
  We train 6 distinct model conditions from the identical Phase-1 warmup checkpoint:
    1. `conv_icl`: Conventional ICL Training (from Exp 7)
    2. `meta_outer_plain`: Meta-Training through Plain Outer-Product (from Exp 7)
    3. `meta_outer_proj`: Meta-Training through Energy-Normalized Anchor-Projected Outer-Product (`outer_anc_proj_normed`)
    4. `meta_ridge_no_anc`: Meta-Training through Ridge WITHOUT Anchors (`X_anc` omitted from solver)
    5. `meta_ridge_stopgrad`: Meta-Training through Ridge WITH Anchors, but with `stop_gradient` (`.detach()`)
       on `(X X^T + lam I)^{-1}` so gradients only flow through the numerator `D X^T` (testing whether
       differentiating through the matrix inverse is necessary during meta-training)
    6. `meta_ridge_full`: Meta-Training through Full Ridge WITH Anchors (from Exp 7)

And we evaluate each trained model across all 6 test-time solvers:
    (a) `outer_plain`: Plain Outer-Product (`D_supp X_supp^T`, from Exp 7)
    (b1) `outer_anc_proj_raw`: Outer-Product WITH unrescaled anchor null-space projection (`DeltaW_outer @ (I - P_anc)`)
    (b2) `outer_anc_proj_normed`: Outer-Product WITH energy-normalized full k=8 anchor null-space projection
    (b3) `outer_anc_pc1_normed`: Outer-Product WITH energy-normalized rank-1 common-mode anchor projection
    (c) `ridge_no_anc`: Ridge WITHOUT anchors (`D_supp X_supp^T (X_supp X_supp^T + lam I)^{-1}`)
    (d) `ridge_with_anc`: Ridge WITH anchors (from Exp 7)

We also audit:
  - Sequential 5-rule continual learning (Section 4D) where no extra anchor tokens are passed, isolating pure
    cross-task + within-task covariance correction (`(X_cum X_cum^T + lam I)^{-1}`).
  - Residual energy of `X_supp` after projecting out `span(X_anc)` vs `PC1(X_anc)` across all trained models.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
ANALYTICAL_DIR = REPO_ROOT / "src" / "solvers"
for _p in (THIS_DIR, ANALYTICAL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exp6_meta_plasticity import MiniRuleTransformer
from exp7_outer_vs_ridge_meta import (
    SEEDS,
    TransformerRuleTaskDistribution,
    _agg_across_seeds,
    analyze_transformer_representation_geometry,
    outer_product_update,
    ridge_regression_update,
)
from math_solvers import effective_rank

RESULTS_DIR = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------------------
# 1. Solvers Isolating Anchor Projection, Covariance Inversion, and Stop-Grad
# ---------------------------------------------------------------------------
def outer_product_anchor_projected_update(
    X_supp: torch.Tensor,
    D_supp: torch.Tensor,
    X_anc: torch.Tensor,
    eta: float,
    n_supp: int,
    energy_normalize: bool = False,
    rank_k: int | None = None,
) -> torch.Tensor:
    """Outer-product update equipped with explicit anchor null-space projection:
        P_anc = Q_anc Q_anc^T  (either full span of X_anc via QR, or top-k SVD directions of X_anc)
        X_perp = (I - P_anc) X_supp
    If `energy_normalize=False`:
        DeltaW = (eta / (n_supp * d_in)) * D_supp X_perp^T = DeltaW_outer @ (I - P_anc)
    If `energy_normalize=True`:
        DeltaW = (eta / ||X_perp||_F^2) * D_supp X_perp^T
        (compensates for the common-mode energy removed from X_supp so single-example update has unit gain).
    """
    if X_anc is None or X_anc.numel() == 0:
        return outer_product_update(X_supp, D_supp, eta=eta, n_supp=n_supp)

    if rank_k is None:
        Q_anc, _ = torch.linalg.qr(X_anc, mode="reduced")  # [d_in, k]
    else:
        U_a, _, _ = torch.linalg.svd(X_anc, full_matrices=False)
        Q_anc = U_a[:, :rank_k]

    X_perp = X_supp - torch.matmul(Q_anc, torch.matmul(Q_anc.T, X_supp))
    if energy_normalize:
        denom = X_perp.pow(2).sum().clamp(min=1e-6)
        return (float(eta) / denom) * torch.matmul(D_supp, X_perp.T)
    else:
        d_in = X_supp.shape[0]
        scale = float(eta) / max(1.0, float(n_supp * d_in))
        return scale * torch.matmul(D_supp, X_perp.T)


def ridge_no_anchors_update(
    X_supp: torch.Tensor,
    D_supp: torch.Tensor,
    lam: float,
    n_supp: int,
) -> torch.Tensor:
    """Ridge regression using ONLY support examples X_supp (no X_anc passed to solver)."""
    return ridge_regression_update(X_supp, D_supp, lam=lam, n_supp=n_supp)


def ridge_with_anchors_stopgrad_inv_update(
    X_c: torch.Tensor,
    D_c: torch.Tensor,
    lam: float,
    n_supp: int,
) -> torch.Tensor:
    """Ridge regression WITH anchors, but stopping gradients through `(X_c X_c^T + lam_abs I)^{-1}`!
    In primal form:
        DeltaW = (D_c X_c^T) @ [(X_c X_c^T + lam_abs I)^{-1}].detach()
    """
    d_in, m = X_c.shape
    mean_eig = (X_c.pow(2).sum() / float(d_in)).clamp(min=1e-6)
    lam_abs = float(lam) * mean_eig
    with torch.no_grad():
        cov = torch.matmul(X_c, X_c.T) + lam_abs * torch.eye(d_in, dtype=X_c.dtype, device=X_c.device)
        cov_inv_detached = torch.linalg.inv(cov)
    rhs = torch.matmul(D_c, X_c.T)  # [d_out, d_in] — gradients flow through D_c and X_c here!
    return torch.matmul(rhs, cov_inv_detached)


def apply_solver_variant(
    solver_variant: str,
    X_supp: torch.Tensor,
    D_supp: torch.Tensor,
    X_anc: torch.Tensor,
    hyperparam: float,
    n_supp: int,
) -> torch.Tensor:
    if solver_variant == "outer_plain":
        X_c = torch.cat([X_supp, X_anc], dim=1)
        D_c = torch.cat([D_supp, torch.zeros((D_supp.shape[0], X_anc.shape[1]), dtype=D_supp.dtype, device=D_supp.device)], dim=1)
        return outer_product_update(X_c, D_c, eta=hyperparam, n_supp=n_supp)
    if solver_variant == "outer_anc_proj_raw":
        return outer_product_anchor_projected_update(
            X_supp, D_supp, X_anc, eta=hyperparam, n_supp=n_supp, energy_normalize=False, rank_k=None
        )
    if solver_variant == "outer_anc_proj_normed":
        return outer_product_anchor_projected_update(
            X_supp, D_supp, X_anc, eta=hyperparam, n_supp=n_supp, energy_normalize=True, rank_k=None
        )
    if solver_variant == "outer_anc_pc1_normed":
        return outer_product_anchor_projected_update(
            X_supp, D_supp, X_anc, eta=hyperparam, n_supp=n_supp, energy_normalize=True, rank_k=1
        )
    if solver_variant == "ridge_no_anc":
        return ridge_no_anchors_update(X_supp, D_supp, lam=hyperparam, n_supp=n_supp)
    if solver_variant == "ridge_with_anc":
        X_c = torch.cat([X_supp, X_anc], dim=1)
        D_c = torch.cat([D_supp, torch.zeros((D_supp.shape[0], X_anc.shape[1]), dtype=D_supp.dtype, device=D_supp.device)], dim=1)
        return ridge_regression_update(X_c, D_c, lam=hyperparam, n_supp=n_supp)
    if solver_variant == "ridge_stopgrad_inv":
        X_c = torch.cat([X_supp, X_anc], dim=1)
        D_c = torch.cat([D_supp, torch.zeros((D_supp.shape[0], X_anc.shape[1]), dtype=D_supp.dtype, device=D_supp.device)], dim=1)
        return ridge_with_anchors_stopgrad_inv_update(X_c, D_c, lam=hyperparam, n_supp=n_supp)
    raise ValueError(f"Unknown solver_variant: {solver_variant!r}")


# ---------------------------------------------------------------------------
# 2. Proof of Mathematical Blindness of Plain Outer-Product to Zero-Target Anchors
# ---------------------------------------------------------------------------
def verify_outer_product_anchor_blindness() -> dict:
    torch.manual_seed(42)
    d_in, d_out, n_supp, n_anc = 48, 32, 10, 8
    X_supp = torch.randn(d_in, n_supp, dtype=torch.float64)
    D_supp = torch.randn(d_out, n_supp, dtype=torch.float64)
    X_anc = torch.randn(d_in, n_anc, dtype=torch.float64)
    D_anc = torch.zeros(d_out, n_anc, dtype=torch.float64)

    X_c = torch.cat([X_supp, X_anc], dim=1)
    D_c = torch.cat([D_supp, D_anc], dim=1)

    dw_with_anc = outer_product_update(X_c, D_c, eta=0.8, n_supp=n_supp)
    dw_without_anc = outer_product_update(X_supp, D_supp, eta=0.8, n_supp=n_supp)
    diff_fro = float(torch.linalg.norm(dw_with_anc - dw_without_anc, ord="fro").item())

    # Meanwhile check Ridge with vs without X_anc
    dw_ridge_with = ridge_regression_update(X_c, D_c, lam=0.25, n_supp=n_supp)
    dw_ridge_without = ridge_regression_update(X_supp, D_supp, lam=0.25, n_supp=n_supp)
    ridge_diff_fro = float(torch.linalg.norm(dw_ridge_with - dw_ridge_without, ord="fro").item())

    # Check anchor drift ||DeltaW X_anc||_F
    anc_drift_outer_plain = float(torch.linalg.norm(torch.matmul(dw_with_anc, X_anc), ord="fro").item())
    dw_outer_proj_raw = outer_product_anchor_projected_update(
        X_supp, D_supp, X_anc, eta=0.8, n_supp=n_supp, energy_normalize=False, rank_k=None
    )
    dw_outer_proj_normed = outer_product_anchor_projected_update(
        X_supp, D_supp, X_anc, eta=0.8, n_supp=n_supp, energy_normalize=True, rank_k=None
    )
    anc_drift_outer_proj_raw = float(torch.linalg.norm(torch.matmul(dw_outer_proj_raw, X_anc), ord="fro").item())
    anc_drift_outer_proj_normed = float(torch.linalg.norm(torch.matmul(dw_outer_proj_normed, X_anc), ord="fro").item())
    anc_drift_ridge_no_anc = float(torch.linalg.norm(torch.matmul(dw_ridge_without, X_anc), ord="fro").item())
    anc_drift_ridge_with_anc = float(torch.linalg.norm(torch.matmul(dw_ridge_with, X_anc), ord="fro").item())

    return {
        "plain_outer_with_vs_without_anchors_fro_diff": diff_fro,
        "plain_outer_is_identically_blind_to_zero_anchors": diff_fro == 0.0,
        "ridge_with_vs_without_anchors_fro_diff": round(ridge_diff_fro, 6),
        "anchor_output_drift_fro": {
            "outer_plain": round(anc_drift_outer_plain, 6),
            "outer_anc_proj_raw": round(anc_drift_outer_proj_raw, 12),
            "outer_anc_proj_normed": round(anc_drift_outer_proj_normed, 12),
            "ridge_no_anc": round(anc_drift_ridge_no_anc, 6),
            "ridge_with_anc": round(anc_drift_ridge_with_anc, 6),
        },
    }


# ---------------------------------------------------------------------------
# 3. Train All 6 Meta-Training Variants and Evaluate Across All 6 Test Solvers
# ---------------------------------------------------------------------------
def train_and_evaluate_seed(seed: int) -> dict:
    torch.manual_seed(seed)
    env = TransformerRuleTaskDistribution(d_token=24, d_out=8, seed=seed)
    g_train = torch.Generator().manual_seed(seed + 10)

    # Identical Phase 1 Warm-up as Exp 7 (450 steps across all 8 domains)
    all_domains = env.train_domains + env.heldout_domains
    base_tf = MiniRuleTransformer(d_token=24, d_model=32, n_heads=4, d_ffn=48, d_out=8)
    opt_warm = torch.optim.AdamW(base_tf.parameters(), lr=3e-3, weight_decay=1e-4)

    for _ in range(450):
        opt_warm.zero_grad()
        ep = env.sample_episode(g_train, all_domains, n_supp=10, n_anchor=8, n_query=12)
        t_out = base_tf.forward_states(ep["teacher_query_seq"])
        s_prot = base_tf.forward_states(ep["student_prot_seq"])
        loss = F.mse_loss(t_out["y_out"], ep["y_query"]) + 0.5 * F.mse_loss(s_prot["y_out"], ep["y_prot_base"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_tf.parameters(), 1.0)
        opt_warm.step()

    # Fork 6 identical copies for matched 450-step Phase 2 training
    models = {
        "conv_icl": copy.deepcopy(base_tf),
        "meta_outer_plain": copy.deepcopy(base_tf),
        "meta_outer_proj": copy.deepcopy(base_tf),
        "meta_ridge_no_anc": copy.deepcopy(base_tf),
        "meta_ridge_stopgrad": copy.deepcopy(base_tf),
        "meta_ridge_full": copy.deepcopy(base_tf),
    }
    opts = {
        k: torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4)
        for k, m in models.items()
    }

    meta_solver_map = {
        "meta_outer_plain": ("outer_plain", 0.8),
        "meta_outer_proj": ("outer_anc_proj_normed", 1.0),
        "meta_ridge_no_anc": ("ridge_no_anc", 0.25),
        "meta_ridge_stopgrad": ("ridge_stopgrad_inv", 0.25),
        "meta_ridge_full": ("ridge_with_anc", 0.25),
    }

    for _ in range(450):
        ep = env.sample_episode(g_train, env.train_domains, n_supp=10, n_anchor=8, n_query=12)
        ep_any = env.sample_episode(g_train, all_domains, n_supp=10, n_anchor=8, n_query=12)
        n_supp = ep["student_supp_seq"].shape[0]

        # 1. Conventional ICL
        opts["conv_icl"].zero_grad()
        t_c = models["conv_icl"].forward_states(ep_any["teacher_query_seq"])
        p_c = models["conv_icl"].forward_states(ep_any["student_prot_seq"])
        l_conv = F.mse_loss(t_c["y_out"], ep_any["y_query"]) + 0.5 * F.mse_loss(p_c["y_out"], ep_any["y_prot_base"])
        l_conv.backward()
        torch.nn.utils.clip_grad_norm_(models["conv_icl"].parameters(), 1.0)
        opts["conv_icl"].step()

        # 2..6. Meta-trained models
        for m_key, (s_var, hp_train) in meta_solver_map.items():
            tf_m = models[m_key]
            opt_m = opts[m_key]
            opt_m.zero_grad()

            t_supp = tf_m.forward_states(ep["teacher_supp_seq"])
            s_supp = tf_m.forward_states(ep["student_supp_seq"])
            s_anc = tf_m.forward_states(ep["student_anchor_seq"])
            D_supp = t_supp["h_post"] - s_supp["h_post"]

            dw = apply_solver_variant(s_var, s_supp["x_down"], D_supp, s_anc["x_down"], hp_train, n_supp=n_supp)

            sq = tf_m.forward_states(ep["student_query_seq"], custom_delta_w_down=dw)
            sp = tf_m.forward_states(ep["student_prot_seq"], custom_delta_w_down=dw)
            sp_base = tf_m.forward_states(ep["student_prot_seq"], custom_delta_w_down=None)
            tq = tf_m.forward_states(ep_any["teacher_query_seq"])

            l_meta = (
                F.mse_loss(sq["y_out"], ep["y_query"])
                + 1.0 * F.mse_loss(sp["y_out"], sp_base["y_out"].detach())
                + 0.4 * F.mse_loss(tq["y_out"], ep_any["y_query"])
                + 0.2 * F.mse_loss(sp_base["y_out"], ep["y_prot_base"])
            )
            l_meta.backward()
            torch.nn.utils.clip_grad_norm_(tf_m.parameters(), 1.0)
            opt_m.step()

    # Fair Hyperparameter Tuning on 30 validation episodes for every (model, test_solver) pair
    test_solvers = [
        "outer_plain",
        "outer_anc_proj_raw",
        "outer_anc_proj_normed",
        "outer_anc_pc1_normed",
        "ridge_no_anc",
        "ridge_with_anc",
    ]

    def _tune(tf_model: MiniRuleTransformer, solver_var: str) -> float:
        tf_model.eval()
        is_outer = solver_var.startswith("outer")
        candidates = (
            [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]
            if is_outer
            else [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
        )
        best_val, best_obj = candidates[0], 1e9
        with torch.no_grad():
            for cand in candidates:
                g_val = torch.Generator().manual_seed(seed + 500)
                tot_obj = 0.0
                for _ in range(30):
                    ep = env.sample_episode(g_val, env.train_domains, n_supp=10, n_anchor=8, n_query=12)
                    n_s = ep["student_supp_seq"].shape[0]
                    ts = tf_model.forward_states(ep["teacher_supp_seq"])
                    ss = tf_model.forward_states(ep["student_supp_seq"])
                    sa = tf_model.forward_states(ep["student_anchor_seq"])
                    D_s = ts["h_post"] - ss["h_post"]
                    dw = apply_solver_variant(solver_var, ss["x_down"], D_s, sa["x_down"], cand, n_supp=n_s)
                    sq = tf_model.forward_states(ep["student_query_seq"], custom_delta_w_down=dw)
                    sp = tf_model.forward_states(ep["student_prot_seq"], custom_delta_w_down=dw)
                    sp0 = tf_model.forward_states(ep["student_prot_seq"], custom_delta_w_down=None)
                    tot_obj += float(
                        (F.mse_loss(sq["y_out"], ep["y_query"]) + 0.5 * F.mse_loss(sp["y_out"], sp0["y_out"])).item()
                    )
                if tot_obj < best_obj:
                    best_obj = tot_obj
                    best_val = cand
        return best_val

    def _eval_pair(
        tf_model: MiniRuleTransformer,
        solver_var: str,
        hp: float,
        domain_pool: list[int],
        heldout_rule_structure: bool,
        eval_seed: int,
        n_supp: int = 10,
        n_anchor: int = 8,
        num_episodes: int = 60,
    ) -> dict:
        tf_model.eval()
        g = torch.Generator().manual_seed(eval_seed)
        base_mses, teach_mses, adapt_mses, prot_mses = [], [], [], []
        dw_norms, dw_ranks = [], []
        with torch.no_grad():
            for _ in range(num_episodes):
                ep = env.sample_episode(
                    g, domain_pool, n_supp=n_supp, n_anchor=n_anchor, n_query=16, heldout_rule_structure=heldout_rule_structure
                )
                ts = tf_model.forward_states(ep["teacher_supp_seq"])
                ss = tf_model.forward_states(ep["student_supp_seq"])
                sa = tf_model.forward_states(ep["student_anchor_seq"])
                D_s = ts["h_post"] - ss["h_post"]
                dw = apply_solver_variant(solver_var, ss["x_down"], D_s, sa["x_down"], hp, n_supp=n_supp)

                tq = tf_model.forward_states(ep["teacher_query_seq"])
                sq0 = tf_model.forward_states(ep["student_query_seq"], custom_delta_w_down=None)
                sq_ad = tf_model.forward_states(ep["student_query_seq"], custom_delta_w_down=dw)
                sp0 = tf_model.forward_states(ep["student_prot_seq"], custom_delta_w_down=None)
                sp_ad = tf_model.forward_states(ep["student_prot_seq"], custom_delta_w_down=dw)

                base_mses.append(float(F.mse_loss(sq0["y_out"], ep["y_query"]).item()))
                teach_mses.append(float(F.mse_loss(tq["y_out"], ep["y_query"]).item()))
                adapt_mses.append(float(F.mse_loss(sq_ad["y_out"], ep["y_query"]).item()))
                prot_mses.append(float(F.mse_loss(sp_ad["y_out"], sp0["y_out"]).item()))
                dw_norms.append(float(torch.linalg.norm(dw, ord="fro").item()))
                dw_ranks.append(effective_rank(torch.linalg.svdvals(dw)))

        b_m = sum(base_mses) / len(base_mses)
        t_m = sum(teach_mses) / len(teach_mses)
        a_m = sum(adapt_mses) / len(adapt_mses)
        rec_pct = 100.0 * (b_m - a_m) / max(1e-6, b_m - t_m)
        return {
            "pre_adaptation_mse": round(b_m, 4),
            "teacher_icl_mse": round(t_m, 4),
            "post_adaptation_mse": round(a_m, 4),
            "teacher_gap_recovery_pct": round(rec_pct, 2),
            "unrelated_interference_mse": round(sum(prot_mses) / len(prot_mses), 4),
            "weight_fro_norm": round(sum(dw_norms) / len(dw_norms), 4),
            "weight_effective_rank": round(sum(dw_ranks) / len(dw_ranks), 2),
        }

    # Evaluate full 6 (trained models) x 6 (test solvers) grid on seen domains & held-out families
    seen_grid = {}
    heldout_grid = {}
    tuned_hps = {}
    subspace_energy_audit = {}

    for m_key, tf_m in models.items():
        seen_grid[m_key] = {}
        heldout_grid[m_key] = {}
        tuned_hps[m_key] = {}
        for s_var in test_solvers:
            hp = _tune(tf_m, s_var)
            tuned_hps[m_key][s_var] = hp
            seen_grid[m_key][s_var] = _eval_pair(
                tf_m, s_var, hp, env.train_domains, heldout_rule_structure=False, eval_seed=seed + 100
            )
            heldout_grid[m_key][s_var] = _eval_pair(
                tf_m, s_var, hp, env.heldout_domains, heldout_rule_structure=True, eval_seed=seed + 200
            )

        # Measure fraction of X_supp energy lying inside span(X_anc) [k=8] and PC1(X_anc) [k=1]
        g_sub = torch.Generator().manual_seed(seed + 900)
        e_in_k8, e_in_k1 = [], []
        with torch.no_grad():
            for _ in range(30):
                ep = env.sample_episode(g_sub, env.train_domains, n_supp=10, n_anchor=8, n_query=16)
                ss = tf_m.forward_states(ep["student_supp_seq"])
                sa = tf_m.forward_states(ep["student_anchor_seq"])
                Xs, Xa = ss["x_down"], sa["x_down"]
                Qa, _ = torch.linalg.qr(Xa, mode="reduced")
                Ua, _, _ = torch.linalg.svd(Xa, full_matrices=False)
                u1 = Ua[:, :1]
                e_in_k8.append(float(((Qa.T @ Xs).pow(2).sum() / Xs.pow(2).sum()).item() * 100.0))
                e_in_k1.append(float(((u1.T @ Xs).pow(2).sum() / Xs.pow(2).sum()).item() * 100.0))
        subspace_energy_audit[m_key] = {
            "x_supp_energy_in_full_anchor_span_k8_pct": round(sum(e_in_k8) / len(e_in_k8), 2),
            "x_supp_energy_in_anchor_pc1_k1_pct": round(sum(e_in_k1) / len(e_in_k1), 2),
            "residual_x_supp_energy_outside_k8_pct": round(100.0 - sum(e_in_k8) / len(e_in_k8), 2),
            "residual_x_supp_energy_outside_k1_pct": round(100.0 - sum(e_in_k1) / len(e_in_k1), 2),
        }

    # Also evaluate 5-rule sequential continual learning across the 6 models with outer vs ridge
    from exp7_outer_vs_ridge_meta import evaluate_sequential_5rule_continual

    seq_grid = {}
    for m_key, tf_m in models.items():
        seq_grid[m_key] = {
            "outer": evaluate_sequential_5rule_continual(
                tf_m, env, "outer", tuned_hps[m_key]["outer_plain"], seed=seed + 400
            ),
            "ridge": evaluate_sequential_5rule_continual(
                tf_m, env, "ridge", tuned_hps[m_key]["ridge_with_anc"], seed=seed + 400
            ),
        }

    # Representation geometry for all 6 models
    geom = {
        m_key: {
            "seen_domains": analyze_transformer_representation_geometry(tf_m, env, env.train_domains, seed=seed),
            "heldout_domains": analyze_transformer_representation_geometry(tf_m, env, env.heldout_domains, seed=seed),
        }
        for m_key, tf_m in models.items()
    }

    return {
        "tuned_hps": tuned_hps,
        "subspace_energy_audit": subspace_energy_audit,
        "seen_domains_grid": seen_grid,
        "heldout_families_grid": heldout_grid,
        "sequential_5rule_grid": seq_grid,
        "geometry": geom,
    }


def compute_variance_decomposition(agg_grid: dict, split_key: str) -> dict:
    g = agg_grid[split_key]

    def _rec(m: str, s: str) -> float:
        return float(g[m][s]["teacher_gap_recovery_pct"]["mean"])

    def _interf(m: str, s: str) -> float:
        return float(g[m][s]["unrelated_interference_mse"]["mean"])

    a_plain = _rec("conv_icl", "outer_plain")
    a_proj_raw = _rec("conv_icl", "outer_anc_proj_raw")
    a_proj_normed = _rec("conv_icl", "outer_anc_proj_normed")
    a_pc1_normed = _rec("conv_icl", "outer_anc_pc1_normed")
    b_no_anc = _rec("conv_icl", "ridge_no_anc")
    b_with_anc = _rec("conv_icl", "ridge_with_anc")

    c_plain = _rec("meta_outer_plain", "outer_plain")
    c_proj_raw = _rec("meta_outer_plain", "outer_anc_proj_raw")
    c_proj_normed = _rec("meta_outer_plain", "outer_anc_proj_normed")
    c_pc1_normed = _rec("meta_outer_plain", "outer_anc_pc1_normed")
    c_ridge_no_anc = _rec("meta_outer_plain", "ridge_no_anc")
    c_ridge_anc = _rec("meta_outer_plain", "ridge_with_anc")

    d_no_anc_solver = _rec("meta_ridge_full", "ridge_no_anc")
    d_full = _rec("meta_ridge_full", "ridge_with_anc")
    d_stopgrad = _rec("meta_ridge_stopgrad", "ridge_with_anc")
    d_meta_no_anc = _rec("meta_ridge_no_anc", "ridge_with_anc")
    d_proj_normed = _rec("meta_ridge_full", "outer_anc_proj_normed")

    total_A_to_D_gap = round(d_full - a_plain, 2)
    total_C_to_D_gap = round(d_full - c_plain, 2)

    return {
        "key_recovery_pct_points": {
            "Cond_A_conv__outer_plain": round(a_plain, 2),
            "Cond_A_conv__outer_anc_proj_raw (unrescaled k=8)": round(a_proj_raw, 2),
            "Cond_A_conv__outer_anc_proj_normed (energy-normed k=8)": round(a_proj_normed, 2),
            "Cond_A_conv__outer_anc_pc1_normed (energy-normed k=1)": round(a_pc1_normed, 2),
            "Cond_B_conv__ridge_no_anc": round(b_no_anc, 2),
            "Cond_B_conv__ridge_with_anc": round(b_with_anc, 2),
            "Cond_C_meta_outer__outer_plain": round(c_plain, 2),
            "Cond_C_meta_outer__outer_anc_proj_raw": round(c_proj_raw, 2),
            "Cond_C_meta_outer__outer_anc_proj_normed": round(c_proj_normed, 2),
            "Cond_C_meta_outer__outer_anc_pc1_normed": round(c_pc1_normed, 2),
            "Cond_C_meta_outer__ridge_no_anc": round(c_ridge_no_anc, 2),
            "Cond_C_meta_outer__ridge_with_anc": round(c_ridge_anc, 2),
            "Meta_Outer_Proj__outer_anc_proj_normed": round(_rec("meta_outer_proj", "outer_anc_proj_normed"), 2),
            "Meta_Outer_Proj__ridge_with_anc": round(_rec("meta_outer_proj", "ridge_with_anc"), 2),
            "Meta_Ridge_NoAnc__ridge_no_anc": round(_rec("meta_ridge_no_anc", "ridge_no_anc"), 2),
            "Meta_Ridge_NoAnc__ridge_with_anc": round(d_meta_no_anc, 2),
            "Meta_Ridge_StopGradInv__ridge_with_anc": round(d_stopgrad, 2),
            "Cond_D_meta_ridge_full__outer_plain": round(_rec("meta_ridge_full", "outer_plain"), 2),
            "Cond_D_meta_ridge_full__outer_anc_proj_normed": round(d_proj_normed, 2),
            "Cond_D_meta_ridge_full__ridge_no_anc": round(d_no_anc_solver, 2),
            "Cond_D_meta_ridge_full__ridge_with_anc": round(d_full, 2),
        },
        "key_interference_mse": {
            "Cond_A_conv__outer_plain": round(_interf("conv_icl", "outer_plain"), 4),
            "Cond_A_conv__outer_anc_proj_raw (unrescaled k=8)": round(_interf("conv_icl", "outer_anc_proj_raw"), 4),
            "Cond_A_conv__outer_anc_proj_normed (energy-normed k=8)": round(_interf("conv_icl", "outer_anc_proj_normed"), 4),
            "Cond_A_conv__outer_anc_pc1_normed (energy-normed k=1)": round(_interf("conv_icl", "outer_anc_pc1_normed"), 4),
            "Cond_B_conv__ridge_no_anc": round(_interf("conv_icl", "ridge_no_anc"), 4),
            "Cond_B_conv__ridge_with_anc": round(_interf("conv_icl", "ridge_with_anc"), 4),
            "Cond_C_meta_outer__outer_plain": round(_interf("meta_outer_plain", "outer_plain"), 4),
            "Cond_C_meta_outer__outer_anc_proj_normed": round(_interf("meta_outer_plain", "outer_anc_proj_normed"), 4),
            "Cond_C_meta_outer__ridge_with_anc": round(_interf("meta_outer_plain", "ridge_with_anc"), 4),
            "Meta_Ridge_NoAnc__ridge_no_anc": round(_interf("meta_ridge_no_anc", "ridge_no_anc"), 4),
            "Meta_Ridge_NoAnc__ridge_with_anc": round(_interf("meta_ridge_no_anc", "ridge_with_anc"), 4),
            "Meta_Ridge_StopGradInv__ridge_with_anc": round(_interf("meta_ridge_stopgrad", "ridge_with_anc"), 4),
            "Cond_D_meta_ridge_full__ridge_no_anc": round(_interf("meta_ridge_full", "ridge_no_anc"), 4),
            "Cond_D_meta_ridge_full__ridge_with_anc": round(_interf("meta_ridge_full", "ridge_with_anc"), 4),
        },
        "factor_attribution_recovery_pct": {
            "total_gap_Cond_D_minus_Cond_A": total_A_to_D_gap,
            "on_conventional_backbone": {
                "1a_unrescaled_k8_anchor_proj_on_outer": round(a_proj_raw - a_plain, 2),
                "1b_energy_normed_k8_anchor_proj_on_outer": round(a_proj_normed - a_plain, 2),
                "1c_energy_normed_k1_common_mode_proj_on_outer": round(a_pc1_normed - a_plain, 2),
                "2_support_covariance_inversion_alone_without_anchors (ridge_no_anc - outer_plain)": round(b_no_anc - a_plain, 2),
                "3_anchors_added_to_ridge (ridge_with_anc - ridge_no_anc, trades accuracy for lower interference)": round(b_with_anc - b_no_anc, 2),
                "4_total_test_solver_upgrade_on_conv (ridge_with_anc - outer_plain)": round(b_with_anc - a_plain, 2),
            },
            "decomposing_Cond_D_minus_Cond_C_gap": {
                "total_Cond_D_minus_Cond_C": total_C_to_D_gap,
                "step1_upgrading_Cond_C_test_solver_to_ridge_with_anc (Cross_C - Cond_C)": round(c_ridge_anc - c_plain, 2),
                "step2_upgrading_meta_training_from_outer_to_ridge_stopgrad": round(d_stopgrad - c_ridge_anc, 2),
                "step3_unfreezing_gradients_through_ridge_inverse (Cond_D - Meta_Ridge_StopGradInv)": round(d_full - d_stopgrad, 2),
            },
            "meta_training_ablations_evaluated_with_ridge_with_anc": {
                "meta_ridge_full_minus_conv_icl": round(d_full - b_with_anc, 2),
                "meta_ridge_full_minus_meta_ridge_stopgrad_inv": round(d_full - d_stopgrad, 2),
                "meta_ridge_full_minus_meta_ridge_no_anc": round(d_full - d_meta_no_anc, 2),
            },
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Phase 0.A: Running Experiment 7 Confounder Isolation Audit (3 Seeds: 42, 137, 2026) ===")
    math_blindness = verify_outer_product_anchor_blindness()
    print(
        f"  [Math Check] Plain outer-product difference with vs without zero-target anchors: "
        f"{math_blindness['plain_outer_with_vs_without_anchors_fro_diff']:.2e} "
        f"(Identically blind: {math_blindness['plain_outer_is_identically_blind_to_zero_anchors']})"
    )

    seed_runs = []
    for s in SEEDS:
        print(f"  Running 6-Model x 6-Solver audit for seed={s}...")
        seed_runs.append(train_and_evaluate_seed(s))

    agg = _agg_across_seeds(seed_runs)
    seen_decomp = compute_variance_decomposition(agg, "seen_domains_grid")
    heldout_decomp = compute_variance_decomposition(agg, "heldout_families_grid")

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "audit": "phase0_exp7_confounder_isolation",
        "seeds": SEEDS,
        "wall_time_sec": elapsed,
        "mathematical_blindness_proof": math_blindness,
        "subspace_energy_audit": agg["subspace_energy_audit"],
        "seen_domains_decomposition": seen_decomp,
        "heldout_families_decomposition": heldout_decomp,
        "aggregated_6x6_grids": agg,
        "per_seed_raw": seed_runs,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "phase0_exp7_audit.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== Exp 7 Confounder Audit Completed in {elapsed}s -> {out_file} ===")
    print("\n--- Subspace Energy Audit (% of X_supp Energy Inside Anchor Subspace) ---")
    for m_k, s_v in agg["subspace_energy_audit"].items():
        print(
            f"  {m_k:<22}: In span(X_anc)[k=8]={s_v['x_supp_energy_in_full_anchor_span_k8_pct']['mean']:>5.2f}% "
            f"(Residual={s_v['residual_x_supp_energy_outside_k8_pct']['mean']:>5.2f}%) "
            f"| In PC1(X_anc)[k=1]={s_v['x_supp_energy_in_anchor_pc1_k1_pct']['mean']:>5.2f}%"
        )

    print("\n--- Seen Domains Recovery (%) & Interference MSE ---")
    for k, v in seen_decomp["key_recovery_pct_points"].items():
        interf = seen_decomp["key_interference_mse"].get(k, None)
        interf_str = f" | Interf MSE={interf:.4f}" if interf is not None else ""
        print(f"  {k:<58}: {v:>6.2f}%{interf_str}")

    print("\n--- Held-Out Families Recovery (%) & Interference MSE ---")
    for k, v in heldout_decomp["key_recovery_pct_points"].items():
        interf = heldout_decomp["key_interference_mse"].get(k, None)
        interf_str = f" | Interf MSE={interf:.4f}" if interf is not None else ""
        print(f"  {k:<58}: {v:>6.2f}%{interf_str}")

    print("\n--- Sequential 5-Rule Continual Learning (Final Macro Recovery %) ---")
    for m_k, m_v in agg["sequential_5rule_grid"].items():
        o_p = m_v["outer"]["final_macro_recovery_pct"]["mean"]
        o_f = m_v["outer"]["average_forgetting_pct"]["mean"]
        r_p = m_v["ridge"]["final_macro_recovery_pct"]["mean"]
        r_f = m_v["ridge"]["average_forgetting_pct"]["mean"]
        print(f"  {m_k:<24} | Outer Final={o_p:>6.2f}% (F={o_f:>+6.2f}%) | Ridge Final={r_p:>6.2f}% (F={r_f:>+6.2f}%)")


if __name__ == "__main__":
    main()
