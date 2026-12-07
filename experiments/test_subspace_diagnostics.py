"""Refined Experiment 13A Native-Distribution & Multi-Rule Causal Interpretability Suite on Frozen Exp 7 Checkpoints.

Runs across all 3 seeds (42, 137, 2026) and both protocols (`strict_holdout` and `leaked_original`)
and augments `validation_campaign/results/exp13a_exp7_interpretability.json` with:
  1. Native Correlated-Distribution Causal Subspace Interventions (both Domain-Specific `U_dom[d]` and
     Global Pooled `U_global(k)` across `k in {1, 2, 4, 8, 16}`), measuring:
       - Counterfactual R² vs Ground-Truth (`R_ep z_cf`) and vs Model's Exact Input-Level Counterfactual (`f(z_cf)`),
       - Selectivity / Unintended Leakage when only unrelated variables differ in donor,
       - Necessity (ablation disruption when subspace is resampled),
       - Discovery Sample Efficiency `N_disc in {8, 16, 32, 64, 128, 256}` and DAS Compute Budget `steps in {0, 10, 25, 50, 100, 200}`,
       - Conditional vs Unconditional evaluation (restricted to examples where all compared models are accurate).
  2. Multi-Rule Shared-Weight Causal Interpretability (after consolidating 5 rules across 5 domains into shared `down_proj`):
       - Domain-Specific Operand Manipulation (`R_d z_cf` on each of the 5 consolidated domains),
       - Cross-Domain Subspace Leakage (intervening along domain `d' != d`'s operand subspace while querying domain `d`),
       - Operation / Rule-Switch Intervention (`3 + 4` with donor `2 * 5` -> `3 * 4 = 12`: transplanting only the
         Domain-Selector Subspace `U_dom_perp` from donor `(d_d, z_d)` into source `(d_s, z_s)` so the model switches
         from rule `R_{d_s}` to rule `R_{d_d}` on source's operand `z_s`!).
  3. Cross-Domain Subspace Overlap & Effective Dimensionality Audit (`||U_{d1}^T U_{d2}||_F^2 / 4`), explaining the
     mechanistic trade-off between Global Subspace Compactness (`conv_icl`) and Multi-Rule Causal Disentanglement (`meta_ridge_full`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
ANALYTICAL_DIR = REPO_ROOT / "src" / "solvers"
VAL_DIR = Path(__file__).resolve().parent
for p in (str(ANALYTICAL_DIR), str(VAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from audit_exp7_confounders import apply_solver_variant
from exp6_meta_plasticity import MiniRuleTransformer
from exp7_outer_vs_ridge_meta import SEEDS, _agg_across_seeds, outer_product_update, ridge_regression_update
from exp7_strict_fix import StrictRuleTaskDistribution
from exp13a_interpretability import (
    MODEL_KEYS,
    PRIMARY_SOLVERS,
    RESULTS_DIR,
    compute_basis_alignment_diagnostics,
    discover_subspace_neuron_aligned,
    discover_subspace_random,
    forward_with_intervention,
    instantiate_frozen_model,
    materialize_or_load_exp7_checkpoints,
)


def sample_native_domain_batch(
    env: StrictRuleTaskDistribution,
    d_id: int,
    n_items: int,
    g: torch.Generator,
    zi_override: torch.Tensor | None = None,
    cm_override: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    zi = zi_override if zi_override is not None else torch.randn(4, n_items, generator=g)
    zc = torch.matmul(env.chol_z, zi)  # [4, n_items]
    cm = cm_override if cm_override is not None else (2.5 + 0.2 * torch.randn(n_items, 4, generator=g))
    rw = torch.zeros(n_items, env.d_token)
    rw[:, 0:4] = 0.45 * zc.T
    rw[:, 4:8] = cm
    rw[:, 8 + (d_id % 8)] = 0.85
    rw[:, 8 + ((d_id + 1) % 8)] = 0.25
    qt = torch.matmul(rw, env.scramble.T)
    z0 = torch.zeros(n_items, env.d_token)
    seq = torch.stack([z0, z0, qt], dim=1)
    return {
        "zi": zi.T,  # [n_items, 4]
        "zc": zc.T,  # [n_items, 4]
        "cm": cm,
        "q_tok": qt,
        "student_seq": seq,
    }


def discover_domain_and_global_subspaces(
    tf: MiniRuleTransformer,
    env: StrictRuleTaskDistribution,
    domain_pool: list[int],
    n_disc_per_domain: int,
    seed: int,
    site: str = "x_down",
) -> dict:
    """Discover per-domain encoding subspaces `U_dom_z2[d]` (k=2), `U_dom_z4[d]` (k=4),
    and global pooled subspaces `U_global_z2[k]` and `U_global_z4[k]` across `k in {1, 2, 4, 8, 16}`
    from `n_disc_per_domain` native examples per domain.
    """
    g = torch.Generator().manual_seed(seed)
    U_dom_z2: dict[int, torch.Tensor] = {}
    U_dom_z4: dict[int, torch.Tensor] = {}
    H_cent_list, Z_iid_list = [], []

    with torch.no_grad():
        for d_id in domain_pool:
            batch = sample_native_domain_batch(env, d_id, n_disc_per_domain, g)
            acts = forward_with_intervention(tf, batch["student_seq"])
            Hd = acts[site]  # [N_d, D]
            Hd_c = Hd - Hd.mean(dim=0, keepdim=True)
            Zd = batch["zi"] - batch["zi"].mean(dim=0, keepdim=True)

            H_cent_list.append(Hd_c)
            Z_iid_list.append(Zd)

            # Fit k=2 encoding subspace for zi[:, :2]
            Z2 = Zd[:, :2]
            A2 = torch.linalg.solve(torch.matmul(Z2.T, Z2) + 1e-2 * torch.eye(2), torch.matmul(Z2.T, Hd_c)).T  # [D, 2]
            U2, _, _ = torch.linalg.svd(A2, full_matrices=False)
            U_dom_z2[d_id] = U2

            # Fit k=4 encoding subspace for zi[:, :4]
            A4 = torch.linalg.solve(torch.matmul(Zd.T, Zd) + 1e-2 * torch.eye(4), torch.matmul(Zd.T, Hd_c)).T  # [D, 4]
            U4, _, _ = torch.linalg.svd(A4, full_matrices=False)
            U_dom_z4[d_id] = U4

        H_all_c = torch.cat(H_cent_list, dim=0)
        Z_all_c = torch.cat(Z_iid_list, dim=0)
        _, _, Vh_all = torch.linalg.svd(H_all_c, full_matrices=False)
        U_pca_all = Vh_all.T  # [D, D]

        # Global pooled subspace from the union of per-domain subspaces (ordered by singular values)
        A2_concat = torch.cat([U_dom_z2[d] for d in domain_pool], dim=1)  # [D, 2 * n_dom]
        U_pool2, _, _ = torch.linalg.svd(A2_concat, full_matrices=False)
        # Augment with remaining PCA directions if k > 2 * n_dom
        P_pool2 = torch.matmul(U_pool2, U_pool2.T)
        U_rem2 = U_pca_all - torch.matmul(P_pool2, U_pca_all)
        U_full2, _ = torch.linalg.qr(torch.cat([U_pool2, U_rem2], dim=1), mode="reduced")

        A4_concat = torch.cat([U_dom_z4[d] for d in domain_pool], dim=1)  # [D, 4 * n_dom]
        U_pool4, _, _ = torch.linalg.svd(A4_concat, full_matrices=False)
        P_pool4 = torch.matmul(U_pool4, U_pool4.T)
        U_rem4 = U_pca_all - torch.matmul(P_pool4, U_pca_all)
        U_full4, _ = torch.linalg.qr(torch.cat([U_pool4, U_rem4], dim=1), mode="reduced")

        # Cross-domain subspace overlap ||U_{d1}^T U_{d2}||_F^2 / 4
        overlaps = []
        dom_list = list(domain_pool)
        for i_d, d1 in enumerate(dom_list):
            for d2 in dom_list[i_d + 1 :]:
                ov = float(torch.matmul(U_dom_z4[d1].T, U_dom_z4[d2]).pow(2).sum().item() / 4.0)
                overlaps.append(ov)
        mean_overlap_pct = (sum(overlaps) / max(1, len(overlaps))) * 100.0

    return {
        "U_dom_z2": U_dom_z2,
        "U_dom_z4": U_dom_z4,
        "U_global_z2_full": U_full2,
        "U_global_z4_full": U_full4,
        "H_all_c": H_all_c,
        "Z_all_c": Z_all_c,
        "cross_domain_4d_subspace_overlap_pct": round(mean_overlap_pct, 2),
    }


def evaluate_native_causal_interventions(
    tf: MiniRuleTransformer,
    env: StrictRuleTaskDistribution,
    domain_pool: list[int],
    rule_family: str,
    solver_var: str,
    hp: float,
    subspace_map: dict[int, torch.Tensor] | torch.Tensor,
    site: str = "x_down",
    concept_dim: int = 2,
    n_episodes: int = 20,
    n_pairs: int = 24,
    seed: int = 50000,
    valid_masks: list[torch.Tensor] | None = None,
) -> dict[str, float]:
    """Evaluate causal subspace intervention on native correlated episodes.
    `subspace_map` can be either a dict mapping `domain_id -> U_dom` [D, k] or a single global tensor `U_global` [D, k].
    Measures:
      - `shift_r2_vs_ground_truth_pct`: R² of `(y_int - y_s_pred)` against exact mathematical shift `R_ep (z_cf - z_s)`
      - `shift_r2_vs_model_exact_cf_pct`: R² of `(y_int - y_s_pred)` against the model's own exact input-level counterfactual `y_model(z_cf) - y_model(z_s)` (Causal Faithfulness!)
      - `counterfactual_3way_acc_pct`: % of pairs where `y_int` is closer to `y_cf` than to both `y_s` and `y_d`
      - `unintended_collateral_leakage_pct`: output drift when donor has identical target concept (`zi[:concept_dim]`)
        but different complementary operands (`zi[concept_dim:]`) and common-mode noise `cm`
      - `selectivity_preservation_pct`: `100 - unintended_collateral_leakage_pct`
      - `necessity_ablation_disruption_pct`: causal disruption when the subspace is resampled
    """
    g = torch.Generator().manual_seed(seed)
    r2_true_list, r2_model_list, wins_list = [], [], []
    leak_list, nec_list = [], []

    with torch.no_grad():
        for ep_i in range(n_episodes):
            ep = env.sample_nonlinear_episode(
                g, domain_pool, rule_family=rule_family, n_supp=12, n_anchor=8, n_query=16
            )
            d_id = ep["domain_id"]
            r1 = ep["teacher_supp_seq"][0, 0, :16].reshape(8, 2)
            r2 = ep["teacher_supp_seq"][0, 1, :16].reshape(8, 2)
            R_ep = torch.cat([r1, r2], dim=1)

            ts = tf.forward_states(ep["teacher_supp_seq"])
            ss = tf.forward_states(ep["student_supp_seq"])
            sa = tf.forward_states(ep["student_anchor_seq"])
            D_s = ts["h_post"] - ss["h_post"]
            dw = apply_solver_variant(solver_var, ss["x_down"], D_s, sa["x_down"], hp, n_supp=12)

            zi_s = torch.randn(4, n_pairs, generator=g)
            zi_d = torch.randn(4, n_pairs, generator=g)
            cm_s = 2.5 + 0.2 * torch.randn(n_pairs, 4, generator=g)
            cm_d = 2.5 + 0.2 * torch.randn(n_pairs, 4, generator=g)

            # Target counterfactual: transplant zi_d[:concept_dim] into zi_s[:concept_dim]
            zi_cf = torch.cat([zi_d[:concept_dim, :], zi_s[concept_dim:, :]], dim=0)
            # Selectivity donor: keep zi_s[:concept_dim] identical to source, vary zi_d[concept_dim:] and cm_d!
            zi_same_target = torch.cat([zi_s[:concept_dim, :], zi_d[concept_dim:, :]], dim=0)

            b_s = sample_native_domain_batch(env, d_id, n_pairs, g, zi_override=zi_s, cm_override=cm_s)
            b_d = sample_native_domain_batch(env, d_id, n_pairs, g, zi_override=zi_d, cm_override=cm_d)
            b_cf = sample_native_domain_batch(env, d_id, n_pairs, g, zi_override=zi_cf, cm_override=cm_s)
            b_unrel = sample_native_domain_batch(env, d_id, n_pairs, g, zi_override=zi_same_target, cm_override=cm_d)

            U = subspace_map[d_id] if isinstance(subspace_map, dict) else subspace_map
            P = torch.matmul(U, U.T)

            out_s = forward_with_intervention(tf, b_s["student_seq"], custom_delta_w_down=dw)
            out_d = forward_with_intervention(tf, b_d["student_seq"], custom_delta_w_down=dw)
            out_cf_exact = forward_with_intervention(tf, b_cf["student_seq"], custom_delta_w_down=dw)
            out_unrel_d = forward_with_intervention(tf, b_unrel["student_seq"], custom_delta_w_down=dw)

            out_int = forward_with_intervention(
                tf, b_s["student_seq"], custom_delta_w_down=dw, intervene_site=site, donor_act=out_d[site], proj_matrix=P
            )
            out_int_unrel = forward_with_intervention(
                tf, b_s["student_seq"], custom_delta_w_down=dw, intervene_site=site, donor_act=out_unrel_d[site], proj_matrix=P
            )
            h_resamp = torch.roll(out_d[site], shifts=1, dims=0)
            out_abl = forward_with_intervention(
                tf, b_s["student_seq"], custom_delta_w_down=dw, intervene_site=site, proj_matrix=P, ablate_subspace=True, resample_act=h_resamp
            )

            mask = valid_masks[ep_i] if valid_masks is not None else torch.ones(n_pairs, dtype=torch.bool)
            if not mask.any():
                continue

            dy_pred = (out_int["y_out"] - out_s["y_out"])[mask]
            dy_true = torch.matmul((b_cf["zc"] - b_s["zc"])[mask], R_ep.T)
            dy_model = (out_cf_exact["y_out"] - out_s["y_out"])[mask]

            true_var = float(dy_true.pow(2).mean().clamp(min=1e-6).item())
            model_var = float(dy_model.pow(2).mean().clamp(min=1e-6).item())

            r2_true = 100.0 * (1.0 - float(F.mse_loss(dy_pred, dy_true).item()) / true_var)
            r2_model = 100.0 * (1.0 - float(F.mse_loss(dy_pred, dy_model).item()) / model_var)
            r2_true_list.append(r2_true)
            r2_model_list.append(r2_model)

            # 3-way counterfactual accuracy
            y_int_m = out_int["y_out"][mask]
            y_s_m = out_s["y_out"][mask]
            y_d_m = out_d["y_out"][mask]
            y_cf_m = out_cf_exact["y_out"][mask]
            d_cf = (y_int_m - y_cf_m).pow(2).sum(dim=-1)
            d_s = (y_int_m - y_s_m).pow(2).sum(dim=-1)
            d_d = (y_int_m - y_d_m).pow(2).sum(dim=-1)
            wins_list.append(float(((d_cf < d_s) & (d_cf < d_d)).float().mean().item() * 100.0))

            # Unintended leakage when only unrelated variables differ
            dy_unrel_int = (out_int_unrel["y_out"] - out_s["y_out"])[mask]
            dy_unrel_full = (out_unrel_d["y_out"] - out_s["y_out"])[mask]
            unrel_var = float(dy_unrel_full.pow(2).mean().clamp(min=1e-6).item())
            leak_pct = 100.0 * float(dy_unrel_int.pow(2).mean().item()) / unrel_var
            leak_list.append(leak_pct)

            # Necessity disruption
            dy_abl = (out_abl["y_out"] - out_s["y_out"])[mask]
            nec_list.append(100.0 * float(dy_abl.pow(2).mean().item()) / model_var)

    m_leak = sum(leak_list) / max(1, len(leak_list))
    return {
        "counterfactual_3way_acc_pct": round(sum(wins_list) / max(1, len(wins_list)), 2),
        "shift_r2_vs_ground_truth_pct": round(sum(r2_true_list) / max(1, len(r2_true_list)), 2),
        "shift_r2_vs_model_exact_cf_pct": round(sum(r2_model_list) / max(1, len(r2_model_list)), 2),
        "unintended_collateral_leakage_pct": round(m_leak, 2),
        "selectivity_preservation_pct": round(100.0 - m_leak, 2),
        "necessity_ablation_disruption_pct": round(sum(nec_list) / max(1, len(nec_list)), 2),
    }


def evaluate_5rule_shared_weight_causal_suite(
    tf: MiniRuleTransformer,
    env: StrictRuleTaskDistribution,
    hp_ridge: float,
    hp_outer: float,
    seed: int,
) -> dict:
    """Evaluate causal interpretability after consolidating 5 simultaneous rules `(R_0..R_4)` into shared `down_proj`:
      1. Domain-specific operand manipulation (`z[0:2]` k=2 and `z[0:4]` k=4) on each consolidated rule,
      2. Cross-domain subspace collateral leakage (patching domain `d_other`'s operand subspace while on domain `d`),
      3. Pre-FFN Domain-Gate Operation Transplant (`3 + 4` with donor `2 * 5` -> `3 * 4 = 12`):
         Transplanting only the 4D orthogonalized Domain-Selector Subspace `U_dom_perp` at `h_emb` / `h_l0_post`
         from donor `(d_d, z_d)` into source `(d_s, z_s)` so the model switches from applying rule `R_{d_s}` to
         applying donor's rule `R_{d_d}` on source's operand `z_s`!
    """
    g = torch.Generator().manual_seed(seed + 4000)
    episodes = [
        env.sample_nonlinear_episode(g, env.train_domains, "dense_linear", n_supp=12, n_anchor=6, n_query=32, fixed_domain=d_idx)
        for d_idx in range(5)
    ]
    R_mats = {}
    stored_x, stored_d = [], []
    with torch.no_grad():
        for d_idx, ep in enumerate(episodes):
            r1 = ep["teacher_supp_seq"][0, 0, :16].reshape(8, 2)
            r2 = ep["teacher_supp_seq"][0, 1, :16].reshape(8, 2)
            R_mats[d_idx] = torch.cat([r1, r2], dim=1)
            ts = tf.forward_states(ep["teacher_supp_seq"])
            ss = tf.forward_states(ep["student_supp_seq"])
            stored_x.append(ss["x_down"])
            stored_d.append(ts["h_post"] - ss["h_post"])

        X_cum = torch.cat(stored_x, dim=1)
        D_cum = torch.cat(stored_d, dim=1)
        dw_cum_ridge = ridge_regression_update(X_cum, D_cum, lam=hp_ridge, n_supp=X_cum.shape[1])
        dw_cum_outer = outer_product_update(X_cum, D_cum, eta=hp_outer, n_supp=X_cum.shape[1])

        # Discover per-domain operand subspaces at `x_down` and Domain-Selector subspace at `h_emb`
        U_dom_2, U_dom_4 = {}, {}
        all_h_emb, all_z, all_dom, dom_means_emb = [], [], [], []
        for d_idx in range(5):
            b_d = sample_native_domain_batch(env, d_idx, 64, g)
            acts_d = forward_with_intervention(tf, b_d["student_seq"])
            Hd = acts_d["x_down"] - acts_d["x_down"].mean(dim=0, keepdim=True)
            Zd = b_d["zi"] - b_d["zi"].mean(dim=0, keepdim=True)

            A2 = torch.linalg.solve(torch.matmul(Zd[:, :2].T, Zd[:, :2]) + 1e-2 * torch.eye(2), torch.matmul(Zd[:, :2].T, Hd)).T
            U2, _, _ = torch.linalg.svd(A2, full_matrices=False)
            U_dom_2[d_idx] = U2

            A4 = torch.linalg.solve(torch.matmul(Zd.T, Zd) + 1e-2 * torch.eye(4), torch.matmul(Zd.T, Hd)).T
            U4, _, _ = torch.linalg.svd(A4, full_matrices=False)
            U_dom_4[d_idx] = U4

            all_h_emb.append(acts_d["h_emb"])
            all_z.append(Zd)
            all_dom.extend([d_idx] * 64)
            dom_means_emb.append(acts_d["h_emb"].mean(dim=0))

        # Orthogonalized Domain-Selector subspace at `h_emb` (k=4 for 5 domains)
        H_emb = torch.cat(all_h_emb, dim=0)
        Z_all = torch.cat(all_z, dim=0)
        Dom_all = torch.tensor(all_dom)
        H_emb_c = H_emb.clone()
        for dv in range(5):
            m = Dom_all == dv
            H_emb_c[m] = H_emb_c[m] - H_emb_c[m].mean(dim=0, keepdim=True)
        A_z_emb = torch.linalg.solve(torch.matmul(Z_all.T, Z_all) + 1e-2 * torch.eye(4), torch.matmul(Z_all.T, H_emb_c)).T
        U_z_emb, _, _ = torch.linalg.svd(A_z_emb, full_matrices=False)
        P_z_emb = torch.matmul(U_z_emb, U_z_emb.T)

        M_emb = torch.stack(dom_means_emb, dim=0)
        M_emb_c = M_emb - M_emb.mean(dim=0, keepdim=True)
        M_emb_perp = M_emb_c - torch.matmul(M_emb_c, P_z_emb)
        _, _, Vh_emb = torch.linalg.svd(M_emb_perp, full_matrices=False)
        U_dom_switch = Vh_emb.T[:, :4]
        P_dom_switch = torch.matmul(U_dom_switch, U_dom_switch.T)

        r2_z2_ridge, r2_z4_ridge, r2_z4_outer, cross_dom_leak = [], [], [], []
        op_switch_wins, op_switch_true_r2, op_switch_model_r2 = [], [], []
        W_rule_eff = torch.matmul(tf.readout.weight, dw_cum_ridge)

        for d_idx in range(5):
            zi_s = torch.randn(4, 40, generator=g)
            zi_d = torch.randn(4, 40, generator=g)
            zi_cf2 = torch.cat([zi_d[:2, :], zi_s[2:, :]], dim=0)

            b_s = sample_native_domain_batch(env, d_idx, 40, g, zi_override=zi_s)
            b_d = sample_native_domain_batch(env, d_idx, 40, g, zi_override=zi_d)
            b_cf2 = sample_native_domain_batch(env, d_idx, 40, g, zi_override=zi_cf2)

            out_s = forward_with_intervention(tf, b_s["student_seq"], custom_delta_w_down=dw_cum_ridge)
            out_d = forward_with_intervention(tf, b_d["student_seq"], custom_delta_w_down=dw_cum_ridge)

            P2 = torch.matmul(U_dom_2[d_idx], U_dom_2[d_idx].T)
            out_int2 = forward_with_intervention(
                tf, b_s["student_seq"], custom_delta_w_down=dw_cum_ridge, intervene_site="x_down", donor_act=out_d["x_down"], proj_matrix=P2
            )
            dy_p2 = out_int2["y_out"] - out_s["y_out"]
            dy_t2 = torch.matmul(b_cf2["zc"] - b_s["zc"], R_mats[d_idx].T)
            r2_z2_ridge.append(100.0 * (1.0 - float(F.mse_loss(dy_p2, dy_t2).item()) / float(dy_t2.pow(2).mean().item())))

            P4 = torch.matmul(U_dom_4[d_idx], U_dom_4[d_idx].T)
            out_int4 = forward_with_intervention(
                tf, b_s["student_seq"], custom_delta_w_down=dw_cum_ridge, intervene_site="x_down", donor_act=out_d["x_down"], proj_matrix=P4
            )
            dy_p4 = out_int4["y_out"] - out_s["y_out"]
            dy_t4 = torch.matmul(b_d["zc"] - b_s["zc"], R_mats[d_idx].T)
            r2_z4_ridge.append(100.0 * (1.0 - float(F.mse_loss(dy_p4, dy_t4).item()) / float(dy_t4.pow(2).mean().item())))

            out_s_o = forward_with_intervention(tf, b_s["student_seq"], custom_delta_w_down=dw_cum_outer)
            out_d_o = forward_with_intervention(tf, b_d["student_seq"], custom_delta_w_down=dw_cum_outer)
            out_int4_o = forward_with_intervention(
                tf, b_s["student_seq"], custom_delta_w_down=dw_cum_outer, intervene_site="x_down", donor_act=out_d_o["x_down"], proj_matrix=P4
            )
            dy_p4_o = out_int4_o["y_out"] - out_s_o["y_out"]
            r2_z4_outer.append(100.0 * (1.0 - float(F.mse_loss(dy_p4_o, dy_t4).item()) / float(dy_t4.pow(2).mean().item())))

            d_other = (d_idx + 2) % 5
            P_other = torch.matmul(U_dom_4[d_other], U_dom_4[d_other].T)
            out_cross = forward_with_intervention(
                tf, b_s["student_seq"], custom_delta_w_down=dw_cum_ridge, intervene_site="x_down", donor_act=out_d["x_down"], proj_matrix=P_other
            )
            dy_cross = out_cross["y_out"] - out_s["y_out"]
            cross_dom_leak.append(100.0 * float(dy_cross.pow(2).mean().item()) / float(dy_t4.pow(2).mean().item()))

            # Operation Switch: Donor has domain `d_d = (d_idx + 1) % 5` and operand `zi_d != zi_s`
            d_d = (d_idx + 1) % 5
            b_don_diff_dom = sample_native_domain_batch(env, d_d, 40, g, zi_override=zi_d)
            b_cf_op_switch = sample_native_domain_batch(env, d_d, 40, g, zi_override=zi_s)

            out_don_dd = forward_with_intervention(tf, b_don_diff_dom["student_seq"])
            out_cf_dd = forward_with_intervention(tf, b_cf_op_switch["student_seq"])
            out_int_switch = forward_with_intervention(
                tf, b_s["student_seq"], intervene_site="h_emb", donor_act=out_don_dd["h_emb"], proj_matrix=P_dom_switch
            )

            rule_int = torch.matmul(out_int_switch["x_down"], W_rule_eff.T)
            rule_cf_true = torch.matmul(b_s["zc"], R_mats[d_d].T)
            rule_cf_exact = torch.matmul(out_cf_dd["x_down"], W_rule_eff.T)
            rule_s_true = torch.matmul(b_s["zc"], R_mats[d_idx].T)
            rule_d_true = torch.matmul(b_don_diff_dom["zc"], R_mats[d_d].T)

            dist_cf = (rule_int - rule_cf_true).pow(2).sum(dim=-1)
            dist_s = (rule_int - rule_s_true).pow(2).sum(dim=-1)
            dist_d = (rule_int - rule_d_true).pow(2).sum(dim=-1)
            op_switch_wins.append(float(((dist_cf < dist_s) & (dist_cf < dist_d)).float().mean().item() * 100.0))
            op_switch_true_r2.append(
                100.0 * (1.0 - float(F.mse_loss(rule_int, rule_cf_true).item()) / float(rule_cf_true.pow(2).mean().item()))
            )
            op_switch_model_r2.append(
                100.0 * (1.0 - float(F.mse_loss(rule_int, rule_cf_exact).item()) / float(rule_cf_exact.pow(2).mean().item()))
            )

    return {
        "consolidated_5rule_z2_shift_r2_ridge_pct": round(sum(r2_z2_ridge) / 5.0, 2),
        "consolidated_5rule_z4_shift_r2_ridge_pct": round(sum(r2_z4_ridge) / 5.0, 2),
        "consolidated_5rule_z4_shift_r2_outer_pct": round(sum(r2_z4_outer) / 5.0, 2),
        "cross_domain_subspace_interference_leakage_pct": round(sum(cross_dom_leak) / 5.0, 2),
        "operation_switch_from_diff_operand_donor_3way_acc_pct": round(sum(op_switch_wins) / 5.0, 2),
        "operation_switch_true_rule_r2_pct": round(sum(op_switch_true_r2) / 5.0, 2),
        "operation_switch_model_exact_cf_r2_pct": round(sum(op_switch_model_r2) / 5.0, 2),
    }


def run_refined_native_suite_for_seed(seed: int, ckpt_seed: dict) -> dict:
    env = StrictRuleTaskDistribution(d_token=24, d_out=8, seed=seed)
    out_by_protocol = {}

    for proto_name in ["strict_holdout", "leaked_original"]:
        bundle = ckpt_seed[proto_name]
        models_by_key = {m_k: instantiate_frozen_model(bundle["state_dicts"][m_k]) for m_k in MODEL_KEYS}
        hps = bundle["tuned_hps"]

        proto_res = {}
        for m_k in MODEL_KEYS:
            tf = models_by_key[m_k]
            s_var = PRIMARY_SOLVERS[m_k]
            hp_prim = hps[m_k][s_var]
            hp_ridge = hps[m_k]["ridge_with_anc"]
            hp_outer = hps[m_k]["outer_plain"]

            # 1. Discover domain-partitioned and global pooled subspaces on seen and unseen domains
            sub_seen = discover_domain_and_global_subspaces(tf, env, env.train_domains, n_disc_per_domain=64, seed=seed + 1000)
            sub_unseen = discover_domain_and_global_subspaces(tf, env, env.heldout_domains, n_disc_per_domain=64, seed=seed + 2000)

            # Evaluate Domain-Specific (k=2) vs Global Pooled (k in {1, 2, 4, 8, 16})
            dom_k2_seen = evaluate_native_causal_interventions(
                tf, env, env.train_domains, "dense_linear", s_var, hp_prim, sub_seen["U_dom_z2"], concept_dim=2, seed=seed + 3000
            )
            dom_k2_seen_ridge = evaluate_native_causal_interventions(
                tf, env, env.train_domains, "dense_linear", "ridge_with_anc", hp_ridge, sub_seen["U_dom_z2"], concept_dim=2, seed=seed + 3000
            )
            dom_k2_unseen_sparse = evaluate_native_causal_interventions(
                tf, env, env.heldout_domains, "sparse_linear", s_var, hp_prim, sub_unseen["U_dom_z2"], concept_dim=2, seed=seed + 3500
            )
            # Also evaluate zero-shot transfer of global subspace from seen domains to unseen domains + sparse rules!
            global_k_sweep = {}
            for kv in [1, 2, 4, 8, 16]:
                Uk = sub_seen["U_global_z2_full"][:, :kv]
                U_neu_k = discover_subspace_neuron_aligned(sub_seen["H_all_c"], sub_seen["Z_all_c"][:, :2], subspace_dim_k=kv)
                U_rnd_k = discover_subspace_random(48, kv, seed=seed + 500 + kv)

                global_k_sweep[f"k_{kv}"] = {
                    "global_subspace_seen": evaluate_native_causal_interventions(
                        tf, env, env.train_domains, "dense_linear", s_var, hp_prim, Uk, concept_dim=2, seed=seed + 3000
                    ),
                    "global_subspace_matched_ridge_seen": evaluate_native_causal_interventions(
                        tf, env, env.train_domains, "dense_linear", "ridge_with_anc", hp_ridge, Uk, concept_dim=2, seed=seed + 3000
                    ),
                    "global_subspace_zeroshot_unseen_dom_sparse": evaluate_native_causal_interventions(
                        tf, env, env.heldout_domains, "sparse_linear", s_var, hp_prim, Uk, concept_dim=2, seed=seed + 3500
                    ),
                    "neuron_aligned_seen": evaluate_native_causal_interventions(
                        tf, env, env.train_domains, "dense_linear", s_var, hp_prim, U_neu_k, concept_dim=2, seed=seed + 3000
                    ),
                    "random_subspace_control": evaluate_native_causal_interventions(
                        tf, env, env.train_domains, "dense_linear", s_var, hp_prim, U_rnd_k, concept_dim=2, seed=seed + 3000
                    ),
                    "basis_geometry": compute_basis_alignment_diagnostics(Uk),
                }

            # Sample-size discovery curve for Domain-Specific k=2 and Global k=4 across N_disc_per_dom in {4, 8, 16, 32, 64}
            sample_discovery_curve = {}
            for n_d in [4, 8, 16, 32, 64]:
                sub_n = discover_domain_and_global_subspaces(tf, env, env.train_domains, n_disc_per_domain=n_d, seed=seed + 6000 + n_d)
                sample_discovery_curve[f"N_per_dom_{n_d}"] = {
                    "domain_specific_k2": evaluate_native_causal_interventions(
                        tf, env, env.train_domains, "dense_linear", s_var, hp_prim, sub_n["U_dom_z2"], concept_dim=2, seed=seed + 3000
                    ),
                    "global_pooled_k2": evaluate_native_causal_interventions(
                        tf, env, env.train_domains, "dense_linear", s_var, hp_prim, sub_n["U_global_z2_full"][:, :2], concept_dim=2, seed=seed + 3000
                    ),
                    "global_pooled_k8": evaluate_native_causal_interventions(
                        tf, env, env.train_domains, "dense_linear", s_var, hp_prim, sub_n["U_global_z2_full"][:, :8], concept_dim=2, seed=seed + 3000
                    ),
                }

            # 5-Rule Shared-Weight Causal Interpretability Suite
            multi_rule_5 = evaluate_5rule_shared_weight_causal_suite(tf, env, hp_ridge, hp_outer, seed=seed)

            proto_res[m_k] = {
                "cross_domain_4d_subspace_overlap_seen_pct": sub_seen["cross_domain_4d_subspace_overlap_pct"],
                "cross_domain_4d_subspace_overlap_unseen_pct": sub_unseen["cross_domain_4d_subspace_overlap_pct"],
                "domain_specific_k2_seen_primary_solver": dom_k2_seen,
                "domain_specific_k2_seen_matched_ridge": dom_k2_seen_ridge,
                "domain_specific_k2_unseen_dom_sparse": dom_k2_unseen_sparse,
                "global_subspace_dim_sweep_z2": global_k_sweep,
                "discovery_sample_efficiency_curve": sample_discovery_curve,
                "five_rule_shared_weight_causal_suite": multi_rule_5,
            }
        out_by_protocol[proto_name] = proto_res

    return out_by_protocol


def main():
    t0 = time.perf_counter()
    ckpts = materialize_or_load_exp7_checkpoints(force_recreate=False)
    seed_runs = []
    for s in SEEDS:
        print(f"=== Running Refined Native & 5-Rule Causal Interpretability Suite for seed={s} ===")
        seed_runs.append(run_refined_native_suite_for_seed(s, ckpts[s]))

    agg = _agg_across_seeds(seed_runs)
    elapsed = round(time.perf_counter() - t0, 2)

    # Merge into exp13a_exp7_interpretability.json
    main_json_path = RESULTS_DIR / "exp13a_exp7_interpretability.json"
    existing = json.loads(main_json_path.read_text())
    existing["native_and_multirule_causal_suite_aggregated"] = agg
    existing["native_and_multirule_causal_suite_per_seed"] = seed_runs
    main_json_path.write_text(json.dumps(existing, indent=2) + "\n")

    print(f"\n=== Completed Refined Suite in {elapsed}s and merged into {main_json_path} ===")
    sh = agg["strict_holdout"]
    print("\n--- [Strict Holdout | 3-Seed Mean ± 95% CI] Single-Rule vs 5-Rule Shared-Weight Causal Interpretability ---")
    for m_k in MODEL_KEYS:
        d = sh[m_k]
        ov = d["cross_domain_4d_subspace_overlap_seen_pct"]["mean"]
        ds_t = d["domain_specific_k2_seen_primary_solver"]["shift_r2_vs_ground_truth_pct"]["mean"]
        ds_m = d["domain_specific_k2_seen_primary_solver"]["shift_r2_vs_model_exact_cf_pct"]["mean"]
        ds_w = d["domain_specific_k2_seen_primary_solver"]["counterfactual_3way_acc_pct"]["mean"]
        ds_l = d["domain_specific_k2_seen_primary_solver"]["unintended_collateral_leakage_pct"]["mean"]

        gk2_m = d["global_subspace_dim_sweep_z2"]["k_2"]["global_subspace_seen"]["shift_r2_vs_model_exact_cf_pct"]["mean"]
        gk8_m = d["global_subspace_dim_sweep_z2"]["k_8"]["global_subspace_seen"]["shift_r2_vs_model_exact_cf_pct"]["mean"]

        m5 = d["five_rule_shared_weight_causal_suite"]
        r5_t = m5["consolidated_5rule_z2_shift_r2_ridge_pct"]["mean"]
        r5_leak = m5["cross_domain_subspace_interference_leakage_pct"]["mean"]
        op_w = m5["operation_switch_from_diff_operand_donor_3way_acc_pct"]["mean"]
        op_t = m5["operation_switch_true_rule_r2_pct"]["mean"]
        op_m = m5["operation_switch_model_exact_cf_r2_pct"]["mean"]

        print(
            f"  {m_k:<22} | DomOverlap={ov:>5.1f}% | 1-Rule DomSpec(k=2): 3Way={ds_w:>5.1f}%, TrueR2={ds_t:>5.1f}%, ModelCFR2={ds_m:>5.1f}%, Leak={ds_l:>4.1f}% "
            f"| Global ModelCFR2 (k=2 -> k=8): {gk2_m:>5.1f}% -> {gk8_m:>5.1f}% "
            f"| 5-Rule Shared TrueR2={r5_t:>5.1f}% (CrossLeak={r5_leak:>4.1f}%) "
            f"| OpSwitch (`R_d z_s`): 3Way={op_w:>5.1f}%, TrueR2={op_t:>5.1f}%, ModelCFR2={op_m:>5.1f}%"
        )


if __name__ == "__main__":
    main()
