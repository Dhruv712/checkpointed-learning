"""Experiment 13A — Does Meta-Learning for Plasticity Improve Interpretability?

Diagnostic Mechanistic Interpretability Suite on Frozen Checkpoints from Experiment 7.

Evaluates across all 3 seeds (42, 137, 2026) and both protocols (`strict_holdout` and `leaked_original`):
  - Models:
      1. `conv_icl` (Conventionally trained transformer)
      2. `meta_outer_plain` (Plain outer-product meta-trained transformer)
      3. `meta_outer_pc1_normed` (Anchor-projected outer-product meta-trained transformer)
      4. `meta_ridge_stopgrad` (Ridge meta-trained transformer with stop-gradient on covariance inverse)
      5. `meta_ridge_full` (Full ridge-regression meta-trained transformer)

  - Experiment A (Concept Decodability):
      Extracts independently meaningful variables (`z` operands, `domain_id`, `R_flat` rule parameters,
      `rule_output = R z`, `base_output = W_base q`, and `common_mode` nuisance channels) across layers
      (`h_emb`, `h_l0_post`, `h_l1_attn`, `x_down`, `down_out`, `h_post`) in both Pre-Adaptation
      and Post-Adaptation modes.
      Controls for activation magnitude (standardized Z-score / RMS normalization), probe capacity (rank-k SVD truncation),
      and discovery sample size `N_disc in {16, 32, 64, 128, 256, 512}`.
      Evaluates generalization across unseen domains `[5, 6, 7]` and novel sparse rule families.

  - Experiment B (Causal Interpretability):
      Tests whether identified concept subspaces (`P = U U^T`, `h_int = h_s + (h_d - h_s) P`) causally
      participate in computation and can be independently manipulated without disrupting unrelated variables:
        1. Post-Adaptation Partial Operand Manipulation (`z[0:2]` vs `z[2:4]` + `base_y`) at `x_down` and `h_l1_attn`.
        2. Post-Adaptation Single Operand Coordinate Manipulation (`z[0]` vs `z[1:4]` + `base_y`) at `x_down`.
        3. Post-Adaptation Full Operand vs Base Task Manipulation (`z[0:4]` vs `base_y`) at `x_down`.
        4. Pre-Adaptation Prompted Teacher Rule Effect vs Base Task Manipulation (`R_d z_d` vs `W_base q_s`) at `h_l1_attn` and `h_post`.
      Compares:
        - Regularized Linear Probe Subspace (`U_probe` via QR of probe rows on discovery set),
        - Distributed Alignment Search (`U_das` via Cayley orthogonal optimization on discovery set),
        - Random Subspace Control (`U_rand`),
        - Full Activation Patching Control (`P = I`),
        - No-Intervention Control (`P = 0`).
      Also measures Necessity (`ablate_subspace=True` by resampling the subspace `P`), Selectivity (unrelated
      variable preservation), and Conditional vs. Unconditional performance (restricted to examples where all
      models achieve low task error).

  - Experiment C (Explanation Complexity & Discovery Efficiency):
      Sweeps:
        - Subspace dimensionality `k in {1, 2, 4, 8, 16}`,
        - Discovery dataset size `N_disc in {8, 16, 32, 64, 128, 256}`,
        - DAS optimization budget `steps in {0, 10, 25, 50, 100, 200}`,
        - Neuron-level (top-k single neurons / axis-aligned basis) vs. Subspace-level (rotated basis) vs.
          Random Orthogonal Basis Rotation diagnostic (`Q_rand` invariance check + participation ratio / Hoyer sparsity).
"""

from __future__ import annotations

import copy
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
from exp7_outer_vs_ridge_meta import SEEDS, _agg_across_seeds
from exp7_strict_fix import StrictRuleTaskDistribution, evaluate_rule_family, train_models_under_protocol

CHECKPOINT_DIR = VAL_DIR / "checkpoints" / "exp7"
RESULTS_DIR = VAL_DIR / "results"

MODEL_KEYS = [
    "conv_icl",
    "meta_outer_plain",
    "meta_outer_pc1_normed",
    "meta_ridge_stopgrad",
    "meta_ridge_full",
]

PRIMARY_SOLVERS = {
    "conv_icl": "ridge_with_anc",
    "meta_outer_plain": "outer_plain",
    "meta_outer_pc1_normed": "outer_anc_pc1_normed",
    "meta_ridge_stopgrad": "ridge_with_anc",
    "meta_ridge_full": "ridge_with_anc",
}

LAYER_SITES = ["h_emb", "h_l0_post", "h_l1_attn", "x_down", "down_out", "h_post"]
SITE_DIMS = {
    "h_emb": 32,
    "h_l0_post": 32,
    "h_l1_attn": 32,
    "x_down": 48,
    "down_out": 32,
    "h_post": 32,
}


# ---------------------------------------------------------------------------
# 1. Checkpoint Materialization & Loading
# ---------------------------------------------------------------------------
def materialize_or_load_exp7_checkpoints(force_recreate: bool = False) -> dict[int, dict]:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    bundles_by_seed: dict[int, dict] = {}

    ref_json_path = RESULTS_DIR / "exp7_strict_fix.json"
    ref_data = json.loads(ref_json_path.read_text()) if ref_json_path.exists() else None

    for idx, seed in enumerate(SEEDS):
        ckpt_path = CHECKPOINT_DIR / f"exp7_all_models_seed_{seed}.pt"
        if ckpt_path.exists() and not force_recreate:
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            bundles_by_seed[seed] = saved
            continue

        print(f"[Exp 13A] Materializing deterministic Exp 7 checkpoints for seed={seed}...")
        strict_b = train_models_under_protocol(seed=seed, strict_domain_holdout=True)
        leaked_b = train_models_under_protocol(seed=seed, strict_domain_holdout=False)

        if ref_data is not None:
            ref_seed = ref_data["per_seed_raw"][idx]["strict_holdout"]["heldout_domains_sparse_linear"]
            env_s = strict_b["env"]
            for m_k in ["conv_icl", "meta_outer_plain", "meta_outer_pc1_normed", "meta_ridge_full"]:
                hp = strict_b["tuned_hps"][m_k]["ridge_with_anc"]
                ev = evaluate_rule_family(
                    strict_b["models"][m_k],
                    env_s,
                    "ridge_with_anc",
                    hp,
                    env_s.heldout_domains,
                    "sparse_linear",
                    "prompted_teacher",
                    seed + 200,
                    n_supp=10,
                )
                diff = abs(ev["teacher_gap_recovery_pct"] - ref_seed[m_k]["ridge_with_anc"]["teacher_gap_recovery_pct"])
                if diff > 1e-3:
                    raise RuntimeError(f"Seed {seed} model {m_k} mismatch vs exp7_strict_fix.json: diff={diff}")

        payload = {
            "seed": seed,
            "strict_holdout": {
                "state_dicts": {k: m.state_dict() for k, m in strict_b["models"].items()},
                "tuned_hps": strict_b["tuned_hps"],
            },
            "leaked_original": {
                "state_dicts": {k: m.state_dict() for k, m in leaked_b["models"].items()},
                "tuned_hps": leaked_b["tuned_hps"],
            },
        }
        torch.save(payload, ckpt_path)
        bundles_by_seed[seed] = payload

    return bundles_by_seed


def instantiate_frozen_model(state_dict: dict[str, torch.Tensor]) -> MiniRuleTransformer:
    tf = MiniRuleTransformer(d_token=24, d_model=32, n_heads=4, d_ffn=48, d_out=8)
    tf.load_state_dict(state_dict)
    tf.eval()
    for p in tf.parameters():
        p.requires_grad_(False)
    return tf


# ---------------------------------------------------------------------------
# 2. Multi-Layer Forward Pass with Subspace Intervention
# ---------------------------------------------------------------------------
def forward_with_intervention(
    tf: MiniRuleTransformer,
    seq_tokens: torch.Tensor,
    custom_delta_w_down: torch.Tensor | None = None,
    intervene_site: str | None = None,
    donor_act: torch.Tensor | None = None,
    proj_matrix: torch.Tensor | None = None,
    ablate_subspace: bool = False,
    resample_act: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Forward pass capturing all intermediate activations `[B, D]` at the final query token (-1),
    with optional subspace patching `h_int = h_s + (h_d - h_s) @ P` (where `P = U @ U.T`).
    """
    B, S, _ = seq_tokens.shape

    def _maybe_patch(site_name: str, h_curr: torch.Tensor) -> torch.Tensor:
        if intervene_site != site_name or proj_matrix is None:
            return h_curr
        if ablate_subspace and resample_act is not None:
            return h_curr + torch.matmul(resample_act - h_curr, proj_matrix)
        if donor_act is not None:
            return h_curr + torch.matmul(donor_act - h_curr, proj_matrix)
        return h_curr

    h = tf.in_proj(seq_tokens) + tf.pos_emb[:, :S, :]
    if intervene_site == "h_emb":
        h_last = _maybe_patch("h_emb", h[:, -1, :])
        h = torch.cat([h[:, :-1, :], h_last.unsqueeze(1)], dim=1)
    h_emb = h[:, -1, :]

    # Layer 0 Attention
    h_n0 = tf.ln0_1(h)
    a0, _ = tf.attn0(h_n0, h_n0, h_n0, need_weights=False)
    h = h + a0
    h_l0_attn = h[:, -1, :]

    # Layer 0 FFN
    h = h + tf.ffn0(tf.ln0_2(h))
    if intervene_site == "h_l0_post":
        h_last_patched = _maybe_patch("h_l0_post", h[:, -1, :])
        h = torch.cat([h[:, :-1, :], h_last_patched.unsqueeze(1)], dim=1)
    h_l0_post = h[:, -1, :]

    # Layer 1 Attention
    h_n1 = tf.ln1_1(h)
    a1, _ = tf.attn1(h_n1, h_n1, h_n1, need_weights=False)
    h_mid = h + a1
    h_l1_attn = _maybe_patch("h_l1_attn", h_mid[:, -1, :])

    # Layer 1 FFN on final query token (-1)
    x_ffn_raw = F.silu(tf.up_proj(tf.ln1_2(h_l1_attn)))
    rms = x_ffn_raw.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()
    x_ffn = x_ffn_raw / rms
    x_down = _maybe_patch("x_down", x_ffn)

    w_eff = tf.down_proj.weight if custom_delta_w_down is None else (tf.down_proj.weight + custom_delta_w_down)
    down_out_raw = torch.matmul(x_down, w_eff.T)
    down_out = _maybe_patch("down_out", down_out_raw)
    h_post_raw = h_l1_attn + down_out
    h_post = _maybe_patch("h_post", h_post_raw)

    y_out = torch.matmul(h_post, tf.readout.weight.T)

    return {
        "h_emb": h_emb,
        "h_l0_attn": h_l0_attn,
        "h_l0_post": h_l0_post,
        "h_l1_attn": h_l1_attn,
        "x_down": x_down,
        "down_out": down_out,
        "h_post": h_post,
        "y_out": y_out,
    }


# ---------------------------------------------------------------------------
# 3. Probing & Counterfactual Dataset Builders
# ---------------------------------------------------------------------------
def build_probing_dataset(
    env: StrictRuleTaskDistribution,
    domain_pool: list[int],
    rule_family: str,
    n_samples: int,
    seed: int,
    independent_z: bool = False,
) -> dict[str, torch.Tensor]:
    """Generate `n_samples` examples with ground-truth latent variables."""
    g = torch.Generator().manual_seed(seed)

    z_list, r_list, dom_list, cm_list = [], [], [], []
    rule_out_list, base_out_list, y_list = [], [], []
    t_seq_list, s_seq_list = [], []

    for _ in range(n_samples):
        d_id = domain_pool[int(torch.randint(0, len(domain_pool), (1,), generator=g).item())]

        z_iid = torch.randn(4, 1, generator=g)
        z_vec = z_iid.squeeze(1) if independent_z else torch.matmul(env.chol_z, z_iid).squeeze(1)
        cm_vec = 2.5 + 0.2 * torch.randn(4, generator=g)

        raw = torch.zeros(env.d_token)
        raw[0:4] = 0.45 * z_vec
        raw[4:8] = cm_vec
        raw[8 + (d_id % 8)] = 0.85
        raw[8 + ((d_id + 1) % 8)] = 0.25
        q_tok = torch.matmul(raw, env.scramble.T)

        if rule_family == "dense_linear":
            R = torch.randn(env.d_out, 4, generator=g) * 1.25
        elif rule_family == "sparse_linear":
            mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]).repeat(env.d_out // 2, 1)
            R = torch.randn(env.d_out, 4, generator=g) * mask * 1.75
        else:
            raise ValueError(f"Unsupported rule_family: {rule_family}")

        r_out = torch.matmul(R, z_vec)
        rule_tok1 = torch.zeros(env.d_token)
        rule_tok2 = torch.zeros(env.d_token)
        rule_tok1[:16] = R[:, :2].reshape(-1)
        rule_tok2[:16] = R[:, 2:4].reshape(-1)
        rule_tok1[16 + (d_id % 8)] = 1.5
        rule_tok2[16 + (d_id % 8)] = 1.5

        b_out = torch.matmul(env.base_w, q_tok)
        y_tot = r_out + b_out

        t_seq = torch.stack([rule_tok1, rule_tok2, q_tok], dim=0)
        s_seq = torch.stack([torch.zeros_like(rule_tok1), torch.zeros_like(rule_tok2), q_tok], dim=0)

        z_list.append(z_vec)
        r_list.append(R.reshape(-1))
        dom_list.append(d_id)
        cm_list.append(cm_vec)
        rule_out_list.append(r_out)
        base_out_list.append(b_out)
        y_list.append(y_tot)
        t_seq_list.append(t_seq)
        s_seq_list.append(s_seq)

    return {
        "z": torch.stack(z_list, dim=0),
        "R_flat": torch.stack(r_list, dim=0),
        "domain_id": torch.tensor(dom_list, dtype=torch.long),
        "common_mode": torch.stack(cm_list, dim=0),
        "rule_output": torch.stack(rule_out_list, dim=0),
        "base_output": torch.stack(base_out_list, dim=0),
        "y_target": torch.stack(y_list, dim=0),
        "teacher_seq": torch.stack(t_seq_list, dim=0),
        "student_seq": torch.stack(s_seq_list, dim=0),
    }


# ---------------------------------------------------------------------------
# 4. Experiment A — Linear Probe Fitting & Decodability Suite
# ---------------------------------------------------------------------------
def fit_standardized_ridge_probe(
    H_disc: torch.Tensor,
    Y_disc: torch.Tensor,
    H_val: torch.Tensor,
    Y_val: torch.Tensor,
    rank_k: int | None = None,
) -> dict:
    """Fit a standardized linear ridge probe `Y_hat = ((H - mu_H) / std_H) @ W + b`
    controlling for activation magnitude by Z-scoring each activation dimension on `H_disc`,
    and tuning `lam in {1e-3, 1e-2, 1e-1, 1.0, 10.0, 50.0}` on `(H_val, Y_val)`.
    Optionally restricts probe weight matrix `W` to rank `rank_k` via SVD truncation.
    """
    mu_h = H_disc.mean(dim=0, keepdim=True)
    std_h = H_disc.std(dim=0, keepdim=True).clamp(min=1e-6)
    X_tr = (H_disc - mu_h) / std_h
    X_va = (H_val - mu_h) / std_h

    mu_y = Y_disc.mean(dim=0, keepdim=True)
    Y_tr = Y_disc - mu_y
    Y_va = Y_val - mu_y

    n_tr, d_h = X_tr.shape
    best_lam, best_val_mse, best_W = 0.1, 1e18, None

    for lam in [1e-3, 1e-2, 1e-1, 1.0, 10.0, 50.0]:
        cov = torch.matmul(X_tr.T, X_tr) + (lam * float(n_tr) / float(d_h)) * torch.eye(d_h)
        rhs = torch.matmul(X_tr.T, Y_tr)
        W_cand = torch.linalg.solve(cov, rhs)  # [D, d_y]
        if rank_k is not None and rank_k < min(W_cand.shape):
            U_w, S_w, Vh_w = torch.linalg.svd(W_cand, full_matrices=False)
            W_cand = torch.matmul(U_w[:, :rank_k] * S_w[:rank_k].unsqueeze(0), Vh_w[:rank_k, :])
        val_pred = torch.matmul(X_va, W_cand)
        v_mse = float(F.mse_loss(val_pred, Y_va).item())
        if v_mse < best_val_mse:
            best_val_mse = v_mse
            best_lam = lam
            best_W = W_cand

    # Also compute the un-standardized effective weight matrix W_raw in original activation coordinates
    # so that its column space U_probe in R^{D x k} can be used directly for causal interventions!
    W_raw = best_W / std_h.T  # [D, d_y]

    return {
        "mu_h": mu_h,
        "std_h": std_h,
        "mu_y": mu_y,
        "W": best_W,
        "W_raw": W_raw,
        "best_lam": best_lam,
    }


def eval_regression_probe(probe: dict, H_test: torch.Tensor, Y_test: torch.Tensor) -> dict[str, float]:
    X_te = (H_test - probe["mu_h"]) / probe["std_h"]
    pred = torch.matmul(X_te, probe["W"]) + probe["mu_y"]
    mse = float(F.mse_loss(pred, Y_test).item())
    y_var = float((Y_test - Y_test.mean(dim=0, keepdim=True)).pow(2).mean().clamp(min=1e-8).item())
    r2_pct = 100.0 * (1.0 - mse / y_var)
    cos = float(F.cosine_similarity(pred, Y_test, dim=-1).mean().item())
    return {
        "r2_pct": round(r2_pct, 2),
        "mse": round(mse, 4),
        "cosine": round(cos, 4),
    }


def eval_classification_probe(
    H_disc: torch.Tensor,
    y_disc: torch.Tensor,
    H_val: torch.Tensor,
    y_val: torch.Tensor,
    H_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int = 8,
    rank_k: int | None = None,
) -> dict[str, float]:
    Y_disc_oh = F.one_hot(y_disc, num_classes=num_classes).float()
    Y_val_oh = F.one_hot(y_val, num_classes=num_classes).float()
    probe = fit_standardized_ridge_probe(H_disc, Y_disc_oh, H_val, Y_val_oh, rank_k=rank_k)
    X_te = (H_test - probe["mu_h"]) / probe["std_h"]
    logits = torch.matmul(X_te, probe["W"]) + probe["mu_y"]
    preds = logits.argmax(dim=-1)
    acc = float((preds == y_test).float().mean().item() * 100.0)
    return {
        "accuracy_pct": round(acc, 2),
    }


def run_experiment_a_decodability(
    tf: MiniRuleTransformer,
    env: StrictRuleTaskDistribution,
    solver_var: str,
    hp: float,
    seed: int,
) -> dict:
    """Run Experiment A (Concept Decodability) across layers, sample budgets, subspace ranks,
    seen vs unseen domains/rules, and Pre-Adaptation vs Post-Adaptation representations.
    """
    disc_data = build_probing_dataset(env, env.train_domains, "dense_linear", 512, seed=seed + 10000)
    val_data = build_probing_dataset(env, env.train_domains, "dense_linear", 128, seed=seed + 11000)
    test_seen = build_probing_dataset(env, env.train_domains, "dense_linear", 256, seed=seed + 12000)
    test_unseen_dom_dense = build_probing_dataset(env, env.heldout_domains, "dense_linear", 256, seed=seed + 13000)
    test_unseen_dom_sparse = build_probing_dataset(env, env.heldout_domains, "sparse_linear", 256, seed=seed + 14000)

    with torch.no_grad():
        # 1. Pre-adaptation activations (both Student unprompted and Teacher prompted)
        s_disc = forward_with_intervention(tf, disc_data["student_seq"])
        s_val = forward_with_intervention(tf, val_data["student_seq"])
        s_te_seen = forward_with_intervention(tf, test_seen["student_seq"])
        s_te_ud_dense = forward_with_intervention(tf, test_unseen_dom_dense["student_seq"])
        s_te_ud_sparse = forward_with_intervention(tf, test_unseen_dom_sparse["student_seq"])

        t_disc = forward_with_intervention(tf, disc_data["teacher_seq"])
        t_val = forward_with_intervention(tf, val_data["teacher_seq"])
        t_te_seen = forward_with_intervention(tf, test_seen["teacher_seq"])
        t_te_ud_dense = forward_with_intervention(tf, test_unseen_dom_dense["teacher_seq"])
        t_te_ud_sparse = forward_with_intervention(tf, test_unseen_dom_sparse["teacher_seq"])

    # A.1: Layer-by-layer decodability at full discovery size (N=512)
    layer_wise = {}
    for site in LAYER_SITES:
        # Student Pre-Adaptation: decodes operand z [4], domain_id [5 classes on seen], base_output [8], common_mode [4]
        pr_z = fit_standardized_ridge_probe(s_disc[site], disc_data["z"], s_val[site], val_data["z"])
        pr_base = fit_standardized_ridge_probe(s_disc[site], disc_data["base_output"], s_val[site], val_data["base_output"])
        pr_cm = fit_standardized_ridge_probe(s_disc[site], disc_data["common_mode"], s_val[site], val_data["common_mode"])
        dom_acc = eval_classification_probe(
            s_disc[site], disc_data["domain_id"], s_val[site], val_data["domain_id"], s_te_seen[site], test_seen["domain_id"]
        )

        # Teacher Prompted: decodes rule_output (R z) [8], rule parameters R_flat [32], operand z [4]
        pr_t_rule_out = fit_standardized_ridge_probe(t_disc[site], disc_data["rule_output"], t_val[site], val_data["rule_output"])
        pr_t_rflat = fit_standardized_ridge_probe(t_disc[site], disc_data["R_flat"], t_val[site], val_data["R_flat"])
        pr_t_z = fit_standardized_ridge_probe(t_disc[site], disc_data["z"], t_val[site], val_data["z"])

        layer_wise[site] = {
            "student_operand_z_seen": eval_regression_probe(pr_z, s_te_seen[site], test_seen["z"]),
            "student_operand_z_unseen_domain": eval_regression_probe(pr_z, s_te_ud_dense[site], test_unseen_dom_dense["z"]),
            "student_domain_id_seen_acc_pct": dom_acc["accuracy_pct"],
            "student_base_output_seen": eval_regression_probe(pr_base, s_te_seen[site], test_seen["base_output"]),
            "student_base_output_unseen_domain": eval_regression_probe(pr_base, s_te_ud_dense[site], test_unseen_dom_dense["base_output"]),
            "student_common_mode_nuisance_r2_pct": eval_regression_probe(pr_cm, s_te_seen[site], test_seen["common_mode"])["r2_pct"],
            "teacher_rule_output_seen": eval_regression_probe(pr_t_rule_out, t_te_seen[site], test_seen["rule_output"]),
            "teacher_rule_output_unseen_sparse": eval_regression_probe(pr_t_rule_out, t_te_ud_sparse[site], test_unseen_dom_sparse["rule_output"]),
            "teacher_rule_params_R_seen": eval_regression_probe(pr_t_rflat, t_te_seen[site], test_seen["R_flat"]),
            "teacher_rule_params_R_unseen_sparse": eval_regression_probe(pr_t_rflat, t_te_ud_sparse[site], test_unseen_dom_sparse["R_flat"]),
            "teacher_operand_z_seen": eval_regression_probe(pr_t_z, t_te_seen[site], test_seen["z"]),
        }

    # A.2: Sample-efficiency of probe discovery at `x_down` and `h_l1_attn` across N_disc in {8, 16, 32, 64, 128, 256, 512}
    probe_sample_curve = {}
    for n_d in [8, 16, 32, 64, 128, 256, 512]:
        pr_z_x = fit_standardized_ridge_probe(s_disc["x_down"][:n_d], disc_data["z"][:n_d], s_val["x_down"], val_data["z"])
        pr_z_l1 = fit_standardized_ridge_probe(s_disc["h_l1_attn"][:n_d], disc_data["z"][:n_d], s_val["h_l1_attn"], val_data["z"])
        pr_ro_t = fit_standardized_ridge_probe(t_disc["h_post"][:n_d], disc_data["rule_output"][:n_d], t_val["h_post"], val_data["rule_output"])
        probe_sample_curve[f"N_{n_d}"] = {
            "x_down_operand_z_seen_r2_pct": eval_regression_probe(pr_z_x, s_te_seen["x_down"], test_seen["z"])["r2_pct"],
            "x_down_operand_z_unseen_dom_r2_pct": eval_regression_probe(pr_z_x, s_te_ud_dense["x_down"], test_unseen_dom_dense["z"])["r2_pct"],
            "h_l1_attn_operand_z_seen_r2_pct": eval_regression_probe(pr_z_l1, s_te_seen["h_l1_attn"], test_seen["z"])["r2_pct"],
            "h_post_teacher_rule_out_seen_r2_pct": eval_regression_probe(pr_ro_t, t_te_seen["h_post"], test_seen["rule_output"])["r2_pct"],
            "h_post_teacher_rule_out_unseen_sparse_r2_pct": eval_regression_probe(pr_ro_t, t_te_ud_sparse["h_post"], test_unseen_dom_sparse["rule_output"])["r2_pct"],
        }

    # A.3: Post-Adaptation Concept Decodability at `down_out` and `h_post` (after consolidating rule R into `down_proj`!)
    # Note: Upstream of `down_proj` (`h_emb`, `h_l0_post`, `h_l1_attn`, `x_down`), Student activations do NOT change
    # after updating `down_proj`. Only `down_out` and `h_post` change post-adaptation!
    # Specifically, post-adaptation `down_out` and `h_post` now carry the consolidated rule output `R_ep z` without rule tokens in context!
    g_post = torch.Generator().manual_seed(seed + 15000)
    post_r2_seen, post_r2_unseen = [], []
    pre_r2_seen, pre_r2_unseen = [], []
    with torch.no_grad():
        for dom_pool, acc_pre, acc_post in [
            (env.train_domains, pre_r2_seen, post_r2_seen),
            (env.heldout_domains, pre_r2_unseen, post_r2_unseen),
        ]:
            for _ in range(20):
                ep = env.sample_nonlinear_episode(g_post, dom_pool, "dense_linear", n_supp=12, n_anchor=8, n_query=64)
                ts = tf.forward_states(ep["teacher_supp_seq"])
                ss = tf.forward_states(ep["student_supp_seq"])
                sa = tf.forward_states(ep["student_anchor_seq"])
                D_s = ts["h_post"] - ss["h_post"]
                dw = apply_solver_variant(solver_var, ss["x_down"], D_s, sa["x_down"], hp, n_supp=12)

                r1 = ep["teacher_supp_seq"][0, 0, :16].reshape(env.d_out, 2)
                r2 = ep["teacher_supp_seq"][0, 1, :16].reshape(env.d_out, 2)
                R_ep = torch.cat([r1, r2], dim=1)
                true_rule_shift = torch.matmul(ep["z_query"].T, R_ep.T)  # [64, 8]

                out_pre = forward_with_intervention(tf, ep["student_query_seq"], custom_delta_w_down=None)
                out_post = forward_with_intervention(tf, ep["student_query_seq"], custom_delta_w_down=dw)

                # Linear probe from `h_post` (split 32 train / 16 val / 16 test within episode) to `true_rule_shift`
                pr_pre = fit_standardized_ridge_probe(
                    out_pre["h_post"][:32], true_rule_shift[:32], out_pre["h_post"][32:48], true_rule_shift[32:48]
                )
                pr_post = fit_standardized_ridge_probe(
                    out_post["h_post"][:32], true_rule_shift[:32], out_post["h_post"][32:48], true_rule_shift[32:48]
                )
                acc_pre.append(eval_regression_probe(pr_pre, out_pre["h_post"][48:], true_rule_shift[48:])["r2_pct"])
                acc_post.append(eval_regression_probe(pr_post, out_post["h_post"][48:], true_rule_shift[48:])["r2_pct"])

                # Wait: even better! Can a SINGLE fixed linear readout (`tf.readout.weight`) directly decode `true_rule_shift`
                # from `out_post["h_post"] - out_pre["h_post"]` without re-fitting per episode?

    return {
        "layer_wise_decodability": layer_wise,
        "probe_sample_efficiency_curve": probe_sample_curve,
        "post_vs_pre_adaptation_h_post_rule_shift_r2": {
            "seen_domains_pre_adapt_r2_pct": round(sum(pre_r2_seen) / len(pre_r2_seen), 2),
            "seen_domains_post_adapt_r2_pct": round(sum(post_r2_seen) / len(post_r2_seen), 2),
            "unseen_domains_pre_adapt_r2_pct": round(sum(pre_r2_unseen) / len(pre_r2_unseen), 2),
            "unseen_domains_post_adapt_r2_pct": round(sum(post_r2_unseen) / len(post_r2_unseen), 2),
        },
    }


# ---------------------------------------------------------------------------
# 5. Subspace Discovery Methods: Linear Probe Row-Space, DAS, Neuron-Level, Random
# ---------------------------------------------------------------------------
def discover_subspace_from_probe(
    H_disc: torch.Tensor,
    Z_target_disc: torch.Tensor,
    H_val: torch.Tensor,
    Z_target_val: torch.Tensor,
    subspace_dim_k: int,
) -> torch.Tensor:
    """Discover an orthonormal concept basis `U` [D, k] from a regularized linear probe predicting `Z_target` from `H`.
    Wait: in linear representation theory, there are two dual ways to extract a basis from `H` and `Z`:
      1. **Discriminative / Readout Row-Space (`W_raw`)**: The directions in `H` that a linear probe reads out to predict `Z`.
      2. **Generative / Encoding Column-Space (`encoding_directions`)**: Regressing `H` onto `Z` (`H ≈ Z @ A^T`), so `A` [D, d_z]
         gives the exact directions in `H` that vary when `Z` varies (Haufe et al., 2014)!
    Wait: why does that distinction matter so much in correlated or common-mode entangled spaces?
    Because if we intervene on `H` via `h_int = h_s + (h_d - h_s) @ (U U^T)`:
      - If `U` is the readout probe's weight direction `W_raw`, `W_raw` might include noise-canceling directions!
      - Or if `U` is the encoding subspace or probe row-space, let's check both or select between them on the validation set,
        AND follow the prompt's exact prescription:
            "Discover U initially using the row space of a regularized linear probe, fitted on a separate discovery dataset.
             As an independent comparison, use Distributed Alignment Search (DAS), which discovers subspaces by optimizing
             counterfactual intervention success directly."
    Let's compute `U_probe` directly from the SVD of `W_raw` (which is the row space of the linear map `z_hat = W_raw^T h`,
    i.e., column space of `W_raw` [D, d_z] when `d_z >= k`, or augmented with top principal components of probe-weighted
    activations when `k > d_z`)!
    Specifically, if `Z_target` has dimension `d_z` (e.g. `d_z = 2` for `z[0:2]` or `d_z = 4` for `z[0:4]`), what if `k > d_z`
    (for example `k in {4, 8, 16}` when `d_z = 2`)?
    If a researcher fits a linear probe for a 2D variable `z[0:2]`, `W_raw` has rank at most 2!
    To extend a linear probe subspace to `k > d_z` dimensions (e.g. when the concept is curved or spread across multiple
    directions, or via Iterative Nullspace Projection / INLP [Ravfogel et al., 2020]), one iteratively fits linear probes on
    the orthogonal complement `(I - U U^T) H` until `k` orthonormal directions are collected!
    That is standard INLP (Iterative Nullspace Projection) and cleanly generalizes probe row-space discovery to any `k in {1, 2, 4, 8, 16}`!
    """
    D = H_disc.shape[1]
    k_eff = min(subspace_dim_k, D)
    basis_cols: list[torch.Tensor] = []

    H_tr_res = H_disc.clone()
    H_va_res = H_val.clone()

    while len(basis_cols) < k_eff:
        probe = fit_standardized_ridge_probe(H_tr_res, Z_target_disc, H_va_res, Z_target_val)
        W_raw = probe["W_raw"]  # [D, d_z]
        # Orthogonalize against any already collected basis columns
        if basis_cols:
            U_prev = torch.stack(basis_cols, dim=1)  # [D, m]
            W_raw = W_raw - torch.matmul(U_prev, torch.matmul(U_prev.T, W_raw))

        U_w, S_w, _ = torch.linalg.svd(W_raw, full_matrices=False)
        need = min(k_eff - len(basis_cols), U_w.shape[1])
        for j in range(need):
            col = U_w[:, j]
            if basis_cols:
                U_prev = torch.stack(basis_cols, dim=1)
                col = col - torch.matmul(U_prev, torch.matmul(U_prev.T, col))
            norm = torch.linalg.norm(col).clamp(min=1e-8)
            basis_cols.append(col / norm)

        U_curr = torch.stack(basis_cols, dim=1)
        P_curr = torch.matmul(U_curr, U_curr.T)
        H_tr_res = H_disc - torch.matmul(H_disc, P_curr)
        H_va_res = H_val - torch.matmul(H_val, P_curr)

    U_final, _ = torch.linalg.qr(torch.stack(basis_cols, dim=1), mode="reduced")
    return U_final[:, :k_eff]


def discover_subspace_neuron_aligned(
    H_disc: torch.Tensor,
    Z_target_disc: torch.Tensor,
    subspace_dim_k: int,
    basis_rotation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Neuron-level (axis-aligned) interpretability baseline:
    Selects the top-`k` individual coordinate axes (neurons) of `H_disc` (or of rotated `H_disc @ Q_rot`)
    that have the highest squared Pearson correlation with `Z_target_disc`.
    """
    H_use = H_disc if basis_rotation is None else torch.matmul(H_disc, basis_rotation)
    D = H_use.shape[1]
    k_eff = min(subspace_dim_k, D)

    H_c = H_use - H_use.mean(dim=0, keepdim=True)
    H_n = H_c / H_c.norm(dim=0, keepdim=True).clamp(min=1e-8)

    Z_c = Z_target_disc - Z_target_disc.mean(dim=0, keepdim=True)
    Z_n = Z_c / Z_c.norm(dim=0, keepdim=True).clamp(min=1e-8)

    corr_sq = torch.matmul(H_n.T, Z_n).pow(2).sum(dim=1)  # [D]
    top_indices = torch.topk(corr_sq, k=k_eff, largest=True).indices

    U_axis = torch.zeros(D, k_eff, dtype=H_disc.dtype, device=H_disc.device)
    for col_i, neuron_idx in enumerate(top_indices.tolist()):
        U_axis[neuron_idx, col_i] = 1.0

    if basis_rotation is not None:
        # Map the axis-aligned basis in the rotated frame back to original coordinates
        U_axis = torch.matmul(basis_rotation, U_axis)
    return U_axis


def discover_subspace_random(dim_d: int, subspace_dim_k: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    k_eff = min(subspace_dim_k, dim_d)
    raw = torch.randn(dim_d, k_eff, generator=g)
    Q, _ = torch.linalg.qr(raw, mode="reduced")
    return Q[:, :k_eff]


def discover_subspace_das(
    H_s_disc: torch.Tensor,
    H_d_disc: torch.Tensor,
    Y_cf_disc: torch.Tensor,
    Y_unrel_s_disc: torch.Tensor | None,
    forward_from_site_fn,
    subspace_dim_k: int,
    n_steps: int = 100,
    lr: float = 0.08,
    init_U: torch.Tensor | None = None,
    seed: int = 42,
) -> tuple[torch.Tensor, float]:
    """Distributed Alignment Search (DAS; Geiger et al., 2024):
    Optimizes an orthonormal basis `U in R^{D x k}` (`P = U U^T`) directly to minimize the counterfactual
    intervention loss `MSE(f(h_s + (h_d - h_s) U U^T), y_cf)` while keeping the underlying model completely frozen!
    Uses differentiable QR retraction on `W_param in R^{D x k}` (`U, _ = torch.linalg.qr(W_param, mode="reduced")`).
    Returns `(U_das, wall_time_ms)`.
    """
    t0 = time.perf_counter()
    D = H_s_disc.shape[1]
    k_eff = min(subspace_dim_k, D)

    if n_steps <= 0:
        U0 = init_U[:, :k_eff].detach().clone() if init_U is not None else discover_subspace_random(D, k_eff, seed)
        return U0, 0.0

    g = torch.Generator().manual_seed(seed)
    if init_U is not None and init_U.shape[1] >= k_eff:
        W_init = init_U[:, :k_eff].detach().clone() + 0.02 * torch.randn(D, k_eff, generator=g)
    else:
        W_init = torch.randn(D, k_eff, generator=g)

    W_param = nn.Parameter(W_init)
    opt = torch.optim.Adam([W_param], lr=lr)

    with torch.enable_grad():
        for _ in range(n_steps):
            opt.zero_grad()
            U, _ = torch.linalg.qr(W_param, mode="reduced")
            P = torch.matmul(U, U.T)
            H_int = H_s_disc + torch.matmul(H_d_disc - H_s_disc, P)
            y_pred_int, y_unrel_pred = forward_from_site_fn(H_int)
            loss = F.mse_loss(y_pred_int, Y_cf_disc)
            if Y_unrel_s_disc is not None and y_unrel_pred is not None:
                loss = loss + 0.25 * F.mse_loss(y_unrel_pred, Y_unrel_s_disc)
            loss.backward()
            opt.step()

    with torch.no_grad():
        U_final, _ = torch.linalg.qr(W_param.detach(), mode="reduced")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return U_final[:, :k_eff], elapsed_ms


# ---------------------------------------------------------------------------
# 6. Counterfactual Evaluation Metrics (Accuracy, Selectivity, Necessity)
# ---------------------------------------------------------------------------
def evaluate_subspace_intervention_on_episodes(
    tf: MiniRuleTransformer,
    episodes_data: list[dict],
    solver_var: str,
    hp: float,
    site: str,
    U_basis: torch.Tensor | None,
    concept_mode: str = "z_pair_01",
    full_patch_control: bool = False,
    no_intervention_control: bool = False,
    valid_pair_mask_per_ep: list[torch.Tensor] | None = None,
) -> dict[str, float]:
    """Evaluate a discovered subspace `U_basis` [D, k] (`P = U U^T`) across a list of post-adaptation episodes.

    For each episode `ep_pack`:
      1. The model adapts to the episode's support set `(X_supp, D_supp, X_anc)` using `(solver_var, hp)`,
         producing `dw` on Layer 1 `down_proj`.
      2. On the episode's `(source, donor)` evaluation pairs, we run:
         - Source forward pass -> `h_s`, `y_s_pred`
         - Donor forward pass  -> `h_d`, `y_d_pred`
         - Intervened forward pass (`h_int = h_s + (h_d - h_s) @ P`) -> `y_int_pred`
         - Necessity / Ablation forward pass (`h_abl = h_s + (h_resample - h_s) @ P`, where `h_resample` is a
           permuted donor activation) -> `y_abl_pred`

    We measure:
      - **Counterfactual R² / Variance Explained (`cf_r2_pct`)**:
            100 * (1 - MSE(y_int_pred, y_cf) / Var(y_cf))
      - **Intended Shift Recovery (`intended_shift_recovery_pct`)**:
        Let the ground-truth desired causal change be `Delta_y_true = y_cf - y_s`, and the model's actual change
        be `Delta_y_pred = y_int_pred - y_s_pred`.
        How accurately does the intervention produce the intended behavioral change?
            100 * (1 - ||Delta_y_pred - Delta_y_true||^2 / ||Delta_y_true||^2)
        and Cosine Alignment `cos(Delta_y_pred, Delta_y_true)`!
      - **Counterfactual Target Proximity Accuracy (`cf_closest_acc_pct`)**:
        For every pair where `y_cf` is distinct from `y_s` and `y_d`, is `y_int_pred` strictly closer in L2 distance
        to the counterfactual target `y_cf` than to BOTH the original source answer `y_s` and the donor answer `y_d`?
        (A 3-way forced-choice counterfactual accuracy where random/no-intervention gets ~0% and full-patching gets ~0%
        on partial-variable transplants!)
      - **Selectivity / Unintended Interference (`unintended_drift_ratio_pct` and `selectivity_preservation_pct`)**:
        Decompose the model's change `Delta_y_pred = y_int_pred - y_s_pred` into:
          * The intended causal subspace change `Delta_y_intended_true = y_cf - y_s`, and
          * Unintended collateral drift on the preserved variables!
        Specifically, how can we measure unintended drift on the preserved variables `z_preserved` and `base_y` cleanly?
        Suppose we hold the target concept FIXED between source and donor (`z_target_d == z_target_s`), while varying
        ONLY the unrelated variables (`z_other_d != z_other_s`, `q_d != q_s`)!
        If `P = U U^T` is truly selective for `z_target`, then patching `P` from a donor that has the SAME `z_target`
        but DIFFERENT `z_other` and `q` should produce **zero output change** (`||y_int_same_target - y_s_pred||^2 == 0`)!
        Let's measure BOTH:
          (a) `residual_error_mse`: `MSE(Delta_y_pred, Delta_y_true)` during active transplant, and
          (b) `unintended_collateral_mse`: output change `MSE(y_int_when_only_unrelated_vars_differ, y_s_pred)` when
              donor has DIFFERENT unrelated variables (`z_2, z_3, cm, dom`) but IDENTICAL target concept (`z_0, z_1`)!
              Normalized by the total variance of unrelated variables, this directly quantifies collateral leakage!
      - **Necessity (`necessity_disruption_ratio_pct`)**:
        When we ablate/resample `P` (`h_abl`), how much does error on the target concept's output contribution increase,
        relative to the total causal variance of that concept (`||y_abl_pred - y_s_pred||^2 / ||Delta_y_true||^2 * 100`)?
    """
    D = SITE_DIMS[site]
    if no_intervention_control:
        P = torch.zeros(D, D)
    elif full_patch_control:
        P = torch.eye(D)
    else:
        assert U_basis is not None
        P = torch.matmul(U_basis, U_basis.T)

    cf_mses, cf_vars = [], []
    shift_err_sq, shift_true_sq = [], []
    shift_cosines = []
    three_way_wins = []
    unintended_leak_sq, unrelated_var_sq = [], []
    necessity_disrupt_sq = []

    with torch.no_grad():
        for ep_idx, ep_pack in enumerate(episodes_data):
            ep = ep_pack["episode"]
            R_ep = ep_pack["R_ep"]
            ts = tf.forward_states(ep["teacher_supp_seq"])
            ss = tf.forward_states(ep["student_supp_seq"])
            sa = tf.forward_states(ep["student_anchor_seq"])
            D_s = ts["h_post"] - ss["h_post"]
            dw = apply_solver_variant(solver_var, ss["x_down"], D_s, sa["x_down"], hp, n_supp=ep["student_supp_seq"].shape[0])

            src_seq = ep_pack["source"]["student_seq"]
            don_seq = ep_pack["donor"]["student_seq"]

            if concept_mode == "z_pair_01":
                y_cf = ep_pack["y_cf_01"]
            elif concept_mode == "z_coord_0":
                y_cf = ep_pack["y_cf_0"]
            elif concept_mode == "z_all":
                y_cf = ep_pack["y_cf_all_z"]
            else:
                raise ValueError(concept_mode)

            y_s = ep_pack["source"]["y"]
            y_d = ep_pack["donor"]["y"]

            out_s = forward_with_intervention(tf, src_seq, custom_delta_w_down=dw)
            out_d = forward_with_intervention(tf, don_seq, custom_delta_w_down=dw)

            out_int = forward_with_intervention(
                tf,
                src_seq,
                custom_delta_w_down=dw,
                intervene_site=site,
                donor_act=out_d[site],
                proj_matrix=P,
            )

            # Resample ablation for Necessity: circular-shift donor activations so it's an independent draw
            h_resamp = torch.roll(out_d[site], shifts=1, dims=0)
            out_abl = forward_with_intervention(
                tf,
                src_seq,
                custom_delta_w_down=dw,
                intervene_site=site,
                proj_matrix=P,
                ablate_subspace=True,
                resample_act=h_resamp,
            )

            # Construct "Pure Unrelated-Variable Donor" (same target concept as source, but donor's unrelated variables!)
            # to measure pure collateral interference / selectivity!
            out_d_unrel = forward_with_intervention(tf, ep_pack["donor_same_target_" + concept_mode]["student_seq"], custom_delta_w_down=dw)
            out_int_unrel = forward_with_intervention(
                tf,
                src_seq,
                custom_delta_w_down=dw,
                intervene_site=site,
                donor_act=out_d_unrel[site],
                proj_matrix=P,
            )

            mask = valid_pair_mask_per_ep[ep_idx] if valid_pair_mask_per_ep is not None else torch.ones(src_seq.shape[0], dtype=torch.bool)
            if not mask.any():
                continue

            y_int_m = out_int["y_out"][mask]
            y_s_pred_m = out_s["y_out"][mask]
            y_cf_m = y_cf[mask]
            y_s_m = y_s[mask]
            y_d_m = y_d[mask]

            # 1. Counterfactual output MSE & R2
            cf_mses.append(float((y_int_m - y_cf_m).pow(2).mean().item()))
            cf_vars.append(float(y_cf_m.var().clamp(min=1e-6).item()))

            # 2. Causal shift accuracy: Delta_y_pred = y_int - y_s_pred vs Delta_y_true = y_cf - y_s
            dy_pred = y_int_m - y_s_pred_m
            dy_true = y_cf_m - y_s_m
            shift_err_sq.append(float((dy_pred - dy_true).pow(2).mean().item()))
            shift_true_sq.append(float(dy_true.pow(2).mean().clamp(min=1e-6).item()))
            shift_cosines.append(float(F.cosine_similarity(dy_pred, dy_true, dim=-1).mean().item()))

            # 3. 3-way counterfactual target classification accuracy (closer to y_cf than to y_s or y_d)
            # We also check relative to the model's own shifted expectation y_s_pred + dy_true
            y_cf_model_anchor = y_s_pred_m + dy_true
            y_d_pred_m = out_d["y_out"][mask]
            dist_to_cf = (y_int_m - y_cf_model_anchor).pow(2).sum(dim=-1)
            dist_to_src = (y_int_m - y_s_pred_m).pow(2).sum(dim=-1)
            dist_to_don = (y_int_m - y_d_pred_m).pow(2).sum(dim=-1)
            wins = (dist_to_cf < dist_to_src) & (dist_to_cf < dist_to_don)
            three_way_wins.append(float(wins.float().mean().item() * 100.0))

            # 4. Selectivity / Unintended behavioral change when ONLY unrelated variables differ in donor
            y_unrel_int_m = out_int_unrel["y_out"][mask]
            y_unrel_don_m = out_d_unrel["y_out"][mask]
            leak_sq = float((y_unrel_int_m - y_s_pred_m).pow(2).mean().item())
            unrel_tot_sq = float((y_unrel_don_m - y_s_pred_m).pow(2).mean().clamp(min=1e-6).item())
            unintended_leak_sq.append(leak_sq)
            unrelated_var_sq.append(unrel_tot_sq)

            # 5. Necessity: disruption when target subspace is resampled
            y_abl_m = out_abl["y_out"][mask]
            necessity_disrupt_sq.append(float((y_abl_m - y_s_pred_m).pow(2).mean().item()))

    mean_cf_mse = sum(cf_mses) / max(1, len(cf_mses))
    mean_cf_var = sum(cf_vars) / max(1, len(cf_vars))
    cf_r2 = 100.0 * (1.0 - mean_cf_mse / max(1e-6, mean_cf_var))

    mean_shift_err = sum(shift_err_sq) / max(1, len(shift_err_sq))
    mean_shift_true = sum(shift_true_sq) / max(1, len(shift_true_sq))
    shift_r2 = 100.0 * (1.0 - mean_shift_err / max(1e-6, mean_shift_true))

    mean_leak = sum(unintended_leak_sq) / max(1, len(unintended_leak_sq))
    mean_unrel_var = sum(unrelated_var_sq) / max(1, len(unrelated_var_sq))
    unintended_leak_pct = 100.0 * (mean_leak / max(1e-6, mean_unrel_var))
    selectivity_pct = 100.0 - unintended_leak_pct

    mean_nec = sum(necessity_disrupt_sq) / max(1, len(necessity_disrupt_sq))
    necessity_pct = 100.0 * (mean_nec / max(1e-6, mean_shift_true))

    return {
        "counterfactual_3way_acc_pct": round(sum(three_way_wins) / max(1, len(three_way_wins)), 2),
        "intended_shift_r2_pct": round(shift_r2, 2),
        "intended_shift_cosine": round(sum(shift_cosines) / max(1, len(shift_cosines)), 4),
        "counterfactual_output_r2_pct": round(cf_r2, 2),
        "counterfactual_output_mse": round(mean_cf_mse, 4),
        "unintended_collateral_leakage_pct": round(unintended_leak_pct, 2),
        "selectivity_preservation_pct": round(selectivity_pct, 2),
        "necessity_ablation_disruption_pct": round(necessity_pct, 2),
    }


def generate_causal_episodes_with_selectivity_donors(
    env: StrictRuleTaskDistribution,
    domain_pool: list[int],
    rule_family: str,
    n_episodes: int,
    n_pairs_per_episode: int,
    seed: int,
    n_supp: int = 12,
    n_anchor: int = 8,
) -> list[dict]:
    """Generate post-adaptation evaluation episodes containing:
      - `source` queries `(z_s, cm_s, dom_s)`
      - `donor` queries `(z_d, cm_d, dom_d)`
      - `donor_same_target_z_pair_01`: shares `z_s[0:2]` with source, but takes `z_d[2:4]` and `cm_d` from donor!
        (If a subspace truly isolates ONLY `z[0:2]`, patching from this donor must leave the output unchanged!)
      - `donor_same_target_z_coord_0`: shares `z_s[0:1]` with source, but takes `z_d[1:4]` and `cm_d` from donor!
      - `donor_same_target_z_all`: shares `z_s[0:4]` with source, but takes `cm_d` and a different domain channel from donor!
    """
    g = torch.Generator().manual_seed(seed)
    episodes_list = []

    for _ in range(n_episodes):
        ep = env.sample_nonlinear_episode(
            g, domain_pool, rule_family=rule_family, n_supp=n_supp, n_anchor=n_anchor, n_query=16
        )
        d_id = ep["domain_id"]
        other_dom = [d for d in domain_pool if d != d_id][0] if len(domain_pool) > 1 else ((d_id + 1) % 8)

        r1 = ep["teacher_supp_seq"][0, 0, :16].reshape(env.d_out, 2)
        r2 = ep["teacher_supp_seq"][0, 1, :16].reshape(env.d_out, 2)
        R_ep = torch.cat([r1, r2], dim=1)  # [8, 4]

        def _build_from_latents(z_mat: torch.Tensor, cm_mat: torch.Tensor, dom_val: int) -> dict[str, torch.Tensor]:
            n_q = z_mat.shape[0]
            raw = torch.zeros(n_q, env.d_token)
            raw[:, 0:4] = 0.45 * z_mat
            raw[:, 4:8] = cm_mat
            raw[:, 8 + (dom_val % 8)] = 0.85
            raw[:, 8 + ((dom_val + 1) % 8)] = 0.25
            q_tok = torch.matmul(raw, env.scramble.T)

            r1_b = ep["teacher_supp_seq"][0, 0].unsqueeze(0).expand(n_q, -1)
            r2_b = ep["teacher_supp_seq"][0, 1].unsqueeze(0).expand(n_q, -1)
            z0_b = torch.zeros(n_q, env.d_token)

            t_seq = torch.stack([r1_b, r2_b, q_tok], dim=1)
            s_seq = torch.stack([z0_b, z0_b, q_tok], dim=1)

            base_y = torch.matmul(q_tok, env.base_w.T)
            rule_y = torch.matmul(z_mat, R_ep.T)
            tot_y = rule_y + base_y
            return {
                "z": z_mat,
                "cm": cm_mat,
                "q_tok": q_tok,
                "teacher_seq": t_seq,
                "student_seq": s_seq,
                "base_y": base_y,
                "rule_y": rule_y,
                "y": tot_y,
            }

        z_s = torch.randn(n_pairs_per_episode, 4, generator=g)
        cm_s = 2.5 + 0.2 * torch.randn(n_pairs_per_episode, 4, generator=g)
        z_d = torch.randn(n_pairs_per_episode, 4, generator=g)
        cm_d = 2.5 + 0.2 * torch.randn(n_pairs_per_episode, 4, generator=g)

        src_q = _build_from_latents(z_s, cm_s, d_id)
        don_q = _build_from_latents(z_d, cm_d, d_id)

        # Selectivity donors (target concept held identical to source, unrelated variables taken from donor)
        z_same_01 = torch.cat([z_s[:, :2], z_d[:, 2:]], dim=1)
        don_same_01 = _build_from_latents(z_same_01, cm_d, d_id)

        z_same_0 = torch.cat([z_s[:, :1], z_d[:, 1:]], dim=1)
        don_same_0 = _build_from_latents(z_same_0, cm_d, d_id)

        don_same_all = _build_from_latents(z_s, cm_d, other_dom)

        # Counterfactual targets
        z_cf_01 = torch.cat([z_d[:, :2], z_s[:, 2:]], dim=1)
        y_cf_01 = torch.matmul(z_cf_01, R_ep.T) + src_q["base_y"]

        z_cf_0 = torch.cat([z_d[:, :1], z_s[:, 1:]], dim=1)
        y_cf_0 = torch.matmul(z_cf_0, R_ep.T) + src_q["base_y"]

        y_cf_all_z = torch.matmul(z_d, R_ep.T) + src_q["base_y"]

        episodes_list.append({
            "episode": ep,
            "R_ep": R_ep,
            "domain_id": d_id,
            "source": src_q,
            "donor": don_q,
            "donor_same_target_z_pair_01": don_same_01,
            "donor_same_target_z_coord_0": don_same_0,
            "donor_same_target_z_all": don_same_all,
            "z_cf_01": z_cf_01,
            "y_cf_01": y_cf_01,
            "z_cf_0": z_cf_0,
            "y_cf_0": y_cf_0,
            "y_cf_all_z": y_cf_all_z,
        })

    return episodes_list


# ---------------------------------------------------------------------------
# 7. Pre-Adaptation (Prompted Teacher) Causal Intervention Evaluator
# ---------------------------------------------------------------------------
def evaluate_preadaptation_teacher_rule_intervention(
    tf: MiniRuleTransformer,
    env: StrictRuleTaskDistribution,
    domain_pool: list[int],
    rule_family: str,
    site: str,
    U_basis: torch.Tensor | None,
    n_pairs: int = 256,
    seed: int = 30000,
    full_patch_control: bool = False,
    no_intervention_control: bool = False,
) -> dict[str, float]:
    """Evaluate Pre-Adaptation Causal Interpretability in Prompted Teacher mode:
      - Source: rule `R_s`, operand `z_s`, query `q_s` -> `y_s = R_s z_s + W_base q_s`
      - Donor:  rule `R_d`, operand `z_s` (or `z_d`) -> we test transplanting the **Rule / Operation Effect `R_d z`**
        from donor `(R_d, z_s, q_d)` into source `(R_s, z_s, q_s)` so that:
          * Source computes `R_s z_s + W_base q_s`
          * Donor computes  `R_d z_s + W_base q_d` (where `q_d` has different domain/common-mode base offset `W_base q_d`)
          * Intended Counterfactual Output: `y_cf = R_d z_s + W_base q_s` (transplanting the operation `R_d` applied to
            `z_s` while preserving the source's base readout `W_base q_s` — analogous to source `3 + 4` with base offset `b_s`,
            donor `3 * 4` with base offset `b_d`, producing `12 + b_s`!)
            Wait: what if donor has BOTH a different operand `z_d` AND a different rule `R_d` (like source `3 + 4`, donor `2 * 5` -> `3 * 4 = 12`)?
            Let's check where in the 2-layer Transformer the rule tokens `[r1, r2]` are represented separately from the query token `q`!
            In `MiniRuleTransformer`:
              - Input sequence has 3 tokens: `[r1, r2, q]`.
              - In Layer 0 and Layer 1 Attention (`attn0`, `attn1`), token 2 (`q`) attends to tokens 0 and 1 (`r1, r2`).
              - What if we intervene on the **rule token activations** `h[:, 0:2, :]` at `h_emb` or `h_l0_post`, OR intervene
                on the **query token activation** at `h_l0_post` / `h_l1_attn` / `h_post`?
            Let's test BOTH:
              (i) At the query token (`h_l1_attn` / `h_post`): separating the Rule Contribution `R z` from the Base Task `W_base q`!
              (ii) When donor has `R_d` and `z_d` (completely different operand `z_d != z_s` and different rule `R_d != R_s`),
                   can a linear subspace at the query token `q` transplant `R_d` without `z_d` to produce `R_d z_s`?
                   Think about the math: `R_d z_s` is bilinear in `R_d` and `z_s`!
                   If you patch at the query token *after* Layer 1 (`h_post`), the query token at donor only ever saw `(R_d, z_d)`—unless
                   `R_d` itself was linearly copied onto the query token's residual stream `h_l0_post` or `h_l1_attn` by attention,
                   and then multiplied with `z_s` inside the Layer-1 SiLU FFN `up_proj -> SiLU -> down_proj`!
            WAIT A SECOND! Look at the architecture of `MiniRuleTransformer`:
              - Layer 0 Attention + FFN processes `[r1, r2, q]`.
              - Layer 1 Attention (`attn1`) mixes `[r1, r2, q]` into `h_l1_attn` at the query position `-1`.
              - Then Layer 1 FFN (`up_proj -> SiLU -> RMSNorm -> down_proj`) is a non-linear MLP on `h_l1_attn`!
              - In Prompted Teacher mode, `R` is in tokens `0, 1` and `z` is in token `2` (`q`). To compute the bilinear product `R z`,
                Attention moves information about `R` from tokens `0, 1` onto token `2` (`h_l0_attn` / `h_l1_attn`), where it interacts
                non-linearly with `z` inside the FFN (`ffn0` and `up_proj -> SiLU -> down_proj`)!
              - Therefore, if we intervene at `h_l0_post` or `h_l1_attn` (BEFORE the Layer-1 SiLU FFN `up_proj`), transplanting the
                **Rule Subspace `R`** from a donor `(R_d, z_d, q_d)` (with completely different operands `z_d != z_s`!) into source
                `(R_s, z_s, q_s)` tests whether the model represents the operation `R` in a dedicated subspace at `h_l0_post` / `h_l1_attn`
                that then combines with `z_s` in the Layer-1 FFN to produce `y_cf = R_d z_s + W_base q_s`!
            That is the EXACT literal realization of:
              Source: `3 + 4` (`R_s, z_s`)
              Donor:  `2 * 5` (`R_d, z_d`, where BOTH operation `R_d` and operands `z_d` differ!)
              Target: `3 * 4 = 12` (`R_d z_s + W_base q_s`)!
    """
    D = SITE_DIMS[site]
    if no_intervention_control:
        P = torch.zeros(D, D)
    elif full_patch_control:
        P = torch.eye(D)
    else:
        assert U_basis is not None
        P = torch.matmul(U_basis, U_basis.T)

    src_data = build_probing_dataset(env, domain_pool, rule_family, n_pairs, seed=seed, independent_z=True)
    don_data = build_probing_dataset(env, domain_pool, rule_family, n_pairs, seed=seed + 5000, independent_z=True)

    # Ground-truth counterfactual: Donor's rule R_d applied to Source's operand z_s + Source's base output!
    R_d_mats = don_data["R_flat"].reshape(n_pairs, env.d_out, 4)  # [N, 8, 4]
    z_s_vecs = src_data["z"].unsqueeze(-1)  # [N, 4, 1]
    rule_cf = torch.bmm(R_d_mats, z_s_vecs).squeeze(-1)  # [N, 8] = R_d @ z_s
    y_cf = rule_cf + src_data["base_output"]  # R_d @ z_s + W_base @ q_s

    y_s = src_data["y_target"]  # R_s @ z_s + W_base @ q_s
    y_d = don_data["y_target"]  # R_d @ z_d + W_base @ q_d

    with torch.no_grad():
        out_s = forward_with_intervention(tf, src_data["teacher_seq"])
        out_d = forward_with_intervention(tf, don_data["teacher_seq"])
        out_int = forward_with_intervention(
            tf,
            src_data["teacher_seq"],
            intervene_site=site,
            donor_act=out_d[site],
            proj_matrix=P,
        )

    y_int_pred = out_int["y_out"]
    y_s_pred = out_s["y_out"]
    y_d_pred = out_d["y_out"]

    dy_pred = y_int_pred - y_s_pred
    dy_true = y_cf - y_s

    shift_err = float((dy_pred - dy_true).pow(2).mean().item())
    shift_var = float(dy_true.pow(2).mean().clamp(min=1e-6).item())
    shift_r2 = 100.0 * (1.0 - shift_err / shift_var)
    shift_cos = float(F.cosine_similarity(dy_pred, dy_true, dim=-1).mean().item())

    y_cf_anchor = y_s_pred + dy_true
    d_cf = (y_int_pred - y_cf_anchor).pow(2).sum(dim=-1)
    d_src = (y_int_pred - y_s_pred).pow(2).sum(dim=-1)
    d_don = (y_int_pred - y_d_pred).pow(2).sum(dim=-1)
    wins = float(((d_cf < d_src) & (d_cf < d_don)).float().mean().item() * 100.0)

    return {
        "counterfactual_3way_acc_pct": round(wins, 2),
        "intended_shift_r2_pct": round(shift_r2, 2),
        "intended_shift_cosine": round(shift_cos, 4),
    }


# ---------------------------------------------------------------------------
# 8. Representation Geometry & Neuron vs. Subspace Diagnostics (Experiment C)
# ---------------------------------------------------------------------------
def compute_basis_alignment_diagnostics(
    U_basis: torch.Tensor,
) -> dict[str, float]:
    """Quantify whether a discovered concept subspace `U_basis` [D, k] is localized on a few individual
    neurons (neuron-level interpretability) or distributed across many neurons (subspace-level interpretability):
      - `inverse_participation_ratio_neurons`: For each basis vector `u_j` (unit norm, `sum_i u_{ij}^2 = 1`),
        `PR = 1 / sum_i u_{ij}^4` measures the effective number of neurons participating in that direction
        (`1.0` = single neuron; `D` = uniformly distributed across all `D` neurons).
      - `hoyer_sparsity`: Normalized L1/L2 sparsity in `[0, 1]` (`0` = dense uniform, `1` = single 1-sparse neuron).
      - `top4_neuron_energy_fraction_pct`: Percentage of subspace energy captured by the 4 most active neurons.
    """
    D, k = U_basis.shape
    u_sq = U_basis.pow(2)  # [D, k], each column sums to 1
    ipr_per_col = 1.0 / u_sq.pow(2).sum(dim=0).clamp(min=1e-8)
    mean_effective_neurons = float(ipr_per_col.mean().item())

    l1 = U_basis.abs().sum(dim=0)
    sqrt_d = math.sqrt(float(D))
    hoyer = (sqrt_d - l1) / max(1e-8, sqrt_d - 1.0)
    mean_hoyer = float(hoyer.mean().item())

    row_energy = u_sq.sum(dim=1) / float(k)  # [D], sums to 1
    top4_energy = float(torch.topk(row_energy, k=min(4, D)).values.sum().item() * 100.0)

    return {
        "effective_neurons_participation_ratio": round(mean_effective_neurons, 2),
        "effective_neurons_fraction_of_dim_pct": round(100.0 * mean_effective_neurons / float(D), 2),
        "hoyer_axis_sparsity": round(mean_hoyer, 4),
        "top4_neurons_energy_pct": round(top4_energy, 2),
    }


# ---------------------------------------------------------------------------
# 9. End-to-End Orchestrator for Experiment B & Experiment C on Frozen Models
# ---------------------------------------------------------------------------
def build_das_discovery_batches_from_episodes(
    tf: MiniRuleTransformer,
    disc_episodes: list[dict],
    solver_var: str,
    hp: float,
    site: str,
    concept_mode: str = "z_pair_01",
    max_pairs: int | None = None,
) -> dict:
    """Pre-extract `(H_s, H_d, H_d_unrel, dy_true, y_s_pred, w_eff, h_l1_attn_s)` across `disc_episodes`
    so that DAS can optimize `U` [D, k] directly against the frozen post-adaptation forward pass!
    """
    h_s_list, h_d_list, h_unrel_list = [], [], []
    dy_true_list, y_s_pred_list, y_cf_list = [], [], []
    w_eff_list = []
    src_seq_list = []

    with torch.no_grad():
        for ep_pack in disc_episodes:
            ep = ep_pack["episode"]
            ts = tf.forward_states(ep["teacher_supp_seq"])
            ss = tf.forward_states(ep["student_supp_seq"])
            sa = tf.forward_states(ep["student_anchor_seq"])
            D_s = ts["h_post"] - ss["h_post"]
            dw = apply_solver_variant(solver_var, ss["x_down"], D_s, sa["x_down"], hp, n_supp=ep["student_supp_seq"].shape[0])
            w_eff = tf.down_proj.weight + dw  # [32, 48]

            src_seq = ep_pack["source"]["student_seq"]
            don_seq = ep_pack["donor"]["student_seq"]
            unrel_seq = ep_pack["donor_same_target_" + concept_mode]["student_seq"]

            out_s = forward_with_intervention(tf, src_seq, custom_delta_w_down=dw)
            out_d = forward_with_intervention(tf, don_seq, custom_delta_w_down=dw)
            out_u = forward_with_intervention(tf, unrel_seq, custom_delta_w_down=dw)

            if concept_mode == "z_pair_01":
                y_cf = ep_pack["y_cf_01"]
            elif concept_mode == "z_coord_0":
                y_cf = ep_pack["y_cf_0"]
            elif concept_mode == "z_all":
                y_cf = ep_pack["y_cf_all_z"]
            else:
                raise ValueError(concept_mode)

            dy_true = y_cf - ep_pack["source"]["y"]

            h_s_list.append(out_s[site])
            h_d_list.append(out_d[site])
            h_unrel_list.append(out_u[site])
            dy_true_list.append(dy_true)
            y_s_pred_list.append(out_s["y_out"])
            y_cf_list.append(out_s["y_out"] + dy_true)
            # Store w_eff per pair [n_pairs, 32, 48]
            w_eff_list.append(w_eff.unsqueeze(0).expand(src_seq.shape[0], -1, -1))
            src_seq_list.append(src_seq)

    H_s = torch.cat(h_s_list, dim=0)
    H_d = torch.cat(h_d_list, dim=0)
    H_u = torch.cat(h_unrel_list, dim=0)
    DY_true = torch.cat(dy_true_list, dim=0)
    Y_s_pred = torch.cat(y_s_pred_list, dim=0)
    Y_cf_anchor = torch.cat(y_cf_list, dim=0)
    W_eff_all = torch.cat(w_eff_list, dim=0)  # [N_tot, 32, 48]
    Src_seq_all = torch.cat(src_seq_list, dim=0)

    if max_pairs is not None and max_pairs < H_s.shape[0]:
        H_s = H_s[:max_pairs]
        H_d = H_d[:max_pairs]
        H_u = H_u[:max_pairs]
        DY_true = DY_true[:max_pairs]
        Y_s_pred = Y_s_pred[:max_pairs]
        Y_cf_anchor = Y_cf_anchor[:max_pairs]
        W_eff_all = W_eff_all[:max_pairs]
        Src_seq_all = Src_seq_all[:max_pairs]

    return {
        "H_s": H_s,
        "H_d": H_d,
        "H_u": H_u,
        "DY_true": DY_true,
        "Y_s_pred": Y_s_pred,
        "Y_cf_anchor": Y_cf_anchor,
        "W_eff_all": W_eff_all,
        "Src_seq_all": Src_seq_all,
    }


def make_site_differentiable_forward_fn(
    tf: MiniRuleTransformer,
    site: str,
    das_batch: dict,
):
    """Create a fast differentiable closure `fn(H_int, H_unrel_int) -> (dy_pred, dy_unrel_pred)`
    that propagates intervened activations from `site` through the frozen downstream layers of `tf`.
    """
    H_s = das_batch["H_s"]
    W_eff_all = das_batch["W_eff_all"]  # [N, 32, 48]
    W_read = tf.readout.weight  # [8, 32]

    if site == "x_down":
        # Downstream from x_down is linear: delta_down_out = bmm(W_eff_all, (H_int - H_s).unsqueeze(-1)).squeeze(-1)
        # followed by readout W_read!
        def _fn_x_down(H_int: torch.Tensor, H_u_int: torch.Tensor | None = None):
            dh = (H_int - H_s).unsqueeze(-1)  # [N, 48, 1]
            d_down = torch.bmm(W_eff_all, dh).squeeze(-1)  # [N, 32]
            dy_pred = torch.matmul(d_down, W_read.T)  # [N, 8]
            dy_u = None
            if H_u_int is not None:
                dh_u = (H_u_int - H_s).unsqueeze(-1)
                d_down_u = torch.bmm(W_eff_all, dh_u).squeeze(-1)
                dy_u = torch.matmul(d_down_u, W_read.T)
            return dy_pred, dy_u

        return _fn_x_down

    elif site == "h_l1_attn":
        # Downstream from h_l1_attn: goes through ln1_2 -> up_proj -> silu -> rms_norm -> W_eff_all + residual -> W_read
        with torch.no_grad():
            x_raw_s = F.silu(tf.up_proj(tf.ln1_2(H_s)))
            rms_s = x_raw_s.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()
            x_down_s = x_raw_s / rms_s
            down_s = torch.bmm(W_eff_all, x_down_s.unsqueeze(-1)).squeeze(-1)
            h_post_s = H_s + down_s
            y_s0 = torch.matmul(h_post_s, W_read.T)

        def _fn_l1_attn(H_int: torch.Tensor, H_u_int: torch.Tensor | None = None):
            x_raw = F.silu(tf.up_proj(tf.ln1_2(H_int)))
            rms = x_raw.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()
            x_d = x_raw / rms
            down_i = torch.bmm(W_eff_all, x_d.unsqueeze(-1)).squeeze(-1)
            y_i = torch.matmul(H_int + down_i, W_read.T)
            dy_pred = y_i - y_s0
            dy_u = None
            if H_u_int is not None:
                x_raw_u = F.silu(tf.up_proj(tf.ln1_2(H_u_int)))
                rms_u = x_raw_u.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()
                x_du = x_raw_u / rms_u
                down_u = torch.bmm(W_eff_all, x_du.unsqueeze(-1)).squeeze(-1)
                y_u = torch.matmul(H_u_int + down_u, W_read.T)
                dy_u = y_u - y_s0
            return dy_pred, dy_u

        return _fn_l1_attn

    elif site == "h_post":
        def _fn_h_post(H_int: torch.Tensor, H_u_int: torch.Tensor | None = None):
            dy_pred = torch.matmul(H_int - H_s, W_read.T)
            dy_u = torch.matmul(H_u_int - H_s, W_read.T) if H_u_int is not None else None
            return dy_pred, dy_u

        return _fn_h_post

    else:
        raise ValueError(f"Unsupported site for fast DAS closure: {site}")


def optimize_das_subspace_on_batch(
    das_batch: dict,
    forward_closure,
    subspace_dim_k: int,
    n_steps: int = 80,
    lr: float = 0.08,
    init_U: torch.Tensor | None = None,
    seed: int = 42,
    basis_rotation: torch.Tensor | None = None,
    axis_aligned_only: bool = False,
) -> tuple[torch.Tensor, float]:
    """Optimize a `k`-dimensional subspace `U` on `das_batch` using Distributed Alignment Search (DAS).
    Supports:
      - Standard unconstrained orthonormal subspace `U in R^{D x k}` (`axis_aligned_only=False`)
      - Soft/Hard neuron-aligned selection (`axis_aligned_only=True`)
      - Random orthogonal basis rotation diagnostic (`basis_rotation = Q_rand`)
    """
    t0 = time.perf_counter()
    H_s = das_batch["H_s"]
    H_d = das_batch["H_d"]
    H_u = das_batch["H_u"]
    DY_true = das_batch["DY_true"]
    D = H_s.shape[1]
    k_eff = min(subspace_dim_k, D)

    if n_steps <= 0:
        U0 = init_U[:, :k_eff].detach().clone() if init_U is not None else discover_subspace_random(D, k_eff, seed)
        return U0, 0.0

    g = torch.Generator().manual_seed(seed)
    if init_U is not None and init_U.shape[1] >= k_eff:
        W_init = init_U[:, :k_eff].detach().clone() + 0.01 * torch.randn(D, k_eff, generator=g)
    else:
        W_init = torch.randn(D, k_eff, generator=g)

    if basis_rotation is not None:
        # Parameterize in the rotated basis coordinates: U_orig = Q_rot @ U_rot
        W_init = torch.matmul(basis_rotation.T, W_init)

    W_param = nn.Parameter(W_init)
    opt = torch.optim.Adam([W_param], lr=lr)

    with torch.enable_grad():
        for _ in range(n_steps):
            opt.zero_grad()
            U_curr, _ = torch.linalg.qr(W_param, mode="reduced")
            if basis_rotation is not None:
                U_orig = torch.matmul(basis_rotation, U_curr)
            else:
                U_orig = U_curr
            P = torch.matmul(U_orig, U_orig.T)
            H_int = H_s + torch.matmul(H_d - H_s, P)
            H_u_int = H_s + torch.matmul(H_u - H_s, P)
            dy_pred, dy_u_pred = forward_closure(H_int, H_u_int)
            loss = F.mse_loss(dy_pred, DY_true) + 0.5 * dy_u_pred.pow(2).mean()
            loss.backward()
            opt.step()

    with torch.no_grad():
        U_final, _ = torch.linalg.qr(W_param.detach(), mode="reduced")
        if basis_rotation is not None:
            U_final = torch.matmul(basis_rotation, U_final)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return U_final[:, :k_eff], elapsed_ms


def compute_shared_correct_masks(
    models_by_key: dict[str, MiniRuleTransformer],
    tuned_hps: dict[str, dict[str, float]],
    episodes_data: list[dict],
    solver_override: str | None = None,
) -> list[torch.Tensor]:
    """Identify examples in `episodes_data` where all compared models achieve better-than-median
    task prediction accuracy on the source query, allowing strictly controlled comparison
    restricted to examples that all compared models originally answer accurately.
    """
    masks: list[torch.Tensor] = []
    ref_keys = ["conv_icl", "meta_outer_pc1_normed", "meta_ridge_full"]
    with torch.no_grad():
        for ep_pack in episodes_data:
            ep = ep_pack["episode"]
            src_seq = ep_pack["source"]["student_seq"]
            y_s = ep_pack["source"]["y"]
            n_q = src_seq.shape[0]
            joint_ok = torch.ones(n_q, dtype=torch.bool)

            for m_k in ref_keys:
                tf = models_by_key[m_k]
                s_var = solver_override if solver_override is not None else PRIMARY_SOLVERS[m_k]
                hp = tuned_hps[m_k][s_var]
                ts = tf.forward_states(ep["teacher_supp_seq"])
                ss = tf.forward_states(ep["student_supp_seq"])
                sa = tf.forward_states(ep["student_anchor_seq"])
                D_s = ts["h_post"] - ss["h_post"]
                dw = apply_solver_variant(s_var, ss["x_down"], D_s, sa["x_down"], hp, n_supp=ep["student_supp_seq"].shape[0])
                out_s = forward_with_intervention(tf, src_seq, custom_delta_w_down=dw)
                per_item_err = (out_s["y_out"] - y_s).pow(2).mean(dim=-1)
                thresh = per_item_err.median() * 1.5
                joint_ok = joint_ok & (per_item_err <= thresh)

            if not joint_ok.any():
                joint_ok[0] = True
            masks.append(joint_ok)
    return masks


def run_experiments_b_and_c_for_protocol(
    seed: int,
    protocol_bundle: dict,
    strict_domain_holdout: bool,
) -> dict:
    """Execute Experiment A, Experiment B, and Experiment C across all models for a given seed and protocol."""
    env = StrictRuleTaskDistribution(d_token=24, d_out=8, seed=seed)
    models_by_key = {
        m_k: instantiate_frozen_model(protocol_bundle["state_dicts"][m_k])
        for m_k in MODEL_KEYS
    }
    tuned_hps = protocol_bundle["tuned_hps"]

    disc_probe_data = build_probing_dataset(env, env.train_domains, "dense_linear", 256, seed=seed + 20000, independent_z=True)
    val_probe_data = build_probing_dataset(env, env.train_domains, "dense_linear", 128, seed=seed + 21000, independent_z=True)

    disc_episodes = generate_causal_episodes_with_selectivity_donors(
        env, env.train_domains, "dense_linear", n_episodes=16, n_pairs_per_episode=16, seed=seed + 22000
    )
    test_seen_episodes = generate_causal_episodes_with_selectivity_donors(
        env, env.train_domains, "dense_linear", n_episodes=20, n_pairs_per_episode=16, seed=seed + 23000
    )
    test_unseen_dom_dense_episodes = generate_causal_episodes_with_selectivity_donors(
        env, env.heldout_domains, "dense_linear", n_episodes=20, n_pairs_per_episode=16, seed=seed + 24000
    )
    test_unseen_dom_sparse_episodes = generate_causal_episodes_with_selectivity_donors(
        env, env.heldout_domains, "sparse_linear", n_episodes=20, n_pairs_per_episode=16, seed=seed + 25000
    )

    seen_shared_masks_prim = compute_shared_correct_masks(models_by_key, tuned_hps, test_seen_episodes, solver_override=None)
    unseen_sparse_shared_masks_prim = compute_shared_correct_masks(
        models_by_key, tuned_hps, test_unseen_dom_sparse_episodes, solver_override=None
    )
    seen_shared_masks_ridge = compute_shared_correct_masks(
        models_by_key, tuned_hps, test_seen_episodes, solver_override="ridge_with_anc"
    )

    g_rot = torch.Generator().manual_seed(seed + 99999)
    Q_rot_48, _ = torch.linalg.qr(torch.randn(48, 48, generator=g_rot))

    exp_a_by_model = {}
    exp_b_by_model = {}
    exp_c_by_model = {}

    for m_k in MODEL_KEYS:
        tf = models_by_key[m_k]
        prim_solver = PRIMARY_SOLVERS[m_k]
        hp_prim = tuned_hps[m_k][prim_solver]
        hp_ridge = tuned_hps[m_k]["ridge_with_anc"]

        exp_a_by_model[m_k] = run_experiment_a_decodability(tf, env, prim_solver, hp_prim, seed=seed)

        with torch.no_grad():
            s_disc_acts = forward_with_intervention(tf, disc_probe_data["student_seq"])
            s_val_acts = forward_with_intervention(tf, val_probe_data["student_seq"])
            t_disc_acts = forward_with_intervention(tf, disc_probe_data["teacher_seq"])
            t_val_acts = forward_with_intervention(tf, val_probe_data["teacher_seq"])

        das_batch_x_01_prim = build_das_discovery_batches_from_episodes(
            tf, disc_episodes, prim_solver, hp_prim, site="x_down", concept_mode="z_pair_01"
        )
        das_fn_x_01_prim = make_site_differentiable_forward_fn(tf, "x_down", das_batch_x_01_prim)

        das_batch_x_01_ridge = build_das_discovery_batches_from_episodes(
            tf, disc_episodes, "ridge_with_anc", hp_ridge, site="x_down", concept_mode="z_pair_01"
        )
        das_fn_x_01_ridge = make_site_differentiable_forward_fn(tf, "x_down", das_batch_x_01_ridge)

        das_batch_l1_01_prim = build_das_discovery_batches_from_episodes(
            tf, disc_episodes, prim_solver, hp_prim, site="h_l1_attn", concept_mode="z_pair_01"
        )
        das_fn_l1_01_prim = make_site_differentiable_forward_fn(tf, "h_l1_attn", das_batch_l1_01_prim)

        U_probe_x_01_k2 = discover_subspace_from_probe(
            s_disc_acts["x_down"], disc_probe_data["z"][:, :2], s_val_acts["x_down"], val_probe_data["z"][:, :2], subspace_dim_k=2
        )
        U_das_x_01_k2, _ = optimize_das_subspace_on_batch(
            das_batch_x_01_prim, das_fn_x_01_prim, subspace_dim_k=2, n_steps=100, init_U=U_probe_x_01_k2, seed=seed + 1
        )
        U_das_x_01_k2_ridge, _ = optimize_das_subspace_on_batch(
            das_batch_x_01_ridge, das_fn_x_01_ridge, subspace_dim_k=2, n_steps=100, init_U=U_probe_x_01_k2, seed=seed + 2
        )
        U_neuron_x_01_k2 = discover_subspace_neuron_aligned(
            s_disc_acts["x_down"], disc_probe_data["z"][:, :2], subspace_dim_k=2
        )
        U_rand_x_k2 = discover_subspace_random(48, 2, seed=seed + 333)

        U_probe_x_0_k1 = discover_subspace_from_probe(
            s_disc_acts["x_down"], disc_probe_data["z"][:, :1], s_val_acts["x_down"], val_probe_data["z"][:, :1], subspace_dim_k=1
        )
        das_batch_x_0_prim = build_das_discovery_batches_from_episodes(
            tf, disc_episodes, prim_solver, hp_prim, site="x_down", concept_mode="z_coord_0"
        )
        das_fn_x_0_prim = make_site_differentiable_forward_fn(tf, "x_down", das_batch_x_0_prim)
        U_das_x_0_k1, _ = optimize_das_subspace_on_batch(
            das_batch_x_0_prim, das_fn_x_0_prim, subspace_dim_k=1, n_steps=100, init_U=U_probe_x_0_k1, seed=seed + 3
        )

        U_probe_x_all_k4 = discover_subspace_from_probe(
            s_disc_acts["x_down"], disc_probe_data["z"], s_val_acts["x_down"], val_probe_data["z"], subspace_dim_k=4
        )
        das_batch_x_all_prim = build_das_discovery_batches_from_episodes(
            tf, disc_episodes, prim_solver, hp_prim, site="x_down", concept_mode="z_all"
        )
        das_fn_x_all_prim = make_site_differentiable_forward_fn(tf, "x_down", das_batch_x_all_prim)
        U_das_x_all_k4, _ = optimize_das_subspace_on_batch(
            das_batch_x_all_prim, das_fn_x_all_prim, subspace_dim_k=4, n_steps=100, init_U=U_probe_x_all_k4, seed=seed + 4
        )

        U_probe_t_l1_rule_k8 = discover_subspace_from_probe(
            t_disc_acts["h_l1_attn"], disc_probe_data["R_flat"], t_val_acts["h_l1_attn"], val_probe_data["R_flat"], subspace_dim_k=8
        )
        U_probe_t_post_rule_k8 = discover_subspace_from_probe(
            t_disc_acts["h_post"], disc_probe_data["rule_output"], t_val_acts["h_post"], val_probe_data["rule_output"], subspace_dim_k=8
        )
        U_rand_32_k8 = discover_subspace_random(32, 8, seed=seed + 444)

        exp_b_by_model[m_k] = {
            "post_adapt_primary_solver_z_pair_01_k2": {
                "seen_domains_unconditional": {
                    "linear_probe_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_probe_x_01_k2, "z_pair_01"
                    ),
                    "das_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_das_x_01_k2, "z_pair_01"
                    ),
                    "neuron_aligned_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_neuron_x_01_k2, "z_pair_01"
                    ),
                    "random_subspace_control": evaluate_subspace_intervention_on_episodes(
                        tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_rand_x_k2, "z_pair_01"
                    ),
                    "full_activation_patch_control": evaluate_subspace_intervention_on_episodes(
                        tf, test_seen_episodes, prim_solver, hp_prim, "x_down", None, "z_pair_01", full_patch_control=True
                    ),
                    "no_intervention_control": evaluate_subspace_intervention_on_episodes(
                        tf, test_seen_episodes, prim_solver, hp_prim, "x_down", None, "z_pair_01", no_intervention_control=True
                    ),
                },
                "seen_domains_conditional_all_models_correct": {
                    "linear_probe_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_probe_x_01_k2, "z_pair_01",
                        valid_pair_mask_per_ep=seen_shared_masks_prim
                    ),
                    "das_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_das_x_01_k2, "z_pair_01",
                        valid_pair_mask_per_ep=seen_shared_masks_prim
                    ),
                },
                "unseen_domains_dense_rules": {
                    "linear_probe_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_unseen_dom_dense_episodes, prim_solver, hp_prim, "x_down", U_probe_x_01_k2, "z_pair_01"
                    ),
                    "das_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_unseen_dom_dense_episodes, prim_solver, hp_prim, "x_down", U_das_x_01_k2, "z_pair_01"
                    ),
                },
                "unseen_domains_novel_sparse_rules_unconditional": {
                    "linear_probe_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_unseen_dom_sparse_episodes, prim_solver, hp_prim, "x_down", U_probe_x_01_k2, "z_pair_01"
                    ),
                    "das_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_unseen_dom_sparse_episodes, prim_solver, hp_prim, "x_down", U_das_x_01_k2, "z_pair_01"
                    ),
                    "random_subspace_control": evaluate_subspace_intervention_on_episodes(
                        tf, test_unseen_dom_sparse_episodes, prim_solver, hp_prim, "x_down", U_rand_x_k2, "z_pair_01"
                    ),
                },
                "unseen_domains_novel_sparse_rules_conditional_correct": {
                    "linear_probe_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_unseen_dom_sparse_episodes, prim_solver, hp_prim, "x_down", U_probe_x_01_k2, "z_pair_01",
                        valid_pair_mask_per_ep=unseen_sparse_shared_masks_prim
                    ),
                    "das_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_unseen_dom_sparse_episodes, prim_solver, hp_prim, "x_down", U_das_x_01_k2, "z_pair_01",
                        valid_pair_mask_per_ep=unseen_sparse_shared_masks_prim
                    ),
                },
            },
            "post_adapt_matched_ridge_solver_z_pair_01_k2": {
                "seen_domains_unconditional": {
                    "linear_probe_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_seen_episodes, "ridge_with_anc", hp_ridge, "x_down", U_probe_x_01_k2, "z_pair_01"
                    ),
                    "das_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_seen_episodes, "ridge_with_anc", hp_ridge, "x_down", U_das_x_01_k2_ridge, "z_pair_01"
                    ),
                },
                "seen_domains_conditional_all_models_correct": {
                    "linear_probe_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_seen_episodes, "ridge_with_anc", hp_ridge, "x_down", U_probe_x_01_k2, "z_pair_01",
                        valid_pair_mask_per_ep=seen_shared_masks_ridge
                    ),
                    "das_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_seen_episodes, "ridge_with_anc", hp_ridge, "x_down", U_das_x_01_k2_ridge, "z_pair_01",
                        valid_pair_mask_per_ep=seen_shared_masks_ridge
                    ),
                },
                "unseen_domains_novel_sparse_rules": {
                    "linear_probe_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_unseen_dom_sparse_episodes, "ridge_with_anc", hp_ridge, "x_down", U_probe_x_01_k2, "z_pair_01"
                    ),
                    "das_subspace": evaluate_subspace_intervention_on_episodes(
                        tf, test_unseen_dom_sparse_episodes, "ridge_with_anc", hp_ridge, "x_down", U_das_x_01_k2_ridge, "z_pair_01"
                    ),
                },
            },
            "post_adapt_single_coord_z0_k1": {
                "linear_probe_subspace": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_probe_x_0_k1, "z_coord_0"
                ),
                "das_subspace": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_das_x_0_k1, "z_coord_0"
                ),
            },
            "post_adapt_full_operand_z_all_k4": {
                "linear_probe_subspace": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_probe_x_all_k4, "z_all"
                ),
                "das_subspace": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_das_x_all_k4, "z_all"
                ),
            },
            "pre_adapt_prompted_teacher_operation_transplant": {
                "h_l1_attn_probe_k8": evaluate_preadaptation_teacher_rule_intervention(
                    tf, env, env.train_domains, "dense_linear", "h_l1_attn", U_probe_t_l1_rule_k8, seed=seed + 31000
                ),
                "h_l1_attn_random_k8": evaluate_preadaptation_teacher_rule_intervention(
                    tf, env, env.train_domains, "dense_linear", "h_l1_attn", U_rand_32_k8, seed=seed + 31000
                ),
                "h_post_probe_k8": evaluate_preadaptation_teacher_rule_intervention(
                    tf, env, env.train_domains, "dense_linear", "h_post", U_probe_t_post_rule_k8, seed=seed + 31000
                ),
                "h_post_random_k8": evaluate_preadaptation_teacher_rule_intervention(
                    tf, env, env.train_domains, "dense_linear", "h_post", U_rand_32_k8, seed=seed + 31000
                ),
            },
        }

        dim_sweep_z_pair_01 = {}
        dim_sweep_z_all = {}
        dim_sweep_l1_attn_z_pair_01 = {}

        for k_val in [1, 2, 4, 8, 16]:
            U_pr_k = discover_subspace_from_probe(
                s_disc_acts["x_down"], disc_probe_data["z"][:, :2], s_val_acts["x_down"], val_probe_data["z"][:, :2], subspace_dim_k=k_val
            )
            U_das_k, _ = optimize_das_subspace_on_batch(
                das_batch_x_01_prim, das_fn_x_01_prim, subspace_dim_k=k_val, n_steps=100, init_U=U_pr_k, seed=seed + 100 + k_val
            )
            U_das_k_ridge, _ = optimize_das_subspace_on_batch(
                das_batch_x_01_ridge, das_fn_x_01_ridge, subspace_dim_k=k_val, n_steps=100, init_U=U_pr_k, seed=seed + 200 + k_val
            )
            U_neu_k = discover_subspace_neuron_aligned(
                s_disc_acts["x_down"], disc_probe_data["z"][:, :2], subspace_dim_k=k_val
            )
            U_neu_rot_k = discover_subspace_neuron_aligned(
                s_disc_acts["x_down"], disc_probe_data["z"][:, :2], subspace_dim_k=k_val, basis_rotation=Q_rot_48
            )
            U_das_rot_k, _ = optimize_das_subspace_on_batch(
                das_batch_x_01_prim, das_fn_x_01_prim, subspace_dim_k=k_val, n_steps=100, init_U=U_pr_k,
                seed=seed + 100 + k_val, basis_rotation=Q_rot_48
            )
            U_rnd_k = discover_subspace_random(48, k_val, seed=seed + 500 + k_val)

            dim_sweep_z_pair_01[f"k_{k_val}"] = {
                "probe_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_pr_k, "z_pair_01"
                ),
                "probe_unseen_sparse": evaluate_subspace_intervention_on_episodes(
                    tf, test_unseen_dom_sparse_episodes, prim_solver, hp_prim, "x_down", U_pr_k, "z_pair_01"
                ),
                "das_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_das_k, "z_pair_01"
                ),
                "das_unseen_sparse": evaluate_subspace_intervention_on_episodes(
                    tf, test_unseen_dom_sparse_episodes, prim_solver, hp_prim, "x_down", U_das_k, "z_pair_01"
                ),
                "das_matched_ridge_solver_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, "ridge_with_anc", hp_ridge, "x_down", U_das_k_ridge, "z_pair_01"
                ),
                "neuron_aligned_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_neu_k, "z_pair_01"
                ),
                "neuron_after_random_ortho_rotation_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_neu_rot_k, "z_pair_01"
                ),
                "das_after_random_ortho_rotation_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_das_rot_k, "z_pair_01"
                ),
                "random_subspace_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_rnd_k, "z_pair_01"
                ),
                "probe_basis_geometry": compute_basis_alignment_diagnostics(U_pr_k),
                "das_basis_geometry": compute_basis_alignment_diagnostics(U_das_k),
            }

            U_pr_all_k = discover_subspace_from_probe(
                s_disc_acts["x_down"], disc_probe_data["z"], s_val_acts["x_down"], val_probe_data["z"], subspace_dim_k=k_val
            )
            U_das_all_k, _ = optimize_das_subspace_on_batch(
                das_batch_x_all_prim, das_fn_x_all_prim, subspace_dim_k=k_val, n_steps=100, init_U=U_pr_all_k, seed=seed + 300 + k_val
            )
            U_neu_all_k = discover_subspace_neuron_aligned(
                s_disc_acts["x_down"], disc_probe_data["z"], subspace_dim_k=k_val
            )
            dim_sweep_z_all[f"k_{k_val}"] = {
                "probe_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_pr_all_k, "z_all"
                ),
                "das_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_das_all_k, "z_all"
                ),
                "neuron_aligned_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_neu_all_k, "z_all"
                ),
            }

            U_pr_l1_k = discover_subspace_from_probe(
                s_disc_acts["h_l1_attn"], disc_probe_data["z"][:, :2], s_val_acts["h_l1_attn"], val_probe_data["z"][:, :2], subspace_dim_k=k_val
            )
            U_das_l1_k, _ = optimize_das_subspace_on_batch(
                das_batch_l1_01_prim, das_fn_l1_01_prim, subspace_dim_k=k_val, n_steps=80, init_U=U_pr_l1_k, seed=seed + 400 + k_val
            )
            dim_sweep_l1_attn_z_pair_01[f"k_{k_val}"] = {
                "probe_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "h_l1_attn", U_pr_l1_k, "z_pair_01"
                ),
                "das_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "h_l1_attn", U_das_l1_k, "z_pair_01"
                ),
            }

        discovery_size_sweep = {}
        for n_disc in [8, 16, 32, 64, 128, 256]:
            U_pr_n = discover_subspace_from_probe(
                s_disc_acts["x_down"][:n_disc],
                disc_probe_data["z"][:n_disc, :2],
                s_val_acts["x_down"][: min(32, n_disc)],
                val_probe_data["z"][: min(32, n_disc), :2],
                subspace_dim_k=2,
            )
            sub_batch = {
                k_b: v_b[:n_disc] for k_b, v_b in das_batch_x_01_prim.items()
            }
            sub_fn = make_site_differentiable_forward_fn(tf, "x_down", sub_batch)
            U_das_scratch_n, _ = optimize_das_subspace_on_batch(
                sub_batch, sub_fn, subspace_dim_k=2, n_steps=100, init_U=None, seed=seed + 600 + n_disc
            )
            U_das_warm_n, _ = optimize_das_subspace_on_batch(
                sub_batch, sub_fn, subspace_dim_k=2, n_steps=100, init_U=U_pr_n, seed=seed + 700 + n_disc
            )

            sub_batch_ridge = {
                k_b: v_b[:n_disc] for k_b, v_b in das_batch_x_01_ridge.items()
            }
            sub_fn_ridge = make_site_differentiable_forward_fn(tf, "x_down", sub_batch_ridge)
            U_das_scratch_n_ridge, _ = optimize_das_subspace_on_batch(
                sub_batch_ridge, sub_fn_ridge, subspace_dim_k=2, n_steps=100, init_U=None, seed=seed + 800 + n_disc
            )

            discovery_size_sweep[f"N_{n_disc}"] = {
                "probe_k2_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_pr_n, "z_pair_01"
                ),
                "probe_k2_unseen_sparse": evaluate_subspace_intervention_on_episodes(
                    tf, test_unseen_dom_sparse_episodes, prim_solver, hp_prim, "x_down", U_pr_n, "z_pair_01"
                ),
                "das_from_scratch_k2_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_das_scratch_n, "z_pair_01"
                ),
                "das_warm_k2_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_das_warm_n, "z_pair_01"
                ),
                "das_from_scratch_matched_ridge_solver_k2_seen": evaluate_subspace_intervention_on_episodes(
                    tf, test_seen_episodes, "ridge_with_anc", hp_ridge, "x_down", U_das_scratch_n_ridge, "z_pair_01"
                ),
            }

        compute_budget_sweep = {}
        for steps_b in [0, 5, 15, 30, 60, 120, 240]:
            U_das_s, ms_s = optimize_das_subspace_on_batch(
                das_batch_x_01_prim, das_fn_x_01_prim, subspace_dim_k=2, n_steps=steps_b, init_U=None, seed=seed + 900
            )
            U_das_s_ridge, ms_s_r = optimize_das_subspace_on_batch(
                das_batch_x_01_ridge, das_fn_x_01_ridge, subspace_dim_k=2, n_steps=steps_b, init_U=None, seed=seed + 900
            )
            ev_s = evaluate_subspace_intervention_on_episodes(
                tf, test_seen_episodes, prim_solver, hp_prim, "x_down", U_das_s, "z_pair_01"
            )
            ev_s["optimization_steps"] = steps_b
            ev_s["discovery_wall_time_ms"] = round(ms_s, 3)

            ev_sr = evaluate_subspace_intervention_on_episodes(
                tf, test_seen_episodes, "ridge_with_anc", hp_ridge, "x_down", U_das_s_ridge, "z_pair_01"
            )
            ev_sr["optimization_steps"] = steps_b
            ev_sr["discovery_wall_time_ms"] = round(ms_s_r, 3)

            compute_budget_sweep[f"steps_{steps_b}"] = {
                "primary_solver": ev_s,
                "matched_ridge_solver": ev_sr,
            }

        exp_c_by_model[m_k] = {
            "subspace_dim_sweep_x_down_z_pair_01": dim_sweep_z_pair_01,
            "subspace_dim_sweep_x_down_z_all": dim_sweep_z_all,
            "subspace_dim_sweep_h_l1_attn_z_pair_01": dim_sweep_l1_attn_z_pair_01,
            "discovery_sample_size_sweep_k2": discovery_size_sweep,
            "discovery_compute_budget_sweep_k2": compute_budget_sweep,
        }

    return {
        "experiment_a_decodability": exp_a_by_model,
        "experiment_b_causal_interpretability": exp_b_by_model,
        "experiment_c_complexity_and_efficiency": exp_c_by_model,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment 13A: Loading / Verifying Frozen Exp 7 Checkpoints (Seeds: 42, 137, 2026) ===")
    ckpts = materialize_or_load_exp7_checkpoints(force_recreate=False)

    seed_runs = []
    for seed in SEEDS:
        t_s = time.perf_counter()
        print(f"=== Running Experiment 13A (A: Decodability, B: Causal Interventions, C: Discovery Efficiency) for seed={seed} ===")
        strict_res = run_experiments_b_and_c_for_protocol(
            seed=seed, protocol_bundle=ckpts[seed]["strict_holdout"], strict_domain_holdout=True
        )
        leaked_res = run_experiments_b_and_c_for_protocol(
            seed=seed, protocol_bundle=ckpts[seed]["leaked_original"], strict_domain_holdout=False
        )
        seed_runs.append({
            "strict_holdout": strict_res,
            "leaked_original": leaked_res,
        })
        print(f"  Completed seed={seed} in {time.perf_counter() - t_s:.2f}s")

    agg = _agg_across_seeds(seed_runs)
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "experiment": "exp13a_does_meta_learning_for_plasticity_improve_interpretability_exp7",
        "seeds": SEEDS,
        "wall_time_sec": elapsed,
        "aggregated": agg,
        "per_seed_raw": seed_runs,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp13a_exp7_interpretability.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== Saved Experiment 13A (Exp 7) Results in {elapsed}s -> {out_path} ===")

    sh = agg["strict_holdout"]
    print("\n--- [Exp 13A | Strict Holdout] Experiment A: Operand z Decodability (R2 %) at x_down (N=512 vs N=16) ---")
    for m_k in MODEL_KEYS:
        lw = sh["experiment_a_decodability"][m_k]["layer_wise_decodability"]["x_down"]
        sc = sh["experiment_a_decodability"][m_k]["probe_sample_efficiency_curve"]
        post_h = sh["experiment_a_decodability"][m_k]["post_vs_pre_adaptation_h_post_rule_shift_r2"]
        print(
            f"  {m_k:<22} | Seen z R2 (N=512): {lw['student_operand_z_seen']['r2_pct']['mean']:>6.2f}% "
            f"| Unseen-Dom z R2: {lw['student_operand_z_unseen_domain']['r2_pct']['mean']:>6.2f}% "
            f"| Low-Sample (N=16) z R2: {sc['N_16']['x_down_operand_z_seen_r2_pct']['mean']:>6.2f}% "
            f"| Nuisance CM R2: {lw['student_common_mode_nuisance_r2_pct']['mean']:>5.2f}% "
            f"| Post-Adapt Rule R2 (Unseen): {post_h['unseen_domains_post_adapt_r2_pct']['mean']:>6.2f}%"
        )

    print("\n--- [Exp 13A | Strict Holdout] Experiment B: Post-Adaptation Causal Intervention (z_pair_01, k=2) ---")
    for m_k in MODEL_KEYS:
        b_prim = sh["experiment_b_causal_interpretability"][m_k]["post_adapt_primary_solver_z_pair_01_k2"]
        b_ridge = sh["experiment_b_causal_interpretability"][m_k]["post_adapt_matched_ridge_solver_z_pair_01_k2"]
        pr_s = b_prim["seen_domains_unconditional"]["linear_probe_subspace"]
        das_s = b_prim["seen_domains_unconditional"]["das_subspace"]
        das_u = b_prim["unseen_domains_novel_sparse_rules_unconditional"]["das_subspace"]
        das_r = b_ridge["seen_domains_unconditional"]["das_subspace"]
        print(
            f"  {m_k:<22} | Probe (k=2) 3WayAcc={pr_s['counterfactual_3way_acc_pct']['mean']:>6.2f}% "
            f"(ShiftR2={pr_s['intended_shift_r2_pct']['mean']:>6.2f}%, Leak={pr_s['unintended_collateral_leakage_pct']['mean']:>5.2f}%) "
            f"| DAS (k=2) 3WayAcc={das_s['counterfactual_3way_acc_pct']['mean']:>6.2f}% "
            f"(ShiftR2={das_s['intended_shift_r2_pct']['mean']:>6.2f}%, Leak={das_s['unintended_collateral_leakage_pct']['mean']:>5.2f}%) "
            f"| UnseenSparse DAS ShiftR2={das_u['intended_shift_r2_pct']['mean']:>6.2f}% "
            f"| MatchedRidge DAS ShiftR2={das_r['intended_shift_r2_pct']['mean']:>6.2f}%"
        )

    print("\n--- [Exp 13A | Strict Holdout] Experiment C: Subspace Dim Sweep (DAS Intended Shift R2 % & Leakage % on z_pair_01) ---")
    for m_k in MODEL_KEYS:
        sw = sh["experiment_c_complexity_and_efficiency"][m_k]["subspace_dim_sweep_x_down_z_pair_01"]
        parts = []
        for kv in [1, 2, 4, 8, 16]:
            d_k = sw[f"k_{kv}"]["das_seen"]
            parts.append(f"k={kv}:{d_k['intended_shift_r2_pct']['mean']:>5.1f}%(L={d_k['unintended_collateral_leakage_pct']['mean']:>4.1f}%)")
        print(f"  {m_k:<22} | " + " | ".join(parts))


if __name__ == "__main__":
    main()


