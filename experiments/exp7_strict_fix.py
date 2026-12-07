"""Task 1 — Strict Exp 7 Fix: Zero Held-Out Domain Leakage & True Out-of-Family Non-Linear Rule Generalization.

Fixes the two methodological flaws uncovered in `analytical-consolidation/exp7_outer_vs_ridge_meta.py` during Phase 0:
  1. Strict Domain Holdout:
     In original Exp 7, `all_domains = [0..7]` (including `heldout_domains = [5, 6, 7]`) was trained on during
     Phase 1 warmup (450 steps) AND during Phase 2 via `ep_any` (450 steps).
     Here, in `strict_holdout` mode, Phase 1 warmup and Phase 2 `ep_any` ONLY ever sample from
     `train_domains = [0, 1, 2, 3, 4]`. `heldout_domains = [5, 6, 7]` are 100% unseen until final evaluation!
     We run both `leaked_original` and `strict_holdout` side by side across 3 seeds (42, 137, 2026) to measure
     the exact impact of the domain leak.

  2. True Out-of-Family Rule Generalization (Linear vs. Quadratic/Bilinear vs. Piecewise-Threshold):
     In original Exp 7, the "held-out rule structure" was merely a sparse 8x4 linear matrix `R_sparse`, which is
     a linear subspace of the dense 8x4 linear training rules.
     Here we evaluate all trained models and solvers on four distinct rule families:
       (F1) `dense_linear`: y = R z + W_base q  (in-distribution rule family)
       (F2) `sparse_linear`: y = R_sparse z + W_base q  (original Exp 7 held-out subset)
       (F3) `quadratic_bilinear`: y = 0.70 * R_lin z + 0.70 * R_quad phi_quad(z) + W_base q
            where phi_quad(z) = [z0*z1, z1*z2, z2*z3, (z0^2 - z3^2)/sqrt(2)] / sqrt(2)
       (F4) `piecewise_threshold`: y = R_pos * ReLU(z - 0.35) - R_neg * ReLU(-z - 0.35) + W_base q
     For non-linear families (F3, F4), we evaluate both:
       - Prompted Teacher (`teacher_prompted`): where rule tokens encode the effective rule parameters and non-linear
         query features are presented in context.
       - Direct Functional Target (`oracle_functional_shift`): where support examples provide exact functional shifts
         D_supp = W_readout^+ (y_supp - y_stud_0) for the non-linear rule f(z), directly testing whether the
         meta-learned Layer-1 SiLU representation `x_down` (in R^48) can linearly interpolate and generalize
         non-linear rules on unseen queries or whether linear meta-training collapses non-linear basis directions.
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
    evaluate_sequential_5rule_continual,
    outer_product_update,
    ridge_regression_update,
)
from math_solvers import effective_rank

from audit_exp7_confounders import apply_solver_variant

RESULTS_DIR = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------------------
# 1. Extended Task Distribution with True Out-of-Family Non-Linear Rules
# ---------------------------------------------------------------------------
class StrictRuleTaskDistribution(TransformerRuleTaskDistribution):
    """Extends TransformerRuleTaskDistribution with genuinely non-linear rule families
    (quadratic/bilinear interactions and piecewise threshold rules) and strict domain holdout.
    """

    def sample_nonlinear_episode(
        self,
        g: torch.Generator,
        domain_pool: list[int],
        rule_family: str = "dense_linear",
        n_supp: int = 10,
        n_anchor: int = 8,
        n_query: int = 16,
        fixed_domain: int | None = None,
    ) -> dict:
        if fixed_domain is not None:
            d_id = fixed_domain
        else:
            d_id = domain_pool[int(torch.randint(0, len(domain_pool), (1,), generator=g).item())]
        other_domains = [d for d in domain_pool if d != d_id] or [((d_id + 1) % 8)]

        q_supp, z_supp = self._make_query_tokens(d_id, n_supp, g)
        q_query, z_query = self._make_query_tokens(d_id, n_query, g)

        q_anc_list, q_prot_list = [], []
        for i in range(n_anchor):
            od = other_domains[i % len(other_domains)]
            qa, _ = self._make_query_tokens(od, 1, g)
            q_anc_list.append(qa)
        for i in range(n_query):
            od = other_domains[i % len(other_domains)]
            qp, _ = self._make_query_tokens(od, 1, g)
            q_prot_list.append(qp)

        q_anchor = torch.cat(q_anc_list, dim=0)
        q_prot = torch.cat(q_prot_list, dim=0)

        if rule_family == "dense_linear":
            R = torch.randn(self.d_out, 4, generator=g) * 1.25
            rule_supp = torch.matmul(R, z_supp)
            rule_query = torch.matmul(R, z_query)
            R_tok = R
        elif rule_family == "sparse_linear":
            mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]).repeat(self.d_out // 2, 1)
            R = torch.randn(self.d_out, 4, generator=g) * mask * 1.75
            rule_supp = torch.matmul(R, z_supp)
            rule_query = torch.matmul(R, z_query)
            R_tok = R
        elif rule_family == "quadratic_bilinear":
            R_lin = torch.randn(self.d_out, 4, generator=g) * 0.85
            R_quad = torch.randn(self.d_out, 4, generator=g) * 0.85

            def _phi_quad(z: torch.Tensor) -> torch.Tensor:
                # Pairwise bilinear interactions + quadratic contrast, variance-normalized
                q0 = z[0] * z[1]
                q1 = z[1] * z[2]
                q2 = z[2] * z[3]
                q3 = (z[0].pow(2) - z[3].pow(2)) / 1.4142
                return torch.stack([q0, q1, q2, q3], dim=0) / 1.4142

            rule_supp = torch.matmul(R_lin, z_supp) + torch.matmul(R_quad, _phi_quad(z_supp))
            rule_query = torch.matmul(R_lin, z_query) + torch.matmul(R_quad, _phi_quad(z_query))
            R_tok = R_lin + 0.5 * R_quad
        elif rule_family == "piecewise_threshold":
            R_pos = torch.randn(self.d_out, 4, generator=g) * 1.55
            R_neg = torch.randn(self.d_out, 4, generator=g) * 1.55
            tau = 0.35

            def _phi_pw(z: torch.Tensor) -> torch.Tensor:
                return torch.matmul(R_pos, F.relu(z - tau)) - torch.matmul(R_neg, F.relu(-z - tau))

            rule_supp = _phi_pw(z_supp)
            rule_query = _phi_pw(z_query)
            R_tok = 0.5 * (R_pos + R_neg)
        else:
            raise ValueError(f"Unknown rule_family: {rule_family!r}")

        rule_tok1 = torch.zeros(self.d_token)
        rule_tok2 = torch.zeros(self.d_token)
        rule_tok1[:16] = R_tok[:, :2].reshape(-1)
        rule_tok2[:16] = R_tok[:, 2:4].reshape(-1)
        rule_tok1[16 + (d_id % 8)] = 1.5
        rule_tok2[16 + (d_id % 8)] = 1.5

        y_supp = rule_supp + torch.matmul(self.base_w, q_supp.T)
        y_query = rule_query + torch.matmul(self.base_w, q_query.T)
        y_prot_base = torch.matmul(self.base_w, q_prot.T)

        def _pack(q_b: torch.Tensor, with_rule: bool) -> torch.Tensor:
            B = q_b.shape[0]
            if with_rule:
                r1 = rule_tok1.unsqueeze(0).expand(B, -1)
                r2 = rule_tok2.unsqueeze(0).expand(B, -1)
            else:
                r1 = torch.zeros(B, self.d_token)
                r2 = torch.zeros(B, self.d_token)
            return torch.stack([r1, r2, q_b], dim=1)

        return {
            "domain_id": d_id,
            "rule_family": rule_family,
            "z_supp": z_supp,
            "z_query": z_query,
            "teacher_supp_seq": _pack(q_supp, True),
            "student_supp_seq": _pack(q_supp, False),
            "student_anchor_seq": _pack(q_anchor, False),
            "teacher_query_seq": _pack(q_query, True),
            "student_query_seq": _pack(q_query, False),
            "student_prot_seq": _pack(q_prot, False),
            "y_supp": y_supp,
            "y_query": y_query,
            "y_prot_base": y_prot_base,
        }


# ---------------------------------------------------------------------------
# 2. Training Under Strict Holdout vs. Leaked Holdout
# ---------------------------------------------------------------------------
def train_models_under_protocol(seed: int, strict_domain_holdout: bool = True) -> dict:
    """Train all 6 model conditions under either:
      - `strict_domain_holdout=True`: Phase 1 warmup and Phase 2 `ep_any` ONLY see `train_domains = [0,1,2,3,4]`.
        `heldout_domains = [5,6,7]` are 100% unseen until evaluation.
      - `strict_domain_holdout=False`: Original Exp 7 protocol where `all_domains = [0..7]` is used in Phase 1 & `ep_any`.
    """
    torch.manual_seed(seed)
    env = StrictRuleTaskDistribution(d_token=24, d_out=8, seed=seed)
    g_train = torch.Generator().manual_seed(seed + 10)

    warmup_and_aux_pool = env.train_domains if strict_domain_holdout else (env.train_domains + env.heldout_domains)

    base_tf = MiniRuleTransformer(d_token=24, d_model=32, n_heads=4, d_ffn=48, d_out=8)
    opt_warm = torch.optim.AdamW(base_tf.parameters(), lr=3e-3, weight_decay=1e-4)

    for _ in range(450):
        opt_warm.zero_grad()
        ep = env.sample_episode(g_train, warmup_and_aux_pool, n_supp=10, n_anchor=8, n_query=12)
        t_out = base_tf.forward_states(ep["teacher_query_seq"])
        s_prot = base_tf.forward_states(ep["student_prot_seq"])
        loss = F.mse_loss(t_out["y_out"], ep["y_query"]) + 0.5 * F.mse_loss(s_prot["y_out"], ep["y_prot_base"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_tf.parameters(), 1.0)
        opt_warm.step()

    models = {
        "conv_icl": copy.deepcopy(base_tf),
        "meta_outer_plain": copy.deepcopy(base_tf),
        "meta_outer_pc1_normed": copy.deepcopy(base_tf),
        "meta_ridge_no_anc": copy.deepcopy(base_tf),
        "meta_ridge_stopgrad": copy.deepcopy(base_tf),
        "meta_ridge_full": copy.deepcopy(base_tf),
    }
    opts = {k: torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4) for k, m in models.items()}

    meta_solver_map = {
        "meta_outer_plain": ("outer_plain", 0.8),
        "meta_outer_pc1_normed": ("outer_anc_pc1_normed", 1.0),
        "meta_ridge_no_anc": ("ridge_no_anc", 0.25),
        "meta_ridge_stopgrad": ("ridge_stopgrad_inv", 0.25),
        "meta_ridge_full": ("ridge_with_anc", 0.25),
    }

    for _ in range(450):
        ep = env.sample_episode(g_train, env.train_domains, n_supp=10, n_anchor=8, n_query=12)
        ep_any = env.sample_episode(g_train, warmup_and_aux_pool, n_supp=10, n_anchor=8, n_query=12)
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

    # Tune hyperparameters strictly on validation episodes from train_domains (dense_linear)
    test_solvers = [
        "outer_plain",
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

    tuned_hps = {
        m_key: {s_var: _tune(tf_m, s_var) for s_var in test_solvers}
        for m_key, tf_m in models.items()
    }

    return {
        "env": env,
        "models": models,
        "tuned_hps": tuned_hps,
        "test_solvers": test_solvers,
    }


def evaluate_rule_family(
    tf_model: MiniRuleTransformer,
    env: StrictRuleTaskDistribution,
    solver_var: str,
    hp: float,
    domain_pool: list[int],
    rule_family: str,
    target_mode: str = "prompted_teacher",
    eval_seed: int = 1000,
    n_supp: int = 12,
    n_anchor: int = 8,
    num_episodes: int = 60,
) -> dict:
    """Evaluate a (model, solver) pair on a specific domain pool and rule family.
    `target_mode`:
      - `"prompted_teacher"`: uses `D_supp = ts["h_post"] - ss["h_post"]` from the prompted teacher forward pass.
      - `"exact_rule_target"`: computes the minimum-norm residual shift `D_supp = pinv(W_readout) @ (y_supp - ss["y_out"])`
        that realizes the ground-truth non-linear rule on support examples, testing whether the Layer-1 SiLU
        representation `x_down` can represent and generalize the non-linear rule to unseen query inputs!
    """
    tf_model.eval()
    g = torch.Generator().manual_seed(eval_seed)
    base_mses, teach_mses, adapt_mses, prot_mses = [], [], [], []
    r2_scores = []

    with torch.no_grad():
        w_read_pinv = torch.linalg.pinv(tf_model.readout.weight)  # [d_model, d_out]
        for _ in range(num_episodes):
            ep = env.sample_nonlinear_episode(
                g, domain_pool, rule_family=rule_family, n_supp=n_supp, n_anchor=n_anchor, n_query=16
            )
            ts = tf_model.forward_states(ep["teacher_supp_seq"])
            ss = tf_model.forward_states(ep["student_supp_seq"])
            sa = tf_model.forward_states(ep["student_anchor_seq"])

            if target_mode == "prompted_teacher":
                D_s = ts["h_post"] - ss["h_post"]
            elif target_mode == "exact_rule_target":
                D_s = torch.matmul(w_read_pinv, ep["y_supp"] - ss["y_out"])
            else:
                raise ValueError(target_mode)

            dw = apply_solver_variant(solver_var, ss["x_down"], D_s, sa["x_down"], hp, n_supp=n_supp)

            tq = tf_model.forward_states(ep["teacher_query_seq"])
            sq0 = tf_model.forward_states(ep["student_query_seq"], custom_delta_w_down=None)
            sq_ad = tf_model.forward_states(ep["student_query_seq"], custom_delta_w_down=dw)
            sp0 = tf_model.forward_states(ep["student_prot_seq"], custom_delta_w_down=None)
            sp_ad = tf_model.forward_states(ep["student_prot_seq"], custom_delta_w_down=dw)

            b_mse = float(F.mse_loss(sq0["y_out"], ep["y_query"]).item())
            t_mse = (
                float(F.mse_loss(tq["y_out"], ep["y_query"]).item())
                if target_mode == "prompted_teacher"
                else 0.0
            )
            a_mse = float(F.mse_loss(sq_ad["y_out"], ep["y_query"]).item())
            p_mse = float(F.mse_loss(sp_ad["y_out"], sp0["y_out"]).item())

            y_var = float(ep["y_query"].var().clamp(min=1e-6).item())
            r2_scores.append(100.0 * (1.0 - a_mse / y_var))

            base_mses.append(b_mse)
            teach_mses.append(t_mse)
            adapt_mses.append(a_mse)
            prot_mses.append(p_mse)

    b_m = sum(base_mses) / len(base_mses)
    t_m = sum(teach_mses) / len(teach_mses)
    a_m = sum(adapt_mses) / len(adapt_mses)
    rec_pct = 100.0 * (b_m - a_m) / max(1e-6, b_m - t_m)
    gain_over_base_pct = 100.0 * (b_m - a_m) / max(1e-6, b_m)

    return {
        "pre_adaptation_mse": round(b_m, 4),
        "teacher_icl_mse": round(t_m, 4),
        "post_adaptation_mse": round(a_m, 4),
        "mse_reduction_vs_base_pct": round(gain_over_base_pct, 2),
        "teacher_gap_recovery_pct": round(rec_pct, 2),
        "variance_explained_r2_pct": round(sum(r2_scores) / len(r2_scores), 2),
        "unrelated_interference_mse": round(sum(prot_mses) / len(prot_mses), 4),
    }


def run_seed_comparison(seed: int) -> dict:
    strict_bundle = train_models_under_protocol(seed=seed, strict_domain_holdout=True)
    leaked_bundle = train_models_under_protocol(seed=seed, strict_domain_holdout=False)

    def _eval_bundle(bundle: dict) -> dict:
        env: StrictRuleTaskDistribution = bundle["env"]
        models = bundle["models"]
        hps = bundle["tuned_hps"]
        solvers = bundle["test_solvers"]

        seen_dense = {}
        heldout_dom_dense = {}
        heldout_dom_sparse = {}
        nonlinear_families_seen_dom = {}
        nonlinear_families_heldout_dom = {}
        seq_5rule = {}
        geometry = {}

        for m_key, tf_m in models.items():
            seen_dense[m_key] = {}
            heldout_dom_dense[m_key] = {}
            heldout_dom_sparse[m_key] = {}
            nonlinear_families_seen_dom[m_key] = {}
            nonlinear_families_heldout_dom[m_key] = {}

            for s_var in solvers:
                hp = hps[m_key][s_var]
                seen_dense[m_key][s_var] = evaluate_rule_family(
                    tf_m, env, s_var, hp, env.train_domains, "dense_linear", "prompted_teacher", seed + 100, n_supp=10
                )
                heldout_dom_dense[m_key][s_var] = evaluate_rule_family(
                    tf_m, env, s_var, hp, env.heldout_domains, "dense_linear", "prompted_teacher", seed + 150, n_supp=10
                )
                heldout_dom_sparse[m_key][s_var] = evaluate_rule_family(
                    tf_m, env, s_var, hp, env.heldout_domains, "sparse_linear", "prompted_teacher", seed + 200, n_supp=10
                )

            # Evaluate out-of-family non-linear rules (quadratic_bilinear and piecewise_threshold)
            # using each model's primary matched solver and ridge_with_anc
            primary_solver = {
                "conv_icl": "ridge_with_anc",
                "meta_outer_plain": "outer_plain",
                "meta_outer_pc1_normed": "outer_anc_pc1_normed",
                "meta_ridge_no_anc": "ridge_no_anc",
                "meta_ridge_stopgrad": "ridge_with_anc",
                "meta_ridge_full": "ridge_with_anc",
            }[m_key]
            hp_prim = hps[m_key][primary_solver]
            hp_ridge = hps[m_key]["ridge_with_anc"]

            for fam in ["dense_linear", "sparse_linear", "quadratic_bilinear", "piecewise_threshold"]:
                nonlinear_families_seen_dom[m_key][fam] = {
                    "prompted_teacher_primary_solver": evaluate_rule_family(
                        tf_m, env, primary_solver, hp_prim, env.train_domains, fam, "prompted_teacher", seed + 300, n_supp=15
                    ),
                    "exact_rule_target_ridge_solver": evaluate_rule_family(
                        tf_m, env, "ridge_with_anc", hp_ridge, env.train_domains, fam, "exact_rule_target", seed + 300, n_supp=15
                    ),
                }
                nonlinear_families_heldout_dom[m_key][fam] = {
                    "prompted_teacher_primary_solver": evaluate_rule_family(
                        tf_m, env, primary_solver, hp_prim, env.heldout_domains, fam, "prompted_teacher", seed + 350, n_supp=15
                    ),
                    "exact_rule_target_ridge_solver": evaluate_rule_family(
                        tf_m, env, "ridge_with_anc", hp_ridge, env.heldout_domains, fam, "exact_rule_target", seed + 350, n_supp=15
                    ),
                }

            seq_5rule[m_key] = {
                "outer": evaluate_sequential_5rule_continual(
                    tf_m, env, "outer", hps[m_key]["outer_plain"], seed=seed + 400
                ),
                "ridge": evaluate_sequential_5rule_continual(
                    tf_m, env, "ridge", hps[m_key]["ridge_with_anc"], seed=seed + 400
                ),
            }

            geometry[m_key] = {
                "seen_domains": analyze_transformer_representation_geometry(tf_m, env, env.train_domains, seed=seed),
                "heldout_domains": analyze_transformer_representation_geometry(tf_m, env, env.heldout_domains, seed=seed),
            }

        return {
            "tuned_hps": hps,
            "seen_domains_dense_linear": seen_dense,
            "heldout_domains_dense_linear": heldout_dom_dense,
            "heldout_domains_sparse_linear": heldout_dom_sparse,
            "out_of_family_rules_seen_domains": nonlinear_families_seen_dom,
            "out_of_family_rules_heldout_domains": nonlinear_families_heldout_dom,
            "sequential_5rule": seq_5rule,
            "geometry": geometry,
        }

    return {
        "strict_holdout": _eval_bundle(strict_bundle),
        "leaked_original": _eval_bundle(leaked_bundle),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Task 1: Running Strict Exp 7 Holdout Fix & Out-of-Family Rule Generalization (3 Seeds: 42, 137, 2026) ===")
    seed_runs = []
    for s in SEEDS:
        print(f"  Running strict vs. leaked holdout comparison for seed={s}...")
        seed_runs.append(run_seed_comparison(s))

    agg = _agg_across_seeds(seed_runs)
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "experiment": "exp7_strict_holdout_and_nonlinear_rule_families",
        "seeds": SEEDS,
        "wall_time_sec": elapsed,
        "aggregated": agg,
        "per_seed_raw": seed_runs,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp7_strict_fix.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== Completed in {elapsed}s -> {out_path} ===")
    for mode in ["leaked_original", "strict_holdout"]:
        print(f"\n--- Protocol: {mode.upper()} (Held-Out Domains [5,6,7] Sparse Linear Rules) ---")
        grid = agg[mode]["heldout_domains_sparse_linear"]
        for m_k in ["conv_icl", "meta_outer_plain", "meta_outer_pc1_normed", "meta_ridge_stopgrad", "meta_ridge_full"]:
            for s_k in ["outer_plain", "outer_anc_pc1_normed", "ridge_with_anc"]:
                cell = grid[m_k][s_k]
                print(
                    f"  {m_k:<22} + {s_k:<20} | BaseMSE={cell['pre_adaptation_mse']['mean']:.3f} "
                    f"| TeachMSE={cell['teacher_icl_mse']['mean']:.3f} "
                    f"| AdaptMSE={cell['post_adaptation_mse']['mean']:.3f} "
                    f"| MSE_Gain={cell['mse_reduction_vs_base_pct']['mean']:>6.2f}% "
                    f"| Rec={cell['teacher_gap_recovery_pct']['mean']:>6.2f}% (±{cell['teacher_gap_recovery_pct']['ci95']:>4.2f})"
                )

    print("\n--- True Out-of-Family Generalization (Strict Holdout — Seen Domains & Unseen Domains) ---")
    for fam in ["dense_linear", "sparse_linear", "quadratic_bilinear", "piecewise_threshold"]:
        print(f"  Rule Family: {fam}")
        for m_k in ["conv_icl", "meta_outer_plain", "meta_outer_pc1_normed", "meta_ridge_stopgrad", "meta_ridge_full"]:
            s_pt = agg["strict_holdout"]["out_of_family_rules_seen_domains"][m_k][fam]["prompted_teacher_primary_solver"]
            s_ex = agg["strict_holdout"]["out_of_family_rules_seen_domains"][m_k][fam]["exact_rule_target_ridge_solver"]
            h_ex = agg["strict_holdout"]["out_of_family_rules_heldout_domains"][m_k][fam]["exact_rule_target_ridge_solver"]
            print(
                f"    {m_k:<22} | Seen Prompted Rec={s_pt['teacher_gap_recovery_pct']['mean']:>6.2f}% "
                f"(AdaptMSE={s_pt['post_adaptation_mse']['mean']:.3f}) "
                f"| Seen Exact-Rule R2={s_ex['variance_explained_r2_pct']['mean']:>6.2f}% "
                f"| Unseen-Dom Exact-Rule R2={h_ex['variance_explained_r2_pct']['mean']:>6.2f}%"
            )


if __name__ == "__main__":
    main()
