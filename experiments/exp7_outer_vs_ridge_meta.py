"""Experiment 7: Meta-Learning with Analytical Interference Correction (2x2 Study on Rule-Learning Transformer).

Tests the central research question:
Can meta-training make a model sufficiently good at organizing its representations that simple
outer-product learning (DeltaW = eta D X^T) becomes as effective as ridge regression
(DeltaW = D X^T (X X^T + lambda I)^{-1})? Or does analytical interference correction provide
an additional advantage even after meta-training?

2x2 Experimental Matrix (reusing the 2-layer Rule-Learning Transformer from Experiment 6D, across 3 seeds):
  - Condition A: Conventional ICL Training + Outer-Product Learning at test time
  - Condition B: Conventional ICL Training + Ridge Regression Learning at test time
  - Condition C: Meta-Training through Outer-Product Learning + Outer-Product at test time
  - Condition D: Meta-Training through Ridge Regression + Ridge Regression at test time

Plus:
  - Section 4A: Novel knowledge acquisition, sample efficiency N in {1, 3, 5, 15, 30}, held-out rule families,
    prompted teacher verification, and unrelated-domain interference.
  - Section 4B: Emergent representation geometry (between-domain cosine, within-domain isotropy/condition number,
    shift-compatibility vs input-similarity alignment, update norm & effective rank).
  - Section 4C: 2x2 Cross-Solver Evaluation (evaluating Meta-Outer with Ridge, and Meta-Ridge with Outer-Product).
  - Section 4D: 5-Stage Sequential Continual Learning of 5 novel rules on shared weights.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys

THIS_DIR = Path(__file__).resolve().parent
SOLVERS_DIR = THIS_DIR.parent / "src" / "solvers"
for _p in (THIS_DIR, SOLVERS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exp6_meta_plasticity import MiniRuleTransformer, differentiable_ridge_solve
from math_solvers import effective_rank

RESULTS_DIR = THIS_DIR / "results"
SEEDS = [42, 137, 2026]


# ---------------------------------------------------------------------------
# 1. Learning Rules: Outer-Product vs. Ridge Regression (Differentiable)
# ---------------------------------------------------------------------------
def outer_product_update(X: torch.Tensor, D: torch.Tensor, eta: float, n_supp: int) -> torch.Tensor:
    """Outer-product Hebbian update:
        DeltaW = (eta / (n_supp * d_in)) * D X^T
    Normalized by support count n_supp and d_in (since ||x_i||_2^2 == d_in under RMSNorm)
    so that for N=1 and eta=1.0, DeltaW x_1 == d_1 exactly.
    Note: Zero-target anchor columns (where d_j = 0) naturally contribute 0 to D X^T!
    """
    d_in = X.shape[0]
    scale = float(eta) / max(1.0, float(n_supp * d_in))
    return scale * torch.matmul(D, X.T)


def ridge_regression_update(X: torch.Tensor, D: torch.Tensor, lam: float, n_supp: int) -> torch.Tensor:
    """Analytical ridge regression update:
        DeltaW = D X^T (X X^T + lam_scaled * I)^{-1}
    where lam_scaled = lam * (tr(X X^T) / d_in) scales regularization proportionally to total activation energy.
    """
    d_in, m = X.shape
    mean_eig = (X.pow(2).sum() / float(d_in)).clamp(min=1e-6)
    lam_abs = float(lam) * mean_eig
    if m < d_in:
        gram = torch.matmul(X.T, X) + lam_abs * torch.eye(m, dtype=X.dtype, device=X.device)
        z = torch.linalg.solve(gram, X.T)
        return torch.matmul(D, z)
    cov = torch.matmul(X, X.T) + lam_abs * torch.eye(d_in, dtype=X.dtype, device=X.device)
    rhs = torch.matmul(D, X.T)
    return torch.linalg.solve(cov, rhs.T).T


# ---------------------------------------------------------------------------
# 2. Gradient Verification for Both Outer-Product & Ridge Meta-Solvers
# ---------------------------------------------------------------------------
def verify_exp7_gradients(seed: int = 42) -> dict:
    torch.manual_seed(seed)
    d_in, d_out, m = 12, 6, 5
    X = (torch.randn(d_in, m, dtype=torch.float64) * 0.5).requires_grad_(True)
    D = (torch.randn(d_out, m, dtype=torch.float64) * 0.5).requires_grad_(True)
    X_q = torch.randn(d_in, 4, dtype=torch.float64)
    Y_q = torch.randn(d_out, 4, dtype=torch.float64)

    def _loss_outer(x_in, d_in_):
        dw = outer_product_update(x_in, d_in_, eta=0.8, n_supp=m)
        return F.mse_loss(torch.matmul(dw, X_q), Y_q)

    def _loss_ridge(x_in, d_in_):
        dw = ridge_regression_update(x_in, d_in_, lam=0.3, n_supp=m)
        return F.mse_loss(torch.matmul(dw, X_q), Y_q)

    l_o = _loss_outer(X, D)
    g_xo, g_do = torch.autograd.grad(l_o, (X, D))
    l_r = _loss_ridge(X, D)
    g_xr, g_dr = torch.autograd.grad(l_r, (X, D))

    eps = 1e-6
    fd_xo = torch.zeros_like(X)
    fd_xr = torch.zeros_like(X)
    for i in range(d_in):
        for j in range(m):
            xp, xm = X.detach().clone(), X.detach().clone()
            xp[i, j] += eps
            xm[i, j] -= eps
            fd_xo[i, j] = (_loss_outer(xp, D.detach()) - _loss_outer(xm, D.detach())) / (2.0 * eps)
            fd_xr[i, j] = (_loss_ridge(xp, D.detach()) - _loss_ridge(xm, D.detach())) / (2.0 * eps)

    err_outer = float((torch.linalg.norm(g_xo - fd_xo) / torch.linalg.norm(fd_xo)).item())
    err_ridge = float((torch.linalg.norm(g_xr - fd_xr) / torch.linalg.norm(fd_xr)).item())
    return {
        "passed": err_outer < 1e-7 and err_ridge < 1e-7,
        "outer_product_grad_rel_err": err_outer,
        "ridge_regression_grad_rel_err": err_ridge,
    }


# ---------------------------------------------------------------------------
# 3. Correlated & Entangled Rule-Learning Environment for the 2-Layer Transformer
# ---------------------------------------------------------------------------
class TransformerRuleTaskDistribution:
    """Generates in-context rule-learning episodes with two realistic challenges:
    1. Within-rule feature correlation: the 4 latent features z in R^4 have covariance Sigma_z with
       off-diagonal correlation rho = 0.70 (so X X^T is anisotropic unless the network whitens it).
    2. Cross-domain common-mode entanglement: all domains share a strong common-mode vector in raw token
       space (like x_cryo = [3, 1] vs x_cooking = [3, 1.01]), plus a scrambled domain signature.
    3. Train vs. Held-Out Rule Families:
       - Train domains {0, 1, 2, 3, 4} with dense Gaussian rules R ~ N(0, I)
       - Held-out domains {5, 6, 7} with sparse/antisymmetric rules never seen during training.
    """

    def __init__(self, d_token: int = 24, d_out: int = 8, seed: int = 42):
        g = torch.Generator().manual_seed(seed)
        self.d_token = d_token
        self.d_out = d_out
        self.train_domains = [0, 1, 2, 3, 4]
        self.heldout_domains = [5, 6, 7]

        # Fixed orthonormal scrambling matrix on the query token channels (dims 0..23)
        q_mat, _ = torch.linalg.qr(torch.randn(d_token, d_token, generator=g))
        self.scramble = q_mat

        # Correlated 4x4 Cholesky factor for latent variables z (off-diagonal correlation rho = 0.70)
        rho = 0.70
        cov_z = (1.0 - rho) * torch.eye(4) + rho * torch.ones(4, 4)
        self.chol_z = torch.linalg.cholesky(cov_z)

        # Base domain readout target (so every domain has a baseline capability that must not be corrupted)
        self.base_w = torch.randn(d_out, d_token, generator=g) * 0.25

    def _make_query_tokens(self, dom_id: int, n_items: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        z_iid = torch.randn(4, n_items, generator=g)
        z_corr = torch.matmul(self.chol_z, z_iid)  # [4, n_items] correlated features

        raw = torch.zeros(n_items, self.d_token)
        raw[:, 0:4] = 0.45 * z_corr.T
        # Strong shared common mode across all domains (causes severe outer-product interference unless removed!)
        raw[:, 4:8] = 2.5 + 0.2 * torch.randn(n_items, 4, generator=g)
        # Domain-specific coordinate in channels 8..15
        raw[:, 8 + (dom_id % 8)] = 0.85
        # Neighbor domain bleed
        raw[:, 8 + ((dom_id + 1) % 8)] = 0.25

        q_tok = torch.matmul(raw, self.scramble.T)
        return q_tok, z_corr

    def sample_episode(
        self,
        g: torch.Generator,
        domain_pool: list[int],
        n_supp: int = 10,
        n_anchor: int = 8,
        n_query: int = 16,
        heldout_rule_structure: bool = False,
        fixed_domain: int | None = None,
    ) -> dict:
        if fixed_domain is not None:
            d_id = fixed_domain
        else:
            d_id = domain_pool[int(torch.randint(0, len(domain_pool), (1,), generator=g).item())]
        other_domains = [d for d in domain_pool if d != d_id] or [((d_id + 1) % 8)]

        if not heldout_rule_structure:
            R = torch.randn(self.d_out, 4, generator=g) * 1.25
        else:
            # Strictly held-out rule family: sparse 2-feature interaction rules (scaled to match variance on z_corr)
            mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]).repeat(self.d_out // 2, 1)
            R = torch.randn(self.d_out, 4, generator=g) * mask * 1.75

        rule_tok1 = torch.zeros(self.d_token)
        rule_tok2 = torch.zeros(self.d_token)
        rule_tok1[:16] = R[:, :2].reshape(-1)
        rule_tok2[:16] = R[:, 2:4].reshape(-1)
        rule_tok1[16 + (d_id % 8)] = 1.5
        rule_tok2[16 + (d_id % 8)] = 1.5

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

        y_supp = torch.matmul(R, z_supp) + torch.matmul(self.base_w, q_supp.T)
        y_query = torch.matmul(R, z_query) + torch.matmul(self.base_w, q_query.T)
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
            "R": R,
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
# 4. Training & Hyperparameter Tuning for the 2x2 Matrix
# ---------------------------------------------------------------------------
def train_and_tune_models_for_seed(seed: int) -> dict:
    """Train Conventional ICL model, Meta-Outer-Product model, and Meta-Ridge model for a given seed,
    and tune eta and lambda fairly on a held-out validation set of episodes.
    """
    torch.manual_seed(seed)
    env = TransformerRuleTaskDistribution(d_token=24, d_out=8, seed=seed)
    g_train = torch.Generator().manual_seed(seed + 10)

    # Phase 1: Warm-up base Transformer on In-Context Teacher across all 8 domains (so Teacher ICL works on all domains),
    # while Phase 2 Meta-Training only sees train_domains [0..4] (leaving heldout_domains [5..7] strictly unseen by meta-learning!).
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

    # Fork 3 identical copies for matched 450-step continuation:
    # 1. Conventional ICL Training (used by Condition A and Condition B)
    # 2. Meta-Training through Outer-Product (Condition C)
    # 3. Meta-Training through Ridge Regression (Condition D)
    conv_tf = copy.deepcopy(base_tf)
    meta_outer_tf = copy.deepcopy(base_tf)
    meta_ridge_tf = copy.deepcopy(base_tf)

    opt_conv = torch.optim.AdamW(conv_tf.parameters(), lr=1.5e-3, weight_decay=1e-4)
    opt_outer = torch.optim.AdamW(meta_outer_tf.parameters(), lr=1.5e-3, weight_decay=1e-4)
    opt_ridge = torch.optim.AdamW(meta_ridge_tf.parameters(), lr=1.5e-3, weight_decay=1e-4)

    for _ in range(450):
        ep = env.sample_episode(g_train, env.train_domains, n_supp=10, n_anchor=8, n_query=12)
        ep_any = env.sample_episode(g_train, all_domains, n_supp=10, n_anchor=8, n_query=12)
        n_supp = ep["student_supp_seq"].shape[0]

        # (1) Conventional Training (Teacher ICL + Unprompted Base Preservation across all domains)
        opt_conv.zero_grad()
        t_c = conv_tf.forward_states(ep_any["teacher_query_seq"])
        p_c = conv_tf.forward_states(ep_any["student_prot_seq"])
        l_conv = F.mse_loss(t_c["y_out"], ep_any["y_query"]) + 0.5 * F.mse_loss(p_c["y_out"], ep_any["y_prot_base"])
        l_conv.backward()
        torch.nn.utils.clip_grad_norm_(conv_tf.parameters(), 1.0)
        opt_conv.step()

        # (2) Meta-Outer-Product Training (Condition C — meta-consolidation strictly on train_domains [0..4])
        opt_outer.zero_grad()
        t_supp_o = meta_outer_tf.forward_states(ep["teacher_supp_seq"])
        s_supp_o = meta_outer_tf.forward_states(ep["student_supp_seq"])
        s_anc_o = meta_outer_tf.forward_states(ep["student_anchor_seq"])
        X_o = torch.cat([s_supp_o["x_down"], s_anc_o["x_down"]], dim=1)
        D_o = torch.cat(
            [
                t_supp_o["h_post"] - s_supp_o["h_post"],
                torch.zeros((t_supp_o["h_post"].shape[0], s_anc_o["x_down"].shape[1])),
            ],
            dim=1,
        )
        dw_o = outer_product_update(X_o, D_o, eta=0.8, n_supp=n_supp)
        sq_o = meta_outer_tf.forward_states(ep["student_query_seq"], custom_delta_w_down=dw_o)
        sp_o = meta_outer_tf.forward_states(ep["student_prot_seq"], custom_delta_w_down=dw_o)
        sp_base_o = meta_outer_tf.forward_states(ep["student_prot_seq"], custom_delta_w_down=None)
        tq_o = meta_outer_tf.forward_states(ep_any["teacher_query_seq"])
        l_outer = (
            F.mse_loss(sq_o["y_out"], ep["y_query"])
            + 1.0 * F.mse_loss(sp_o["y_out"], sp_base_o["y_out"].detach())
            + 0.4 * F.mse_loss(tq_o["y_out"], ep_any["y_query"])
            + 0.2 * F.mse_loss(sp_base_o["y_out"], ep["y_prot_base"])
        )
        l_outer.backward()
        torch.nn.utils.clip_grad_norm_(meta_outer_tf.parameters(), 1.0)
        opt_outer.step()

        # (3) Meta-Ridge Training (Condition D — meta-consolidation strictly on train_domains [0..4])
        opt_ridge.zero_grad()
        t_supp_r = meta_ridge_tf.forward_states(ep["teacher_supp_seq"])
        s_supp_r = meta_ridge_tf.forward_states(ep["student_supp_seq"])
        s_anc_r = meta_ridge_tf.forward_states(ep["student_anchor_seq"])
        X_r = torch.cat([s_supp_r["x_down"], s_anc_r["x_down"]], dim=1)
        D_r = torch.cat(
            [
                t_supp_r["h_post"] - s_supp_r["h_post"],
                torch.zeros((t_supp_r["h_post"].shape[0], s_anc_r["x_down"].shape[1])),
            ],
            dim=1,
        )
        dw_r = ridge_regression_update(X_r, D_r, lam=0.25, n_supp=n_supp)
        sq_r = meta_ridge_tf.forward_states(ep["student_query_seq"], custom_delta_w_down=dw_r)
        sp_r = meta_ridge_tf.forward_states(ep["student_prot_seq"], custom_delta_w_down=dw_r)
        sp_base_r = meta_ridge_tf.forward_states(ep["student_prot_seq"], custom_delta_w_down=None)
        tq_r = meta_ridge_tf.forward_states(ep_any["teacher_query_seq"])
        l_ridge = (
            F.mse_loss(sq_r["y_out"], ep["y_query"])
            + 1.0 * F.mse_loss(sp_r["y_out"], sp_base_r["y_out"].detach())
            + 0.4 * F.mse_loss(tq_r["y_out"], ep_any["y_query"])
            + 0.2 * F.mse_loss(sp_base_r["y_out"], ep["y_prot_base"])
        )
        l_ridge.backward()
        torch.nn.utils.clip_grad_norm_(meta_ridge_tf.parameters(), 1.0)
        opt_ridge.step()

    # Fair Hyperparameter Tuning of eta and lambda on a separate validation set (30 episodes)
    def _tune_hyperparam(tf_model: MiniRuleTransformer, solver_kind: str) -> float:
        tf_model.eval()
        candidates = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5] if solver_kind == "outer" else [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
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
                    X_c = torch.cat([ss["x_down"], sa["x_down"]], dim=1)
                    D_c = torch.cat(
                        [ts["h_post"] - ss["h_post"], torch.zeros((ts["h_post"].shape[0], sa["x_down"].shape[1]))],
                        dim=1,
                    )
                    if solver_kind == "outer":
                        dw = outer_product_update(X_c, D_c, eta=cand, n_supp=n_s)
                    else:
                        dw = ridge_regression_update(X_c, D_c, lam=cand, n_supp=n_s)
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

    tuned_params = {
        "eta_conv_outer": _tune_hyperparam(conv_tf, "outer"),
        "lam_conv_ridge": _tune_hyperparam(conv_tf, "ridge"),
        "eta_meta_outer": _tune_hyperparam(meta_outer_tf, "outer"),
        "lam_meta_outer_cross": _tune_hyperparam(meta_outer_tf, "ridge"),
        "eta_meta_ridge_cross": _tune_hyperparam(meta_ridge_tf, "outer"),
        "lam_meta_ridge": _tune_hyperparam(meta_ridge_tf, "ridge"),
    }

    return {
        "env": env,
        "conv_tf": conv_tf,
        "meta_outer_tf": meta_outer_tf,
        "meta_ridge_tf": meta_ridge_tf,
        "tuned_params": tuned_params,
    }


# ---------------------------------------------------------------------------
# 5. Evaluation Helpers: Acquisition, Sample Efficiency, Geometry, & Sequential CL
# ---------------------------------------------------------------------------
def evaluate_model_with_solver(
    tf_model: MiniRuleTransformer,
    env: TransformerRuleTaskDistribution,
    solver_kind: str,
    hyperparam: float,
    domain_pool: list[int],
    n_supp: int = 10,
    n_anchor: int = 8,
    heldout_rule_structure: bool = False,
    num_episodes: int = 60,
    seed: int = 1000,
) -> dict:
    tf_model.eval()
    g = torch.Generator().manual_seed(seed)

    base_mses, teach_mses, adapt_mses, prot_drift_mses = [], [], [], []
    dw_norms, dw_ranks, solve_times = [], [], []

    with torch.no_grad():
        for _ in range(num_episodes):
            ep = env.sample_episode(
                g,
                domain_pool,
                n_supp=n_supp,
                n_anchor=n_anchor,
                n_query=16,
                heldout_rule_structure=heldout_rule_structure,
            )
            ts = tf_model.forward_states(ep["teacher_supp_seq"])
            ss = tf_model.forward_states(ep["student_supp_seq"])
            sa = tf_model.forward_states(ep["student_anchor_seq"])
            X_c = torch.cat([ss["x_down"], sa["x_down"]], dim=1)
            D_c = torch.cat(
                [ts["h_post"] - ss["h_post"], torch.zeros((ts["h_post"].shape[0], sa["x_down"].shape[1]))],
                dim=1,
            )

            t0 = time.perf_counter()
            if solver_kind == "outer":
                dw = outer_product_update(X_c, D_c, eta=hyperparam, n_supp=n_supp)
            else:
                dw = ridge_regression_update(X_c, D_c, lam=hyperparam, n_supp=n_supp)
            solve_times.append((time.perf_counter() - t0) * 1000.0)

            tq = tf_model.forward_states(ep["teacher_query_seq"])
            sq0 = tf_model.forward_states(ep["student_query_seq"], custom_delta_w_down=None)
            sq_ad = tf_model.forward_states(ep["student_query_seq"], custom_delta_w_down=dw)
            sp0 = tf_model.forward_states(ep["student_prot_seq"], custom_delta_w_down=None)
            sp_ad = tf_model.forward_states(ep["student_prot_seq"], custom_delta_w_down=dw)

            base_mses.append(float(F.mse_loss(sq0["y_out"], ep["y_query"]).item()))
            teach_mses.append(float(F.mse_loss(tq["y_out"], ep["y_query"]).item()))
            adapt_mses.append(float(F.mse_loss(sq_ad["y_out"], ep["y_query"]).item()))
            prot_drift_mses.append(float(F.mse_loss(sp_ad["y_out"], sp0["y_out"]).item()))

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
        "unrelated_interference_mse": round(sum(prot_drift_mses) / len(prot_drift_mses), 4),
        "weight_fro_norm": round(sum(dw_norms) / len(dw_norms), 4),
        "weight_effective_rank": round(sum(dw_ranks) / len(dw_ranks), 2),
        "solve_time_ms": round(sum(solve_times) / len(solve_times), 4),
    }


def analyze_transformer_representation_geometry(
    tf_model: MiniRuleTransformer,
    env: TransformerRuleTaskDistribution,
    domain_pool: list[int],
    seed: int = 2000,
) -> dict:
    """Measure emergent geometry of student input activations X_down [d_ffn, M] and teacher shifts D:
    - Pairwise cosine similarity within same domain vs across different domains.
    - Within-domain Gram matrix condition number (isotropy of the 4 correlated latent features!).
    - Global covariance effective rank.
    - Shift-compatibility vs Input-similarity alignment: correlation between cos(x_i, x_j) and cos(d_i, d_j).
    """
    tf_model.eval()
    g = torch.Generator().manual_seed(seed)

    domain_x_blocks = []
    domain_d_blocks = []
    dom_labels = []
    within_domain_conds = []

    with torch.no_grad():
        for d_id in domain_pool:
            ep = env.sample_episode(g, domain_pool, n_supp=24, n_anchor=4, n_query=4, fixed_domain=d_id)
            ts = tf_model.forward_states(ep["teacher_supp_seq"])
            ss = tf_model.forward_states(ep["student_supp_seq"])
            X_d = ss["x_down"]  # [d_ffn, 24], each col has ||x||_2 == sqrt(d_ffn)
            D_d = ts["h_post"] - ss["h_post"]  # [d_model, 24]

            domain_x_blocks.append(X_d)
            domain_d_blocks.append(D_d)
            dom_labels.extend([d_id] * X_d.shape[1])

            # Within-domain centered covariance top-4 condition number (measuring feature whitening!)
            X_d_cent = X_d - X_d.mean(dim=1, keepdim=True)
            sv_d = torch.linalg.svdvals(X_d_cent)
            # Ratio of 1st to 4th singular value (since latent rule dimension is 4)
            cond_top4 = float((sv_d[0] / sv_d[3].clamp(min=1e-6)).item())
            within_domain_conds.append(cond_top4)

    X_all = torch.cat(domain_x_blocks, dim=1)  # [d_ffn, N_tot]
    D_all = torch.cat(domain_d_blocks, dim=1)  # [d_model, N_tot]

    sv_all = torch.linalg.svdvals(X_all)
    global_eff_rank = effective_rank(sv_all)
    energy = sv_all.pow(2)
    top1_energy_pct = float((energy[0] / energy.sum().clamp(min=1e-12)).item() * 100.0)

    gram_all = torch.matmul(X_all.T, X_all) + 0.1 * float(X_all.shape[0]) * torch.eye(X_all.shape[1])
    global_gram_cond = float(torch.linalg.cond(gram_all).item())

    # Pairwise cosine similarities
    X_unit = F.normalize(X_all.T, dim=-1)  # [N_tot, d_ffn]
    D_unit = F.normalize(D_all.T, dim=-1)  # [N_tot, d_model]
    x_sim = torch.matmul(X_unit, X_unit.T)
    d_sim = torch.matmul(D_unit, D_unit.T)

    lbl = torch.tensor(dom_labels)
    n_tot = len(dom_labels)
    off_diag = ~torch.eye(n_tot, dtype=torch.bool)
    same_dom = (lbl.unsqueeze(0) == lbl.unsqueeze(1)) & off_diag
    diff_dom = lbl.unsqueeze(0) != lbl.unsqueeze(1)

    within_dom_cos = float(x_sim[same_dom].abs().mean().item())
    between_dom_cos = float(x_sim[diff_dom].abs().mean().item())

    # Compatible shifts (cos(d_i, d_j) > 0.5) vs Conflicting/Orthogonal shifts (|cos(d_i, d_j)| < 0.15)
    compat_mask = (d_sim > 0.5) & off_diag
    conflict_mask = (d_sim.abs() < 0.15) & diff_dom
    compat_x_cos = float(x_sim[compat_mask].abs().mean().item()) if compat_mask.any() else 0.0
    conflict_x_cos = float(x_sim[conflict_mask].abs().mean().item()) if conflict_mask.any() else 0.0

    return {
        "global_effective_rank": round(global_eff_rank, 2),
        "top1_common_mode_energy_pct": round(top1_energy_pct, 2),
        "global_gram_condition_number": round(global_gram_cond, 2),
        "within_domain_top4_sv_ratio_isotropy": round(sum(within_domain_conds) / len(within_domain_conds), 2),
        "within_domain_abs_cosine": round(within_dom_cos, 4),
        "between_domain_abs_cosine": round(between_dom_cos, 4),
        "compatible_shift_input_cosine": round(compat_x_cos, 4),
        "conflicting_shift_input_cosine": round(conflict_x_cos, 4),
        "compatibility_contrast_ratio": round(compat_x_cos / max(1e-6, conflict_x_cos), 3),
    }


def evaluate_sequential_5rule_continual(
    tf_model: MiniRuleTransformer,
    env: TransformerRuleTaskDistribution,
    solver_kind: str,
    hyperparam: float,
    seed: int = 3000,
) -> dict:
    """Section 4D: Sequential learning of 5 novel rules across the 5 domains [0, 1, 2, 3, 4]
    on a single shared Layer-1 `down_proj` weight matrix.
    Both Outer-Product and Ridge Regression are given identical historical activation buffers (X_1..t, D_1..t).
    """
    tf_model.eval()
    g = torch.Generator().manual_seed(seed)

    episodes = [
        env.sample_episode(g, env.train_domains, n_supp=12, n_anchor=6, n_query=16, fixed_domain=d_idx)
        for d_idx in range(5)
    ]

    with torch.no_grad():
        # Pre-adaptation and Teacher baselines across the 5 tasks
        base_mses = [
            float(F.mse_loss(tf_model.forward_states(ep["student_query_seq"])["y_out"], ep["y_query"]).item())
            for ep in episodes
        ]
        teach_mses = [
            float(F.mse_loss(tf_model.forward_states(ep["teacher_query_seq"])["y_out"], ep["y_query"]).item())
            for ep in episodes
        ]

        stored_x: list[torch.Tensor] = []
        stored_d: list[torch.Tensor] = []
        stage_matrix_recovery: list[list[float]] = []

        for stage_idx, ep in enumerate(episodes):
            ts = tf_model.forward_states(ep["teacher_supp_seq"])
            ss = tf_model.forward_states(ep["student_supp_seq"])
            stored_x.append(ss["x_down"])
            stored_d.append(ts["h_post"] - ss["h_post"])

            X_cum = torch.cat(stored_x, dim=1)
            D_cum = torch.cat(stored_d, dim=1)
            n_supp_cum = X_cum.shape[1]

            if solver_kind == "outer":
                # Use average outer product across the T accumulated tasks so shared common-mode doesn't scale by T
                dw_cum = outer_product_update(X_cum, D_cum, eta=hyperparam, n_supp=n_supp_cum)
            else:
                dw_cum = ridge_regression_update(X_cum, D_cum, lam=hyperparam, n_supp=n_supp_cum)

            row_rec = []
            for eval_idx, ev_ep in enumerate(episodes):
                sq = tf_model.forward_states(ev_ep["student_query_seq"], custom_delta_w_down=dw_cum)
                mse_val = float(F.mse_loss(sq["y_out"], ev_ep["y_query"]).item())
                rec = 100.0 * (base_mses[eval_idx] - mse_val) / max(1e-6, base_mses[eval_idx] - teach_mses[eval_idx])
                row_rec.append(round(rec, 2))
            stage_matrix_recovery.append(row_rec)

    diag_acq = [stage_matrix_recovery[t][t] for t in range(5)]
    final_rec = stage_matrix_recovery[4]
    forgetting = [diag_acq[t] - final_rec[t] for t in range(4)]

    return {
        "diagonal_acquisition_recovery_pct": round(sum(diag_acq) / 5.0, 2),
        "final_macro_recovery_pct": round(sum(final_rec) / 5.0, 2),
        "average_forgetting_pct": round(sum(forgetting) / 4.0, 2),
        "stage_1_to_5_macro_recovery_curve": [
            round(sum(stage_matrix_recovery[s][: s + 1]) / (s + 1), 2) for s in range(5)
        ],
        "final_per_task_recovery_pct": final_rec,
    }


def _agg_across_seeds(seed_dicts: list[dict]) -> dict:
    """Aggregate numeric leaves across seeds into {mean, std, ci95}."""
    first = seed_dicts[0]
    out = {}
    for k, v in first.items():
        if isinstance(v, dict):
            out[k] = _agg_across_seeds([d[k] for d in seed_dicts])
        elif isinstance(v, list) and v and isinstance(v[0], (int, float)):
            n_s = len(seed_dicts)
            means, ci95s = [], []
            for idx in range(len(v)):
                vals = [float(d[k][idx]) for d in seed_dicts]
                m = sum(vals) / n_s
                var = sum((x - m) ** 2 for x in vals) / max(1, n_s - 1)
                se = (var**0.5) / (n_s**0.5)
                means.append(round(m, 2))
                ci95s.append(round(1.96 * se, 2))
            out[k] = {"mean": means, "ci95": ci95s}
        elif isinstance(v, (int, float)):
            vals = [float(d[k]) for d in seed_dicts]
            n_s = len(vals)
            m = sum(vals) / n_s
            var = sum((x - m) ** 2 for x in vals) / max(1, n_s - 1)
            se = (var**0.5) / (n_s**0.5)
            out[k] = {
                "mean": round(m, 4),
                "std": round(var**0.5, 4),
                "ci95": round(1.96 * se, 4),
            }
        else:
            out[k] = v
    return out


def run_experiment_7() -> dict:
    t0 = time.perf_counter()
    grad_check = verify_exp7_gradients(seed=42)

    per_seed_results = []
    for s_val in SEEDS:
        print(f"[Exp 7] Meta-training & evaluating 2x2 Transformer study for seed={s_val}...")
        bundle = train_and_tune_models_for_seed(seed=s_val)
        env = bundle["env"]
        conv_tf = bundle["conv_tf"]
        meta_outer_tf = bundle["meta_outer_tf"]
        meta_ridge_tf = bundle["meta_ridge_tf"]
        tp = bundle["tuned_params"]

        # 4A & 4C: Full 3 (Training Methods) x 2 (Test Solvers) Matrix = 6 combinations
        # Specifically includes the 2x2 core (A, B, C, D) plus the 2 cross-solver conditions (C_with_Ridge, D_with_Outer)!
        matrix_configs = [
            ("A_conv_train__outer_solver", conv_tf, "outer", tp["eta_conv_outer"]),
            ("B_conv_train__ridge_solver", conv_tf, "ridge", tp["lam_conv_ridge"]),
            ("C_meta_outer_train__outer_solver", meta_outer_tf, "outer", tp["eta_meta_outer"]),
            ("D_meta_ridge_train__ridge_solver", meta_ridge_tf, "ridge", tp["lam_meta_ridge"]),
            ("Cross_C_meta_outer_train__ridge_solver", meta_outer_tf, "ridge", tp["lam_meta_outer_cross"]),
            ("Cross_D_meta_ridge_train__outer_solver", meta_ridge_tf, "outer", tp["eta_meta_ridge_cross"]),
        ]

        novel_seen_domain = {}
        novel_heldout_domain_and_rule = {}
        sample_efficiency_curves = {}
        sequential_5rule = {}

        for label, model_ref, solver_k, hp in matrix_configs:
            novel_seen_domain[label] = evaluate_model_with_solver(
                model_ref,
                env,
                solver_k,
                hp,
                env.train_domains,
                n_supp=10,
                n_anchor=8,
                heldout_rule_structure=False,
                seed=s_val + 100,
            )
            novel_heldout_domain_and_rule[label] = evaluate_model_with_solver(
                model_ref,
                env,
                solver_k,
                hp,
                env.heldout_domains,
                n_supp=10,
                n_anchor=8,
                heldout_rule_structure=True,
                seed=s_val + 200,
            )

            # Sample-efficiency sweep across N in {1, 3, 5, 15, 30}
            se_curve = {}
            for n_b in [1, 3, 5, 15, 30]:
                se_curve[f"N_{n_b}"] = evaluate_model_with_solver(
                    model_ref,
                    env,
                    solver_k,
                    hp,
                    env.train_domains,
                    n_supp=n_b,
                    n_anchor=6,
                    heldout_rule_structure=False,
                    num_episodes=40,
                    seed=s_val + 300 + n_b,
                )
            sample_efficiency_curves[label] = se_curve

            sequential_5rule[label] = evaluate_sequential_5rule_continual(
                model_ref, env, solver_k, hp, seed=s_val + 400
            )

        # 4B: Emergent Representation Geometry for the 3 trained models
        geometry = {
            "conventional_icl_transformer": {
                "seen_domains": analyze_transformer_representation_geometry(conv_tf, env, env.train_domains, seed=s_val),
                "heldout_domains": analyze_transformer_representation_geometry(
                    conv_tf, env, env.heldout_domains, seed=s_val
                ),
            },
            "meta_outer_product_transformer": {
                "seen_domains": analyze_transformer_representation_geometry(
                    meta_outer_tf, env, env.train_domains, seed=s_val
                ),
                "heldout_domains": analyze_transformer_representation_geometry(
                    meta_outer_tf, env, env.heldout_domains, seed=s_val
                ),
            },
            "meta_ridge_regression_transformer": {
                "seen_domains": analyze_transformer_representation_geometry(
                    meta_ridge_tf, env, env.train_domains, seed=s_val
                ),
                "heldout_domains": analyze_transformer_representation_geometry(
                    meta_ridge_tf, env, env.heldout_domains, seed=s_val
                ),
            },
        }

        per_seed_results.append(
            {
                "tuned_hyperparams": tp,
                "section_4a_novel_rules_seen_domains": novel_seen_domain,
                "section_4a_novel_rules_heldout_families": novel_heldout_domain_and_rule,
                "section_4a_sample_efficiency": sample_efficiency_curves,
                "section_4b_representation_geometry": geometry,
                "section_4d_sequential_5rule_continual": sequential_5rule,
            }
        )

    aggregated = _agg_across_seeds(per_seed_results)
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "experiment": "exp7_meta_learning_with_analytical_interference_correction",
        "seeds": SEEDS,
        "num_seeds": len(SEEDS),
        "wall_time_sec": elapsed,
        "gradient_verification": grad_check,
        "aggregated_results": aggregated,
        "per_seed_raw": per_seed_results,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp7_outer_vs_ridge_meta.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    res = run_experiment_7()
    print(f"=== Exp 7 Completed in {res['wall_time_sec']}s | Gradient Check Passed: {res['gradient_verification']['passed']} ===")
    agg = res["aggregated_results"]
    print("\n--- Section 4A & 4C: Novel Rules (Seen Domains | Held-Out Families) ---")
    for k, v in agg["section_4a_novel_rules_seen_domains"].items():
        ho = agg["section_4a_novel_rules_heldout_families"][k]
        print(
            f"  {k:<40} | Seen Rec: {v['teacher_gap_recovery_pct']['mean']:>6.2f}% (±{v['teacher_gap_recovery_pct']['ci95']:>4.2f}) "
            f"[Interf={v['unrelated_interference_mse']['mean']:.4f}] "
            f"| Held-Out Rec: {ho['teacher_gap_recovery_pct']['mean']:>6.2f}% (±{ho['teacher_gap_recovery_pct']['ci95']:>4.2f})"
        )
    print("\n--- Section 4B: Emergent Representation Geometry (Seen Domains) ---")
    for gk, gv in agg["section_4b_representation_geometry"].items():
        sd = gv["seen_domains"]
        print(
            f"  {gk:<36} | Top1Common={sd['top1_common_mode_energy_pct']['mean']:>5.2f}% "
            f"| BetwDomCos={sd['between_domain_abs_cosine']['mean']:.4f} "
            f"| WithinIsotropy(SV1/SV4)={sd['within_domain_top4_sv_ratio_isotropy']['mean']:>5.2f} "
            f"| EffRank={sd['global_effective_rank']['mean']:>5.2f}"
        )
    print("\n--- Section 4D: 5-Rule Sequential Continual Learning ---")
    for sk, sv in agg["section_4d_sequential_5rule_continual"].items():
        print(
            f"  {sk:<40} | Acq(D)={sv['diagonal_acquisition_recovery_pct']['mean']:>6.2f}% "
            f"-> Final(P)={sv['final_macro_recovery_pct']['mean']:>6.2f}% "
            f"| Forgetting(F)={sv['average_forgetting_pct']['mean']:>+6.2f}%"
        )
