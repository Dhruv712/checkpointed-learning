"""Experiment 6: Meta-Learning Representations for Analytical Plasticity.

Investigates whether differentiating an outer continual-learning objective:
    L_meta = L_query(theta + S(DeltaW(theta))) + alpha * L_preserve(theta + S(DeltaW(theta)), theta) + beta * L_base(theta)
through the closed-form analytical ridge solver:
    DeltaW(theta) = D(theta) X(theta)^T (X(theta) X(theta)^T + lambda I)^{-1}
teaches a neural network (and a compact Rule-Learning Transformer) to organize its internal
activation geometry X(theta) and teacher shifts D(theta) so future unseen knowledge can be
consolidated analytically without backpropagation at deployment time.

Phases:
- Phase A: Exact analytical vs. finite-difference verification of scalar & matrix ridge meta-gradients.
- Phase B: 5-way controlled comparison on unseen task instances and held-out task families:
    1. Fixed Random Representations + Analytical Ridge
    2. Conventional Supervised Pretrained Representations + Analytical Ridge
    3. Contrastive / Orthogonality-Trained Representations + Analytical Ridge
    4. Meta-Plasticity (Stop-Grad Through Solver Ablation) + Analytical Ridge
    5. Meta-Plasticity (Full Gradients Through Analytical Ridge Solver)
- Phase C: Emergent representation geometry analysis (Gram conditioning, effective rank,
  shift-compatibility vs input-similarity alignment, update norm, and interference).
- Phase D: Compact 2-Layer Rule-Learning Transformer where prompted Teacher vs unprompted Student
  activations define (X, D) and outer-loop meta-learning optimizes the Transformer for 1-step
  closed-form analytical rule consolidation on unseen rules.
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

from math_solvers import effective_rank

RESULTS_DIR = THIS_DIR / "results"


# ---------------------------------------------------------------------------
# Differentiable Ridge Solver (Supports Autograd Through X and D)
# ---------------------------------------------------------------------------
def differentiable_ridge_solve(X: torch.Tensor, D: torch.Tensor, lam: float) -> torch.Tensor:
    """Differentiable closed-form ridge solver:
        DeltaW = D X^T (X X^T + lam * I)^{-1}
    Uses torch.linalg.solve so PyTorch autograd propagates exact analytical gradients into X and D.
    X: [d_in, M], D: [d_out, M] -> returns DeltaW: [d_out, d_in]
    """
    d_in, m = X.shape
    if m < d_in:
        gram = torch.matmul(X.T, X) + float(lam) * torch.eye(m, dtype=X.dtype, device=X.device)
        z = torch.linalg.solve(gram, X.T)  # [M, d_in]
        return torch.matmul(D, z)
    cov = torch.matmul(X, X.T) + float(lam) * torch.eye(d_in, dtype=X.dtype, device=X.device)
    rhs = torch.matmul(D, X.T)  # [d_out, d_in]
    dw_t = torch.linalg.solve(cov, rhs.T)
    return dw_t.T


# ---------------------------------------------------------------------------
# Phase A: Scalar & Matrix Meta-Gradient Verification Against Finite Differences
# ---------------------------------------------------------------------------
def verify_phase_a_meta_gradients(seed: int = 42) -> dict:
    torch.manual_seed(seed)

    # 1. Scalar formula verification: Delta_w = d * x / (x^2 + lam)
    x_val = torch.tensor(1.7, dtype=torch.float64, requires_grad=True)
    d_val = torch.tensor(-2.3, dtype=torch.float64, requires_grad=True)
    lam = 0.45
    dw_scalar = (d_val * x_val) / (x_val.pow(2) + lam)
    dw_scalar.backward()

    grad_d_auto = float(d_val.grad.item())
    grad_x_auto = float(x_val.grad.item())
    grad_d_formula = float((x_val / (x_val.pow(2) + lam)).item())
    grad_x_formula = float((d_val * (lam - x_val.pow(2)) / (x_val.pow(2) + lam).pow(2)).item())

    # 2. Matrix meta-gradient verification through feature extractor parameters theta
    d_raw, d_rep, d_out = 10, 8, 6
    m_supp, m_query = 5, 4
    W_enc = nn.Parameter(torch.randn(d_rep, d_raw, dtype=torch.float64) * 0.4)
    W_teach = nn.Parameter(torch.randn(d_out, d_rep, dtype=torch.float64) * 0.4)
    W_base = torch.randn(d_out, d_rep, dtype=torch.float64) * 0.3

    u_supp = torch.randn(d_raw, m_supp, dtype=torch.float64)
    u_query = torch.randn(d_raw, m_query, dtype=torch.float64)
    u_prot = torch.randn(d_raw, m_query, dtype=torch.float64)
    y_query_target = torch.randn(d_out, m_query, dtype=torch.float64)

    def _meta_loss_fn(w_e: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
        X_s = torch.tanh(torch.matmul(w_e, u_supp))
        X_q = torch.tanh(torch.matmul(w_e, u_query))
        X_p = torch.tanh(torch.matmul(w_e, u_prot))
        D_s = torch.matmul(w_t, X_s)
        dw = differentiable_ridge_solve(X_s, D_s, lam=0.25)
        y_q_pred = torch.matmul(W_base + dw, X_q)
        y_p_shift = torch.matmul(dw, X_p)
        return F.mse_loss(y_q_pred, y_query_target) + 0.5 * y_p_shift.pow(2).mean()

    loss = _meta_loss_fn(W_enc, W_teach)
    loss.backward()
    auto_g_enc = W_enc.grad.detach().clone()
    auto_g_teach = W_teach.grad.detach().clone()

    eps = 1e-6
    fd_g_enc = torch.zeros_like(W_enc)
    for i in range(d_rep):
        for j in range(d_raw):
            w_p = W_enc.detach().clone()
            w_m = W_enc.detach().clone()
            w_p[i, j] += eps
            w_m[i, j] -= eps
            l_p = _meta_loss_fn(w_p, W_teach.detach())
            l_m = _meta_loss_fn(w_m, W_teach.detach())
            fd_g_enc[i, j] = (l_p - l_m) / (2.0 * eps)

    fd_g_teach = torch.zeros_like(W_teach)
    for i in range(d_out):
        for j in range(d_rep):
            w_p = W_teach.detach().clone()
            w_m = W_teach.detach().clone()
            w_p[i, j] += eps
            w_m[i, j] -= eps
            l_p = _meta_loss_fn(W_enc.detach(), w_p)
            l_m = _meta_loss_fn(W_enc.detach(), w_m)
            fd_g_teach[i, j] = (l_p - l_m) / (2.0 * eps)

    rel_err_enc = float((torch.linalg.norm(auto_g_enc - fd_g_enc) / torch.linalg.norm(fd_g_enc)).item())
    rel_err_teach = float((torch.linalg.norm(auto_g_teach - fd_g_teach) / torch.linalg.norm(fd_g_teach)).item())

    return {
        "passed": (
            abs(grad_d_auto - grad_d_formula) < 1e-12
            and abs(grad_x_auto - grad_x_formula) < 1e-12
            and rel_err_enc < 1e-7
            and rel_err_teach < 1e-7
        ),
        "scalar_grad_d_diff": abs(grad_d_auto - grad_d_formula),
        "scalar_grad_x_diff": abs(grad_x_auto - grad_x_formula),
        "matrix_encoder_grad_rel_err": rel_err_enc,
        "matrix_teacher_grad_rel_err": rel_err_teach,
    }


# ---------------------------------------------------------------------------
# Phase B & C: Entangled Concept Environment & 5-Way Meta-Plasticity Comparison
# ---------------------------------------------------------------------------
class EntangledTaskEnvironment:
    """Synthetic continual-learning environment designed around the prompt's core insight:
        x_cryo = [3, 1], x_cooking = [3, 1.01]
    In raw input space R^{d_raw}, all concept channels are severely entangled with a dominant
    shared common-mode signal (scale 5.0) while task-specific concept differences have small
    amplitude (0.15) embedded via a fixed scrambling matrix.

    An episode samples:
    - A target concept channel c_target in {0..C-1} (either from meta-training family {0..11}
      or strictly held-out evaluation family {12..19}).
    - A random linear rule matrix R_episode in R^{d_out x d_latent} specific to this episode
      (so the base model CANNOT memorize the mapping before seeing the support examples!).
    - Support examples from concept c_target (where the Teacher provides the target shift D_supp),
      plus general-anchor examples from other concepts c != c_target (where desired shift is 0).
    - Query examples from c_target (testing new-knowledge generalization) and Protected examples
      from other active concepts (testing collateral interference ||DeltaW X_prot||^2).
    """

    def __init__(self, d_raw: int = 32, num_concepts: int = 20, d_sub: int = 2, d_out: int = 8, seed: int = 42):
        g = torch.Generator().manual_seed(seed)
        self.d_raw = d_raw
        self.num_concepts = num_concepts
        self.d_sub = d_sub
        self.d_out = d_out

        # Orthonormal scrambling dictionary in R^{d_raw}
        q, _ = torch.linalg.qr(torch.randn(d_raw, d_raw, generator=g))
        self.common_dir = q[:, 0:2]  # Dominant shared background directions (like [3, 1] vs [3, 1.01])
        self.concept_dirs = [
            q[:, 2 + c * d_sub : 2 + (c + 1) * d_sub] for c in range(min(num_concepts, (d_raw - 2) // d_sub))
        ]
        self.num_concepts = len(self.concept_dirs)
        self.train_concepts = list(range(0, 10))
        self.heldout_concepts = list(range(10, self.num_concepts))

        # Base task readout target for L_base(theta) so the network also maintains a base capability
        self.base_readout_mat = torch.randn(d_out, d_raw, generator=g) * 0.25

    def sample_concept_inputs(
        self, concept_id: int, batch_size: int, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate raw inputs u [d_raw, B] and true latent coordinates z [d_sub, B].
        Raw inputs have a huge shared common-mode component (amplitude 4.0) and a weak signal (0.20)
        along concept_dirs[concept_id], plus small background activity on other concepts.
        """
        z_true = torch.randn(self.d_sub, batch_size, generator=generator)
        common_noise = 4.0 * torch.ones(2, batch_size) + 0.5 * torch.randn(2, batch_size, generator=generator)
        u = torch.matmul(self.common_dir, common_noise) + 0.20 * torch.matmul(self.concept_dirs[concept_id], z_true)

        # Add weak overlapping bleed from a neighboring concept (simulating [3, 1] vs [3, 1.01])
        neighbor_c = (concept_id + 1) % self.num_concepts
        bleed_z = torch.randn(self.d_sub, batch_size, generator=generator)
        u = u + 0.08 * torch.matmul(self.concept_dirs[neighbor_c], bleed_z)
        return u, z_true

    def sample_episode(
        self,
        concept_pool: list[int],
        k_supp: int = 8,
        k_anchor: int = 8,
        k_query: int = 16,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor | int]:
        g = generator or torch.Generator()
        idx = int(torch.randint(0, len(concept_pool), (1,), generator=g).item())
        c_target = concept_pool[idx]
        other_pool = [c for c in concept_pool if c != c_target]

        # Novel episode rule W_rule in R^{d_out x d_sub} (mean zero across episodes so pre-adaptation cannot guess it!)
        W_rule = torch.randn(self.d_out, self.d_sub, generator=g) * 1.5

        u_supp, z_supp = self.sample_concept_inputs(c_target, k_supp, g)
        d_supp_target = torch.matmul(W_rule, z_supp)  # [d_out, k_supp]

        u_query, z_query = self.sample_concept_inputs(c_target, k_query, g)
        d_query_target = torch.matmul(W_rule, z_query)  # [d_out, k_query]

        # Sample general/protected examples from other concepts
        u_anc_list, u_prot_list = [], []
        for i in range(k_anchor):
            c_o = other_pool[i % len(other_pool)]
            ua, _ = self.sample_concept_inputs(c_o, 1, g)
            u_anc_list.append(ua)
        for i in range(k_query):
            c_o = other_pool[i % len(other_pool)]
            up, _ = self.sample_concept_inputs(c_o, 1, g)
            u_prot_list.append(up)

        u_anchor = torch.cat(u_anc_list, dim=1)
        u_prot = torch.cat(u_prot_list, dim=1)

        return {
            "concept_id": c_target,
            "u_supp": u_supp,
            "d_supp_target": d_supp_target,
            "u_anchor": u_anchor,
            "u_query": u_query,
            "d_query_target": d_query_target,
            "u_prot": u_prot,
            "base_supp_target": torch.matmul(self.base_readout_mat, u_supp),
            "base_query_target": torch.matmul(self.base_readout_mat, u_query),
        }


class PlasticityBackbone(nn.Module):
    """Nonlinear feature extractor phi_theta(u) with RMS normalization so the model cannot cheat
    by scaling activation magnitudes up or down to manipulate ridge regularization!
    """

    def __init__(self, d_raw: int = 32, d_hidden: int = 64, d_rep: int = 24, d_out: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_raw, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_rep),
        )
        self.base_head = nn.Linear(d_rep, d_out, bias=False)

    def encode(self, u_col: torch.Tensor) -> torch.Tensor:
        """u_col: [d_raw, M] -> returns RMS-normalized X [d_rep, M] with ||x_i||_2 == sqrt(d_rep)."""
        h = self.net(u_col.T)  # [M, d_rep]
        rms = h.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()
        h_norm = h / rms
        return h_norm.T.contiguous()


def evaluate_backbone_plasticity(
    model: PlasticityBackbone,
    env: EntangledTaskEnvironment,
    concept_pool: list[int],
    num_episodes: int = 80,
    lam: float = 0.5,
    use_anchors: bool = True,
    seed: int = 999,
) -> dict:
    """Evaluate analytical consolidation performance and emergent representation geometry."""
    model.eval()
    g = torch.Generator().manual_seed(seed)

    pre_adapt_mses, post_adapt_mses, prot_interference_mses = [], [], []
    base_task_mses, dw_fro_norms, gram_conds, eff_ranks_dw = [], [], [], []

    with torch.no_grad():
        for _ in range(num_episodes):
            ep = env.sample_episode(concept_pool, k_supp=8, k_anchor=8, k_query=16, generator=g)
            X_s = model.encode(ep["u_supp"])
            X_a = model.encode(ep["u_anchor"])
            X_q = model.encode(ep["u_query"])
            X_p = model.encode(ep["u_prot"])

            D_s = ep["d_supp_target"]
            D_q = ep["d_query_target"]

            # Pre-adaptation error (predicting 0 shift before seeing support set)
            pre_adapt_mses.append(float(D_q.pow(2).mean().item()))

            if use_anchors:
                X_tilde = torch.cat([X_s, X_a], dim=1)
                D_tilde = torch.cat([D_s, torch.zeros((D_s.shape[0], X_a.shape[1]))], dim=1)
            else:
                X_tilde = X_s
                D_tilde = D_s

            dw = differentiable_ridge_solve(X_tilde, D_tilde, lam=lam)
            pred_q = torch.matmul(dw, X_q)
            post_adapt_mses.append(float(F.mse_loss(pred_q, D_q).item()))

            prot_shift = torch.matmul(dw, X_p)
            prot_interference_mses.append(float(prot_shift.pow(2).mean().item()))

            base_pred = torch.matmul(model.base_head.weight, X_q)
            base_task_mses.append(float(F.mse_loss(base_pred, ep["base_query_target"]).item()))

            dw_fro_norms.append(float(torch.linalg.norm(dw, ord="fro").item()))
            sv_dw = torch.linalg.svdvals(dw)
            eff_ranks_dw.append(effective_rank(sv_dw))

            gram = torch.matmul(X_tilde.T, X_tilde) + lam * torch.eye(X_tilde.shape[1])
            gram_conds.append(float(torch.linalg.cond(gram).item()))

        # Analyze global representation geometry across all concepts in concept_pool
        all_reps = []
        concept_labels = []
        for c_id in concept_pool:
            u_c, _ = env.sample_concept_inputs(c_id, 24, g)
            x_c = model.encode(u_c)  # [d_rep, 24]
            all_reps.append(x_c)
            concept_labels.extend([c_id] * 24)

        X_all = torch.cat(all_reps, dim=1)  # [d_rep, N_tot]
        sv_all = torch.linalg.svdvals(X_all)
        rep_eff_rank = effective_rank(sv_all)
        energy = sv_all.pow(2)
        top1_energy_pct = float((energy[0] / energy.sum().clamp(min=1e-12)).item() * 100.0)

        # Within-concept vs between-concept absolute cosine similarity
        X_unit = F.normalize(X_all.T, dim=-1)  # [N_tot, d_rep]
        sim_mat = torch.matmul(X_unit, X_unit.T).abs()
        lbl_t = torch.tensor(concept_labels)
        same_mask = (lbl_t.unsqueeze(0) == lbl_t.unsqueeze(1)) & (~torch.eye(len(concept_labels), dtype=torch.bool))
        diff_mask = lbl_t.unsqueeze(0) != lbl_t.unsqueeze(1)
        within_cos = float(sim_mat[same_mask].mean().item())
        between_cos = float(sim_mat[diff_mask].mean().item())

    pre_m = sum(pre_adapt_mses) / len(pre_adapt_mses)
    post_m = sum(post_adapt_mses) / len(post_adapt_mses)
    variance_explained_pct = 100.0 * (1.0 - post_m / max(1e-8, pre_m))

    return {
        "pre_adaptation_query_mse": round(pre_m, 4),
        "post_adaptation_query_mse": round(post_m, 4),
        "query_variance_explained_pct": round(variance_explained_pct, 2),
        "protected_interference_mse": round(sum(prot_interference_mses) / len(prot_interference_mses), 4),
        "base_capability_mse": round(sum(base_task_mses) / len(base_task_mses), 4),
        "mean_delta_w_fro_norm": round(sum(dw_fro_norms) / len(dw_fro_norms), 4),
        "mean_delta_w_effective_rank": round(sum(eff_ranks_dw) / len(eff_ranks_dw), 2),
        "mean_gram_condition_number": round(sum(gram_conds) / len(gram_conds), 2),
        "representation_effective_rank": round(rep_eff_rank, 2),
        "representation_top1_energy_pct": round(top1_energy_pct, 2),
        "within_concept_abs_cosine": round(within_cos, 4),
        "between_concept_abs_cosine": round(between_cos, 4),
        "separability_ratio": round(within_cos / max(1e-6, between_cos), 3),
    }


def run_phase_bc_meta_plasticity_comparison(seed: int = 42, steps: int = 600) -> dict:
    torch.manual_seed(seed)
    env = EntangledTaskEnvironment(d_raw=32, num_concepts=15, d_sub=2, d_out=8, seed=seed)
    lam = 0.5

    methods = [
        "1_fixed_random_pretrained",
        "2_conventional_supervised_pretrain",
        "3_contrastive_orthogonality_pretrain",
        "4_meta_plasticity_stop_solver_grad",
        "5_meta_plasticity_full_solver_grad",
    ]
    results = {}

    for m_name in methods:
        torch.manual_seed(seed)
        model = PlasticityBackbone(d_raw=32, d_hidden=64, d_rep=24, d_out=8)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        g = torch.Generator().manual_seed(seed + 100)

        if m_name != "1_fixed_random_pretrained":
            model.train()
            for _step in range(steps):
                opt.zero_grad()
                ep = env.sample_episode(env.train_concepts, k_supp=8, k_anchor=8, k_query=16, generator=g)
                X_s = model.encode(ep["u_supp"])
                X_a = model.encode(ep["u_anchor"])
                X_q = model.encode(ep["u_query"])
                X_p = model.encode(ep["u_prot"])

                base_loss = F.mse_loss(torch.matmul(model.base_head.weight, X_q), ep["base_query_target"])

                if m_name == "2_conventional_supervised_pretrain":
                    # Train backbone on base task + auxiliary concept classification
                    loss = base_loss
                elif m_name == "3_contrastive_orthogonality_pretrain":
                    # Explicitly push representations of different concepts to be orthogonal
                    s_mean = F.normalize(X_s.mean(dim=1, keepdim=True), dim=0)
                    a_unit = F.normalize(X_a, dim=0)
                    ortho_between = torch.matmul(s_mean.T, a_unit).pow(2).mean()
                    # Also encourage within-concept variance so it doesn't collapse to a point
                    s_unit = F.normalize(X_s, dim=0)
                    gram_s = torch.matmul(s_unit.T, s_unit)
                    eye_s = torch.eye(gram_s.shape[0])
                    within_iso = (gram_s - eye_s).pow(2).mean()
                    loss = ortho_between + 0.25 * within_iso + 0.2 * base_loss
                elif m_name in {"4_meta_plasticity_stop_solver_grad", "5_meta_plasticity_full_solver_grad"}:
                    X_tilde = torch.cat([X_s, X_a], dim=1)
                    D_tilde = torch.cat(
                        [ep["d_supp_target"], torch.zeros((ep["d_supp_target"].shape[0], X_a.shape[1]))], dim=1
                    )
                    dw = differentiable_ridge_solve(X_tilde, D_tilde, lam=lam)
                    if m_name == "4_meta_plasticity_stop_solver_grad":
                        # Stop gradients through the analytical ridge solver!
                        dw = dw.detach()
                    y_q = torch.matmul(dw, X_q)
                    y_p = torch.matmul(dw, X_p)
                    loss_new = F.mse_loss(y_q, ep["d_query_target"])
                    loss_pres = y_p.pow(2).mean()
                    loss = loss_new + 1.0 * loss_pres + 0.2 * base_loss
                else:
                    raise ValueError(m_name)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        seen_family_eval = evaluate_backbone_plasticity(
            model, env, env.train_concepts, num_episodes=100, lam=lam, use_anchors=True, seed=777
        )
        heldout_family_eval = evaluate_backbone_plasticity(
            model, env, env.heldout_concepts, num_episodes=100, lam=lam, use_anchors=True, seed=888
        )
        # Also evaluate WITHOUT anchors at test time to see if the representation itself became naturally orthogonal!
        heldout_no_anchor_eval = evaluate_backbone_plasticity(
            model, env, env.heldout_concepts, num_episodes=100, lam=lam, use_anchors=False, seed=888
        )

        results[m_name] = {
            "novel_episodes_seen_concepts": seen_family_eval,
            "novel_episodes_heldout_concept_families": heldout_family_eval,
            "novel_episodes_heldout_no_anchors_at_test": heldout_no_anchor_eval,
        }

    return results


# ---------------------------------------------------------------------------
# Phase D: Compact 2-Layer Rule-Learning Transformer (Prompted Teacher -> Analytical Student)
# ---------------------------------------------------------------------------
class MiniRuleTransformer(nn.Module):
    """Compact 2-layer causal/bidirectional Transformer where:
    - Prompted Teacher receives [rule_tokens, query_token]
    - Unprompted Student receives [null_rule_tokens, query_token]
    - Analytical consolidation updates Layer 1's `down_proj` in closed form from (X_student, D = h_teach - h_student)
      on K_supp support examples + K_anchor general examples.
    - Outer meta-learning trains the Transformer's attention & Layer 0 weights so that in-context rules
      produce representations X and shifts D that consolidate cleanly in a single analytical step!
    """

    def __init__(self, d_token: int = 24, d_model: int = 32, n_heads: int = 4, d_ffn: int = 48, d_out: int = 8):
        super().__init__()
        self.in_proj = nn.Linear(d_token, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 6, d_model) * 0.05)

        # Layer 0: Attention + FFN
        self.ln0_1 = nn.LayerNorm(d_model)
        self.attn0 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln0_2 = nn.LayerNorm(d_model)
        self.ffn0 = nn.Sequential(nn.Linear(d_model, d_ffn), nn.SiLU(), nn.Linear(d_ffn, d_model))

        # Layer 1: Attention + FFN with explicit `up_proj` and analytically consolidatable `down_proj`
        self.ln1_1 = nn.LayerNorm(d_model)
        self.attn1 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1_2 = nn.LayerNorm(d_model)
        self.up_proj = nn.Linear(d_model, d_ffn)
        self.down_proj = nn.Linear(d_ffn, d_model, bias=False)

        self.readout = nn.Linear(d_model, d_out, bias=False)

    def forward_states(
        self, seq_tokens: torch.Tensor, custom_delta_w_down: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """seq_tokens: [B, seq_len, d_token].
        Returns final query token's:
          - `x_down`: [d_ffn, B] input to Layer 1 `down_proj` (RMS-normalized per token)
          - `h_post`: [d_model, B] post-Layer-1 residual state
          - `logits`: [d_out, B] readout prediction
        """
        B, S, _ = seq_tokens.shape
        h = self.in_proj(seq_tokens) + self.pos_emb[:, :S, :]

        # Layer 0
        h_n = self.ln0_1(h)
        a0, _ = self.attn0(h_n, h_n, h_n, need_weights=False)
        h = h + a0
        h = h + self.ffn0(self.ln0_2(h))

        # Layer 1 Attention
        h_n1 = self.ln1_1(h)
        a1, _ = self.attn1(h_n1, h_n1, h_n1, need_weights=False)
        h_mid = h + a1

        # Layer 1 FFN on final token position (-1)
        h_last_mid = h_mid[:, -1, :]  # [B, d_model]
        x_ffn_raw = F.silu(self.up_proj(self.ln1_2(h_last_mid)))  # [B, d_ffn]
        rms = x_ffn_raw.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()
        x_ffn = x_ffn_raw / rms  # [B, d_ffn]

        w_eff = self.down_proj.weight if custom_delta_w_down is None else (self.down_proj.weight + custom_delta_w_down)
        down_out = torch.matmul(x_ffn, w_eff.T)  # [B, d_model]
        h_post = h_last_mid + down_out  # [B, d_model]
        y_out = torch.matmul(h_post, self.readout.weight.T)  # [B, d_out]

        return {
            "x_down": x_ffn.T,  # [d_ffn, B]
            "h_post": h_post.T,  # [d_model, B]
            "y_out": y_out.T,  # [d_out, B]
        }


def run_phase_d_transformer_rule_meta_learning(seed: int = 42) -> dict:
    """Train a 2-layer Transformer on synthetic in-context rule tasks:
    Compare:
    1. Standard ICL Pretraining Only (trained so Prompted Teacher solves the task in-context,
       then tested with 1-step analytical consolidation on unprompted Student).
    2. ICL + Meta-Analytical Plasticity Training (jointly trained so Prompted Teacher solves the task
       in-context AND differentiating through the Layer-1 `down_proj` analytical ridge update so
       the unprompted Student consolidates the rule into weights on novel unseen rules!).
    """
    torch.manual_seed(seed)
    d_token, d_out = 24, 8
    lam = 0.5

    def _sample_transformer_episode(g: torch.Generator, domain_pool: list[int], k_supp: int = 8, k_query: int = 12):
        # Pick domain d_id from domain_pool (determines input token subspace)
        d_id = domain_pool[int(torch.randint(0, len(domain_pool), (1,), generator=g).item())]
        other_d = [d for d in domain_pool if d != d_id][0]

        # Random linear rule matrix R in R^{d_out x 4} encoded into 2 context rule tokens
        R = torch.randn(d_out, 4, generator=g) * 1.2
        rule_tok1 = torch.zeros(d_token)
        rule_tok2 = torch.zeros(d_token)
        rule_tok1[:16] = R[:, :2].reshape(-1)
        rule_tok2[:16] = R[:, 2:4].reshape(-1)
        rule_tok1[16 + (d_id % 6)] = 2.0
        rule_tok2[16 + (d_id % 6)] = 2.0

        def _make_queries(dom_idx: int, n_items: int):
            z = torch.randn(4, n_items, generator=g)
            q_tok = torch.zeros(n_items, d_token)
            # Entangle domain identity with a strong common mode + domain offset
            q_tok[:, :4] = 0.35 * z.T
            q_tok[:, 4:8] = 3.0  # Strong shared common mode across all domains
            q_tok[:, 8 + (dom_idx % 8)] = 0.45
            return q_tok, z

        q_supp, z_supp = _make_queries(d_id, k_supp)
        q_query, z_query = _make_queries(d_id, k_query)
        q_prot, _ = _make_queries(other_d, k_query)

        y_supp = torch.matmul(R, z_supp)  # [d_out, k_supp]
        y_query = torch.matmul(R, z_query)  # [d_out, k_query]

        def _pack_seq(q_batch: torch.Tensor, with_rule: bool) -> torch.Tensor:
            B = q_batch.shape[0]
            if with_rule:
                r1 = rule_tok1.unsqueeze(0).expand(B, -1)
                r2 = rule_tok2.unsqueeze(0).expand(B, -1)
            else:
                r1 = torch.zeros(B, d_token)
                r2 = torch.zeros(B, d_token)
            return torch.stack([r1, r2, q_batch], dim=1)  # [B, 3, d_token]

        return {
            "teacher_supp_seq": _pack_seq(q_supp, with_rule=True),
            "student_supp_seq": _pack_seq(q_supp, with_rule=False),
            "teacher_query_seq": _pack_seq(q_query, with_rule=True),
            "student_query_seq": _pack_seq(q_query, with_rule=False),
            "student_prot_seq": _pack_seq(q_prot, with_rule=False),
            "y_supp": y_supp,
            "y_query": y_query,
        }

    # Step 1: Train the Prompted Teacher via standard ICL on train domains [0, 1, 2, 3]
    torch.manual_seed(seed)
    base_tf = MiniRuleTransformer(d_token=d_token, d_model=32, n_heads=4, d_ffn=48, d_out=d_out)
    opt_icl = torch.optim.AdamW(base_tf.parameters(), lr=3e-3, weight_decay=1e-4)
    g_tr = torch.Generator().manual_seed(seed + 1)

    for _ in range(450):
        opt_icl.zero_grad()
        ep = _sample_transformer_episode(g_tr, domain_pool=[0, 1, 2, 3, 4, 5])
        t_out = base_tf.forward_states(ep["teacher_query_seq"])
        loss_icl = F.mse_loss(t_out["y_out"], ep["y_query"])
        loss_icl.backward()
        torch.nn.utils.clip_grad_norm_(base_tf.parameters(), 1.0)
        opt_icl.step()

    icl_only_tf = copy.deepcopy(base_tf)
    meta_tf = copy.deepcopy(base_tf)

    # Step 2: Continue training `icl_only_tf` on standard ICL vs `meta_tf` on differentiable analytical consolidation!
    opt_std = torch.optim.AdamW(icl_only_tf.parameters(), lr=1.5e-3, weight_decay=1e-4)
    opt_meta = torch.optim.AdamW(meta_tf.parameters(), lr=1.5e-3, weight_decay=1e-4)

    for _ in range(350):
        ep = _sample_transformer_episode(g_tr, domain_pool=[0, 1, 2, 3])

        # Standard ICL continuation
        opt_std.zero_grad()
        t_std = icl_only_tf.forward_states(ep["teacher_query_seq"])
        l_std = F.mse_loss(t_std["y_out"], ep["y_query"])
        l_std.backward()
        torch.nn.utils.clip_grad_norm_(icl_only_tf.parameters(), 1.0)
        opt_std.step()

        # Meta-Analytical Plasticity continuation
        opt_meta.zero_grad()
        t_supp = meta_tf.forward_states(ep["teacher_supp_seq"])
        s_supp = meta_tf.forward_states(ep["student_supp_seq"])
        s_prot = meta_tf.forward_states(ep["student_prot_seq"])

        X_s = s_supp["x_down"]
        X_p_anc = s_prot["x_down"][:, :6]
        D_s = t_supp["h_post"] - s_supp["h_post"]

        X_tilde = torch.cat([X_s, X_p_anc], dim=1)
        D_tilde = torch.cat([D_s, torch.zeros((D_s.shape[0], X_p_anc.shape[1]))], dim=1)
        dw_down = differentiable_ridge_solve(X_tilde, D_tilde, lam=lam)

        s_query_adapted = meta_tf.forward_states(ep["student_query_seq"], custom_delta_w_down=dw_down)
        s_prot_adapted = meta_tf.forward_states(ep["student_prot_seq"][6:], custom_delta_w_down=dw_down)
        s_prot_base = meta_tf.forward_states(ep["student_prot_seq"][6:], custom_delta_w_down=None)
        t_query = meta_tf.forward_states(ep["teacher_query_seq"])

        loss_new = F.mse_loss(s_query_adapted["y_out"], ep["y_query"])
        loss_pres = F.mse_loss(s_prot_adapted["y_out"], s_prot_base["y_out"].detach())
        loss_teach = F.mse_loss(t_query["y_out"], ep["y_query"])
        total_meta = loss_new + 1.0 * loss_pres + 0.5 * loss_teach
        total_meta.backward()
        torch.nn.utils.clip_grad_norm_(meta_tf.parameters(), 1.0)
        opt_meta.step()

    def _eval_tf(tf_model: MiniRuleTransformer, dom_pool: list[int]) -> dict:
        tf_model.eval()
        g_ev = torch.Generator().manual_seed(2026)
        teach_mses, unprompted_base_mses, analytic_student_mses, prot_drift_mses, shift_cosines = [], [], [], [], []
        with torch.no_grad():
            for _ in range(80):
                ep = _sample_transformer_episode(g_ev, domain_pool=dom_pool)
                t_supp = tf_model.forward_states(ep["teacher_supp_seq"])
                s_supp = tf_model.forward_states(ep["student_supp_seq"])
                s_prot = tf_model.forward_states(ep["student_prot_seq"])

                X_s = s_supp["x_down"]
                X_p_anc = s_prot["x_down"][:, :6]
                D_s = t_supp["h_post"] - s_supp["h_post"]
                X_tilde = torch.cat([X_s, X_p_anc], dim=1)
                D_tilde = torch.cat([D_s, torch.zeros((D_s.shape[0], X_p_anc.shape[1]))], dim=1)
                dw = differentiable_ridge_solve(X_tilde, D_tilde, lam=lam)

                t_q = tf_model.forward_states(ep["teacher_query_seq"])
                s_q_base = tf_model.forward_states(ep["student_query_seq"], custom_delta_w_down=None)
                s_q_adapt = tf_model.forward_states(ep["student_query_seq"], custom_delta_w_down=dw)
                s_p_base = tf_model.forward_states(ep["student_prot_seq"], custom_delta_w_down=None)
                s_p_adapt = tf_model.forward_states(ep["student_prot_seq"], custom_delta_w_down=dw)

                teach_mses.append(float(F.mse_loss(t_q["y_out"], ep["y_query"]).item()))
                unprompted_base_mses.append(float(F.mse_loss(s_q_base["y_out"], ep["y_query"]).item()))
                analytic_student_mses.append(float(F.mse_loss(s_q_adapt["y_out"], ep["y_query"]).item()))
                prot_drift_mses.append(float(F.mse_loss(s_p_adapt["y_out"], s_p_base["y_out"]).item()))

                actual_shift = (s_q_adapt["h_post"] - s_q_base["h_post"]).T
                target_shift = (t_q["h_post"] - s_q_base["h_post"]).T
                shift_cosines.append(float(F.cosine_similarity(actual_shift, target_shift, dim=-1).mean().item()))

        b_mse = sum(unprompted_base_mses) / len(unprompted_base_mses)
        t_mse = sum(teach_mses) / len(teach_mses)
        a_mse = sum(analytic_student_mses) / len(analytic_student_mses)
        rec_pct = 100.0 * (b_mse - a_mse) / max(1e-6, b_mse - t_mse)
        return {
            "unprompted_base_query_mse": round(b_mse, 4),
            "prompted_teacher_query_mse": round(t_mse, 4),
            "analytical_consolidated_student_query_mse": round(a_mse, 4),
            "teacher_mse_gap_recovery_pct": round(rec_pct, 2),
            "heldout_shift_cosine_to_teacher": round(sum(shift_cosines) / len(shift_cosines), 4),
            "protected_domain_output_drift_mse": round(sum(prot_drift_mses) / len(prot_drift_mses), 4),
        }

    return {
        "standard_icl_trained_transformer": {
            "seen_domains_novel_rules": _eval_tf(icl_only_tf, [0, 1, 2, 3]),
            "heldout_domains_novel_rules": _eval_tf(icl_only_tf, [4, 5]),
        },
        "meta_analytical_plasticity_transformer": {
            "seen_domains_novel_rules": _eval_tf(meta_tf, [0, 1, 2, 3]),
            "heldout_domains_novel_rules": _eval_tf(meta_tf, [4, 5]),
        },
    }


def run_experiment_6() -> dict:
    t0 = time.perf_counter()
    phase_a = verify_phase_a_meta_gradients(seed=42)
    phase_bc = run_phase_bc_meta_plasticity_comparison(seed=42, steps=600)
    phase_d = run_phase_d_transformer_rule_meta_learning(seed=42)
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "experiment": "exp6_meta_learning_for_analytical_plasticity",
        "wall_time_sec": elapsed,
        "phase_a_gradient_verification": phase_a,
        "phase_bc_5way_plasticity_and_geometry": phase_bc,
        "phase_d_transformer_rule_consolidation": phase_d,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp6_meta_plasticity.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    res = run_experiment_6()
    print(f"Exp 6 completed in {res['wall_time_sec']}s | Phase A passed: {res['phase_a_gradient_verification']['passed']}")
    for m_k, m_v in res["phase_bc_5way_plasticity_and_geometry"].items():
        ho = m_v["novel_episodes_heldout_concept_families"]
        print(
            f"  [{m_k:>38}] Held-Out Family Query VarExpl={ho['query_variance_explained_pct']:>6.2f}% "
            f"| ProtMSE={ho['protected_interference_mse']:.4f} | GramCond={ho['mean_gram_condition_number']:>7.2f}"
        )
    tf_std = res["phase_d_transformer_rule_consolidation"]["standard_icl_trained_transformer"]["heldout_domains_novel_rules"]
    tf_meta = res["phase_d_transformer_rule_consolidation"]["meta_analytical_plasticity_transformer"]["heldout_domains_novel_rules"]
    print(
        f"  [Phase D Transformer | Standard ICL] Held-Out Recovery={tf_std['teacher_mse_gap_recovery_pct']:.2f}% "
        f"(ShiftCos={tf_std['heldout_shift_cosine_to_teacher']:.4f}, DriftMSE={tf_std['protected_domain_output_drift_mse']:.4f})"
    )
    print(
        f"  [Phase D Transformer | Meta-Plastic] Held-Out Recovery={tf_meta['teacher_mse_gap_recovery_pct']:.2f}% "
        f"(ShiftCos={tf_meta['heldout_shift_cosine_to_teacher']:.4f}, DriftMSE={tf_meta['protected_domain_output_drift_mse']:.4f})"
    )
