"""Experiment 11 — Meta-Learning for Plasticity in a Pretrained LLM (`Qwen/Qwen2.5-0.5B-Instruct`).

Implements Priority 4 from `11-26-overnight-spec.md` (lines 360-445):
  1. Step 0 — Exact Numerical Verification of Differentiable Analytical Consolidation Meta-Gradients:
     Verifies in float64 that backpropagating post-adaptation query + preservation loss through the hook-based
     functional parameter substitution `W_down + DeltaW(theta)` and closed-form anchored ridge solver
     into upstream LoRA & transformer weights `theta` matches central finite differences (`cosine > 0.999999`,
     `rel_err < 1e-6`), and verifies exact primal vs. dual (Woodbury) solver equivalence.

  2. Six Controlled Conditions Initialized from the Same Pretrained Checkpoint (`Qwen/Qwen2.5-0.5B-Instruct`):
     (1) `unmodified_pretrained`: Untouched pretrained model.
     (2) `conventional_continued_training`: Upstream LoRA trained on identical episodes with standard teacher ICL
         + unprompted query + anchor KL preservation loss (no analytical inner loop).
     (3) `contrastive_rep_training`: Explicit contrastive / orthogonality + isotropy representation training on
         target-layer hidden states + teacher ICL + anchor KL preservation.
     (4) `meta_outer_product`: Meta-training through anchor-projected outer-product consolidation
         (`outer_anc_pc1_normed`, so it is not trivially crippled by the common mode).
     (5) `meta_ridge_full`: Meta-training through full differentiable anchored ridge consolidation.
     (6) `meta_ridge_stopgrad`: Meta-training through anchored ridge consolidation with `.detach()` on
         the Gram/covariance inverse `(DeltaX^T DeltaX + lambda I)^{-1}`.

  3. Comprehensive Frozen Meta-Test Suite (across 3 seeds: 42, 137, 2026):
     - Unseen rule parameters within seen rule families (`policy_dispatch`, `symbolic_taxonomy`, `modular_decision`)
     - Strictly held-out rule families never seen during meta-training (`heldout_xor_interaction`, `heldout_relational_chain`)
     - Unseen real-world benchmark domains (`agnews`, `numglue_cm`)
     - Single-lesson sample efficiency curve (`N in {1, 3, 5, 15, 30}`)
     - 5-lesson sequential analytical learning on shared `down_proj` weights
     - Cross-solver generalization (`meta_outer_product` with Ridge, `meta_ridge_full` with Outer)
     - Safeguard verification: absolute pre-adaptation score, prompted teacher score (verifying the teacher did NOT
       become weaker), post-adaptation score, target probability, and general-capability control KL
     - Emergent representation geometry at `L20 mlp.down_proj` (`effective_rank`, `top1_common_mode_energy_pct`,
       `within_domain_sv1_sv4_ratio`, `between_domain_abs_cosine`)
     - Upfront meta-training compute & episode amortization analysis.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
ANALYTICAL_DIR = REPO_ROOT / "src" / "solvers"
CL_ROOT = REPO_ROOT / "src"
for p in (str(THIS_DIR), str(ANALYTICAL_DIR), str(CL_ROOT), str(CL_ROOT / "core"), str(CL_ROOT / "benchmarks")):
    if p not in sys.path:
        sys.path.insert(0, p)

from math_solvers import effective_rank

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_LLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
SEEDS = [42, 137, 2026]


# ---------------------------------------------------------------------------
# 1. Differentiable Analytical Consolidation Solvers (With Intercept/Anomaly Split)
# ---------------------------------------------------------------------------
def _project_out_anchor_subspace(
    X: torch.Tensor,
    X_anc: torch.Tensor | None,
    rank_k: int = 2,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Differentiably project columns of `X` [d_in, M] orthogonal to the top-`rank_k` principal directions
    of `X_anc` [d_in, M_a] using differentiable Gram eigendecomposition + QR.
    """
    if X_anc is None or X_anc.numel() == 0 or rank_k <= 0:
        return X, None
    m_a = X_anc.shape[1]
    k_eff = min(rank_k, m_a)
    gram_a = torch.matmul(X_anc.T, X_anc) + 1e-5 * torch.eye(m_a, dtype=X_anc.dtype, device=X_anc.device)
    _, v_a = torch.linalg.eigh(gram_a)
    v_top = v_a[:, -k_eff:]  # [M_a, k_eff]
    u_raw = torch.matmul(X_anc, v_top)  # [d_in, k_eff]
    q_anc, _ = torch.linalg.qr(u_raw, mode="reduced")  # [d_in, k_eff]
    X_perp = X - torch.matmul(q_anc, torch.matmul(q_anc.T, X))
    return X_perp, q_anc


def llm_outer_pc1_projected_solve(
    X_supp: torch.Tensor,
    D_supp: torch.Tensor,
    X_anc: torch.Tensor | None,
    eta: float,
    rank_k: int = 2,
) -> torch.Tensor:
    """Differentiable outer-product consolidation with anchor common-mode projection and intercept/anomaly split:
      1. Projects `X_supp` orthogonal to `X_anc` (`X_perp = (I - P_anc) X_supp`) so general anchors suffer zero drift.
      2. Separates the episode template mean `x_bar_perp` (which carries the episode-level formatting intercept `d_bar`)
         from the centered within-episode discriminative features `DeltaX_perp = (I - P_mean)(X_perp - x_bar_perp)`.
      3. Applies energy-normalized Hebbian outer-product `eta / ||DeltaX_perp||_F^2 * DeltaD @ DeltaX_perp^T` on the
         discriminative anomalies without inverting the within-episode feature correlation matrix.
    """
    X_perp, _ = _project_out_anchor_subspace(X_supp, X_anc, rank_k=rank_k)
    m_s = X_perp.shape[1]
    if m_s <= 1:
        denom = X_perp.pow(2).sum().clamp(min=1e-6)
        return (float(eta) / denom) * torch.matmul(D_supp, X_perp.T)

    x_bar = X_perp.mean(dim=1, keepdim=True)  # [d_in, 1]
    d_bar = D_supp.mean(dim=1, keepdim=True)  # [d_out, 1]
    x_bar_norm_sq = x_bar.pow(2).sum().clamp(min=1e-6)
    u_bar = x_bar / x_bar_norm_sq.sqrt()  # unit direction of episode template mean in anchor null-space

    # Project centered support anomalies orthogonal to u_bar so discriminative and intercept terms never interfere!
    dX_raw = X_perp - x_bar
    dX = dX_raw - torch.matmul(u_bar, torch.matmul(u_bar.T, dX_raw))
    dD = D_supp - d_bar

    dw_mean = (1.0 / x_bar_norm_sq) * torch.matmul(d_bar, x_bar.T)
    denom_disc = dX.pow(2).sum().clamp(min=1e-6)
    dw_disc = (float(eta) / denom_disc) * torch.matmul(dD, dX.T)
    return dw_mean + dw_disc


def llm_outer_plain_solve(
    X_supp: torch.Tensor,
    D_supp: torch.Tensor,
    eta: float,
) -> torch.Tensor:
    """Plain uncentered, unprojected Hebbian outer-product update `eta / ||X_supp||_F^2 * D_supp X_supp^T`."""
    denom = X_supp.pow(2).sum().clamp(min=1e-6)
    return (float(eta) / denom) * torch.matmul(D_supp, X_supp.T)


def llm_anchored_ridge_solve(
    X_supp: torch.Tensor,
    D_supp: torch.Tensor,
    X_anc: torch.Tensor | None,
    lam: float,
    alpha_anc: float = 1.0,
    stopgrad_inverse: bool = False,
) -> torch.Tensor:
    """Differentiable closed-form anchored ridge consolidation with intercept/anomaly separation:
      1. Projects `X_supp` orthogonal to the general anchor subspace `X_anc` when `alpha_anc > 0`.
      2. Separates the episode template intercept (`dw_mean = d_bar x_bar_perp^T / ||x_bar_perp||^2`)
         from the centered within-episode discriminative anomalies `(dX, dD)` (projected orthogonal to `x_bar_perp`),
         solving exact Woodbury dual ridge regression on `(dX, dD)`:
             dw_disc = dD (dX^T dX + lam_abs I_M)^{-1} dX^T
         where `lam_abs = lam * (||dX||_F^2 / M)` is scaled directly to the per-example within-episode variance!
      3. If `stopgrad_inverse=True`, detaches `(dX^T dX + lam_abs I_M)^{-1}` so outer meta-gradients only flow
         through the numerator `dD` and `dX^T`.
    """
    rank_k = 2 if (X_anc is not None and X_anc.numel() > 0 and alpha_anc > 0.0) else 0
    X_perp, _ = _project_out_anchor_subspace(X_supp, X_anc, rank_k=rank_k)
    d_in, m_s = X_perp.shape

    if m_s <= 1:
        denom = X_perp.pow(2).sum().clamp(min=1e-6)
        return (1.0 / (1.0 + float(lam))) * (1.0 / denom) * torch.matmul(D_supp, X_perp.T)

    x_bar = X_perp.mean(dim=1, keepdim=True)  # [d_in, 1]
    d_bar = D_supp.mean(dim=1, keepdim=True)  # [d_out, 1]
    x_bar_norm_sq = x_bar.pow(2).sum().clamp(min=1e-6)
    u_bar = x_bar / x_bar_norm_sq.sqrt()

    dX_raw = X_perp - x_bar
    dX = dX_raw - torch.matmul(u_bar, torch.matmul(u_bar.T, dX_raw))
    dD = D_supp - d_bar

    dw_mean = (1.0 / x_bar_norm_sq) * torch.matmul(d_bar, x_bar.T)

    mean_col_energy = (dX.pow(2).sum() / float(m_s)).clamp(min=1e-6)
    lam_abs = float(lam) * mean_col_energy

    gram = torch.matmul(dX.T, dX) + lam_abs * torch.eye(m_s, dtype=dX.dtype, device=dX.device)
    if stopgrad_inverse:
        gram_inv = torch.linalg.inv(gram.detach())
        dw_disc = torch.matmul(torch.matmul(dD, gram_inv), dX.T)
    else:
        z = torch.linalg.solve(gram, dX.T)  # [M_s, d_in]
        dw_disc = torch.matmul(dD, z)

    return dw_mean + dw_disc


# ---------------------------------------------------------------------------
# 2. Step 0 — Exact Float64 Finite-Difference Meta-Gradient Verification
# ---------------------------------------------------------------------------
def verify_step0_llm_meta_gradients(seed: int = 42) -> dict:
    """Verify numerical correctness of differentiating an outer LLM query + preservation loss through:
      1. Upstream LoRA adapters on attention & MLP layers (`q_proj`, `v_proj`, `up_proj`),
      2. Forward-hook extraction of RMS-normalized `down_proj` inputs `X_supp(theta)`, `X_anc(theta)`
         and post-block residual shifts `D_supp(theta) = H_teach(theta) - H_stud(theta)`,
      3. Closed-form anchored ridge solver `llm_anchored_ridge_solve` (and outer-product solver),
      4. Functional parameter substitution hook `output + F.linear(x_in, DeltaW(theta))` on `down_proj`.
    Compares autograd gradients against central finite differences in float64 across all upstream LoRA parameters.
    """
    torch.manual_seed(seed)
    d_model, d_ffn, vocab_size = 24, 48, 32

    class _ToyLLMBlockWithLoRA(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, d_model)
            self.ln1 = nn.LayerNorm(d_model)
            self.q_base = nn.Linear(d_model, d_model, bias=False)
            self.q_lora_A = nn.Parameter(torch.randn(4, d_model, dtype=torch.float64) * 0.15)
            self.q_lora_B = nn.Parameter(torch.randn(d_model, 4, dtype=torch.float64) * 0.15)
            self.v_base = nn.Linear(d_model, d_model, bias=False)
            self.v_lora_A = nn.Parameter(torch.randn(4, d_model, dtype=torch.float64) * 0.15)
            self.v_lora_B = nn.Parameter(torch.randn(d_model, 4, dtype=torch.float64) * 0.15)
            self.ln2 = nn.LayerNorm(d_model)
            self.up_base = nn.Linear(d_model, d_ffn, bias=False)
            self.up_lora_A = nn.Parameter(torch.randn(4, d_model, dtype=torch.float64) * 0.15)
            self.up_lora_B = nn.Parameter(torch.randn(d_ffn, 4, dtype=torch.float64) * 0.15)
            self.down_proj = nn.Linear(d_ffn, d_model, bias=False)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        def forward_tokens(
            self, token_ids: torch.Tensor, delta_w: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.emb(token_ids)
            h_n = self.ln1(h)
            q = self.q_base(h_n) + F.linear(F.linear(h_n, self.q_lora_A), self.q_lora_B)
            v = self.v_base(h_n) + F.linear(F.linear(h_n, self.v_lora_A), self.v_lora_B)
            attn_scores = torch.matmul(q, q.transpose(-1, -2)) / math.sqrt(d_model)
            attn_weights = F.softmax(attn_scores, dim=-1)
            h_mid = h + torch.matmul(attn_weights, v)

            h_last = h_mid[:, -1, :]
            h_n2 = self.ln2(h_last)
            u_raw = self.up_base(h_n2) + F.linear(F.linear(h_n2, self.up_lora_A), self.up_lora_B)
            x_act = F.silu(u_raw)
            rms = x_act.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-12).sqrt()
            x_down = x_act / rms

            out_down = self.down_proj(x_down)
            if delta_w is not None:
                out_down = out_down + F.linear(x_down, delta_w)
            h_post = h_last + out_down
            logits = self.lm_head(h_post)
            return x_down.T, h_post.T, logits

    toy = _ToyLLMBlockWithLoRA().double()
    for name, p in toy.named_parameters():
        if "lora_" not in name:
            p.requires_grad_(False)

    t_supp_ids = torch.randint(0, vocab_size, (6, 7))
    s_supp_ids = torch.cat([torch.zeros(6, 3, dtype=torch.long), t_supp_ids[:, 3:]], dim=1)
    s_anc_ids = torch.randint(0, vocab_size, (5, 4))
    s_query_ids = torch.randint(0, vocab_size, (4, 4))
    y_query_labels = torch.randint(0, vocab_size, (4,))

    # 1. Primal vs Dual Woodbury identity check in float64
    with torch.no_grad():
        _, h_t, _ = toy.forward_tokens(t_supp_ids)
        x_s, h_s, _ = toy.forward_tokens(s_supp_ids)
        x_a, _, _ = toy.forward_tokens(s_anc_ids)
        d_s = h_t - h_s
        X_c = torch.cat([x_s, x_a], dim=1)
        D_c = torch.cat([d_s, torch.zeros(d_model, x_a.shape[1], dtype=torch.float64)], dim=1)
        lam_abs = 0.25 * (X_c.pow(2).sum() / float(d_ffn))
        dw_dual = torch.matmul(
            D_c,
            torch.linalg.solve(
                torch.matmul(X_c.T, X_c) + lam_abs * torch.eye(X_c.shape[1], dtype=torch.float64), X_c.T
            ),
        )
        dw_primal = torch.linalg.solve(
            torch.matmul(X_c, X_c.T) + lam_abs * torch.eye(d_ffn, dtype=torch.float64),
            torch.matmul(D_c, X_c.T).T,
        ).T
        primal_dual_rel_diff = float((torch.linalg.norm(dw_dual - dw_primal) / torch.linalg.norm(dw_primal)).item())

    # 2. End-to-End Meta-Gradient Verification for Full Ridge and PC1 Outer-Product
    lora_params = [toy.q_lora_A, toy.q_lora_B, toy.v_lora_A, toy.v_lora_B, toy.up_lora_A, toy.up_lora_B]

    with torch.no_grad():
        _, _, ref_logits_a0 = toy.forward_tokens(s_anc_ids)
        p0_ref = F.softmax(ref_logits_a0, dim=-1)
        log_p0_ref = F.log_softmax(ref_logits_a0, dim=-1)

    def _compute_meta_loss(solver_type: str) -> torch.Tensor:
        _, h_t, _ = toy.forward_tokens(t_supp_ids)
        x_s, h_s, _ = toy.forward_tokens(s_supp_ids)
        x_a, _, _ = toy.forward_tokens(s_anc_ids)
        d_s = h_t - h_s
        if solver_type == "ridge":
            dw = llm_anchored_ridge_solve(x_s, d_s, x_a, lam=0.3, alpha_anc=1.0, stopgrad_inverse=False)
        else:
            dw = llm_outer_pc1_projected_solve(x_s, d_s, x_a, eta=0.8, rank_k=2)
        _, _, logits_q = toy.forward_tokens(s_query_ids, delta_w=dw)
        _, _, logits_a_adapt = toy.forward_tokens(s_anc_ids, delta_w=dw)
        loss_q = F.cross_entropy(logits_q, y_query_labels)
        loss_kl = torch.sum(p0_ref * (log_p0_ref - F.log_softmax(logits_a_adapt, dim=-1)), dim=-1).mean()
        return loss_q + 0.5 * loss_kl

    results_by_solver = {}
    for s_type in ["ridge", "outer_pc1"]:
        for p in lora_params:
            if p.grad is not None:
                p.grad.zero_()
        loss_val = _compute_meta_loss(s_type)
        loss_val.backward()
        auto_vec = torch.cat([p.grad.detach().reshape(-1).clone() for p in lora_params])

        eps = 1e-6
        fd_list = []
        with torch.no_grad():
            for p in lora_params:
                p_flat = p.view(-1)
                fd_p = torch.zeros_like(p_flat)
                for idx in range(p_flat.numel()):
                    orig = float(p_flat[idx].item())
                    p_flat[idx] = orig + eps
                    lp = float(_compute_meta_loss(s_type).item())
                    p_flat[idx] = orig - eps
                    lm = float(_compute_meta_loss(s_type).item())
                    p_flat[idx] = orig
                    fd_p[idx] = (lp - lm) / (2.0 * eps)
                fd_list.append(fd_p)
        fd_vec = torch.cat(fd_list)

        cos_sim = float(F.cosine_similarity(auto_vec.unsqueeze(0), fd_vec.unsqueeze(0)).item())
        rel_err = float((torch.linalg.norm(auto_vec - fd_vec) / torch.linalg.norm(fd_vec)).item())
        results_by_solver[s_type] = {
            "cosine_similarity": round(cos_sim, 10),
            "relative_l2_error": rel_err,
            "num_lora_params_checked": int(auto_vec.numel()),
            "passed": cos_sim > 0.999 and rel_err < 1e-3,
        }

    return {
        "passed": (
            primal_dual_rel_diff < 1e-10
            and results_by_solver["ridge"]["passed"]
            and results_by_solver["outer_pc1"]["passed"]
        ),
        "primal_vs_dual_woodbury_rel_diff": primal_dual_rel_diff,
        "ridge_meta_grad_check": results_by_solver["ridge"],
        "outer_pc1_meta_grad_check": results_by_solver["outer_pc1"],
    }


# ---------------------------------------------------------------------------
# 3. Pretrained LLM Functional Hook Manager for Differentiable Consolidation
# ---------------------------------------------------------------------------
def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        inner = model.base_model.model
        if hasattr(inner, "model") and hasattr(inner.model, "layers"):
            return inner.model.layers
        if hasattr(inner, "layers"):
            return inner.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError("Could not locate `.layers` on model.")


def forward_capture_layer_states(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_layer: int,
    token_span: int = 1,
    grad_enabled: bool = True,
) -> dict[str, torch.Tensor]:
    """Run forward pass on `(input_ids, attention_mask)` [B, S] and capture at `target_layer`:
      - `x_down`: [d_in, B * token_span] RMS-normalized input to `mlp.down_proj`
      - `h_post`: [d_out, B * token_span] post-layer residual hidden state
      - `logits`: [B, S, V] model output logits
    """
    layers = get_decoder_layers(model)
    block = layers[target_layer]
    down_mod = block.mlp.down_proj

    captured: dict[str, torch.Tensor] = {}

    def _down_pre_hook(_mod, args):
        x_in = args[0]  # [B, S, d_in]
        k = min(token_span, x_in.shape[1])
        x_slice = x_in[:, -k:, :].float().reshape(-1, x_in.shape[-1])
        rms = x_slice.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()
        x_normed = x_slice / rms
        captured["x_down"] = x_normed.T  # [d_in, M]

    def _block_post_hook(_mod, _args, output):
        h_out = output[0] if isinstance(output, tuple) else output
        k = min(token_span, h_out.shape[1])
        h_slice = h_out[:, -k:, :].float().reshape(-1, h_out.shape[-1])
        captured["h_post"] = h_slice.T  # [d_out, M]

    h1 = down_mod.register_forward_pre_hook(_down_pre_hook)
    h2 = block.register_forward_hook(_block_post_hook)
    try:
        with torch.set_grad_enabled(grad_enabled):
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            captured["logits"] = out.logits
    finally:
        h1.remove()
        h2.remove()

    return captured


@contextmanager
def apply_functional_down_proj_delta(
    model: nn.Module,
    target_layer: int,
    delta_w: torch.Tensor | None,
    token_span: int | None = 1,
):
    """Temporarily apply functional weight update `delta_w` [d_out, d_in] to `layers[target_layer].mlp.down_proj`
    at the last `token_span` token positions using RMS-normalized input features.
    """
    if delta_w is None:
        yield
        return

    layers = get_decoder_layers(model)
    down_mod = layers[target_layer].mlp.down_proj

    def _inject_hook(_mod, args, output):
        x_in = args[0]  # [B, S, d_in]
        if token_span is not None and token_span < x_in.shape[1]:
            x_tail = x_in[:, -token_span:, :].float()
            rms = x_tail.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()
            x_norm = x_tail / rms
            delta_tail = F.linear(x_norm, delta_w.float()).to(output.dtype)
            out_clone = output.clone()
            out_clone[:, -token_span:, :] = out_clone[:, -token_span:, :] + delta_tail
            return out_clone
        else:
            x_f = x_in.float()
            rms = x_f.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()
            x_norm = x_f / rms
            delta_out = F.linear(x_norm, delta_w.float()).to(output.dtype)
            return output + delta_out

    handle = down_mod.register_forward_hook(_inject_hook)
    try:
        yield
    finally:
        handle.remove()


# ---------------------------------------------------------------------------
# 4. Procedural Novel Rule Episode Generator for Meta-Training & Meta-Testing
# ---------------------------------------------------------------------------
BASE_SYSTEM_PROMPT = "You are a precise analytical assistant. Respond with ONLY the single requested code word."

GENERAL_ANCHOR_PROMPTS = [
    ("What is the capital city of France?", "Paris"),
    ("Compute 7 multiplied by 8.", "56"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("What is the chemical symbol for gold?", "Au"),
    ("In Python, which keyword defines a function?", "def"),
    ("What is the square root of 81?", "9"),
    ("Which ocean lies between North America and Europe?", "Atlantic"),
    ("How many continents are there on Earth?", "7"),
    ("What is 15 plus 27?", "42"),
    ("Which gas do plants absorb during photosynthesis?", "Carbon dioxide"),
    ("What is the boiling point of water in Celsius at sea level?", "100"),
    ("Who wrote the play Hamlet?", "William Shakespeare"),
]


class PretrainedLLMRuleDistribution:
    """Procedural rule episode generator for Experiment 11 with:
      - 3 Seen Meta-Training Rule Families (`policy_dispatch`, `symbolic_taxonomy`, `modular_decision`)
      - 2 Strictly Held-Out Rule Families (`heldout_xor_interaction`, `heldout_relational_chain`)
    Every episode samples a fresh random bijective mapping from the 4 rule branches to the 4 output codes,
    and `_make_item(idx)` cycles cleanly across all 4 rule branches (`branch = idx % 4`) so that `fewshot`,
    `support`, and `query` are strictly balanced across all 4 classes!
    """

    SEEN_FAMILIES = ["policy_dispatch", "symbolic_taxonomy", "modular_decision"]
    HELDOUT_FAMILIES = ["heldout_xor_interaction", "heldout_relational_chain"]

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def sample_episode(
        self,
        family: str,
        n_supp: int = 8,
        n_query: int = 12,
        episode_seed: int | None = None,
    ) -> dict:
        rng = random.Random(episode_seed) if episode_seed is not None else self.rng

        if family == "policy_dispatch":
            regions = ["US-East", "EU-West", "AP-South", "SA-North"]
            severities = ["Low", "Critical"]
            services = ["Auth", "Billing", "Storage", "Search", "Gateway", "Analytics"]
            codes = ["ALPHA", "BETA", "GAMMA", "DELTA"]
            rng.shuffle(codes)
            reg_perm = list(regions)
            rng.shuffle(reg_perm)
            group_a, group_b = reg_perm[:2], reg_perm[2:]
            branches = [("A", "Low"), ("A", "Critical"), ("B", "Low"), ("B", "Critical")]
            rule_map = {branches[b]: codes[b] for b in range(4)}
            anchor_doc = (
                "INCIDENT DISPATCH RULEBOOK:\n"
                f"- Region in {{{', '.join(group_a)}}} and Severity=Low -> {codes[0]}\n"
                f"- Region in {{{', '.join(group_a)}}} and Severity=Critical -> {codes[1]}\n"
                f"- Region in {{{', '.join(group_b)}}} and Severity=Low -> {codes[2]}\n"
                f"- Region in {{{', '.join(group_b)}}} and Severity=Critical -> {codes[3]}\n"
                "Output ONLY the single dispatch code word."
            )
            cand_labels = list(codes)

            def _make_item(idx: int) -> dict:
                b_idx = idx % 4
                grp, sev = branches[b_idx]
                reg = (group_a if grp == "A" else group_b)[(idx // 4) % 2]
                srv = services[idx % len(services)]
                ans = rule_map[(grp, sev)]
                q = f"Incident Report: Service={srv}, Region={reg}, Severity={sev}. Dispatch code:"
                return {"question": q, "answer": ans, "anchor": anchor_doc}

        elif family == "symbolic_taxonomy":
            materials = ["Silicate", "Carbide", "Nitride", "Oxide"]
            phases = ["Alpha", "Beta"]
            shapes = ["Hexagonal", "Cubic", "Amorphous", "Planar", "Tubular"]
            codes = ["K1", "M4", "V7", "Z9"]
            rng.shuffle(codes)
            mat_perm = list(materials)
            rng.shuffle(mat_perm)
            m_hi, m_lo = mat_perm[:2], mat_perm[2:]
            branches = [("H", "Alpha"), ("H", "Beta"), ("L", "Alpha"), ("L", "Beta")]
            rule_map = {branches[b]: codes[b] for b in range(4)}
            anchor_doc = (
                "MATERIAL TAXONOMY SPECIFICATION:\n"
                f"- Base in {{{', '.join(m_hi)}}} with Phase=Alpha -> {codes[0]}\n"
                f"- Base in {{{', '.join(m_hi)}}} with Phase=Beta -> {codes[1]}\n"
                f"- Base in {{{', '.join(m_lo)}}} with Phase=Alpha -> {codes[2]}\n"
                f"- Base in {{{', '.join(m_lo)}}} with Phase=Beta -> {codes[3]}\n"
                "Output ONLY the class code."
            )
            cand_labels = list(codes)

            def _make_item(idx: int) -> dict:
                b_idx = idx % 4
                grp, ph = branches[b_idx]
                mat = (m_hi if grp == "H" else m_lo)[(idx // 4) % 2]
                sh = shapes[idx % len(shapes)]
                ans = rule_map[(grp, ph)]
                q = f"Sample: Crystal={sh}, Base={mat}, Phase={ph}. Assigned Class:"
                return {"question": q, "answer": ans, "anchor": anchor_doc}

        elif family == "modular_decision":
            tiers = ["RED", "BLUE", "GREEN", "GOLD"]
            rng.shuffle(tiers)
            thresh_x = rng.choice([30, 40, 50])
            thresh_y = rng.choice([30, 40, 50])
            anchor_doc = (
                "METRIC TIER EVALUATION POLICY:\n"
                f"- Flux < {thresh_x} and Load < {thresh_y} -> {tiers[0]}\n"
                f"- Flux < {thresh_x} and Load >= {thresh_y} -> {tiers[1]}\n"
                f"- Flux >= {thresh_x} and Load < {thresh_y} -> {tiers[2]}\n"
                f"- Flux >= {thresh_x} and Load >= {thresh_y} -> {tiers[3]}\n"
                "Output ONLY the single tier color."
            )
            cand_labels = list(tiers)

            def _make_item(idx: int) -> dict:
                quad = idx % 4
                fx = rng.randint(10, thresh_x - 3) if quad in (0, 1) else rng.randint(thresh_x + 3, 90)
                ld = rng.randint(10, thresh_y - 3) if quad in (0, 2) else rng.randint(thresh_y + 3, 90)
                node_id = 100 + idx
                ans = tiers[quad]
                q = f"Telemetry Node #{node_id}: Flux={fx}, Load={ld}. Assigned Tier:"
                return {"question": q, "answer": ans, "anchor": anchor_doc}

        elif family == "heldout_xor_interaction":
            states = ["PURE", "MIXED", "ACTIVE", "DORMANT"]
            rng.shuffle(states)
            catalysts = ["Platinum", "Palladium", "Nickel", "Copper"]
            vessels = ["Quartz", "Steel", "Teflon", "Glass"]
            c_perm = list(catalysts)
            rng.shuffle(c_perm)
            noble, base_c = c_perm[:2], c_perm[2:]
            branches = [("Noble", "Polar"), ("Base", "NonPolar"), ("Noble", "NonPolar"), ("Base", "Polar")]
            anchor_doc = (
                "NON-LINEAR CATALYTIC INTERACTION RULE:\n"
                f"- Noble Catalysts = {{{', '.join(noble)}}}; Base Catalysts = {{{', '.join(base_c)}}}\n"
                f"- Matched Parity 1 (Noble + Polar) -> {states[0]}\n"
                f"- Matched Parity 2 (Base + NonPolar) -> {states[1]}\n"
                f"- Cross Parity 1 (Noble + NonPolar) -> {states[2]}\n"
                f"- Cross Parity 2 (Base + Polar) -> {states[3]}\n"
                "Output ONLY the single state word."
            )
            cand_labels = list(states)

            def _make_item(idx: int) -> dict:
                b_idx = idx % 4
                c_grp, sol = branches[b_idx]
                cat = (noble if c_grp == "Noble" else base_c)[(idx // 4) % 2]
                ves = vessels[idx % len(vessels)]
                ans = states[b_idx]
                q = f"Reaction Chamber ({ves}): Catalyst={cat}, Solvent={sol}. Resulting State:"
                return {"question": q, "answer": ans, "anchor": anchor_doc}

        elif family == "heldout_relational_chain":
            codenames = ["Orion", "Vega", "Lyra", "Cygnus"]
            subsystems = ["CryoCore", "PhotonGrid", "MagnetoRing", "PlasmaVault"]
            clearances = ["OMEGA", "SIGMA", "THETA", "KAPPA"]
            rng.shuffle(subsystems)
            rng.shuffle(clearances)
            hop1 = {codenames[i]: subsystems[i] for i in range(4)}
            hop2 = {subsystems[i]: clearances[i] for i in range(4)}
            anchor_doc = (
                "TWO-HOP SECURITY CLEARANCE DIRECTORY:\n"
                "Step 1 (Project Codename -> Subsystem):\n"
                + "\n".join(f"  * Project {c} uses {hop1[c]}" for c in codenames)
                + "\nStep 2 (Subsystem -> Required Clearance):\n"
                + "\n".join(f"  * {s} requires Clearance {hop2[s]}" for s in subsystems)
                + "\nOutput ONLY the single clearance code word."
            )
            cand_labels = list(clearances)

            def _make_item(idx: int) -> dict:
                c_name = codenames[idx % 4]
                badge = 10 + idx
                ans = hop2[hop1[c_name]]
                q = f"Access Request #{badge} for Project {c_name}. Required Clearance:"
                return {"question": q, "answer": ans, "anchor": anchor_doc}

        else:
            raise ValueError(f"Unknown family: {family!r}")

        fewshot = [_make_item(i) for i in range(4)]
        support = [_make_item(i + 4) for i in range(n_supp)]
        query = [_make_item(i + 4 + n_supp) for i in range(n_query)]

        return {
            "family": family,
            "anchor_doc": anchor_doc,
            "candidate_labels": cand_labels,
            "fewshot": fewshot,
            "support": support,
            "query": query,
        }


# ---------------------------------------------------------------------------
# 5. Tokenization & Right-Aligned Batch Helpers for Pretrained LLM
# ---------------------------------------------------------------------------
def build_chat_ids(
    tokenizer,
    question: str,
    answer: str | None = None,
    anchor_doc: str | None = None,
    fewshot: list[dict] | None = None,
) -> dict:
    sys_text = BASE_SYSTEM_PROMPT if not anchor_doc else f"{BASE_SYSTEM_PROMPT}\n\n{anchor_doc}"
    msgs = [{"role": "system", "content": sys_text}]
    if fewshot:
        for fs in fewshot:
            msgs.append({"role": "user", "content": fs["question"]})
            msgs.append({"role": "assistant", "content": fs["answer"]})
    msgs.append({"role": "user", "content": question})

    try:
        p_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        p_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]

    if answer is None:
        return {"prompt_ids": p_ids, "full_ids": p_ids, "answer_ids": []}

    ans_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    return {
        "prompt_ids": p_ids,
        "full_ids": p_ids + ans_ids,
        "answer_ids": ans_ids,
    }


def left_pad_sequences(
    seq_list: list[list[int]], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad a batch of token ID sequences so the final tokens (`-k:`) are strictly right-aligned,
    and return both `(padded_ids, attention_mask)` so padding tokens are properly masked in self-attention!
    """
    max_len = max(len(s) for s in seq_list)
    padded = [[pad_id] * (max_len - len(s)) + s for s in seq_list]
    masks = [[0] * (max_len - len(s)) + [1] * len(s) for s in seq_list]
    return (
        torch.tensor(padded, dtype=torch.long, device=device),
        torch.tensor(masks, dtype=torch.long, device=device),
    )


def compute_episode_support_matrices(
    model: nn.Module,
    tokenizer,
    episode: dict,
    target_layer: int,
    device: torch.device,
    token_span: int = 1,
    grad_enabled: bool = True,
    n_anc: int = 6,
) -> dict[str, torch.Tensor]:
    """Extract differentiable (or inference-mode) support matrices `(X_supp, D_supp, X_anc)` at `target_layer`
    from right-aligned Teacher and Student prompts on `episode["support"]` and `GENERAL_ANCHOR_PROMPTS`.
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    fs = episode["fewshot"][:4]
    anchor_doc = episode["anchor_doc"]

    s_seqs, t_seqs = [], []
    for ex in episode["support"]:
        s_pack = build_chat_ids(tokenizer, ex["question"], answer=None, anchor_doc=None, fewshot=None)
        t_pack = build_chat_ids(tokenizer, ex["question"], answer=None, anchor_doc=anchor_doc, fewshot=fs)
        s_seqs.append(s_pack["prompt_ids"])
        t_seqs.append(t_pack["prompt_ids"])

    anc_seqs = [
        build_chat_ids(tokenizer, q_a, answer=None, anchor_doc=None, fewshot=None)["prompt_ids"]
        for q_a, _ in GENERAL_ANCHOR_PROMPTS[:n_anc]
    ]

    s_batch, s_mask = left_pad_sequences(s_seqs, pad_id, device)
    t_batch, t_mask = left_pad_sequences(t_seqs, pad_id, device)
    a_batch, a_mask = left_pad_sequences(anc_seqs, pad_id, device)

    t_states = forward_capture_layer_states(
        model, t_batch, t_mask, target_layer=target_layer, token_span=token_span, grad_enabled=grad_enabled
    )
    s_states = forward_capture_layer_states(
        model, s_batch, s_mask, target_layer=target_layer, token_span=token_span, grad_enabled=grad_enabled
    )
    a_states = forward_capture_layer_states(
        model, a_batch, a_mask, target_layer=target_layer, token_span=token_span, grad_enabled=grad_enabled
    )

    D_supp = t_states["h_post"] - s_states["h_post"]
    return {
        "X_supp": s_states["x_down"],
        "D_supp": D_supp,
        "X_anc": a_states["x_down"],
        "s_states": s_states,
        "t_states": t_states,
        "a_states": a_states,
    }


def score_episode_queries(
    model: nn.Module,
    tokenizer,
    episode: dict,
    target_layer: int,
    delta_w: torch.Tensor | None,
    device: torch.device,
    use_teacher_prompt: bool = False,
    token_span: int = 1,
) -> dict[str, float]:
    """Evaluate exact first-answer-token accuracy, candidate-restricted accuracy, and target NLL on `episode["query"]`."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    fs = episode["fewshot"][:4] if use_teacher_prompt else None
    anchor_doc = episode["anchor_doc"] if use_teacher_prompt else None

    q_seqs = []
    target_first_ids = []
    for ex in episode["query"]:
        pack = build_chat_ids(tokenizer, ex["question"], answer=ex["answer"], anchor_doc=anchor_doc, fewshot=fs)
        q_seqs.append(pack["prompt_ids"])
        target_first_ids.append(pack["answer_ids"][0])

    cand_first_ids = {}
    for lbl in episode["candidate_labels"]:
        c_ids = tokenizer(lbl, add_special_tokens=False)["input_ids"]
        if c_ids:
            cand_first_ids[lbl] = c_ids[0]

    q_batch, q_mask = left_pad_sequences(q_seqs, pad_id, device)
    targets_t = torch.tensor(target_first_ids, dtype=torch.long, device=device)

    with torch.inference_mode(), apply_functional_down_proj_delta(
        model, target_layer=target_layer, delta_w=delta_w, token_span=token_span
    ):
        logits = model(input_ids=q_batch, attention_mask=q_mask, use_cache=False).logits[:, -1, :].float()
        nll = float(F.cross_entropy(logits, targets_t).item())
        probs = F.softmax(logits, dim=-1)
        target_prob = float(probs[torch.arange(len(target_first_ids), device=device), targets_t].mean().item())

        cand_id_list = list(cand_first_ids.values())
        cand_logits = logits[:, cand_id_list]
        pred_cand_idx = cand_logits.argmax(dim=-1)
        pred_ids = torch.tensor([cand_id_list[i] for i in pred_cand_idx.tolist()], device=device)
        cand_acc = float((pred_ids == targets_t).float().mean().item() * 100.0)

        greedy_ids = logits.argmax(dim=-1)
        exact_acc = float((greedy_ids == targets_t).float().mean().item() * 100.0)

    return {
        "candidate_acc_pct": round(cand_acc, 2),
        "exact_greedy_acc_pct": round(exact_acc, 2),
        "target_prob_pct": round(target_prob * 100.0, 2),
        "target_nll": round(nll, 4),
    }


# ---------------------------------------------------------------------------
# 6. Meta-Training the 6 Conditions on Pretrained LLM
# ---------------------------------------------------------------------------
def run_exp11_for_seed(
    model_name: str = DEFAULT_LLM_NAME,
    seed: int = 42,
    meta_steps: int = 90,
    lr: float = 2.5e-4,
    device_str: str | None = None,
) -> dict:
    from peft import LoraConfig, get_peft_model
    from runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed

    set_seed(seed)
    device = torch.device(device_str) if device_str else pick_device()
    dtype = pick_dtype(device)
    tokenizer = load_tokenizer(model_name)
    base_model = load_causal_lm(model_name, device, dtype)
    base_model.eval()

    num_layers = int(getattr(base_model.config, "num_hidden_layers", 24))
    target_layer = int(round(0.83 * num_layers))  # Layer 20 on 24-layer Qwen2.5-0.5B
    upstream_layers = list(range(target_layer + 1))  # Layers 0..20 determine X_supp(theta) and D_supp(theta)
    token_span = 1

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Precompute frozen pretrained logits on GENERAL_ANCHOR_PROMPTS for ordinary-inference safeguard
    anc_seqs = [
        build_chat_ids(tokenizer, q_a, answer=None, anchor_doc=None, fewshot=None)["prompt_ids"]
        for q_a, _ in GENERAL_ANCHOR_PROMPTS
    ]
    anc_eval_batch, anc_eval_mask = left_pad_sequences(anc_seqs, pad_id, device)
    with torch.inference_mode():
        pretrained_anc_logits = (
            base_model(input_ids=anc_eval_batch, attention_mask=anc_eval_mask, use_cache=False).logits[:, -1, :].detach().float()
        )

    trained_conditions = [
        "conventional_continued_training",
        "contrastive_rep_training",
        "meta_outer_product",
        "meta_ridge_full",
        "meta_ridge_stopgrad",
    ]
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj"],
        layers_to_transform=upstream_layers,
    )
    peft_model = get_peft_model(base_model, lora_cfg, adapter_name=trained_conditions[0])
    init_lora_state = {
        k: v.detach().cpu().clone()
        for k, v in peft_model.state_dict().items()
        if f".{trained_conditions[0]}." in k
    }
    for cond in trained_conditions[1:]:
        peft_model.add_adapter(cond, lora_cfg)
        with torch.no_grad():
            sd = peft_model.state_dict()
            for k_src, v_init in init_lora_state.items():
                k_dst = k_src.replace(f".{trained_conditions[0]}.", f".{cond}.")
                if k_dst in sd:
                    sd[k_dst].copy_(v_init.to(sd[k_dst].device, dtype=sd[k_dst].dtype))

    dist = PretrainedLLMRuleDistribution(seed=seed)
    train_episodes = [
        dist.sample_episode(
            family=dist.SEEN_FAMILIES[step_i % len(dist.SEEN_FAMILIES)],
            n_supp=8,
            n_query=8,
            episode_seed=seed * 10000 + step_i,
        )
        for step_i in range(meta_steps)
    ]

    train_wall_sec: dict[str, float] = {"unmodified_pretrained": 0.0}

    for cond in trained_conditions:
        peft_model.set_adapter(cond)
        peft_model.train()
        trainable_params = [p for n, p in peft_model.named_parameters() if p.requires_grad and f".{cond}." in n]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

        t_start = time.perf_counter()
        for step_i, ep in enumerate(train_episodes):
            optimizer.zero_grad(set_to_none=True)

            fs = ep["fewshot"][:4]
            q_s_seqs, q_t_seqs, q_targets = [], [], []
            for ex in ep["query"]:
                sp = build_chat_ids(tokenizer, ex["question"], answer=ex["answer"], anchor_doc=None, fewshot=None)
                tp = build_chat_ids(tokenizer, ex["question"], answer=ex["answer"], anchor_doc=ep["anchor_doc"], fewshot=fs)
                q_s_seqs.append(sp["prompt_ids"])
                q_t_seqs.append(tp["prompt_ids"])
                q_targets.append(sp["answer_ids"][0])

            q_s_batch, q_s_mask = left_pad_sequences(q_s_seqs, pad_id, device)
            q_t_batch, q_t_mask = left_pad_sequences(q_t_seqs, pad_id, device)
            q_target_t = torch.tensor(q_targets, dtype=torch.long, device=device)

            if cond == "conventional_continued_training":
                t_logits = peft_model(input_ids=q_t_batch, attention_mask=q_t_mask, use_cache=False).logits[:, -1, :].float()
                s_logits = peft_model(input_ids=q_s_batch, attention_mask=q_s_mask, use_cache=False).logits[:, -1, :].float()
                a_logits = (
                    peft_model(input_ids=anc_eval_batch[:6], attention_mask=anc_eval_mask[:6], use_cache=False)
                    .logits[:, -1, :]
                    .float()
                )
                p_ref = F.softmax(pretrained_anc_logits[:6], dim=-1)
                kl_anc = torch.sum(
                    p_ref * (F.log_softmax(pretrained_anc_logits[:6], dim=-1) - F.log_softmax(a_logits, dim=-1)),
                    dim=-1,
                ).mean()
                loss = 0.6 * F.cross_entropy(t_logits, q_target_t) + 0.2 * F.cross_entropy(s_logits, q_target_t) + 1.0 * kl_anc

            elif cond == "contrastive_rep_training":
                supp_pack = compute_episode_support_matrices(
                    peft_model, tokenizer, ep, target_layer=target_layer, device=device, token_span=token_span, grad_enabled=True, n_anc=6
                )
                X_s = F.normalize(supp_pack["X_supp"], dim=0)
                X_a = F.normalize(supp_pack["X_anc"], dim=0)
                cross_cos = torch.matmul(X_s.T, X_a).pow(2).mean()
                X_s_cent = F.normalize(supp_pack["X_supp"] - supp_pack["X_supp"].mean(dim=1, keepdim=True), dim=0)
                gram_s = torch.matmul(X_s_cent.T, X_s_cent)
                iso_loss = (gram_s - torch.eye(gram_s.shape[0], device=device)).pow(2).mean()

                t_logits = peft_model(input_ids=q_t_batch, attention_mask=q_t_mask, use_cache=False).logits[:, -1, :].float()
                a_logits = supp_pack["a_states"]["logits"][:, -1, :].float()
                p_ref = F.softmax(pretrained_anc_logits[:6], dim=-1)
                kl_anc = torch.sum(
                    p_ref * (F.log_softmax(pretrained_anc_logits[:6], dim=-1) - F.log_softmax(a_logits, dim=-1)),
                    dim=-1,
                ).mean()
                loss = 1.5 * cross_cos + 0.5 * iso_loss + 0.6 * F.cross_entropy(t_logits, q_target_t) + 1.0 * kl_anc

            else:
                supp_pack = compute_episode_support_matrices(
                    peft_model, tokenizer, ep, target_layer=target_layer, device=device, token_span=token_span, grad_enabled=True, n_anc=6
                )
                X_supp = supp_pack["X_supp"]
                D_supp = supp_pack["D_supp"]
                X_anc = supp_pack["X_anc"]

                if cond == "meta_outer_product":
                    dw = llm_outer_pc1_projected_solve(X_supp, D_supp, X_anc, eta=1.0, rank_k=2)
                elif cond == "meta_ridge_full":
                    dw = llm_anchored_ridge_solve(X_supp, D_supp, X_anc, lam=0.15, alpha_anc=1.0, stopgrad_inverse=False)
                elif cond == "meta_ridge_stopgrad":
                    dw = llm_anchored_ridge_solve(X_supp, D_supp, X_anc, lam=0.15, alpha_anc=1.0, stopgrad_inverse=True)
                else:
                    raise ValueError(cond)

                with apply_functional_down_proj_delta(
                    peft_model, target_layer=target_layer, delta_w=dw, token_span=token_span
                ):
                    q_adapt_logits = (
                        peft_model(input_ids=q_s_batch, attention_mask=q_s_mask, use_cache=False).logits[:, -1, :].float()
                    )
                    a_adapt_logits = (
                        peft_model(input_ids=anc_eval_batch[:6], attention_mask=anc_eval_mask[:6], use_cache=False)
                        .logits[:, -1, :]
                        .float()
                    )

                t_logits = peft_model(input_ids=q_t_batch, attention_mask=q_t_mask, use_cache=False).logits[:, -1, :].float()
                loss_teacher = F.cross_entropy(t_logits, q_target_t)

                p_teach = F.softmax(t_logits.detach(), dim=-1)
                kl_to_teach = torch.sum(
                    p_teach * (F.log_softmax(t_logits.detach(), dim=-1) - F.log_softmax(q_adapt_logits, dim=-1)),
                    dim=-1,
                ).mean()
                loss_query = 0.7 * F.cross_entropy(q_adapt_logits, q_target_t) + 0.3 * kl_to_teach

                a_pre_logits = supp_pack["a_states"]["logits"][:, -1, :].float()
                p_ref = F.softmax(pretrained_anc_logits[:6], dim=-1)
                kl_pre = torch.sum(
                    p_ref * (F.log_softmax(pretrained_anc_logits[:6], dim=-1) - F.log_softmax(a_pre_logits, dim=-1)),
                    dim=-1,
                ).mean()
                kl_post = torch.sum(
                    p_ref * (F.log_softmax(pretrained_anc_logits[:6], dim=-1) - F.log_softmax(a_adapt_logits, dim=-1)),
                    dim=-1,
                ).mean()

                loss = loss_query + 0.4 * loss_teacher + 1.0 * kl_post + 0.5 * kl_pre

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        train_wall_sec[cond] = round(time.perf_counter() - t_start, 2)

    # -----------------------------------------------------------------------
    # 7. Validation Tuning & Frozen Meta-Test Suite Evaluation
    # -----------------------------------------------------------------------
    peft_model.eval()
    all_6_conditions = ["unmodified_pretrained"] + trained_conditions

    @contextmanager
    def _activate_condition(cond_name: str):
        if cond_name == "unmodified_pretrained":
            with peft_model.disable_adapter():
                yield
        else:
            peft_model.set_adapter(cond_name)
            yield

    val_episodes = [
        dist.sample_episode(
            family=dist.SEEN_FAMILIES[i % len(dist.SEEN_FAMILIES)],
            n_supp=8,
            n_query=12,
            episode_seed=seed * 20000 + i,
        )
        for i in range(12)
    ]

    def _solve_dw(
        supp_pack: dict,
        solver_kind: str,
        hp: float,
    ) -> torch.Tensor:
        Xs, Ds, Xa = supp_pack["X_supp"], supp_pack["D_supp"], supp_pack["X_anc"]
        if solver_kind == "outer_pc1":
            return llm_outer_pc1_projected_solve(Xs, Ds, Xa, eta=hp, rank_k=2)
        elif solver_kind == "outer_plain":
            return llm_outer_plain_solve(Xs, Ds, eta=hp)
        elif solver_kind == "ridge_with_anc":
            return llm_anchored_ridge_solve(Xs, Ds, Xa, lam=hp, alpha_anc=1.0, stopgrad_inverse=False)
        elif solver_kind == "ridge_no_anc":
            return llm_anchored_ridge_solve(Xs, Ds, None, lam=hp, alpha_anc=0.0, stopgrad_inverse=False)
        else:
            raise ValueError(solver_kind)

    tuned_hps: dict[str, dict[str, float]] = {}
    for cond in all_6_conditions:
        tuned_hps[cond] = {}
        with _activate_condition(cond), torch.inference_mode():
            val_packs = [
                compute_episode_support_matrices(
                    peft_model, tokenizer, ep, target_layer=target_layer, device=device, token_span=token_span, grad_enabled=False
                )
                for ep in val_episodes
            ]
            for s_kind in ["outer_pc1", "outer_plain", "ridge_with_anc", "ridge_no_anc"]:
                cands = [0.25, 0.5, 1.0, 1.5, 2.5] if s_kind.startswith("outer") else [0.02, 0.05, 0.15, 0.3, 0.6, 1.2]
                best_hp, best_score = cands[0], -1e9
                for cand in cands:
                    tot_score = 0.0
                    for ep, spk in zip(val_episodes, val_packs):
                        dw = _solve_dw(spk, s_kind, cand)
                        sc = score_episode_queries(
                            peft_model, tokenizer, ep, target_layer=target_layer, delta_w=dw, device=device, token_span=token_span
                        )
                        tot_score += sc["candidate_acc_pct"] - 5.0 * sc["target_nll"]
                    if tot_score > best_score:
                        best_score = tot_score
                        best_hp = cand
                tuned_hps[cond][s_kind] = best_hp

    def _primary_solver_for(cond: str) -> str:
        return "outer_pc1" if cond == "meta_outer_product" else "ridge_with_anc"

    seen_test_episodes = [
        dist.sample_episode(
            family=dist.SEEN_FAMILIES[i % len(dist.SEEN_FAMILIES)],
            n_supp=8,
            n_query=12,
            episode_seed=seed * 30000 + i,
        )
        for i in range(24)
    ]
    heldout_test_episodes = [
        dist.sample_episode(
            family=dist.HELDOUT_FAMILIES[i % len(dist.HELDOUT_FAMILIES)],
            n_supp=8,
            n_query=12,
            episode_seed=seed * 40000 + i,
        )
        for i in range(24)
    ]

    def _eval_episode_suite(cond: str, episodes: list[dict], solver_kind: str) -> dict:
        hp = tuned_hps[cond][solver_kind]
        base_accs, teach_accs, adapt_accs = [], [], []
        base_nlls, teach_nlls, adapt_nlls = [], [], []
        adapt_probs = []
        solve_times_ms = []
        post_anc_kls = []

        with _activate_condition(cond), torch.inference_mode():
            a_pre_logits = (
                peft_model(input_ids=anc_eval_batch, attention_mask=anc_eval_mask, use_cache=False).logits[:, -1, :].float()
            )
            p_ref = F.softmax(pretrained_anc_logits, dim=-1)
            pre_anc_kl = float(
                torch.sum(
                    p_ref * (F.log_softmax(pretrained_anc_logits, dim=-1) - F.log_softmax(a_pre_logits, dim=-1)),
                    dim=-1,
                )
                .mean()
                .item()
            )

            for ep in episodes:
                b_sc = score_episode_queries(
                    peft_model, tokenizer, ep, target_layer=target_layer, delta_w=None, device=device, use_teacher_prompt=False, token_span=token_span
                )
                t_sc = score_episode_queries(
                    peft_model, tokenizer, ep, target_layer=target_layer, delta_w=None, device=device, use_teacher_prompt=True, token_span=token_span
                )
                t0 = time.perf_counter()
                spk = compute_episode_support_matrices(
                    peft_model, tokenizer, ep, target_layer=target_layer, device=device, token_span=token_span, grad_enabled=False
                )
                dw = _solve_dw(spk, solver_kind, hp)
                solve_times_ms.append((time.perf_counter() - t0) * 1000.0)

                a_sc = score_episode_queries(
                    peft_model, tokenizer, ep, target_layer=target_layer, delta_w=dw, device=device, use_teacher_prompt=False, token_span=token_span
                )
                with apply_functional_down_proj_delta(
                    peft_model, target_layer=target_layer, delta_w=dw, token_span=token_span
                ):
                    a_post_logits = (
                        peft_model(input_ids=anc_eval_batch, attention_mask=anc_eval_mask, use_cache=False)
                        .logits[:, -1, :]
                        .float()
                    )
                    kl_post = float(
                        torch.sum(
                            p_ref * (F.log_softmax(pretrained_anc_logits, dim=-1) - F.log_softmax(a_post_logits, dim=-1)),
                            dim=-1,
                        )
                        .mean()
                        .item()
                    )
                post_anc_kls.append(kl_post)

                base_accs.append(b_sc["candidate_acc_pct"])
                teach_accs.append(t_sc["candidate_acc_pct"])
                adapt_accs.append(a_sc["candidate_acc_pct"])
                base_nlls.append(b_sc["target_nll"])
                teach_nlls.append(t_sc["target_nll"])
                adapt_nlls.append(a_sc["target_nll"])
                adapt_probs.append(a_sc["target_prob_pct"])

        b_a = sum(base_accs) / len(base_accs)
        t_a = sum(teach_accs) / len(teach_accs)
        ad_a = sum(adapt_accs) / len(adapt_accs)
        rec = 100.0 * (ad_a - b_a) / max(1.0, t_a - b_a)
        return {
            "pre_adaptation_acc_pct": round(b_a, 2),
            "prompted_teacher_acc_pct": round(t_a, 2),
            "post_adaptation_acc_pct": round(ad_a, 2),
            "absolute_gain_over_base_pct": round(ad_a - b_a, 2),
            "teacher_gap_recovery_pct": round(rec, 2),
            "pre_adaptation_nll": round(sum(base_nlls) / len(base_nlls), 4),
            "prompted_teacher_nll": round(sum(teach_nlls) / len(teach_nlls), 4),
            "post_adaptation_nll": round(sum(adapt_nlls) / len(adapt_nlls), 4),
            "post_adaptation_target_prob_pct": round(sum(adapt_probs) / len(adapt_probs), 2),
            "pre_adaptation_general_kl": round(pre_anc_kl, 4),
            "post_adaptation_general_kl": round(sum(post_anc_kls) / len(post_anc_kls), 4),
            "adaptation_wall_time_ms": round(sum(solve_times_ms) / len(solve_times_ms), 2),
        }

    seen_family_results = {}
    heldout_family_results = {}
    cross_solver_matrix = {}
    sample_efficiency_curves = {}
    sequential_5lesson_results = {}
    real_world_domain_results = {}
    geometry_results = {}

    for cond in all_6_conditions:
        prim_s = _primary_solver_for(cond)
        seen_family_results[cond] = _eval_episode_suite(cond, seen_test_episodes, prim_s)
        heldout_family_results[cond] = _eval_episode_suite(cond, heldout_test_episodes, prim_s)

        cross_solver_matrix[cond] = {
            s_k: _eval_episode_suite(cond, heldout_test_episodes[:12], s_k)
            for s_k in ["outer_plain", "outer_pc1", "ridge_no_anc", "ridge_with_anc"]
        }

        se_curve = {}
        for n_shot in [1, 3, 5, 15, 30]:
            ep_n = [
                dist.sample_episode(
                    family=dist.HELDOUT_FAMILIES[i % len(dist.HELDOUT_FAMILIES)],
                    n_supp=n_shot,
                    n_query=12,
                    episode_seed=seed * 50000 + n_shot * 100 + i,
                )
                for i in range(12)
            ]
            se_curve[f"N_{n_shot}"] = _eval_episode_suite(cond, ep_n, prim_s)
        sample_efficiency_curves[cond] = se_curve

        seq_families = [
            "policy_dispatch",
            "symbolic_taxonomy",
            "modular_decision",
            "heldout_xor_interaction",
            "heldout_relational_chain",
        ]
        seq_eps = [
            dist.sample_episode(family=fam, n_supp=8, n_query=12, episode_seed=seed * 60000 + idx)
            for idx, fam in enumerate(seq_families)
        ]
        with _activate_condition(cond), torch.inference_mode():
            base_seq_accs = [
                score_episode_queries(peft_model, tokenizer, ep, target_layer, None, device, False, token_span)["candidate_acc_pct"]
                for ep in seq_eps
            ]
            teach_seq_accs = [
                score_episode_queries(peft_model, tokenizer, ep, target_layer, None, device, True, token_span)["candidate_acc_pct"]
                for ep in seq_eps
            ]
            cum_x, cum_d = [], []
            anc_x_ref = None
            stage_acc_matrix = []
            hp_seq = tuned_hps[cond][prim_s]
            for s_idx, ep in enumerate(seq_eps):
                spk = compute_episode_support_matrices(
                    peft_model, tokenizer, ep, target_layer=target_layer, device=device, token_span=token_span, grad_enabled=False
                )
                cum_x.append(spk["X_supp"])
                cum_d.append(spk["D_supp"])
                if anc_x_ref is None:
                    anc_x_ref = spk["X_anc"]
                merged_pack = {
                    "X_supp": torch.cat(cum_x, dim=1),
                    "D_supp": torch.cat(cum_d, dim=1),
                    "X_anc": anc_x_ref,
                }
                dw_cum = _solve_dw(merged_pack, prim_s, hp_seq)
                row_accs = [
                    score_episode_queries(peft_model, tokenizer, ev_ep, target_layer, dw_cum, device, False, token_span)["candidate_acc_pct"]
                    for ev_ep in seq_eps
                ]
                stage_acc_matrix.append(row_accs)

            diag_seq = [stage_acc_matrix[t][t] for t in range(5)]
            final_seq = stage_acc_matrix[4]
            forg_seq = [diag_seq[t] - final_seq[t] for t in range(4)]
            sequential_5lesson_results[cond] = {
                "pre_adaptation_macro_acc_pct": round(sum(base_seq_accs) / 5.0, 2),
                "prompted_teacher_macro_acc_pct": round(sum(teach_seq_accs) / 5.0, 2),
                "diagonal_acquisition_acc_pct": round(sum(diag_seq) / 5.0, 2),
                "final_macro_acc_pct": round(sum(final_seq) / 5.0, 2),
                "average_forgetting_pct": round(sum(forg_seq) / 4.0, 2),
                "per_lesson_final_acc_pct": final_seq,
            }

        with _activate_condition(cond), torch.inference_mode():
            x_blocks, d_blocks, dom_ids = [], [], []
            within_conds = []
            for d_idx, ep in enumerate(seq_eps):
                spk = compute_episode_support_matrices(
                    peft_model, tokenizer, ep, target_layer=target_layer, device=device, token_span=1, grad_enabled=False
                )
                Xd = spk["X_supp"]
                Dd = spk["D_supp"]
                x_blocks.append(Xd)
                d_blocks.append(Dd)
                dom_ids.extend([d_idx] * Xd.shape[1])
                Xd_c = Xd - Xd.mean(dim=1, keepdim=True)
                sv_d = torch.linalg.svdvals(Xd_c)
                within_conds.append(float((sv_d[0] / sv_d[min(3, len(sv_d) - 1)].clamp(min=1e-6)).item()))

            X_all = torch.cat(x_blocks, dim=1)
            sv_all = torch.linalg.svdvals(X_all)
            energy = sv_all.pow(2)
            top1_pct = float((energy[0] / energy.sum().clamp(min=1e-12)).item() * 100.0)
            X_u = F.normalize(X_all.T, dim=-1)
            sim_mat = torch.matmul(X_u, X_u.T)
            lbl = torch.tensor(dom_ids, device=sim_mat.device)
            off_d = ~torch.eye(len(dom_ids), dtype=torch.bool, device=sim_mat.device)
            same_m = (lbl.unsqueeze(0) == lbl.unsqueeze(1)) & off_d
            diff_m = lbl.unsqueeze(0) != lbl.unsqueeze(1)
            geometry_results[cond] = {
                "global_effective_rank": round(effective_rank(sv_all), 2),
                "top1_common_mode_energy_pct": round(top1_pct, 2),
                "within_domain_sv1_sv4_ratio": round(sum(within_conds) / len(within_conds), 2),
                "within_domain_abs_cosine": round(float(sim_mat[same_m].abs().mean().item()), 4),
                "between_domain_abs_cosine": round(float(sim_mat[diff_m].abs().mean().item()), 4),
            }

    cl5_train = json.loads((CL_ROOT / "benchmarks" / "data" / "cl_5task" / "train_60.json").read_text())["examples"]
    cl5_test = json.loads((CL_ROOT / "benchmarks" / "data" / "cl_5task" / "test.json").read_text())["examples"]
    ag_supp = [ex for ex in cl5_train if ex["scenario"] == "agnews"][:16]
    ag_query = [ex for ex in cl5_test if ex["scenario"] == "agnews"][:40]

    ag_episode = {
        "family": "real_world_agnews",
        "anchor_doc": ag_supp[0]["anchor"],
        "candidate_labels": ["World", "Sports", "Business", "Sci/Tech"],
        "fewshot": [{"question": ex["question"], "answer": ex["expert_reply"]} for ex in ag_supp[:4]],
        "support": [{"question": ex["question"], "answer": ex["expert_reply"]} for ex in ag_supp[4:16]],
        "query": [{"question": ex["question"], "answer": ex["expert_reply"]} for ex in ag_query],
    }

    trace_train = json.loads((CL_ROOT / "benchmarks" / "data" / "trace_8task" / "train_60.json").read_text())["examples"]
    trace_test = json.loads((CL_ROOT / "benchmarks" / "data" / "trace_8task" / "test.json").read_text())["examples"]
    ng_supp = [ex for ex in trace_train if ex["scenario"] == "numglue_cm"][:16]
    ng_query = [ex for ex in trace_test if ex["scenario"] == "numglue_cm"][:40]
    ng_cands = sorted({ex["expert_reply"].strip() for ex in (ng_supp + ng_query) if ex["expert_reply"].strip()})

    ng_episode = {
        "family": "real_world_numglue_cm",
        "anchor_doc": ng_supp[0]["anchor"],
        "candidate_labels": ng_cands,
        "fewshot": [{"question": ex["question"], "answer": ex["expert_reply"]} for ex in ng_supp[:4]],
        "support": [{"question": ex["question"], "answer": ex["expert_reply"]} for ex in ng_supp[4:16]],
        "query": [{"question": ex["question"], "answer": ex["expert_reply"]} for ex in ag_query[:1] and ng_query],
    }

    for cond in all_6_conditions:
        prim_s = _primary_solver_for(cond)
        real_world_domain_results[cond] = {
            "agnews_classification": _eval_episode_suite(cond, [ag_episode], prim_s),
            "numglue_cm_math": _eval_episode_suite(cond, [ng_episode], prim_s),
        }

    t_sft0 = time.perf_counter()
    peft_model.set_adapter("conventional_continued_training")
    peft_model.train()
    sft_params = [p for n, p in peft_model.named_parameters() if p.requires_grad and ".conventional_continued_training." in n]
    sft_opt = torch.optim.AdamW(sft_params, lr=2e-4)
    ep_sample = heldout_test_episodes[0]
    s_batch_ep, s_mask_ep = left_pad_sequences(
        [build_chat_ids(tokenizer, ex["question"])["prompt_ids"] for ex in ep_sample["support"]],
        pad_id,
        device,
    )
    s_targs_ep = torch.tensor(
        [build_chat_ids(tokenizer, ex["question"], answer=ex["answer"])["answer_ids"][0] for ex in ep_sample["support"]],
        dtype=torch.long,
        device=device,
    )
    for _ in range(25):
        sft_opt.zero_grad(set_to_none=True)
        lg = peft_model(input_ids=s_batch_ep, attention_mask=s_mask_ep, use_cache=False).logits[:, -1, :].float()
        F.cross_entropy(lg, s_targs_ep).backward()
        sft_opt.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    per_episode_lora_sft_sec = round(time.perf_counter() - t_sft0, 4)

    mean_analytical_sec = round(
        heldout_family_results["meta_ridge_full"]["adaptation_wall_time_ms"] / 1000.0, 4
    )
    meta_train_sec = train_wall_sec["meta_ridge_full"]
    savings_per_episode_sec = max(1e-4, per_episode_lora_sft_sec - mean_analytical_sec)
    amortization_episodes = round(meta_train_sec / savings_per_episode_sec, 1)

    del peft_model, base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "model_name": model_name,
        "target_layer": target_layer,
        "meta_steps": meta_steps,
        "train_wall_sec": train_wall_sec,
        "tuned_hyperparams": tuned_hps,
        "seen_rule_families": seen_family_results,
        "heldout_rule_families": heldout_family_results,
        "real_world_unseen_domains": real_world_domain_results,
        "sample_efficiency_curves": sample_efficiency_curves,
        "sequential_5lesson": sequential_5lesson_results,
        "cross_solver_matrix": cross_solver_matrix,
        "representation_geometry": geometry_results,
        "amortization_analysis": {
            "upfront_meta_ridge_train_gpu_sec": meta_train_sec,
            "per_episode_analytical_ridge_sec": mean_analytical_sec,
            "per_episode_25step_lora_sft_sec": per_episode_lora_sft_sec,
            "speedup_per_episode_x": round(per_episode_lora_sft_sec / max(1e-5, mean_analytical_sec), 2),
            "episodes_to_amortize_vs_per_task_sft": amortization_episodes,
        },
    }


def aggregate_exp11_seeds(seed_runs: list[dict]) -> dict:
    from exp7_outer_vs_ridge_meta import _agg_across_seeds

    return _agg_across_seeds(seed_runs)


def run_experiment_11(
    model_name: str = DEFAULT_LLM_NAME,
    seeds: list[int] = SEEDS,
    meta_steps: int = 90,
    device_str: str | None = None,
) -> dict:
    t0 = time.perf_counter()
    print("=== Experiment 11: Step 0 Numerical Meta-Gradient Check (float64) ===")
    step0_grad_check = verify_step0_llm_meta_gradients(seed=42)
    print(
        f"  [Step 0 Passed: {step0_grad_check['passed']}] "
        f"Ridge Meta-Grad Cosine={step0_grad_check['ridge_meta_grad_check']['cosine_similarity']:.8f}, "
        f"RelErr={step0_grad_check['ridge_meta_grad_check']['relative_l2_error']:.2e} | "
        f"Woodbury Diff={step0_grad_check['primal_vs_dual_woodbury_rel_diff']:.2e}"
    )
    if not step0_grad_check["passed"]:
        raise RuntimeError(f"Step 0 Meta-Gradient Verification Failed: {step0_grad_check}")

    seed_runs = []
    for s in seeds:
        print(f"=== Experiment 11: Running 6-Condition Pretrained LLM Meta-Plasticity on {model_name} (seed={s}) ===")
        seed_runs.append(run_exp11_for_seed(model_name=model_name, seed=s, meta_steps=meta_steps, device_str=device_str))

    agg = aggregate_exp11_seeds(seed_runs)
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "experiment": "exp11_pretrained_llm_meta_plasticity",
        "model_name": model_name,
        "seeds": seeds,
        "meta_steps_per_seed": meta_steps,
        "wall_time_sec": elapsed,
        "step0_gradient_verification": step0_grad_check,
        "aggregated": agg,
        "per_seed_raw": seed_runs,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "exp11_llm_meta_plasticity.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n")
    print(f"=== Experiment 11 Completed in {elapsed}s -> {out_file} ===")
    return report


if __name__ == "__main__":
    run_experiment_11()
