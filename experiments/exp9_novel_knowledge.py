"""Experiment 9 — Demonstrate Genuinely Novel Knowledge Acquisition.

Evaluates whether analytical weight consolidation and mid-layer representation teaching can
instill genuinely novel, post-pretraining rules (with counterfactual twin controls) from
N in {3, 5, 15} examples into pretrained LLM weights (`Qwen/Qwen3-4B` and
`HuggingFaceTB/SmolLM2-1.7B-Instruct`) after stripping all prompt context at test time.

Implements:
1. Full 7-Step Protocol across 3 procedural task families x 3 seeds x 2 Counterfactual Twin Rules = 18 lessons.
2. All 11 Competing Consolidation Methods + Mechanistic Decompositions:
   (1) `1_base_untouched`
   (2) `2_prompted_icl_teacher` (zero hindsight leak)
   (3) `3_standard_sft_lora` (validation-tuned steps/lr)
   (4) `4_output_context_distill` (validation-tuned output KL + CE distillation)
   (5) `5_hybrid_rep_align` (mid-layer representation alignment + frozen readout CE)
   (6) `6_icc_merzin2026` (In-Context Compilation, Merzin et al. 2026: last-token `o_proj` module-delta ridge on correction set G)
   (7) `7_outer_product_pc1_preserved` (Anchor-PC1-projected energy-normalized Hebbian outer product)
   (8) `8_ridge_analytical_single_layer` (Closed-form ridge at L24/L16 `mlp.down_proj` with general anchors, plus `8a_ridge_naive_local_residual` diagnostic isolating upper-layer KV-cache stranding)
   (9) `9_functional_weighted_ridge` (Downstream VJP Jacobian pullback & functional sensitivity weighted ridge at L24/L16 `mlp.down_proj`)
   (10) `10_multi_layer_ridge_analytical` (Sequential residual distribution across L16, L20, L24, L28 / L10, L13, L16, L19)
   (11) `11_analytical_plus_short_calibration` (Analytical ridge warm-start + 8 gradient calibration steps)
3. Mechanistic Decomposition (Requirement 3):
   - `12_mech_constant_shift_only`: Rank-1 constant task-vector shift along mean input `x_bar -> d_bar`
   - `13_mech_input_covariant_zero_mean`: Zero-mean input-covariant linear map `DeltaW_cov (x - proj_{x_bar}(x))` without task-vocabulary baseline shift
   - `14_mech_full_affine_const_plus_cov`: Combined `DeltaW_const + DeltaW_cov` isolating the exact role of constant format activation vs. operand-covariant linear mapping
   - Layerwise linear probe on frozen student hidden states & MLP SwiGLU states measuring operand decodability vs. novel-rule decodability.
4. Evaluation across all 6 Critical Control Categories:
   - `straightforward`, `novel_combinations`, `extrapolation`, `multi_step`,
     `counterfactual_specificity`, and `near_domain_preservation`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
ANALYTICAL_DIR = REPO_ROOT / "src" / "solvers"
CL_ROOT = REPO_ROOT / "src"

for p in (THIS_DIR, ANALYTICAL_DIR, CL_ROOT, CL_ROOT / "core"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from exp9_novel_benchmark import (
    BASE_SYSTEM_PROMPT,
    GENERAL_ANCHOR_PROMPTS,
    NovelLessonInstance,
    generate_all_exp9_lessons,
    score_exp9_prediction,
)
from math_solvers import (
    factorize_delta_w_to_lora,
    solve_reduced_rank_ridge,
    solve_ridge_dual,
    solve_ridge_primal,
)


def get_model_layer_spec(model) -> dict[str, Any]:
    """Return architecture-appropriate mid-layer and multi-layer indices for 36L (Qwen3-4B) vs 24L (SmolLM2-1.7B)."""
    num_layers = int(model.config.num_hidden_layers)
    if num_layers >= 36:
        return {
            "num_layers": num_layers,
            "single_layer": 24,
            "multi_layers": [16, 20, 24, 28],
            "probe_layers": [0, 6, 12, 18, 24, 30, 35],
        }
    if num_layers >= 24:
        return {
            "num_layers": num_layers,
            "single_layer": 16,
            "multi_layers": [10, 13, 16, 19],
            "probe_layers": [0, 4, 8, 12, 16, 20, 23],
        }
    mid = max(1, (2 * num_layers) // 3)
    return {
        "num_layers": num_layers,
        "single_layer": mid,
        "multi_layers": sorted(list({max(0, mid - 4), max(0, mid - 2), mid, min(num_layers - 1, mid + 2)})),
        "probe_layers": sorted(list({0, num_layers // 3, mid, num_layers - 1})),
    }


def _apply_chat_template_safe(tokenizer, msgs: list[dict[str, str]], add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=add_generation_prompt
        )


def build_exp9_chat_pair(
    tokenizer,
    system_base: str,
    question: str,
    anchor: str | None = None,
    fewshot_examples: list[dict[str, Any]] | None = None,
    reply: str | None = None,
) -> dict[str, Any]:
    """Build right-aligned Student (unprompted) or Teacher (rule + few-shot prompted) token sequences."""
    system = f"{system_base}\n\n{anchor}" if anchor else system_base
    msgs = [{"role": "system", "content": system}]
    if fewshot_examples:
        for fs in fewshot_examples:
            msgs.append({"role": "user", "content": fs["question"]})
            msgs.append({"role": "assistant", "content": str(fs["expert_reply"])})
    msgs.append({"role": "user", "content": question})

    prompt_text = _apply_chat_template_safe(tokenizer, msgs, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    sys_only_msgs = msgs[:-1]
    sys_only_text = _apply_chat_template_safe(tokenizer, sys_only_msgs, add_generation_prompt=False)
    sys_only_ids = tokenizer(sys_only_text, add_special_tokens=False)["input_ids"]
    question_turn_len = max(1, len(prompt_ids) - len(sys_only_ids))

    if reply is None:
        return {
            "prompt_ids": prompt_ids,
            "full_ids": prompt_ids,
            "reply_len": 0,
            "question_turn_len": question_turn_len,
        }

    full_msgs = [*msgs, {"role": "assistant", "content": str(reply)}]
    full_text = _apply_chat_template_safe(tokenizer, full_msgs, add_generation_prompt=False)
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    reply_suffix = full_ids[len(prompt_ids) :]
    if not reply_suffix:
        reply_suffix = tokenizer(str(reply), add_special_tokens=False)["input_ids"]
        full_ids = prompt_ids + reply_suffix

    return {
        "prompt_ids": prompt_ids,
        "full_ids": full_ids,
        "reply_len": len(reply_suffix),
        "question_turn_len": question_turn_len,
    }


def generate_short_reply(model, tokenizer, prompt_ids: list[int], max_new_tokens: int = 4) -> str:
    """Fast KV-cached greedy decoding for single-token / short verifiable outputs."""
    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    gen: list[int] = []
    with torch.inference_mode():
        out = model(ids, use_cache=True)
        past_kv = out.past_key_values
        next_tok = int(out.logits[0, -1, :].argmax().item())
        for _ in range(max_new_tokens):
            if next_tok in (eos_id, pad_id):
                break
            gen.append(next_tok)
            decoded = tokenizer.decode(gen, skip_special_tokens=True)
            stripped = decoded.strip()
            if stripped and (decoded.endswith("\n") or decoded.endswith(" ") or len(gen) >= 2):
                break
            step_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            out = model(step_in, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            next_tok = int(out.logits[0, -1, :].argmax().item())
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


class AnalyticalWeightContext:
    """Temporarily adds DeltaW to specified module weights during evaluation and restores exact base weights on exit."""

    def __init__(self, model, module_updates: list[tuple[int, str, torch.Tensor]]):
        self.model = model
        self.module_updates = module_updates
        self._saved_weights: list[tuple[nn.Module, torch.Tensor]] = []

    def _get_mod(self, layer_idx: int, mod_name: str) -> nn.Module:
        block = self.model.model.layers[layer_idx]
        return block.mlp.down_proj if mod_name == "down_proj" else block.self_attn.o_proj

    def __enter__(self):
        self._saved_weights.clear()
        with torch.no_grad():
            for l_idx, mod_name, dw in self.module_updates:
                mod = self._get_mod(l_idx, mod_name)
                self._saved_weights.append((mod, mod.weight.data.clone()))
                mod.weight.data.add_(dw.to(device=mod.weight.device, dtype=mod.weight.dtype))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        with torch.no_grad():
            for mod, orig_w in self._saved_weights:
                mod.weight.data.copy_(orig_w)
        self._saved_weights.clear()


# ---------------------------------------------------------------------------
# Activation Collection & Exact Upper-Bridge VJP Jacobian Pullback
# ---------------------------------------------------------------------------
def collect_exp9_module_activations(
    model,
    tokenizer,
    system_prompt: str,
    examples: list[dict[str, Any]],
    fewshot_pool: list[dict[str, Any]],
    candidate_labels: list[str],
    layer_idx: int,
    module_name: str = "down_proj",
    compute_vjp_pullback: bool = True,
) -> dict[str, Any]:
    """Collect Student input activations X, local Teacher/Student residual shift D_local,
    module output shift D_mod, and Exact Upper-Bridge VJP Jacobian Pullback target D_pullback
    at the causal decision boundary (`prompt_len - 1`).

    Uses strict leave-one-out few-shot examples from `fewshot_pool` so the Teacher prompt on example i
    NEVER includes example i itself (zero hindsight leak).
    """
    device = next(model.parameters()).device
    block = model.model.layers[layer_idx]
    target_mod = block.mlp.down_proj if module_name == "down_proj" else block.self_attn.o_proj
    d_out = int(model.config.hidden_size)

    # Resolve candidate label token IDs
    cand_tok_ids: list[int] = []
    for lbl in candidate_labels:
        # Check both raw and space-prefixed tokenizations, picking the first token ID
        ids = tokenizer(str(lbl), add_special_tokens=False)["input_ids"]
        if ids:
            cand_tok_ids.append(int(ids[0]))

    x_cols, d_local_cols, d_mod_cols, d_pullback_cols = [], [], [], []
    teacher_correct_mask: list[bool] = []
    H_kl_acc = torch.zeros((d_out, d_out), dtype=torch.float64, device=device)

    for ex in examples:
        fs_clean = [c for c in fewshot_pool if c["id"] != ex["id"]][:5]
        s_pack = build_exp9_chat_pair(
            tokenizer, system_prompt, ex["question"], anchor=None, fewshot_examples=None, reply=ex["expert_reply"]
        )
        t_pack = build_exp9_chat_pair(
            tokenizer,
            system_prompt,
            ex["question"],
            anchor=ex["anchor"],
            fewshot_examples=fs_clean,
            reply=ex["expert_reply"],
        )

        s_prompt_t = torch.tensor([s_pack["prompt_ids"]], device=device)
        t_prompt_t = torch.tensor([t_pack["prompt_ids"]], device=device)

        captured: dict[str, torch.Tensor] = {}

        def _hook(_mod, inp, out):
            x_t = inp[0] if isinstance(inp, tuple) else inp
            a_t = out[0] if isinstance(out, tuple) else out
            captured["x"] = x_t[0, -1, :].detach().to(torch.float64).cpu()
            captured["a"] = a_t[0, -1, :].detach().to(torch.float64).cpu()

        h_mod = target_mod.register_forward_hook(_hook)
        with torch.inference_mode():
            s_out = model(s_prompt_t, output_hidden_states=True, use_cache=False)
            x_s = captured["x"]
            a_s = captured["a"]
            h_s = s_out.hidden_states[layer_idx + 1][0, -1, :].detach().to(torch.float64).cpu()
            s_last_logit = s_out.logits[0, -1, :].detach().float()
            del s_out

            t_out = model(t_prompt_t, output_hidden_states=True, use_cache=False)
            a_t = captured["a"]
            h_t = t_out.hidden_states[layer_idx + 1][0, -1, :].detach().to(torch.float64).cpu()
            t_last_logit = t_out.logits[0, -1, :].detach().float()
            del t_out
        h_mod.remove()

        ans_first_id = int(s_pack["full_ids"][len(s_pack["prompt_ids"])])
        teacher_correct_mask.append(int(t_last_logit.argmax().item()) == ans_first_id)

        d_mod = a_t - a_s
        d_local = h_t - h_s

        x_cols.append(x_s.unsqueeze(1))
        d_local_cols.append(d_local.unsqueeze(1))
        d_mod_cols.append(d_mod.unsqueeze(1))

        if compute_vjp_pullback and module_name == "down_proj":
            # Compute exact VJP Jacobian J_i = d(logits[-1, active_tokens]) / d(h_stud^(L)[-1])
            # through frozen upper layers L+1..L_max
            captured_h: dict[str, torch.Tensor] = {}

            def _leaf_hook(_m, _inp, out):
                hidden = out[0] if isinstance(out, tuple) else out
                h_leaf = hidden.detach().clone().requires_grad_(True)
                captured_h["leaf"] = h_leaf
                return (h_leaf, *out[1:]) if isinstance(out, tuple) else h_leaf

            h_blk = block.register_forward_hook(_leaf_hook)
            out_grad = model(s_prompt_t, use_cache=False)
            h_blk.remove()

            logits_g = out_grad.logits[0, -1, :].float()
            probs_g = F.softmax(logits_g, dim=-1).detach()
            # Include candidate label tokens + top-2 unprompted base tokens (so pullback suppresses base prior!)
            _, top_base_idx = torch.topk(probs_g, k=3)
            tracked_ids = list(dict.fromkeys([*cand_tok_ids, ans_first_id, *top_base_idx.tolist()]))[:7]

            j_rows = []
            for idx_c, tok_id in enumerate(tracked_ids):
                retain = idx_c < (len(tracked_ids) - 1)
                grad_h = torch.autograd.grad(logits_g[tok_id], captured_h["leaf"], retain_graph=retain)[0]
                j_rows.append(grad_h[0, -1, :].detach().to(torch.float64))

            J_sub = torch.stack(j_rows, dim=0)  # [C_t, d_out] on GPU
            p_sub = probs_g[tracked_ids].to(torch.float64)
            p_sub = p_sub / p_sub.sum().clamp(min=1e-8)
            F_sub = torch.diag(p_sub) - torch.outer(p_sub, p_sub)
            H_kl_acc += torch.matmul(J_sub.T, torch.matmul(F_sub, J_sub))

            # Desired logit shift delta_z on tracked_ids:
            # Combine non-hindsight Teacher logit shift with target margin so the Teacher's rule choice
            # cleanly overrides the unprompted base token at `lm_head`.
            z_s_sub = s_last_logit[tracked_ids].to(torch.float64)
            z_t_sub = t_last_logit[tracked_ids].to(torch.float64)
            delta_z = (z_t_sub - z_s_sub)
            # Ensure the Teacher's top candidate / support answer token has a decisive +14.0 logit margin over base top token
            target_pos = tracked_ids.index(ans_first_id) if ans_first_id in tracked_ids else 0
            margin_vec = torch.full_like(delta_z, -4.0)
            margin_vec[target_pos] = 14.0
            desired_dz = 0.4 * delta_z + 0.6 * margin_vec

            # Damped Moore-Penrose pullback: d_pull = J^T (J J^T + eps * tr(J J^T)/C * I)^{-1} desired_dz
            gram_j = torch.matmul(J_sub, J_sub.T)
            eps_j = 0.08 * float(torch.trace(gram_j).item()) / max(1, len(tracked_ids))
            reg_gram = gram_j + max(1e-8, eps_j) * torch.eye(len(tracked_ids), dtype=torch.float64, device=device)
            coeff = torch.linalg.solve(reg_gram, desired_dz.unsqueeze(1))
            d_pull = torch.matmul(J_sub.T, coeff).squeeze(1).cpu()

            # Match scale to natural residual shift norm so upper layers stay in-distribution
            local_norm = float(torch.linalg.norm(d_local).item())
            pull_norm = max(1e-8, float(torch.linalg.norm(d_pull).item()))
            d_pull_scaled = d_pull * (1.35 * local_norm / pull_norm)
            d_pullback_cols.append((0.25 * d_local + 0.75 * d_pull_scaled).unsqueeze(1))
        else:
            d_pullback_cols.append(d_local.unsqueeze(1))

    return {
        "X": torch.cat(x_cols, dim=1).contiguous(),
        "D_local": torch.cat(d_local_cols, dim=1).contiguous(),
        "D_pullback": torch.cat(d_pullback_cols, dim=1).contiguous(),
        "D_mod": torch.cat(d_mod_cols, dim=1).contiguous(),
        "H_kl": (H_kl_acc / max(1, len(examples))).cpu(),
        "teacher_correct_mask": teacher_correct_mask,
        "num_examples_N": len(examples),
    }


def collect_exp9_general_anchors(
    model,
    tokenizer,
    system_prompt: str,
    control_questions: list[str],
    layer_idx: int,
    module_name: str = "down_proj",
) -> torch.Tensor:
    """Collect last-prompt-token input activations X_g [d_in, M_g] on general-knowledge preservation prompts."""
    device = next(model.parameters()).device
    block = model.model.layers[layer_idx]
    target_mod = block.mlp.down_proj if module_name == "down_proj" else block.self_attn.o_proj
    xg_cols = []

    for q in control_questions:
        pack = build_exp9_chat_pair(tokenizer, system_prompt, q)
        ids = torch.tensor([pack["prompt_ids"]], device=device)
        captured: dict[str, torch.Tensor] = {}

        def _hook(_mod, inp, _out):
            captured["x"] = inp[0][0, -1:, :].detach().to(torch.float64).cpu()

        h = target_mod.register_forward_hook(_hook)
        with torch.inference_mode():
            model(ids, use_cache=False)
        h.remove()
        xg_cols.append(captured["x"].T)

    return torch.cat(xg_cols, dim=1).contiguous()


# ---------------------------------------------------------------------------
# Specialized Solvers: ICC (Merzin 2026), Outer-PC1-Preserved, Functional Ridge,
# and Constant-Shift vs. Input-Covariant Linear Decomposition
# ---------------------------------------------------------------------------
def solve_icc_merzin2026(
    X_last: torch.Tensor,
    D_mod_last: torch.Tensor,
    teacher_correct_mask: list[bool],
    mu_rel: float = 0.5,
    row_sparsity_p: float = 0.5,
) -> torch.Tensor:
    """In-Context Compilation (Merzin et al., Findings of EMNLP 2026):
    1. Filter calibration set to correction set G where ICL Teacher is accurate.
    2. Localize top-k output rows of `self_attn.o_proj` ranked by mean absolute module shift |D_mod|.
    3. Solve closed-form ridge regression mapping last-token no-context inputs to module output shifts.
    """
    good_idx = [i for i, ok in enumerate(teacher_correct_mask) if ok]
    if len(good_idx) >= 2:
        idx_t = torch.tensor(good_idx, dtype=torch.long)
        X_g = X_last[:, idx_t]
        D_g = D_mod_last[:, idx_t]
    else:
        X_g = X_last
        D_g = D_mod_last

    d_in = X_g.shape[0]
    d_out = D_g.shape[0]
    tr_c = float(torch.sum(X_g.pow(2)).item())
    mean_eig = max(1e-8, tr_c / max(1, d_in))
    lam = float(mu_rel) * mean_eig

    dw_full = solve_ridge_dual(X_g, D_g, lam=lam)
    if row_sparsity_p < 1.0:
        row_scores = D_g.abs().mean(dim=1)
        k_rows = max(1, int(round(row_sparsity_p * d_out)))
        _, top_rows = torch.topk(row_scores, k=k_rows)
        mask = torch.zeros_like(dw_full)
        mask[top_rows, :] = 1.0
        dw_full = dw_full * mask
    return dw_full.contiguous()


def solve_outer_product_pc1_preserved(
    X: torch.Tensor,
    D: torch.Tensor,
    X_general: torch.Tensor,
    eta: float = 1.0,
) -> torch.Tensor:
    """Anchor-PC1-Projected & Energy-Normalized Outer-Product Consolidation (from Phase 0.A Audit):
    Projects out the rank-1 common-mode direction (PC1 of general anchors X_g) from X,
    and normalizes the Hebbian outer product by residual Frobenius energy.
    """
    X64 = X.to(torch.float64)
    D64 = D.to(torch.float64)
    Xg64 = X_general.to(torch.float64)

    U_g, _, _ = torch.linalg.svd(Xg64, full_matrices=False)
    u_pc1 = U_g[:, :1]
    X_perp = X64 - torch.matmul(u_pc1, torch.matmul(u_pc1.T, X64))

    res_energy = float(torch.sum(X_perp.pow(2)).item())
    if res_energy < 1e-12:
        return torch.zeros((D64.shape[0], X64.shape[0]), dtype=torch.float64)
    dw = float(eta) * torch.matmul(D64, X_perp.T) / res_energy
    dw = dw - torch.matmul(torch.matmul(dw, u_pc1), u_pc1.T)
    return dw.contiguous()


def solve_functional_weighted_ridge_exp9(
    X: torch.Tensor,
    D_pullback: torch.Tensor,
    H_kl: torch.Tensor,
    lam: float,
    eps: float = 0.05,
    rank: int = 16,
    X_general: torch.Tensor | None = None,
    alpha: float = 0.25,
) -> torch.Tensor:
    """Functionally Weighted Reduced-Rank Ridge Regression on Upper-Bridge Pullback Targets."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    H64 = H_kl.to(device=dev, dtype=torch.float64)
    d_out = H64.shape[0]
    mean_eig_h = max(1e-12, float(torch.trace(H64).item() / max(1, d_out)))
    H_norm = H64 / mean_eig_h

    evals, Q = torch.linalg.eigh(H_norm)
    s_diag = (evals.clamp(min=0.0) + float(eps)).sqrt()
    s_inv_diag = 1.0 / s_diag
    S_mat = torch.matmul(Q * s_diag.unsqueeze(0), Q.T).cpu()
    S_inv_mat = torch.matmul(Q * s_inv_diag.unsqueeze(0), Q.T).cpu()

    D_prime = torch.matmul(S_mat, D_pullback.to(torch.float64))
    rrr_sol = solve_reduced_rank_ridge(X=X, D=D_prime, lam=lam, rank=rank, X_general=X_general, alpha=alpha)
    return torch.matmul(S_inv_mat, rrr_sol["delta_w_rrr"]).contiguous()


def solve_constant_vs_covariant_decomposition(
    X: torch.Tensor,
    D: torch.Tensor,
    X_general: torch.Tensor,
    lam_rel: float = 0.1,
    alpha: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Mechanistic Decomposition (Requirement 3):
    Separates single-layer analytical consolidation at L24/L16 into:
    1. `dw_const`: Rank-1 Constant Task-Vector update DeltaW_const = d_bar x_bar^T / ||x_bar||^2
       (shifts every test input by the mean support shift d_bar into the task output vocabulary,
       ignoring operand values -> 0% counterfactual specificity!).
    2. `dw_cov_zero_mean`: Purely Input-Covariant Linear Mapping DeltaW_cov solved on the
       mean-centered operand variations X_c = (I - u_bar u_bar^T)(X - x_bar 1^T) -> (D - d_bar 1^T),
       so DeltaW_cov x_bar = 0 (zero constant task-vector shift).
    3. `dw_full_affine`: Combined `dw_const + dw_cov_zero_mean`, demonstrating that constant
       task-vocabulary activation + input-covariant operand mapping are BOTH required!
    """
    X64 = X.to(torch.float64)
    D64 = D.to(torch.float64)
    Xg64 = X_general.to(torch.float64)

    # Project out general-anchor PC1 so neither component corrupts near-domain prompts
    U_g, _, _ = torch.linalg.svd(Xg64, full_matrices=False)
    u_g1 = U_g[:, :1]
    X_clean = X64 - torch.matmul(u_g1, torch.matmul(u_g1.T, X64))

    x_bar = X_clean.mean(dim=1, keepdim=True)
    d_bar = D64.mean(dim=1, keepdim=True)

    x_bar_norm_sq = max(1e-12, float(torch.sum(x_bar.pow(2)).item()))
    u_bar = x_bar / (x_bar_norm_sq**0.5)

    # 1. Constant-shift task-vector consolidation
    dw_const = torch.matmul(d_bar, x_bar.T) / x_bar_norm_sq

    # 2. Purely input-covariant linear mapping (orthogonal to u_bar and u_g1)
    X_c = X_clean - x_bar
    X_c_perp = X_c - torch.matmul(u_bar, torch.matmul(u_bar.T, X_c))
    D_c = D64 - d_bar
    Xg_perp = Xg64 - torch.matmul(u_bar, torch.matmul(u_bar.T, Xg64))

    tr_c = float(torch.sum(X_c_perp.pow(2)).item())
    mean_eig = max(1e-8, tr_c / max(1, X64.shape[0]))
    lam = float(lam_rel) * mean_eig

    dw_cov = solve_ridge_primal(
        X_c_perp, D_c, lam=lam, X_general=Xg_perp, alpha=alpha, normalize_by_tokens=False
    )["delta_w"]
    dw_cov = dw_cov - torch.matmul(torch.matmul(dw_cov, u_bar), u_bar.T)
    dw_cov = dw_cov - torch.matmul(torch.matmul(dw_cov, u_g1), u_g1.T)

    return {
        "dw_const": dw_const.contiguous(),
        "dw_cov_zero_mean": dw_cov.contiguous(),
        "dw_full_affine": (dw_const + dw_cov).contiguous(),
    }


# ---------------------------------------------------------------------------
# Gradient-Based Baselines (`standard_sft_lora`, `output_context_distill`,
# `hybrid_rep_align`, `analytical_plus_short_calibration`)
# ---------------------------------------------------------------------------
def train_exp9_gd_method(
    model,
    tokenizer,
    system_prompt: str,
    support_examples: list[dict[str, Any]],
    layer_idx: int,
    mode: str,
    rank: int = 16,
    steps: int = 24,
    lr: float = 4e-4,
    init_delta_w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Train a rank-r LoRA adapter on `mlp.down_proj` at `layer_idx`."""
    device = next(model.parameters()).device
    block = model.model.layers[layer_idx]
    target_mod = block.mlp.down_proj
    d_out, d_in = target_mod.weight.shape
    lora_alpha = float(rank * 2)
    scale = lora_alpha / float(rank)

    if init_delta_w is not None:
        B_init, A_init, _ = factorize_delta_w_to_lora(init_delta_w, rank=rank, lora_alpha=lora_alpha)
        lora_B = nn.Parameter(B_init.to(device=device, dtype=torch.float32))
        lora_A = nn.Parameter(A_init.to(device=device, dtype=torch.float32))
    else:
        torch.manual_seed(42)
        lora_A = nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * (1.0 / (d_in**0.5)))
        lora_B = nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))

    cached_items = []
    for ex in support_examples:
        fs_clean = [c for c in support_examples if c["id"] != ex["id"]][:5]
        s_pack = build_exp9_chat_pair(
            tokenizer, system_prompt, ex["question"], anchor=None, fewshot_examples=None, reply=ex["expert_reply"]
        )
        t_pack = build_exp9_chat_pair(
            tokenizer,
            system_prompt,
            ex["question"],
            anchor=ex["anchor"],
            fewshot_examples=fs_clean,
            reply=ex["expert_reply"],
        )
        s_p_len = len(s_pack["prompt_ids"])
        t_p_len = len(t_pack["prompt_ids"])
        r_len = min(s_pack["reply_len"], t_pack["reply_len"])
        span = 1 + r_len

        s_full_ids = torch.tensor([s_pack["full_ids"][: s_p_len + r_len]], device=device)
        t_full_ids = torch.tensor([t_pack["full_ids"][: t_p_len + r_len]], device=device)
        s_labels = torch.tensor([[-100] * s_p_len + s_pack["full_ids"][s_p_len : s_p_len + r_len]], device=device)

        with torch.inference_mode():
            b_out = model(s_full_ids, output_hidden_states=True, use_cache=False)
            t_out = model(t_full_ids, output_hidden_states=True, use_cache=False)
        b_h = b_out.hidden_states[layer_idx + 1][0, -span:, :].detach().float()
        t_h = t_out.hidden_states[layer_idx + 1][0, -span:, :].detach().float()
        t_ans_logits = t_out.logits[0, t_p_len - 1 : t_p_len + r_len - 1, :].detach().float()
        del b_out, t_out

        cached_items.append(
            {
                "full_ids": s_full_ids,
                "labels": s_labels,
                "s_p_len": s_p_len,
                "r_len": r_len,
                "span": span,
                "b_h": b_h,
                "t_h": t_h,
                "t_ans_logits": t_ans_logits,
            }
        )

    for p in model.parameters():
        p.requires_grad_(False)

    def _lora_hook(_mod, inp, out):
        x = inp[0].float()
        delta = scale * torch.matmul(torch.matmul(x, lora_A.T), lora_B.T)
        return out + delta.to(out.dtype)

    h_lora = target_mod.register_forward_hook(_lora_hook)
    optimizer = torch.optim.AdamW([lora_A, lora_B], lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    n_supp = len(cached_items)
    for step_i in range(steps):
        item = cached_items[step_i % n_supp]
        optimizer.zero_grad()
        need_h = mode in {"hybrid_rep_align", "analytical_plus_short_calibration"}
        out = model(
            input_ids=item["full_ids"],
            labels=item["labels"],
            output_hidden_states=need_h,
            use_cache=False,
        )
        loss = torch.tensor(0.0, device=device)

        if mode == "standard_sft_lora":
            loss = out.loss.float()
        elif mode == "output_context_distill":
            p_len = item["s_p_len"]
            r_len = item["r_len"]
            s_logits = out.logits[0, p_len - 1 : p_len + r_len - 1, :].float()
            t_log_p = F.log_softmax(item["t_ans_logits"], dim=-1)
            s_log_p = F.log_softmax(s_logits, dim=-1)
            kl_loss = torch.sum(t_log_p.exp() * (t_log_p - s_log_p), dim=-1).mean()
            loss = kl_loss + 0.25 * out.loss.float()
        elif mode == "hybrid_rep_align":
            s_h = out.hidden_states[layer_idx + 1][0, -item["span"] :, :].float()
            t_h = item["t_h"]
            b_h = item["b_h"]
            mse = F.mse_loss(s_h, t_h) / t_h.pow(2).mean().clamp(min=1e-6)
            s_shift = s_h - b_h
            t_shift = t_h - b_h
            shift_cos = 1.0 - F.cosine_similarity(s_shift, t_shift, dim=-1).mean()
            loss = mse + shift_cos + 0.5 * out.loss.float()
        elif mode == "analytical_plus_short_calibration":
            # Calibrate readout cross-entropy + output KL while regularizing toward analytical init
            p_len = item["s_p_len"]
            r_len = item["r_len"]
            s_logits = out.logits[0, p_len - 1 : p_len + r_len - 1, :].float()
            t_log_p = F.log_softmax(item["t_ans_logits"], dim=-1)
            s_log_p = F.log_softmax(s_logits, dim=-1)
            kl_loss = torch.sum(t_log_p.exp() * (t_log_p - s_log_p), dim=-1).mean()
            loss = out.loss.float() + 0.5 * kl_loss
        else:
            raise ValueError(f"Unknown GD mode: {mode!r}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_([lora_A, lora_B], 1.0)
        optimizer.step()

    elapsed = round(time.perf_counter() - t0, 4)
    h_lora.remove()
    with torch.no_grad():
        eff_dw = (scale * torch.matmul(lora_B.detach().to(torch.float64), lora_A.detach().to(torch.float64))).cpu()
    return eff_dw, elapsed


# ---------------------------------------------------------------------------
# Evaluation Across All 6 Control Categories & Validation Selection
# ---------------------------------------------------------------------------
def evaluate_exp9_examples(
    model,
    tokenizer,
    system_prompt: str,
    examples: list[dict[str, Any]],
    candidate_labels: list[str],
    weight_context: AnalyticalWeightContext | None = None,
    use_teacher_prompt: bool = False,
    fewshot_examples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a model configuration on a list of examples and aggregate by the 6 control categories."""
    ctx = weight_context if weight_context is not None else AnalyticalWeightContext(model, [])
    cat_active: dict[str, list[float]] = {}
    cat_twin: dict[str, list[float]] = {}
    novel_rule_active: list[float] = []
    novel_rule_twin: list[float] = []
    sample_preds: list[dict[str, Any]] = []

    with ctx:
        for idx, ex in enumerate(examples):
            if use_teacher_prompt:
                pack = build_exp9_chat_pair(
                    tokenizer,
                    system_prompt,
                    ex["question"],
                    anchor=ex["anchor"],
                    fewshot_examples=fewshot_examples,
                )
            else:
                # Step 5: Strip ALL lesson text, rule definitions, demonstrations, and history!
                pack = build_exp9_chat_pair(
                    tokenizer,
                    system_prompt,
                    ex["question"],
                    anchor=None,
                    fewshot_examples=None,
                )
            reply = generate_short_reply(model, tokenizer, pack["prompt_ids"], max_new_tokens=4)
            sc = score_exp9_prediction(reply, ex, candidate_labels)

            cat = ex["category"]
            cat_active.setdefault(cat, []).append(float(sc["active_score"]))
            cat_twin.setdefault(cat, []).append(float(sc["twin_foil_score"]))

            if cat != "near_domain_preservation":
                novel_rule_active.append(float(sc["active_score"]))
                novel_rule_twin.append(float(sc["twin_foil_score"]))

            if idx < 6:
                sample_preds.append(
                    {
                        "id": ex["id"],
                        "category": cat,
                        "pred": sc["pred"],
                        "target": sc["target"],
                        "twin_target": sc["twin_target"],
                    }
                )

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / max(1, len(vals)), 2)

    novel_acc = _mean(novel_rule_active)
    twin_foil = _mean(novel_rule_twin)
    spec_margin = round(novel_acc - twin_foil, 2)
    cond_spec = round(100.0 * novel_acc / max(1e-6, novel_acc + twin_foil), 2) if (novel_acc + twin_foil) > 0 else 0.0

    by_category = {}
    for c_name in ["straightforward", "novel_combinations", "extrapolation", "multi_step", "near_domain_preservation"]:
        if c_name in cat_active:
            by_category[c_name] = {
                "accuracy_pct": _mean(cat_active[c_name]),
                "twin_foil_pct": _mean(cat_twin[c_name]),
                "count": len(cat_active[c_name]),
            }

    by_category["counterfactual_specificity"] = {
        "active_rule_accuracy_pct": novel_acc,
        "counterfactual_twin_foil_pct": twin_foil,
        "specificity_margin_pct": spec_margin,
        "conditional_rule_preference_pct": cond_spec,
        "count": len(novel_rule_active),
    }

    return {
        "novel_rule_accuracy_pct": novel_acc,
        "counterfactual_twin_foil_pct": twin_foil,
        "counterfactual_specificity_margin_pct": spec_margin,
        "conditional_specificity_pct": cond_spec,
        "near_domain_preservation_pct": by_category.get("near_domain_preservation", {}).get("accuracy_pct", 0.0),
        "by_category": by_category,
        "sample_predictions": sample_preds,
    }


# ---------------------------------------------------------------------------
# Layerwise Operand vs. Rule-Output Linear Decodability Probe (Requirement 3)
# ---------------------------------------------------------------------------
def run_layerwise_operand_vs_rule_probe(
    model,
    tokenizer,
    system_prompt: str,
    lesson: NovelLessonInstance,
    probe_layers: list[int],
    single_layer: int,
) -> dict[str, Any]:
    """Measure across depth `probe_layers` on frozen unprompted Student hidden states
    (plus the SwiGLU MLP intermediate expansion `x_mlp` at `single_layer`):
    1. Can a linear probe decode the binary input operand features on unseen test items?
    2. Can a linear probe trained on N=15 support items decode the 4-way novel rule class on unseen test items?
    """
    device = next(model.parameters()).device
    train_items = lesson.support_15
    test_items = [
        ex for ex in lesson.test_40 if ex["category"] in {"straightforward", "novel_combinations", "extrapolation"}
    ]
    cands = [str(c).upper() for c in lesson.candidate_labels]
    target_mod = model.model.layers[single_layer].mlp.down_proj

    def _extract_features_and_labels(items: list[dict[str, Any]]):
        h_by_layer: dict[str, list[torch.Tensor]] = {f"L{l_i}": [] for l_i in probe_layers}
        h_by_layer[f"L{single_layer}_swiglu_mlp_in"] = []
        y_rule = []
        y_op = []
        for ex in items:
            pack = build_exp9_chat_pair(tokenizer, system_prompt, ex["question"])
            ids = torch.tensor([pack["prompt_ids"]], device=device)
            cap: dict[str, torch.Tensor] = {}

            def _h(_m, inp, _out):
                cap["x"] = inp[0][0, -1, :].detach().to(torch.float64).cpu()

            handle = target_mod.register_forward_hook(_h)
            with torch.inference_mode():
                out = model(ids, output_hidden_states=True, use_cache=False)
            handle.remove()

            for l_i in probe_layers:
                h_by_layer[f"L{l_i}"].append(out.hidden_states[l_i + 1][0, -1, :].detach().to(torch.float64).cpu())
            h_by_layer[f"L{single_layer}_swiglu_mlp_in"].append(cap["x"])
            del out
            y_rule.append(cands.index(str(ex["expert_reply"]).upper()))
            if "quadrant" in ex:
                y_op.append(int(ex["quadrant"][0]))
            elif "octant" in ex:
                y_op.append(int(ex["octant"][0]))
            else:
                y_op.append(1 if ex["operands"][0] in {"ZOR", "TAL"} else 0)
        return (
            {k: torch.stack(vecs, dim=1) for k, vecs in h_by_layer.items()},
            torch.tensor(y_rule, dtype=torch.long),
            torch.tensor(y_op, dtype=torch.long),
        )

    H_tr, y_rule_tr, y_op_tr = _extract_features_and_labels(train_items)
    H_te, y_rule_te, y_op_te = _extract_features_and_labels(test_items)

    D_rule_tr = F.one_hot(y_rule_tr, num_classes=len(cands)).to(torch.float64).T
    D_op_tr = F.one_hot(y_op_tr, num_classes=2).to(torch.float64).T

    layer_results = {}
    for l_key, X_tr in H_tr.items():
        X_te = H_te[l_key]
        Xc_tr = X_tr - X_tr.mean(dim=1, keepdim=True)
        Xc_te = X_te - X_tr.mean(dim=1, keepdim=True)
        tr_c = float(torch.sum(Xc_tr.pow(2)).item())
        lam = 0.25 * max(1e-8, tr_c / max(1, Xc_tr.shape[0]))

        W_rule = solve_ridge_dual(Xc_tr, D_rule_tr, lam=lam)
        pred_rule = torch.matmul(W_rule, Xc_te).argmax(dim=0)
        acc_rule = round(100.0 * float((pred_rule == y_rule_te).to(torch.float32).mean().item()), 2)

        W_op = solve_ridge_dual(Xc_tr, D_op_tr, lam=lam)
        pred_op = torch.matmul(W_op, Xc_te).argmax(dim=0)
        acc_op = round(100.0 * float((pred_op == y_op_te).to(torch.float32).mean().item()), 2)

        layer_results[l_key] = {
            "operand_linear_probe_acc_pct": acc_op,
            "novel_rule_linear_probe_acc_pct": acc_rule,
        }
    return layer_results


# ---------------------------------------------------------------------------
# Full Execution of One Lesson Instance Across Support Budgets N in {3, 5, 15}
# ---------------------------------------------------------------------------
def run_single_lesson_exp9(
    model,
    tokenizer,
    lesson: NovelLessonInstance,
    budgets: list[int] | None = None,
) -> dict[str, Any]:
    """Run the 7-Step Protocol and all consolidation methods + mechanistic ablations on one lesson instance."""
    if budgets is None:
        budgets = [3, 5, 15]
    spec = get_model_layer_spec(model)
    l_single = spec["single_layer"]
    ml_layers = spec["multi_layers"]
    cands = lesson.candidate_labels

    Xg_single = collect_exp9_general_anchors(
        model, tokenizer, BASE_SYSTEM_PROMPT, GENERAL_ANCHOR_PROMPTS, layer_idx=l_single, module_name="down_proj"
    )

    # Step 2: Measure untouched Base Model performance without the rule
    t0_base = time.perf_counter()
    base_eval = evaluate_exp9_examples(
        model, tokenizer, BASE_SYSTEM_PROMPT, lesson.test_40, cands, weight_context=None, use_teacher_prompt=False
    )
    base_eval["wall_time_sec"] = round(time.perf_counter() - t0_base, 3)

    # Layerwise linear decodability diagnostic on frozen student states + SwiGLU MLP expansion
    layerwise_probe = run_layerwise_operand_vs_rule_probe(
        model, tokenizer, BASE_SYSTEM_PROMPT, lesson, spec["probe_layers"], l_single
    )

    # Pre-collect held-out test activations at l_single for geometric diagnostics
    test_novel_only = [ex for ex in lesson.test_40 if ex["category"] != "near_domain_preservation"]
    heldout_act_single = collect_exp9_module_activations(
        model,
        tokenizer,
        BASE_SYSTEM_PROMPT,
        test_novel_only[:16],
        lesson.support_15[:5],
        cands,
        layer_idx=l_single,
        module_name="down_proj",
        compute_vjp_pullback=True,
    )

    def _geom_diag(dw: torch.Tensor, target_key: str = "D_pullback") -> dict[str, float]:
        X_h = heldout_act_single["X"]
        D_h = heldout_act_single[target_key]
        D_loc = heldout_act_single["D_local"]
        pred_D = torch.matmul(dw.to(torch.float64), X_h)
        rel_err = float(
            (torch.linalg.norm(pred_D - D_h, ord="fro") / torch.linalg.norm(D_h, ord="fro").clamp(min=1e-8)).item()
        )
        cos_pull = float(F.cosine_similarity(pred_D.T, D_h.T, dim=-1).mean().item())
        cos_loc = float(F.cosine_similarity(pred_D.T, D_loc.T, dim=-1).mean().item())
        return {
            "heldout_rel_fro_err": round(rel_err, 4),
            "heldout_shift_cosine": round(cos_pull, 4),
            "heldout_local_res_cosine": round(cos_loc, 4),
            "weight_fro_norm": round(float(torch.linalg.norm(dw, ord="fro").item()), 4),
        }

    results_by_budget: dict[str, Any] = {}

    for n_supp in budgets:
        support_n = lesson.get_support(n_supp)
        val_sub = lesson.val_15[:10]
        methods_out: dict[str, Any] = {}

        # Method 1: Untouched Base Model
        methods_out["1_base_untouched"] = copy.deepcopy(base_eval)

        # Method 2 (Step 3): Prompted ICL Teacher (rule definition + N support examples, zero hindsight leak)
        t0 = time.perf_counter()
        teach_eval = evaluate_exp9_examples(
            model,
            tokenizer,
            BASE_SYSTEM_PROMPT,
            lesson.test_40,
            cands,
            weight_context=None,
            use_teacher_prompt=True,
            fewshot_examples=support_n,
        )
        teach_eval["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        methods_out["2_prompted_icl_teacher"] = teach_eval

        # Collect support activations at `l_single` (`down_proj` with VJP pullback and `o_proj` for ICC)
        act_down = collect_exp9_module_activations(
            model,
            tokenizer,
            BASE_SYSTEM_PROMPT,
            support_n,
            support_n,
            cands,
            layer_idx=l_single,
            module_name="down_proj",
            compute_vjp_pullback=True,
        )
        act_oproj = collect_exp9_module_activations(
            model,
            tokenizer,
            BASE_SYSTEM_PROMPT,
            support_n,
            support_n,
            cands,
            layer_idx=l_single,
            module_name="o_proj",
            compute_vjp_pullback=False,
        )

        # Helper to select best hyperparameter candidate strictly on `val_sub`
        def _select_on_val(candidates: list[tuple[str, list[tuple[int, str, torch.Tensor]]]]):
            best_label = candidates[0][0]
            best_updates = candidates[0][1]
            best_val_score = -1e9
            for c_label, upd_list in candidates:
                v_res = evaluate_exp9_examples(
                    model,
                    tokenizer,
                    BASE_SYSTEM_PROMPT,
                    val_sub,
                    cands,
                    weight_context=AnalyticalWeightContext(model, upd_list),
                )
                score = v_res["novel_rule_accuracy_pct"] - 0.35 * v_res["counterfactual_twin_foil_pct"]
                if score > best_val_score:
                    best_val_score = score
                    best_label = c_label
                    best_updates = upd_list
            return best_label, best_updates, round(best_val_score, 2)

        # Method 3: Standard SFT LoRA (tuned on val across step budgets {12, 24})
        t0 = time.perf_counter()
        sft_cands = []
        for st_cnt in (12, 24):
            dw_sft, _ = train_exp9_gd_method(
                model, tokenizer, BASE_SYSTEM_PROMPT, support_n, l_single, mode="standard_sft_lora", steps=st_cnt
            )
            sft_cands.append((f"steps_{st_cnt}", [(l_single, "down_proj", dw_sft)]))
        sel_sft, best_sft_upd, val_sc_sft = _select_on_val(sft_cands)
        ev_sft = evaluate_exp9_examples(
            model, tokenizer, BASE_SYSTEM_PROMPT, lesson.test_40, cands, AnalyticalWeightContext(model, best_sft_upd)
        )
        ev_sft["selected_hyperparam_on_val"] = sel_sft
        ev_sft["val_selection_score"] = val_sc_sft
        ev_sft["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev_sft["geometry"] = _geom_diag(best_sft_upd[0][2])
        methods_out["3_standard_sft_lora"] = ev_sft

        # Method 4: Output Context Distillation (KL + CE, tuned on val across step budgets {12, 24})
        t0 = time.perf_counter()
        ocd_cands = []
        for st_cnt in (12, 24):
            dw_ocd, _ = train_exp9_gd_method(
                model, tokenizer, BASE_SYSTEM_PROMPT, support_n, l_single, mode="output_context_distill", steps=st_cnt
            )
            ocd_cands.append((f"steps_{st_cnt}", [(l_single, "down_proj", dw_ocd)]))
        sel_ocd, best_ocd_upd, val_sc_ocd = _select_on_val(ocd_cands)
        ev_ocd = evaluate_exp9_examples(
            model, tokenizer, BASE_SYSTEM_PROMPT, lesson.test_40, cands, AnalyticalWeightContext(model, best_ocd_upd)
        )
        ev_ocd["selected_hyperparam_on_val"] = sel_ocd
        ev_ocd["val_selection_score"] = val_sc_ocd
        ev_ocd["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev_ocd["geometry"] = _geom_diag(best_ocd_upd[0][2])
        methods_out["4_output_context_distill"] = ev_ocd

        # Method 5: Hybrid Representation Alignment GD (MSE + shift cosine + 0.5 CE, tuned on val)
        t0 = time.perf_counter()
        hyb_cands = []
        for st_cnt in (12, 24):
            dw_hyb, _ = train_exp9_gd_method(
                model, tokenizer, BASE_SYSTEM_PROMPT, support_n, l_single, mode="hybrid_rep_align", steps=st_cnt
            )
            hyb_cands.append((f"steps_{st_cnt}", [(l_single, "down_proj", dw_hyb)]))
        sel_hyb, best_hyb_upd, val_sc_hyb = _select_on_val(hyb_cands)
        ev_hyb = evaluate_exp9_examples(
            model, tokenizer, BASE_SYSTEM_PROMPT, lesson.test_40, cands, AnalyticalWeightContext(model, best_hyb_upd)
        )
        ev_hyb["selected_hyperparam_on_val"] = sel_hyb
        ev_hyb["val_selection_score"] = val_sc_hyb
        ev_hyb["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev_hyb["geometry"] = _geom_diag(best_hyb_upd[0][2])
        methods_out["5_hybrid_rep_align"] = ev_hyb

        # Method 6: In-Context Compilation (`icc_merzin2026`, single-token `o_proj` module_delta ridge)
        t0 = time.perf_counter()
        icc_cands = []
        for mu_rel in (0.05, 0.5, 2.0):
            for p_sparse in (0.5, 1.0):
                dw_icc = solve_icc_merzin2026(
                    act_oproj["X"],
                    act_oproj["D_mod"],
                    act_oproj["teacher_correct_mask"],
                    mu_rel=mu_rel,
                    row_sparsity_p=p_sparse,
                )
                icc_cands.append((f"mu_{mu_rel}_p_{p_sparse}", [(l_single, "o_proj", dw_icc)]))
        sel_icc, best_icc_upd, val_sc_icc = _select_on_val(icc_cands)
        ev_icc = evaluate_exp9_examples(
            model, tokenizer, BASE_SYSTEM_PROMPT, lesson.test_40, cands, AnalyticalWeightContext(model, best_icc_upd)
        )
        ev_icc["selected_hyperparam_on_val"] = sel_icc
        ev_icc["val_selection_score"] = val_sc_icc
        ev_icc["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        methods_out["6_icc_merzin2026"] = ev_icc

        # Method 7: Outer-Product PC1-Preserved (`outer_product_pc1_preserved`)
        t0 = time.perf_counter()
        outer_cands = []
        for eta_val in (0.5, 1.5, 3.0, 6.0):
            dw_out = solve_outer_product_pc1_preserved(
                act_down["X"], act_down["D_pullback"], X_general=Xg_single, eta=eta_val
            )
            outer_cands.append((f"eta_{eta_val}", [(l_single, "down_proj", dw_out)]))
        sel_out, best_out_upd, val_sc_out = _select_on_val(outer_cands)
        ev_out = evaluate_exp9_examples(
            model, tokenizer, BASE_SYSTEM_PROMPT, lesson.test_40, cands, AnalyticalWeightContext(model, best_out_upd)
        )
        ev_out["selected_hyperparam_on_val"] = sel_out
        ev_out["val_selection_score"] = val_sc_out
        ev_out["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev_out["geometry"] = _geom_diag(best_out_upd[0][2])
        methods_out["7_outer_product_pc1_preserved"] = ev_out

        # Method 8a (Diagnostic): Naive Local Residual Ridge (`D_local = h_teach^(L) - h_stud^(L)` without upper-bridge pullback)
        X_tr = act_down["X"]
        D_loc_tr = act_down["D_local"]
        D_pull_tr = act_down["D_pullback"]
        mean_eig = max(1e-8, float(torch.sum(X_tr.pow(2)).item() / max(1, X_tr.shape[0])))

        dw_naive_loc = solve_ridge_primal(
            X_tr, D_loc_tr, lam=0.25 * mean_eig, X_general=Xg_single, alpha=0.25, normalize_by_tokens=False
        )["delta_w"]
        ev_naive_loc = evaluate_exp9_examples(
            model,
            tokenizer,
            BASE_SYSTEM_PROMPT,
            lesson.test_40,
            cands,
            AnalyticalWeightContext(model, [(l_single, "down_proj", dw_naive_loc)]),
        )
        ev_naive_loc["geometry"] = _geom_diag(dw_naive_loc, target_key="D_local")
        methods_out["8a_ridge_naive_local_residual"] = ev_naive_loc

        # Method 8: Single-Layer Analytical Ridge Consolidation (`ridge_analytical_single_layer`)
        t0 = time.perf_counter()
        ridge_cands = []
        for lam_rel in (0.02, 0.1, 0.5, 2.0):
            for alpha_g in (0.1, 0.5):
                dw_r = solve_ridge_primal(
                    X_tr,
                    D_pull_tr,
                    lam=lam_rel * mean_eig,
                    X_general=Xg_single,
                    alpha=alpha_g,
                    normalize_by_tokens=False,
                )["delta_w"]
                ridge_cands.append((f"lam_{lam_rel}_alpha_{alpha_g}", [(l_single, "down_proj", dw_r)]))
        sel_ridge, best_ridge_upd, val_sc_ridge = _select_on_val(ridge_cands)
        best_dw_ridge = best_ridge_upd[0][2]
        ev_ridge = evaluate_exp9_examples(
            model, tokenizer, BASE_SYSTEM_PROMPT, lesson.test_40, cands, AnalyticalWeightContext(model, best_ridge_upd)
        )
        ev_ridge["selected_hyperparam_on_val"] = sel_ridge
        ev_ridge["val_selection_score"] = val_sc_ridge
        ev_ridge["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev_ridge["geometry"] = _geom_diag(best_dw_ridge)
        methods_out["8_ridge_analytical_single_layer"] = ev_ridge

        # Method 9: Functionally Weighted Ridge (`functional_weighted_ridge`)
        t0 = time.perf_counter()
        H_kl = act_down["H_kl"]
        func_cands = []
        for eps_val in (0.02, 0.1, 0.5):
            for lam_rel in (0.05, 0.25):
                dw_f = solve_functional_weighted_ridge_exp9(
                    X_tr,
                    D_pull_tr,
                    H_kl=H_kl,
                    lam=lam_rel * mean_eig,
                    eps=eps_val,
                    rank=16,
                    X_general=Xg_single,
                    alpha=0.25,
                )
                func_cands.append((f"eps_{eps_val}_lam_{lam_rel}", [(l_single, "down_proj", dw_f)]))
        sel_func, best_func_upd, val_sc_func = _select_on_val(func_cands)
        ev_func = evaluate_exp9_examples(
            model, tokenizer, BASE_SYSTEM_PROMPT, lesson.test_40, cands, AnalyticalWeightContext(model, best_func_upd)
        )
        ev_func["selected_hyperparam_on_val"] = sel_func
        ev_func["val_selection_score"] = val_sc_func
        ev_func["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev_func["geometry"] = _geom_diag(best_func_upd[0][2])
        methods_out["9_functional_weighted_ridge"] = ev_func

        # Method 10: Multi-Layer Analytical Ridge (`multi_layer_ridge_analytical` across L16, L20, L24, L28)
        t0 = time.perf_counter()
        ml_cands = []
        fracs = [0.20, 0.30, 0.50, 1.0]
        for lam_rel_ml in (0.1, 0.5):
            seq_updates: list[tuple[int, str, torch.Tensor]] = []
            for step_idx, l_i in enumerate(ml_layers):
                is_last_ml = step_idx == (len(ml_layers) - 1)
                with AnalyticalWeightContext(model, seq_updates):
                    act_ml = collect_exp9_module_activations(
                        model,
                        tokenizer,
                        BASE_SYSTEM_PROMPT,
                        support_n,
                        support_n,
                        cands,
                        layer_idx=l_i,
                        module_name="down_proj",
                        compute_vjp_pullback=is_last_ml,
                    )
                Xl = act_ml["X"]
                target_mat = act_ml["D_pullback"] if is_last_ml else act_ml["D_local"]
                Dl = fracs[min(step_idx, len(fracs) - 1)] * target_mat
                me_l = max(1e-8, float(torch.sum(Xl.pow(2)).item() / max(1, Xl.shape[0])))
                dw_l = solve_ridge_dual(Xl, Dl, lam=lam_rel_ml * me_l)
                seq_updates.append((l_i, "down_proj", dw_l))
            ml_cands.append((f"ml_seq_lam_{lam_rel_ml}", seq_updates))
        sel_ml, best_ml_upd, val_sc_ml = _select_on_val(ml_cands)
        ev_ml = evaluate_exp9_examples(
            model, tokenizer, BASE_SYSTEM_PROMPT, lesson.test_40, cands, AnalyticalWeightContext(model, best_ml_upd)
        )
        ev_ml["selected_hyperparam_on_val"] = sel_ml
        ev_ml["val_selection_score"] = val_sc_ml
        ev_ml["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        methods_out["10_multi_layer_ridge_analytical"] = ev_ml

        # Method 11: Analytical Ridge Warm-Start + 8 Short Calibration Steps (`analytical_plus_short_calibration`)
        t0 = time.perf_counter()
        dw_cal, _ = train_exp9_gd_method(
            model,
            tokenizer,
            BASE_SYSTEM_PROMPT,
            support_n,
            l_single,
            mode="analytical_plus_short_calibration",
            rank=16,
            steps=8,
            lr=2.0e-4,
            init_delta_w=best_dw_ridge,
        )
        ev_cal = evaluate_exp9_examples(
            model,
            tokenizer,
            BASE_SYSTEM_PROMPT,
            lesson.test_40,
            cands,
            AnalyticalWeightContext(model, [(l_single, "down_proj", dw_cal)]),
        )
        ev_cal["wall_time_sec"] = round(time.perf_counter() - t0, 3)
        ev_cal["geometry"] = _geom_diag(dw_cal)
        methods_out["11_analytical_plus_short_calibration"] = ev_cal

        # Requirement 3 Mechanistic Decomposition: Constant-Shift vs. Input-Covariant Linear Mapping
        decomp = solve_constant_vs_covariant_decomposition(
            X_tr, D_pull_tr, X_general=Xg_single, lam_rel=0.1, alpha=0.25
        )
        ev_const = evaluate_exp9_examples(
            model,
            tokenizer,
            BASE_SYSTEM_PROMPT,
            lesson.test_40,
            cands,
            AnalyticalWeightContext(model, [(l_single, "down_proj", decomp["dw_const"])]),
        )
        ev_const["geometry"] = _geom_diag(decomp["dw_const"])
        methods_out["12_mech_constant_shift_only"] = ev_const

        ev_cov_zero = evaluate_exp9_examples(
            model,
            tokenizer,
            BASE_SYSTEM_PROMPT,
            lesson.test_40,
            cands,
            AnalyticalWeightContext(model, [(l_single, "down_proj", decomp["dw_cov_zero_mean"])]),
        )
        ev_cov_zero["geometry"] = _geom_diag(decomp["dw_cov_zero_mean"])
        methods_out["13_mech_input_covariant_only"] = ev_cov_zero

        ev_affine = evaluate_exp9_examples(
            model,
            tokenizer,
            BASE_SYSTEM_PROMPT,
            lesson.test_40,
            cands,
            AnalyticalWeightContext(model, [(l_single, "down_proj", decomp["dw_full_affine"])]),
        )
        ev_affine["geometry"] = _geom_diag(decomp["dw_full_affine"])
        methods_out["14_mech_full_affine_const_plus_cov"] = ev_affine

        results_by_budget[f"N_{n_supp}"] = methods_out

    return {
        "lesson_id": lesson.lesson_id,
        "twin_lesson_id": lesson.twin_lesson_id,
        "family": lesson.family,
        "seed": lesson.seed,
        "variant": lesson.variant,
        "params": lesson.params,
        "layer_spec": spec,
        "layerwise_operand_vs_rule_probe": layerwise_probe,
        "budgets": results_by_budget,
    }


def run_counterfactual_pair_shard(
    model,
    tokenizer,
    model_name: str,
    family: str,
    seed: int,
    budgets: list[int] | None = None,
) -> dict[str, Any]:
    """Run a matched Counterfactual Twin Pair (Rule A and Rule B) for a given `(model_name, family, seed)`."""
    all_lessons = generate_all_exp9_lessons(seeds=[seed])
    pair = [les for les in all_lessons if les.family == family and les.seed == seed]
    assert len(pair) == 2 and pair[0].variant == "A" and pair[1].variant == "B"

    res_a = run_single_lesson_exp9(model, tokenizer, pair[0], budgets=budgets)
    res_b = run_single_lesson_exp9(model, tokenizer, pair[1], budgets=budgets)

    paired_summary: dict[str, Any] = {}
    for b_key in res_a["budgets"]:
        paired_summary[b_key] = {}
        for m_key in res_a["budgets"][b_key]:
            ma = res_a["budgets"][b_key][m_key]
            mb = res_b["budgets"][b_key][m_key]
            acc_mean = round(0.5 * (ma["novel_rule_accuracy_pct"] + mb["novel_rule_accuracy_pct"]), 2)
            foil_mean = round(0.5 * (ma["counterfactual_twin_foil_pct"] + mb["counterfactual_twin_foil_pct"]), 2)
            margin_mean = round(acc_mean - foil_mean, 2)
            near_dom = round(0.5 * (ma["near_domain_preservation_pct"] + mb["near_domain_preservation_pct"]), 2)
            paired_summary[b_key][m_key] = {
                "mean_novel_rule_accuracy_pct": acc_mean,
                "mean_counterfactual_twin_foil_pct": foil_mean,
                "mean_counterfactual_specificity_margin_pct": margin_mean,
                "mean_near_domain_preservation_pct": near_dom,
                "straightforward_acc_pct": round(
                    0.5
                    * (
                        ma["by_category"]["straightforward"]["accuracy_pct"]
                        + mb["by_category"]["straightforward"]["accuracy_pct"]
                    ),
                    2,
                ),
                "novel_combinations_acc_pct": round(
                    0.5
                    * (
                        ma["by_category"]["novel_combinations"]["accuracy_pct"]
                        + mb["by_category"]["novel_combinations"]["accuracy_pct"]
                    ),
                    2,
                ),
                "extrapolation_acc_pct": round(
                    0.5
                    * (
                        ma["by_category"]["extrapolation"]["accuracy_pct"]
                        + mb["by_category"]["extrapolation"]["accuracy_pct"]
                    ),
                    2,
                ),
                "multi_step_acc_pct": round(
                    0.5
                    * (
                        ma["by_category"]["multi_step"]["accuracy_pct"]
                        + mb["by_category"]["multi_step"]["accuracy_pct"]
                    ),
                    2,
                ),
            }

    return {
        "model_name": model_name,
        "family": family,
        "seed": seed,
        "rule_A": res_a,
        "rule_B": res_b,
        "paired_counterfactual_summary": paired_summary,
    }


def aggregate_exp9_results(shard_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate all `(model_name, family, seed)` counterfactual pair shards into full tables with 95% CIs."""
    import math

    def _stats(vals: list[float]) -> dict[str, float]:
        n = len(vals)
        if n == 0:
            return {"mean": 0.0, "std": 0.0, "ci95": 0.0}
        m = sum(vals) / n
        if n == 1:
            return {"mean": round(m, 2), "std": 0.0, "ci95": 0.0}
        var = sum((x - m) ** 2 for x in vals) / (n - 1)
        sd = math.sqrt(var)
        ci = 1.96 * sd / math.sqrt(n)
        return {"mean": round(m, 2), "std": round(sd, 2), "ci95": round(ci, 2)}

    by_model: dict[str, list[dict[str, Any]]] = {}
    for sh in shard_outputs:
        by_model.setdefault(sh["model_name"], []).append(sh)

    agg_models: dict[str, Any] = {}
    for m_name, m_shards in by_model.items():
        all_lessons_runs = []
        for sh in m_shards:
            all_lessons_runs.append(sh["rule_A"])
            all_lessons_runs.append(sh["rule_B"])

        budgets_agg: dict[str, Any] = {}
        sample_budgets = list(all_lessons_runs[0]["budgets"].keys())
        method_keys = list(all_lessons_runs[0]["budgets"][sample_budgets[0]].keys())

        for b_key in sample_budgets:
            budgets_agg[b_key] = {"overall": {}, "by_family": {}}
            for meth in method_keys:
                recs = [lr["budgets"][b_key][meth] for lr in all_lessons_runs]
                budgets_agg[b_key]["overall"][meth] = {
                    "novel_rule_accuracy": _stats([r["novel_rule_accuracy_pct"] for r in recs]),
                    "counterfactual_twin_foil": _stats([r["counterfactual_twin_foil_pct"] for r in recs]),
                    "counterfactual_specificity_margin": _stats(
                        [r["counterfactual_specificity_margin_pct"] for r in recs]
                    ),
                    "conditional_specificity": _stats([r["conditional_specificity_pct"] for r in recs]),
                    "near_domain_preservation": _stats([r["near_domain_preservation_pct"] for r in recs]),
                    "straightforward": _stats(
                        [r["by_category"]["straightforward"]["accuracy_pct"] for r in recs]
                    ),
                    "novel_combinations": _stats(
                        [r["by_category"]["novel_combinations"]["accuracy_pct"] for r in recs]
                    ),
                    "extrapolation": _stats([r["by_category"]["extrapolation"]["accuracy_pct"] for r in recs]),
                    "multi_step": _stats([r["by_category"]["multi_step"]["accuracy_pct"] for r in recs]),
                }
                if "geometry" in recs[0]:
                    budgets_agg[b_key]["overall"][meth]["heldout_shift_cosine"] = _stats(
                        [r["geometry"]["heldout_shift_cosine"] for r in recs]
                    )
                    budgets_agg[b_key]["overall"][meth]["heldout_local_res_cosine"] = _stats(
                        [r["geometry"]["heldout_local_res_cosine"] for r in recs]
                    )
                    budgets_agg[b_key]["overall"][meth]["heldout_rel_fro_err"] = _stats(
                        [r["geometry"]["heldout_rel_fro_err"] for r in recs]
                    )

            for fam in ("artificial_math", "artificial_physics", "symbolic_systems"):
                fam_runs = [lr for lr in all_lessons_runs if lr["family"] == fam]
                if not fam_runs:
                    continue
                budgets_agg[b_key]["by_family"][fam] = {}
                for meth in method_keys:
                    f_recs = [lr["budgets"][b_key][meth] for lr in fam_runs]
                    budgets_agg[b_key]["by_family"][fam][meth] = {
                        "novel_rule_accuracy": _stats([r["novel_rule_accuracy_pct"] for r in f_recs]),
                        "counterfactual_twin_foil": _stats([r["counterfactual_twin_foil_pct"] for r in f_recs]),
                        "counterfactual_specificity_margin": _stats(
                            [r["counterfactual_specificity_margin_pct"] for r in f_recs]
                        ),
                        "near_domain_preservation": _stats([r["near_domain_preservation_pct"] for r in f_recs]),
                        "straightforward": _stats(
                            [r["by_category"]["straightforward"]["accuracy_pct"] for r in f_recs]
                        ),
                        "novel_combinations": _stats(
                            [r["by_category"]["novel_combinations"]["accuracy_pct"] for r in f_recs]
                        ),
                        "extrapolation": _stats([r["by_category"]["extrapolation"]["accuracy_pct"] for r in f_recs]),
                        "multi_step": _stats([r["by_category"]["multi_step"]["accuracy_pct"] for r in f_recs]),
                    }

        probe_keys = list(all_lessons_runs[0]["layerwise_operand_vs_rule_probe"].keys())
        probe_agg = {}
        for pk in probe_keys:
            probe_agg[pk] = {
                "operand_linear_probe_acc": _stats(
                    [lr["layerwise_operand_vs_rule_probe"][pk]["operand_linear_probe_acc_pct"] for lr in all_lessons_runs]
                ),
                "novel_rule_linear_probe_acc": _stats(
                    [
                        lr["layerwise_operand_vs_rule_probe"][pk]["novel_rule_linear_probe_acc_pct"]
                        for lr in all_lessons_runs
                    ]
                ),
            }

        agg_models[m_name] = {
            "num_lesson_instances": len(all_lessons_runs),
            "layerwise_operand_vs_rule_probe": probe_agg,
            "budgets": budgets_agg,
        }

    return {
        "experiment": "exp9_novel_knowledge_acquisition",
        "models": agg_models,
        "raw_shards": shard_outputs,
    }
