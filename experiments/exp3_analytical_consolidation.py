"""Milestone 2 — Experiment 3: Analytical Consolidation Through Closed-Form Weight Updates on Qwen3-4B.

Investigates whether teacher-induced activation changes can be consolidated into model weights
via closed-form linear algebra:
    DeltaW = D X^T (X X^T + beta X_g X_g^T + lambda I)^{-1}
and rank-r Reduced-Rank Ridge Regression:
    DeltaW_r = M_r C^{-1/2},  where C = X X^T + beta X_g X_g^T + lambda I, M = D X^T C^{-1/2}

Covers:
1. Trajectory-level activation patching on Cryo (prefill-only vs step-by-step online Teacher trajectory patching).
2. Phase A & B: Single-module (`mlp.down_proj` and `self_attn.o_proj` at L20 & L24) with `residual_delta` vs `module_delta`.
3. State matching vs. Trajectory matching across 4 token-collection regimes:
   - `all_question` (all user question tokens)
   - `q10_a8` (last 10 question tokens + first 8 answer tokens, unweighted & 3x/1x weighted)
   - `all_question_and_answer` (full question + answer trajectory)
   - `answer_only` (answer tokens only)
4. Sample-efficiency sweep N in {1, 3, 5, 12/15, 30, 60} and ridge lambda sweep.
5. Preliminary general-knowledge anchoring sweep beta in {0, 0.1, 1.0, 5.0, 20.0}.
6. Phase C: Multi-layer independent vs. sequential (recomputing student activations after each layer update) across [L16, L20, L24].
7. Phase D: Rank-constrained updates r in {1, 4, 8, 16, 32, full} + singular spectra of X, D, and DeltaW.
8. Phase E & Matched Baselines: Same-module SFT, Pure Rep-Align GD, Hybrid Rep-Align GD, and Analytical Warm-Start + GD.
"""

from __future__ import annotations

import copy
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

from benchmarks.config import BASE_SYSTEM_PROMPT as BENCH_SYSTEM_PROMPT, CL5_TASK_SPECS, TRACE_TASK_SPECS
from benchmarks.metrics import score_benchmark_example
from domains.cryo.config import BASE_SYSTEM_PROMPT as CRYO_SYSTEM_PROMPT
from exp1_causal_sufficiency import (
    ResidualPatchHook,
    build_aligned_chat_pair,
    compute_teacher_forced_metrics,
    generate_autonomous,
    score_cryo_markers,
)
from math_solvers import (
    effective_rank,
    factorize_delta_w_to_lora,
    solve_reduced_rank_ridge,
    solve_ridge_dual,
    solve_ridge_primal,
)


# ---------------------------------------------------------------------------
# 1. Trajectory-Level Activation Patching Diagnostic on Cryo (Refinement 2)
# ---------------------------------------------------------------------------
def generate_with_online_teacher_trajectory_patch(
    model,
    tokenizer,
    system_prompt: str,
    question: str,
    anchor: str,
    patch_layers: list[int],
    max_new_tokens: int = 120,
    patch_answer_steps: int | None = None,
) -> str:
    """Autoregressively generate with the unprompted Student while transplanting the Teacher's
    exact activation h_teacher^(L)(t) at each step t (using the Student's generated prefix!).

    If patch_answer_steps is None, patches all generated steps; if an int K, patches prefill + first K answer steps,
    then lets the Student continue unpatched for steps > K.
    """
    device = next(model.parameters()).device
    s_pack = build_aligned_chat_pair(tokenizer, system_prompt, question, anchor=None)
    t_pack = build_aligned_chat_pair(tokenizer, system_prompt, question, anchor=anchor)

    s_ids = list(s_pack["prompt_ids"])
    t_ids = list(t_pack["prompt_ids"])
    q_span = min(s_pack["question_turn_len"], len(s_ids), len(t_ids))

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    for step_idx in range(max_new_tokens):
        s_tensor = torch.tensor([s_ids], device=device)
        do_patch = (patch_answer_steps is None) or (step_idx < patch_answer_steps)

        if do_patch:
            t_tensor = torch.tensor([t_ids], device=device)
            with torch.inference_mode():
                t_out = model(t_tensor, output_hidden_states=True, use_cache=False)
            # Align the last (q_span + step_idx) tokens (question + generated answer prefix so far)
            span_now = q_span + step_idx
            patch_map = {
                l_idx: t_out.hidden_states[l_idx + 1][0, -span_now:, :].detach()
                for l_idx in patch_layers
            }
            del t_out
            hook = ResidualPatchHook(model, patch_map, span_len=span_now, prefill_only=False)
            with torch.inference_mode(), hook:
                s_out = model(s_tensor, use_cache=False)
                next_tok = int(s_out.logits[0, -1, :].argmax().item())
        else:
            with torch.inference_mode():
                s_out = model(s_tensor, use_cache=False)
                next_tok = int(s_out.logits[0, -1, :].argmax().item())

        if next_tok in (eos_id, pad_id):
            break
        s_ids.append(next_tok)
        t_ids.append(next_tok)

    gen_ids = s_ids[len(s_pack["prompt_ids"]) :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def run_cryo_trajectory_patching_diagnostic(model, tokenizer) -> dict:
    """Compare prefill-only patching vs online trajectory patching across answer steps on Cryo S2 & representative Cryo set."""
    cryo_test = json.loads((CL_ROOT / "domains/cryo/data/test.json").read_text())["examples"]
    for ex in cryo_test:
        ex["anchor_formatted"] = f"Expert framing principle: {ex['anchor']}"

    # Evaluate on S2 (CPA loading protocol), S3 (High hydrostatic pressure), and S5 (Cooling vs warming) — 6 held-out items
    selected_test = [
        ex
        for ex in cryo_test
        if ex["scenario"] in {"s2_cpa_loading_protocol", "s3_high_pressure", "s5_cooling_vs_warming"}
    ]

    conditions = [
        ("untouched_base", [], 0),
        ("prompted_teacher", [], -1),
        ("L20_prefill_only", [20], 0),
        ("L20_prefill_plus_8_ans_steps", [20], 8),
        ("L20_prefill_plus_24_ans_steps", [20], 24),
        ("L20_full_trajectory_all_steps", [20], None),
        ("L24_prefill_only", [24], 0),
        ("L24_prefill_plus_24_ans_steps", [24], 24),
        ("L24_full_trajectory_all_steps", [24], None),
        ("L16_20_24_full_trajectory_all_steps", [16, 20, 24], None),
    ]

    device = next(model.parameters()).device
    out_conds = {}

    for label, layers, k_steps in conditions:
        s2_scores, all_scores = [], []
        sample_replies = {}
        for ex in selected_test:
            if label == "untouched_base":
                s_pack = build_aligned_chat_pair(tokenizer, CRYO_SYSTEM_PROMPT, ex["question"])
                reply = generate_autonomous(
                    model, tokenizer, torch.tensor([s_pack["prompt_ids"]], device=device), max_new_tokens=96
                )
            elif label == "prompted_teacher":
                t_pack = build_aligned_chat_pair(
                    tokenizer, CRYO_SYSTEM_PROMPT, ex["question"], anchor=ex["anchor_formatted"]
                )
                reply = generate_autonomous(
                    model, tokenizer, torch.tensor([t_pack["prompt_ids"]], device=device), max_new_tokens=96
                )
            elif k_steps == 0:
                # Prefill-only patch on all_question
                s_pack = build_aligned_chat_pair(tokenizer, CRYO_SYSTEM_PROMPT, ex["question"])
                t_pack = build_aligned_chat_pair(
                    tokenizer, CRYO_SYSTEM_PROMPT, ex["question"], anchor=ex["anchor_formatted"]
                )
                q_span = min(s_pack["question_turn_len"], len(s_pack["prompt_ids"]), len(t_pack["prompt_ids"]))
                t_ids = torch.tensor([t_pack["prompt_ids"]], device=device)
                with torch.inference_mode():
                    t_out = model(t_ids, output_hidden_states=True, use_cache=False)
                patch_map = {l_i: t_out.hidden_states[l_i + 1][0, -q_span:, :].detach() for l_i in layers}
                del t_out
                hook = ResidualPatchHook(model, patch_map, span_len=q_span, prefill_only=True)
                reply = generate_autonomous(
                    model,
                    tokenizer,
                    torch.tensor([s_pack["prompt_ids"]], device=device),
                    max_new_tokens=96,
                    patch_context=hook,
                )
            else:
                reply = generate_with_online_teacher_trajectory_patch(
                    model,
                    tokenizer,
                    CRYO_SYSTEM_PROMPT,
                    ex["question"],
                    ex["anchor_formatted"],
                    patch_layers=layers,
                    max_new_tokens=96,
                    patch_answer_steps=k_steps,
                )

            sc = score_cryo_markers(reply, ex)
            all_scores.append(sc)
            if ex["scenario"] == "s2_cpa_loading_protocol":
                s2_scores.append(sc)
                sample_replies[ex["id"]] = reply[:220]

        out_conds[label] = {
            "cryo_s2_mean_score": round(sum(s2_scores) / max(1, len(s2_scores)), 2),
            "cryo_multi_principle_mean_score": round(sum(all_scores) / max(1, len(all_scores)), 2),
            "s2_sample_replies": sample_replies,
        }

    base_s2 = out_conds["untouched_base"]["cryo_s2_mean_score"]
    teach_s2 = out_conds["prompted_teacher"]["cryo_s2_mean_score"]
    gap_s2 = max(1e-6, teach_s2 - base_s2)

    base_all = out_conds["untouched_base"]["cryo_multi_principle_mean_score"]
    teach_all = out_conds["prompted_teacher"]["cryo_multi_principle_mean_score"]
    gap_all = max(1e-6, teach_all - base_all)

    for info in out_conds.values():
        info["cryo_s2_recovery_pct"] = round(100.0 * (info["cryo_s2_mean_score"] - base_s2) / gap_s2, 2)
        info["cryo_multi_principle_recovery_pct"] = round(
            100.0 * (info["cryo_multi_principle_mean_score"] - base_all) / gap_all, 2
        )

    return out_conds


# ---------------------------------------------------------------------------
# 2. Data Preparation & Activation Extraction for Module-Level Analytical Solve
# ---------------------------------------------------------------------------
def select_token_indices(
    span_mode: str,
    prompt_len: int,
    question_turn_len: int,
    reply_len: int,
) -> tuple[list[int], list[float]]:
    """Return token indices in `full_ids` (length prompt_len + reply_len) and per-token regression weights."""
    q_start = max(0, prompt_len - question_turn_len)
    q_indices = list(range(q_start, prompt_len))
    a_indices = list(range(prompt_len, prompt_len + reply_len))

    if span_mode == "all_question":
        return q_indices, [1.0] * len(q_indices)

    if span_mode == "q10_a8":
        q10 = list(range(max(0, prompt_len - 10), prompt_len))
        a8 = list(range(prompt_len, min(prompt_len + reply_len, prompt_len + 8)))
        idx = q10 + a8
        w = [1.0] * len(idx)
        return idx, w

    if span_mode == "q10_a8_weighted_3x1x":
        q10 = list(range(max(0, prompt_len - 10), prompt_len))
        a8 = list(range(prompt_len, min(prompt_len + reply_len, prompt_len + 8)))
        idx = q10 + a8
        w = [3.0] * len(q10) + [1.0] * len(a8)
        mean_w = sum(w) / max(1, len(w))
        w = [val / mean_w for val in w]
        return idx, w

    if span_mode == "all_question_and_answer":
        idx = q_indices + a_indices
        return idx, [1.0] * len(idx)

    if span_mode == "answer_only":
        return a_indices, [1.0] * len(a_indices)

    raise ValueError(f"Unknown span_mode: {span_mode!r}")


def collect_module_activations_for_examples(
    model,
    tokenizer,
    system_prompt: str,
    examples: list[dict],
    layer_idx: int,
    module_name: str = "down_proj",
    span_mode: str = "q10_a8",
) -> dict[str, torch.Tensor | int | float]:
    """Collect Student input activations X, Teacher input activations X*, module outputs A and A*,
    and post-block residual shifts D_res for a given linear module (`down_proj` or `o_proj`) at `layer_idx`.

    Returns column-stacked float64 matrices:
        X: [d_in, M]
        D_res: [d_out, M]   (post-block residual shift h_teacher^(L) - h_student^(L))
        D_mod: [d_out, M]   (module output shift a* - a)
        weights: [M]
    """
    device = next(model.parameters()).device
    block = model.model.layers[layer_idx]
    target_mod = block.mlp.down_proj if module_name == "down_proj" else block.self_attn.o_proj

    x_cols, d_res_cols, d_mod_cols = [], [], []
    verify_rel_errs = []

    W_mat = target_mod.weight.detach().float().cpu()  # [d_out, d_in]

    for ex in examples:
        s_pack = build_aligned_chat_pair(
            tokenizer, system_prompt, ex["question"], anchor=None, fewshot_examples=None, reply=ex["expert_reply"]
        )
        t_pack = build_aligned_chat_pair(
            tokenizer,
            system_prompt,
            ex["question"],
            anchor=ex["anchor"],
            fewshot_examples=ex.get("fewshot_examples"),
            reply=ex["expert_reply"],
        )

        s_p_len = len(s_pack["prompt_ids"])
        t_p_len = len(t_pack["prompt_ids"])
        q_len = min(s_pack["question_turn_len"], s_p_len, t_p_len)
        r_len = min(s_pack["reply_len"], t_pack["reply_len"])

        s_indices, tok_weights = select_token_indices(span_mode, s_p_len, q_len, r_len)
        # Map student token indices (relative to s_p_len) to teacher token indices (relative to t_p_len)
        t_indices = [t_p_len + (idx - s_p_len) for idx in s_indices]

        s_full_ids = torch.tensor([s_pack["full_ids"][: s_p_len + r_len]], device=device)
        t_full_ids = torch.tensor([t_pack["full_ids"][: t_p_len + r_len]], device=device)

        captured: dict[str, torch.Tensor] = {}

        def _hook(_mod, inp, out):
            captured["x"] = inp[0][0].detach().float().cpu()
            captured["a"] = out[0].detach().float().cpu()

        h_mod = target_mod.register_forward_hook(_hook)
        with torch.inference_mode():
            s_out = model(s_full_ids, output_hidden_states=True, use_cache=False)
            x_s = captured["x"][s_indices, :]  # [m_i, d_in]
            a_s = captured["a"][s_indices, :]  # [m_i, d_out]
            h_s = s_out.hidden_states[layer_idx + 1][0, s_indices, :].detach().float().cpu()
            del s_out

            t_out = model(t_full_ids, output_hidden_states=True, use_cache=False)
            x_t = captured["x"][t_indices, :]  # [m_i, d_in]
            a_t = captured["a"][t_indices, :]  # [m_i, d_out]
            h_t = t_out.hidden_states[layer_idx + 1][0, t_indices, :].detach().float().cpu()
            del t_out
        h_mod.remove()

        d_mod = a_t - a_s  # [m_i, d_out]
        d_res = h_t - h_s  # [m_i, d_out]

        # Verify d_mod == (x_t - x_s) @ W^T
        d_mod_from_w = torch.matmul(x_t - x_s, W_mat.T)
        rel_err = float(
            (torch.linalg.norm(d_mod - d_mod_from_w) / torch.linalg.norm(d_mod).clamp(min=1e-8)).item()
        )
        verify_rel_errs.append(rel_err)

        w_sqrt = torch.tensor(tok_weights, dtype=torch.float64).sqrt().unsqueeze(1)  # [m_i, 1]
        x_cols.append((x_s.to(torch.float64) * w_sqrt).T)
        d_res_cols.append((d_res.to(torch.float64) * w_sqrt).T)
        d_mod_cols.append((d_mod.to(torch.float64) * w_sqrt).T)

    X_mat = torch.cat(x_cols, dim=1).contiguous()  # [d_in, M]
    D_res_mat = torch.cat(d_res_cols, dim=1).contiguous()  # [d_out, M]
    D_mod_mat = torch.cat(d_mod_cols, dim=1).contiguous()  # [d_out, M]

    return {
        "X": X_mat,
        "D_res": D_res_mat,
        "D_mod": D_mod_mat,
        "num_examples_N": len(examples),
        "num_tokens_M": int(X_mat.shape[1]),
        "linear_identity_rel_err": round(sum(verify_rel_errs) / max(1, len(verify_rel_errs)), 6),
    }


def collect_general_anchor_activations(
    model,
    tokenizer,
    system_prompt: str,
    control_questions: list[str],
    layer_idx: int,
    module_name: str = "down_proj",
) -> torch.Tensor:
    """Collect input activations X_g [d_in, M_g] on general-knowledge control prompts."""
    device = next(model.parameters()).device
    block = model.model.layers[layer_idx]
    target_mod = block.mlp.down_proj if module_name == "down_proj" else block.self_attn.o_proj
    xg_cols = []

    for q in control_questions:
        pack = build_aligned_chat_pair(tokenizer, system_prompt, q)
        ids = torch.tensor([pack["prompt_ids"]], device=device)
        q_len = min(12, pack["question_turn_len"], len(pack["prompt_ids"]))
        captured = {}

        def _hook(_mod, inp, _out):
            captured["x"] = inp[0][0, -q_len:, :].detach().to(torch.float64).cpu()

        h = target_mod.register_forward_hook(_hook)
        with torch.inference_mode():
            model(ids, use_cache=False)
        h.remove()
        xg_cols.append(captured["x"].T)

    return torch.cat(xg_cols, dim=1).contiguous()


# ---------------------------------------------------------------------------
# 3. Fast Analytical Weight Injection & Evaluation Context
# ---------------------------------------------------------------------------
class AnalyticalWeightContext:
    """Temporarily adds DeltaW to specified module weights during evaluation and restores exact base weights on exit."""

    def __init__(self, model, module_updates: list[tuple[int, str, torch.Tensor]]):
        """module_updates: list of (layer_idx, 'down_proj' | 'o_proj', delta_w_tensor [d_out, d_in])."""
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


def evaluate_consolidated_model(
    model,
    tokenizer,
    system_prompt: str,
    test_examples: list[dict],
    control_kl_items: list[dict],
    score_fn: Callable[[str, dict], float],
    max_new_tokens: int,
    eval_layer: int,
    eval_module: str,
    train_act_data: dict,
    heldout_act_data: dict,
    delta_w_for_geom: torch.Tensor,
    weight_context: AnalyticalWeightContext | None = None,
) -> dict:
    """Measure geometric reconstruction (train & held-out), functional task score, NLL, Teacher KL, and General KL."""
    device = next(model.parameters()).device

    # 1. Geometric metrics on Training and Held-out activations for `delta_w_for_geom`
    def _geom_metrics(act_pack: dict, target_key: str = "D_res") -> dict:
        X = act_pack["X"]  # [d_in, M]
        D = act_pack[target_key]  # [d_out, M]
        pred_D = torch.matmul(delta_w_for_geom.to(torch.float64), X)  # [d_out, M]

        rel_fro_err = float(
            (torch.linalg.norm(pred_D - D, ord="fro") / torch.linalg.norm(D, ord="fro").clamp(min=1e-8)).item()
        )
        # Per-token shift cosine similarity (columns of pred_D vs columns of D)
        shift_cos = float(F.cosine_similarity(pred_D.T, D.T, dim=-1).mean().item())
        mag_ratio = float((pred_D.norm(dim=0) / D.norm(dim=0).clamp(min=1e-8)).mean().item())
        return {
            "rel_fro_reconstruction_err": round(rel_fro_err, 4),
            "shift_cosine": round(shift_cos, 4),
            "shift_magnitude_ratio": round(mag_ratio, 4),
        }

    train_geom = _geom_metrics(train_act_data, "D_res")
    heldout_geom = _geom_metrics(heldout_act_data, "D_res")

    # Weight update norms & effective rank (computed on GPU for speed)
    dw_gpu = delta_w_for_geom.to(device=device, dtype=torch.float32)
    fro_norm = float(torch.linalg.norm(dw_gpu, ord="fro").item())
    gram_dw = torch.matmul(dw_gpu, dw_gpu.T)
    sv = torch.linalg.eigvalsh(gram_dw).clamp(min=0.0).sqrt().flip(0).cpu()
    spec_norm = float(sv[0].item()) if sv.numel() > 0 else 0.0
    eff_rank = effective_rank(sv)

    # 2. Functional evaluation on held-out examples + general-knowledge KL drift
    scores, nlls, kls_1st, kls_ans = [], [], [], []

    ctx = weight_context if weight_context is not None else AnalyticalWeightContext(model, [])
    with ctx:
        for ex in test_examples:
            s_pack = build_aligned_chat_pair(
                tokenizer, system_prompt, ex["question"], anchor=None, fewshot_examples=None, reply=ex["expert_reply"]
            )
            s_prompt_ids = torch.tensor([s_pack["prompt_ids"]], device=device)
            s_full_ids = torch.tensor([s_pack["full_ids"]], device=device)

            reply = generate_autonomous(model, tokenizer, s_prompt_ids, max_new_tokens=max_new_tokens)
            scores.append(score_fn(reply, ex))

            tf = compute_teacher_forced_metrics(
                model, s_full_ids, len(s_pack["prompt_ids"]), ex["teacher_ans_logits"]
            )
            nlls.append(tf["target_nll"])
            kls_1st.append(tf["first_token_kl_to_teacher"])
            kls_ans.append(tf["mean_answer_kl_to_teacher"])

        # General-knowledge KL drift
        gen_kls = []
        for c_item in control_kl_items:
            full_ids = c_item["full_ids"]
            p_len = c_item["prompt_len"]
            b_logits = c_item["base_logits"].to(device)
            with torch.inference_mode():
                m_logits = model(full_ids, use_cache=False).logits[0, p_len - 1 : -1, :].float()
                b_log_p = F.log_softmax(b_logits, dim=-1)
                m_log_p = F.log_softmax(m_logits, dim=-1)
                kl = float(torch.sum(b_log_p.exp() * (b_log_p - m_log_p), dim=-1).mean().item())
                gen_kls.append(kl)

    n = max(1, len(scores))
    return {
        "heldout_score": round(sum(scores) / n, 2),
        "heldout_target_nll": round(sum(nlls) / n, 4),
        "heldout_first_token_kl_to_teacher": round(sum(kls_1st) / n, 4),
        "heldout_mean_answer_kl_to_teacher": round(sum(kls_ans) / n, 4),
        "general_control_kl_drift": round(sum(gen_kls) / max(1, len(gen_kls)), 4),
        "train_geom": train_geom,
        "heldout_geom": heldout_geom,
        "weight_fro_norm": round(fro_norm, 4),
        "weight_spectral_norm": round(spec_norm, 4),
        "weight_effective_rank": round(eff_rank, 2),
    }


# ---------------------------------------------------------------------------
# 4. Matched Single-Module Gradient-Descent & Analytical Warm-Start Baselines
# ---------------------------------------------------------------------------
def run_matched_gd_baseline(
    model,
    tokenizer,
    system_prompt: str,
    train_examples: list[dict],
    layer_idx: int,
    module_name: str,
    rank: int,
    gd_mode: str,
    epochs: int = 8,
    lr: float = 3e-4,
    init_delta_w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Train a rank-r LoRA adapter restricted to the EXACT same module (e.g. L20 mlp.down_proj)
    using:
      - `sft_same_module`: token-level cross-entropy loss only
      - `pure_rep_align_same_module`: activation shift alignment at `layer_idx` only (0 readout loss)
      - `hybrid_rep_align_same_module`: activation shift alignment + 0.5 * frozen readout token loss
      - `analytical_warmstart_hybrid`: initialized from analytical reduced-rank DeltaW_r, then fine-tuned!

    Returns:
        effective_delta_w: [d_out, d_in] float64 tensor
        wall_time_sec: float
    """
    device = next(model.parameters()).device
    block = model.model.layers[layer_idx]
    target_mod = block.mlp.down_proj if module_name == "down_proj" else block.self_attn.o_proj
    d_out, d_in = target_mod.weight.shape
    lora_alpha = float(rank * 2)
    scale = lora_alpha / float(rank)

    # Create explicit low-rank factors B [d_out, r] and A [r, d_in] in float32
    if init_delta_w is not None:
        B_init, A_init, _ = factorize_delta_w_to_lora(init_delta_w, rank=rank, lora_alpha=lora_alpha)
        lora_B = nn.Parameter(B_init.to(device=device, dtype=torch.float32))
        lora_A = nn.Parameter(A_init.to(device=device, dtype=torch.float32))
    else:
        torch.manual_seed(42)
        lora_A = nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * (1.0 / (d_in**0.5)))
        lora_B = nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))

    # Pre-cache training token ids and Teacher/Base states at layer_idx
    cached_items = []
    for ex in train_examples:
        s_pack = build_aligned_chat_pair(
            tokenizer, system_prompt, ex["question"], anchor=None, fewshot_examples=None, reply=ex["expert_reply"]
        )
        t_pack = build_aligned_chat_pair(
            tokenizer,
            system_prompt,
            ex["question"],
            anchor=ex["anchor"],
            fewshot_examples=ex.get("fewshot_examples"),
            reply=ex["expert_reply"],
        )
        s_p_len = len(s_pack["prompt_ids"])
        t_p_len = len(t_pack["prompt_ids"])
        r_len = min(s_pack["reply_len"], t_pack["reply_len"])
        q_span = min(10, s_pack["question_turn_len"], s_p_len, t_p_len)
        k_ans = min(8, r_len)
        total_span = q_span + k_ans

        s_full_ids = torch.tensor([s_pack["full_ids"][: s_p_len + r_len]], device=device)
        s_labels = torch.tensor([[-100] * s_p_len + s_pack["full_ids"][s_p_len : s_p_len + r_len]], device=device)

        s_pref = torch.tensor([s_pack["full_ids"][: s_p_len + k_ans]], device=device)
        t_pref = torch.tensor([t_pack["full_ids"][: t_p_len + k_ans]], device=device)
        with torch.inference_mode():
            b_out = model(s_pref, output_hidden_states=True, use_cache=False)
            t_out = model(t_pref, output_hidden_states=True, use_cache=False)
        b_h = b_out.hidden_states[layer_idx + 1][0, -total_span:, :].detach().float()
        t_h = t_out.hidden_states[layer_idx + 1][0, -total_span:, :].detach().float()
        del b_out, t_out

        cached_items.append(
            {
                "full_ids": s_full_ids,
                "labels": s_labels,
                "p_end": s_p_len + k_ans,
                "span": total_span,
                "b_h": b_h,
                "t_h": t_h,
            }
        )

    # Freeze all base model parameters and attach forward hook adding scale * (x @ A^T @ B^T) to target_mod
    for p in model.parameters():
        p.requires_grad_(False)

    def _lora_hook(_mod, inp, out):
        x = inp[0].float()
        delta = scale * torch.matmul(torch.matmul(x, lora_A.T), lora_B.T)
        return out + delta.to(out.dtype)

    h_lora = target_mod.register_forward_hook(_lora_hook)
    optimizer = torch.optim.AdamW([lora_A, lora_B], lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    for _ep in range(epochs):
        for item in cached_items:
            optimizer.zero_grad()
            need_h = gd_mode != "sft_same_module"
            out = model(
                input_ids=item["full_ids"],
                labels=item["labels"],
                output_hidden_states=need_h,
                use_cache=False,
            )
            loss = torch.tensor(0.0, device=device)
            if need_h:
                s_h = out.hidden_states[layer_idx + 1][0, item["p_end"] - item["span"] : item["p_end"], :].float()
                t_h = item["t_h"]
                b_h = item["b_h"]
                mse = F.mse_loss(s_h, t_h) / t_h.pow(2).mean().clamp(min=1e-6)
                s_shift = s_h - b_h
                t_shift = t_h - b_h
                shift_cos = 1.0 - F.cosine_similarity(s_shift, t_shift, dim=-1).mean()
                loss = loss + mse + shift_cos

            if gd_mode in {"sft_same_module", "hybrid_rep_align_same_module", "analytical_warmstart_hybrid"}:
                w_read = 1.0 if gd_mode == "sft_same_module" else 0.5
                loss = loss + w_read * out.loss.float()

            loss.backward()
            torch.nn.utils.clip_grad_norm_([lora_A, lora_B], 1.0)
            optimizer.step()

    elapsed = time.perf_counter() - t0
    h_lora.remove()

    with torch.no_grad():
        eff_dw = (scale * torch.matmul(lora_B.detach().to(torch.float64), lora_A.detach().to(torch.float64))).cpu()
    return eff_dw, round(elapsed, 3)


# ---------------------------------------------------------------------------
# 5. Full Milestone 2 Campaign Per Testbed
# ---------------------------------------------------------------------------
def run_milestone2_testbed(model, tokenizer, testbed_key: str) -> dict:
    """Execute Milestone 2 (Exp 3 Phases A-E + State vs Trajectory + General Anchoring) for one testbed."""
    device = next(model.parameters()).device

    if testbed_key == "cl5_agnews":
        label = "CL-5: AG News (4-Way Topic Classification)"
        sys_prompt = BENCH_SYSTEM_PROMPT
        train_raw = json.loads((CL_ROOT / "benchmarks/data/cl_5task/train_60.json").read_text())
        test_raw = json.loads((CL_ROOT / "benchmarks/data/cl_5task/test.json").read_text())
        all_train = [dict(ex) for ex in train_raw["examples"] if ex["scenario"] == "agnews"]
        fs = all_train[:2]
        train_pool = []
        for ex in all_train:
            ex_c = dict(ex)
            ex_c["fewshot_examples"] = [c for c in fs if c["id"] != ex["id"]][:2] or fs[:1]
            train_pool.append(ex_c)
        test_examples = [dict(ex) for ex in test_raw["examples"] if ex["scenario"] == "agnews"][:25]
        for ex in test_examples:
            ex["fewshot_examples"] = fs
        controls_q = train_raw.get("control_prompts", [])[:12]
        heldout_ctrl_q = [c["question"] for c in test_raw.get("heldout_controls", [])[:8]]
        score_fn = score_benchmark_example
        max_new_tokens = CL5_TASK_SPECS["agnews"]["max_new_tokens"]
        n_budgets = [1, 3, 5, 15, 30, 60]
        primary_n = 30

    elif testbed_key == "cryo_s2":
        label = "Cryo S2: Dynamic CPA Loading Protocol (Open-Ended Reasoning)"
        sys_prompt = CRYO_SYSTEM_PROMPT
        train_raw = json.loads((CL_ROOT / "domains/cryo/data/train_sleep60.json").read_text())
        test_raw = json.loads((CL_ROOT / "domains/cryo/data/test.json").read_text())
        s2_train = [dict(ex) for ex in train_raw["examples"] if ex["scenario"] == "s2_cpa_loading_protocol"]
        # Populate non-hindsight Teacher replies for practice items where expert_reply is None
        for ex in s2_train:
            ex["anchor"] = f"Expert framing principle: {ex['anchor']}"
            ex["fewshot_examples"] = None
            if not ex.get("expert_reply"):
                t_pack = build_aligned_chat_pair(tokenizer, sys_prompt, ex["question"], anchor=ex["anchor"])
                ex["expert_reply"] = generate_autonomous(
                    model, tokenizer, torch.tensor([t_pack["prompt_ids"]], device=device), max_new_tokens=130
                )
        train_pool = s2_train
        # Evaluate on both S2 test items + all 10 Cryo test items (reporting S2 score as primary)
        test_examples = [dict(ex) for ex in test_raw["examples"] if ex["scenario"] == "s2_cpa_loading_protocol"]
        for ex in test_examples:
            ex["anchor"] = f"Expert framing principle: {ex['anchor']}"
            ex["fewshot_examples"] = None
        controls_q = train_raw.get("control_prompts", [])[:10]
        heldout_ctrl_q = [c["question"] for c in test_raw.get("heldout_controls", [])[:8]]
        score_fn = score_cryo_markers
        max_new_tokens = 96
        n_budgets = [1, 3, 5, 12]
        primary_n = 12

    elif testbed_key == "cryo_all5":
        label = "Cryo All 5 Physical Principles (60 Training / 5 Held-Out Representative)"
        sys_prompt = CRYO_SYSTEM_PROMPT
        train_raw = json.loads((CL_ROOT / "domains/cryo/data/train_sleep60.json").read_text())
        test_raw = json.loads((CL_ROOT / "domains/cryo/data/test.json").read_text())
        all_train = [dict(ex) for ex in train_raw["examples"]]
        for ex in all_train:
            ex["anchor"] = f"Expert framing principle: {ex['anchor']}"
            ex["fewshot_examples"] = None
            if not ex.get("expert_reply"):
                t_pack = build_aligned_chat_pair(tokenizer, sys_prompt, ex["question"], anchor=ex["anchor"])
                ex["expert_reply"] = generate_autonomous(
                    model, tokenizer, torch.tensor([t_pack["prompt_ids"]], device=device), max_new_tokens=96
                )
        # Interleave scenarios so subsets of size 5, 15, 30, 60 are balanced across all 5 principles
        by_sc: dict[str, list[dict]] = {}
        for ex in all_train:
            by_sc.setdefault(ex["scenario"], []).append(ex)
        interleaved = []
        for i in range(12):
            for sc_k in sorted(by_sc.keys()):
                if i < len(by_sc[sc_k]):
                    interleaved.append(by_sc[sc_k][i])
        train_pool = interleaved
        test_examples = [dict(ex) for ex in test_raw["examples"][::2]]
        for ex in test_examples:
            ex["anchor"] = f"Expert framing principle: {ex['anchor']}"
            ex["fewshot_examples"] = None
        controls_q = train_raw.get("control_prompts", [])[:10]
        heldout_ctrl_q = [c["question"] for c in test_raw.get("heldout_controls", [])[:6]]
        score_fn = score_cryo_markers
        max_new_tokens = 96
        n_budgets = [5, 15, 30, 60]
        primary_n = 30

    elif testbed_key == "trace_numglue_cm":
        label = "TRACE-8: NumGLUE-cm (Commonsense Quantitative Math)"
        sys_prompt = BENCH_SYSTEM_PROMPT
        train_raw = json.loads((CL_ROOT / "benchmarks/data/trace_8task/train_60.json").read_text())
        test_raw = json.loads((CL_ROOT / "benchmarks/data/trace_8task/test.json").read_text())
        all_train = [dict(ex) for ex in train_raw["examples"] if ex["scenario"] == "numglue_cm"]
        fs = all_train[:2]
        train_pool = []
        for ex in all_train:
            ex_c = dict(ex)
            ex_c["fewshot_examples"] = [c for c in fs if c["id"] != ex["id"]][:2] or fs[:1]
            train_pool.append(ex_c)
        test_examples = [dict(ex) for ex in test_raw["examples"] if ex["scenario"] == "numglue_cm"][:20]
        for ex in test_examples:
            ex["fewshot_examples"] = fs
        controls_q = train_raw.get("control_prompts", [])[:12]
        heldout_ctrl_q = [c["question"] for c in test_raw.get("heldout_controls", [])[:8]]
        score_fn = score_benchmark_example
        max_new_tokens = TRACE_TASK_SPECS["numglue_cm"]["max_new_tokens"]
        n_budgets = [1, 3, 5, 15, 30, 60]
        primary_n = 30
    else:
        raise ValueError(f"Unknown testbed_key: {testbed_key!r}")

    # Precompute Teacher answer logits on test_examples and Base logits on held-out general controls
    for ex in test_examples:
        t_pack = build_aligned_chat_pair(
            tokenizer,
            sys_prompt,
            ex["question"],
            anchor=ex["anchor"],
            fewshot_examples=ex.get("fewshot_examples"),
            reply=ex["expert_reply"],
        )
        t_full_ids = torch.tensor([t_pack["full_ids"]], device=device)
        t_p_len = len(t_pack["prompt_ids"])
        with torch.inference_mode():
            t_out = model(t_full_ids, use_cache=False)
        ex["teacher_ans_logits"] = t_out.logits[0, t_p_len - 1 : -1, :].detach().float().cpu()
        del t_out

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

    # Reference bounds: Base vs Non-Hindsight Teacher
    base_scores, teach_scores = [], []
    for ex in test_examples:
        s_pack = build_aligned_chat_pair(tokenizer, sys_prompt, ex["question"])
        t_pack = build_aligned_chat_pair(
            tokenizer, sys_prompt, ex["question"], anchor=ex["anchor"], fewshot_examples=ex.get("fewshot_examples")
        )
        b_rep = generate_autonomous(
            model, tokenizer, torch.tensor([s_pack["prompt_ids"]], device=device), max_new_tokens=max_new_tokens
        )
        t_rep = generate_autonomous(
            model, tokenizer, torch.tensor([t_pack["prompt_ids"]], device=device), max_new_tokens=max_new_tokens
        )
        base_scores.append(score_fn(b_rep, ex))
        teach_scores.append(score_fn(t_rep, ex))

    base_score = round(sum(base_scores) / len(base_scores), 2)
    teacher_score = round(sum(teach_scores) / len(teach_scores), 2)
    teacher_gap = round(teacher_score - base_score, 2)

    def _with_rec(res_dict: dict) -> dict:
        if teacher_gap > 1.0:
            res_dict["teacher_gap_recovery_pct"] = round(
                100.0 * (res_dict["heldout_score"] - base_score) / teacher_gap, 2
            )
        else:
            res_dict["teacher_gap_recovery_pct"] = None
        return res_dict

    # Collect held-out activation data at L20 & L24 down_proj and L20 o_proj (using q10_a8)
    heldout_L20_down = collect_module_activations_for_examples(
        model, tokenizer, sys_prompt, test_examples, layer_idx=20, module_name="down_proj", span_mode="q10_a8"
    )
    heldout_L24_down = collect_module_activations_for_examples(
        model, tokenizer, sys_prompt, test_examples, layer_idx=24, module_name="down_proj", span_mode="q10_a8"
    )
    heldout_L20_oproj = collect_module_activations_for_examples(
        model, tokenizer, sys_prompt, test_examples, layer_idx=20, module_name="o_proj", span_mode="q10_a8"
    )

    # Collect General-Knowledge Anchor Activations X_g at L20 & L24 down_proj
    Xg_L20_down = collect_general_anchor_activations(
        model, tokenizer, sys_prompt, controls_q, layer_idx=20, module_name="down_proj"
    )
    Xg_L24_down = collect_general_anchor_activations(
        model, tokenizer, sys_prompt, controls_q, layer_idx=24, module_name="down_proj"
    )

    primary_train = train_pool[:primary_n]

    # ------------------------------------------------------------------
    # Experiment 3A/B: Module & Target Comparison at Primary N (`q10_a8`, beta=1.0)
    # ------------------------------------------------------------------
    train_L20_down = collect_module_activations_for_examples(
        model, tokenizer, sys_prompt, primary_train, layer_idx=20, module_name="down_proj", span_mode="q10_a8"
    )
    train_L24_down = collect_module_activations_for_examples(
        model, tokenizer, sys_prompt, primary_train, layer_idx=24, module_name="down_proj", span_mode="q10_a8"
    )
    train_L20_oproj = collect_module_activations_for_examples(
        model, tokenizer, sys_prompt, primary_train, layer_idx=20, module_name="o_proj", span_mode="q10_a8"
    )

    phase_ab_module_target_comparison = {}
    for cfg_name, l_idx, mod_name, t_pack_act, h_pack_act, xg_mat, target_key in [
        ("L20_down_proj_residual_delta", 20, "down_proj", train_L20_down, heldout_L20_down, Xg_L20_down, "D_res"),
        ("L20_down_proj_module_delta", 20, "down_proj", train_L20_down, heldout_L20_down, Xg_L20_down, "D_mod"),
        ("L24_down_proj_residual_delta", 24, "down_proj", train_L24_down, heldout_L24_down, Xg_L24_down, "D_res"),
        ("L24_down_proj_module_delta", 24, "down_proj", train_L24_down, heldout_L24_down, Xg_L24_down, "D_mod"),
        ("L20_o_proj_residual_delta", 20, "o_proj", train_L20_oproj, heldout_L20_oproj, None, "D_res"),
        ("L20_o_proj_module_delta", 20, "o_proj", train_L20_oproj, heldout_L20_oproj, None, "D_mod"),
    ]:
        X_tr = t_pack_act["X"]
        D_tr = t_pack_act[target_key]
        mean_eig = float(torch.trace(torch.matmul(X_tr, X_tr.T)).item() / X_tr.shape[0])
        lam = 1.0 * mean_eig
        t0 = time.perf_counter()
        sol = solve_ridge_primal(X_tr, D_tr, lam=lam, X_general=xg_mat, alpha=1.0 if xg_mat is not None else 0.0)
        dw = sol["delta_w"]
        solve_sec = round(time.perf_counter() - t0, 4)

        w_ctx = AnalyticalWeightContext(model, [(l_idx, mod_name, dw)])
        ev = evaluate_consolidated_model(
            model,
            tokenizer,
            sys_prompt,
            test_examples,
            control_kl_items,
            score_fn,
            max_new_tokens,
            eval_layer=l_idx,
            eval_module=mod_name,
            train_act_data=t_pack_act,
            heldout_act_data=h_pack_act,
            delta_w_for_geom=dw,
            weight_context=w_ctx,
        )
        ev["solve_time_sec"] = solve_sec
        ev["linear_identity_rel_err"] = t_pack_act["linear_identity_rel_err"]
        phase_ab_module_target_comparison[cfg_name] = _with_rec(ev)

    # ------------------------------------------------------------------
    # Refinement 2: State Matching vs. Trajectory Matching (5 Token-Collection Regimes)
    # Tested on L24 down_proj (and L20 down_proj) at Primary N
    # ------------------------------------------------------------------
    state_vs_trajectory_regimes = {}
    for span_mode in [
        "all_question",
        "q10_a8",
        "q10_a8_weighted_3x1x",
        "all_question_and_answer",
        "answer_only",
    ]:
        t_act = collect_module_activations_for_examples(
            model, tokenizer, sys_prompt, primary_train, layer_idx=24, module_name="down_proj", span_mode=span_mode
        )
        X_tr = t_act["X"]
        D_tr = t_act["D_res"]
        mean_eig = float(torch.trace(torch.matmul(X_tr, X_tr.T)).item() / X_tr.shape[0])
        lam = 1.0 * mean_eig
        dw = solve_ridge_primal(X_tr, D_tr, lam=lam, X_general=Xg_L24_down, alpha=1.0)["delta_w"]
        w_ctx = AnalyticalWeightContext(model, [(24, "down_proj", dw)])
        ev = evaluate_consolidated_model(
            model,
            tokenizer,
            sys_prompt,
            test_examples,
            control_kl_items,
            score_fn,
            max_new_tokens,
            eval_layer=24,
            eval_module="down_proj",
            train_act_data=t_act,
            heldout_act_data=heldout_L24_down,
            delta_w_for_geom=dw,
            weight_context=w_ctx,
        )
        ev["num_train_examples_N"] = t_act["num_examples_N"]
        ev["num_token_constraints_M"] = t_act["num_tokens_M"]
        state_vs_trajectory_regimes[span_mode] = _with_rec(ev)

    # ------------------------------------------------------------------
    # Ridge Regularization Sweep (lambda_rel in {1e-3, 1e-2, 1e-1, 1.0, 5.0, 20.0}) at L24 down_proj
    # ------------------------------------------------------------------
    lambda_sweep = {}
    X_tr24 = train_L24_down["X"]
    D_tr24 = train_L24_down["D_res"]
    mean_eig24 = float(torch.trace(torch.matmul(X_tr24, X_tr24.T)).item() / X_tr24.shape[0])

    for lam_rel in [1e-3, 1e-2, 1e-1, 1.0, 5.0, 20.0]:
        lam = lam_rel * mean_eig24
        dw = solve_ridge_dual(X_tr24, D_tr24, lam=lam)
        w_ctx = AnalyticalWeightContext(model, [(24, "down_proj", dw)])
        ev = evaluate_consolidated_model(
            model,
            tokenizer,
            sys_prompt,
            test_examples,
            control_kl_items,
            score_fn,
            max_new_tokens,
            eval_layer=24,
            eval_module="down_proj",
            train_act_data=train_L24_down,
            heldout_act_data=heldout_L24_down,
            delta_w_for_geom=dw,
            weight_context=w_ctx,
        )
        ev["lambda_rel"] = lam_rel
        ev["lambda_abs"] = round(lam, 4)
        lambda_sweep[f"lam_{lam_rel}"] = _with_rec(ev)

    # ------------------------------------------------------------------
    # Refinement 3: Preliminary General-Knowledge Anchoring Sweep (beta in {0.0, 0.25, 1.0, 5.0, 20.0})
    # ------------------------------------------------------------------
    general_anchoring_sweep = {}
    for beta_val in [0.0, 0.25, 1.0, 5.0, 20.0]:
        lam = 0.1 * mean_eig24
        dw = solve_ridge_primal(
            X_tr24, D_tr24, lam=lam, X_general=Xg_L24_down, alpha=beta_val, normalize_by_tokens=True
        )["delta_w"]
        w_ctx = AnalyticalWeightContext(model, [(24, "down_proj", dw)])
        ev = evaluate_consolidated_model(
            model,
            tokenizer,
            sys_prompt,
            test_examples,
            control_kl_items,
            score_fn,
            max_new_tokens,
            eval_layer=24,
            eval_module="down_proj",
            train_act_data=train_L24_down,
            heldout_act_data=heldout_L24_down,
            delta_w_for_geom=dw,
            weight_context=w_ctx,
        )
        # Also record activation perturbation norm on X_g
        xg_drift = float(
            (torch.linalg.norm(torch.matmul(dw, Xg_L24_down), ord="fro") / (Xg_L24_down.shape[1] ** 0.5)).item()
        )
        ev["beta_general"] = beta_val
        ev["general_anchor_activation_rms_drift"] = round(xg_drift, 4)
        general_anchoring_sweep[f"beta_{beta_val}"] = _with_rec(ev)

    # ------------------------------------------------------------------
    # Sample Budget Sweep: N in n_budgets (Analytical vs. Same-Module GD at L24 down_proj)
    # ------------------------------------------------------------------
    sample_efficiency_sweep = {}
    for n_val in n_budgets:
        sub_train = train_pool[:n_val]
        t_act_n = collect_module_activations_for_examples(
            model,
            tokenizer,
            sys_prompt,
            sub_train,
            layer_idx=24,
            module_name="down_proj",
            span_mode="all_question_and_answer",
        )
        Xn = t_act_n["X"]
        Dn = t_act_n["D_res"]
        m_eig_n = float(torch.trace(torch.matmul(Xn, Xn.T)).item() / Xn.shape[0])
        lam_n = 1.0 * m_eig_n
        t0 = time.perf_counter()
        dw_n = solve_ridge_primal(Xn, Dn, lam=lam_n, X_general=Xg_L24_down, alpha=1.0)["delta_w"]
        analytic_sec = round(time.perf_counter() - t0, 4)

        w_ctx_n = AnalyticalWeightContext(model, [(24, "down_proj", dw_n)])
        ev_n = evaluate_consolidated_model(
            model,
            tokenizer,
            sys_prompt,
            test_examples,
            control_kl_items,
            score_fn,
            max_new_tokens,
            eval_layer=24,
            eval_module="down_proj",
            train_act_data=t_act_n,
            heldout_act_data=heldout_L24_down,
            delta_w_for_geom=dw_n,
            weight_context=w_ctx_n,
        )
        ev_n["num_examples_N"] = n_val
        ev_n["num_tokens_M"] = t_act_n["num_tokens_M"]
        ev_n["wall_time_sec"] = analytic_sec
        sample_efficiency_sweep[f"N_{n_val}"] = _with_rec(ev_n)

    # ------------------------------------------------------------------
    # Phase C: Multi-Layer Independent vs. Sequential Updates across [L16, L20, L24] down_proj
    # ------------------------------------------------------------------
    phase_c_multilayer = {}
    ml_layers = [16, 20, 24]

    # C1. Independent updates (each layer tries to supply 1/3 or 1.0 of its own base-to-teacher residual shift)
    indep_updates_full = []
    indep_updates_scaled = []
    for l_i in ml_layers:
        t_act_l = collect_module_activations_for_examples(
            model,
            tokenizer,
            sys_prompt,
            primary_train,
            layer_idx=l_i,
            module_name="down_proj",
            span_mode="all_question_and_answer",
        )
        Xl, Dl = t_act_l["X"], t_act_l["D_res"]
        me_l = float(torch.trace(torch.matmul(Xl, Xl.T)).item() / Xl.shape[0])
        dw_l = solve_ridge_dual(Xl, Dl, lam=2.0 * me_l)
        indep_updates_full.append((l_i, "down_proj", dw_l))
        indep_updates_scaled.append((l_i, "down_proj", (1.0 / len(ml_layers)) * dw_l))

    for c_label, upd_list in [
        ("multilayer_independent_unscaled_L16_20_24", indep_updates_full),
        ("multilayer_independent_third_scaled_L16_20_24", indep_updates_scaled),
    ]:
        w_ctx = AnalyticalWeightContext(model, upd_list)
        ev = evaluate_consolidated_model(
            model,
            tokenizer,
            sys_prompt,
            test_examples,
            control_kl_items,
            score_fn,
            max_new_tokens,
            eval_layer=24,
            eval_module="down_proj",
            train_act_data=train_L24_down,
            heldout_act_data=heldout_L24_down,
            delta_w_for_geom=upd_list[-1][2],
            weight_context=w_ctx,
        )
        phase_c_multilayer[c_label] = _with_rec(ev)

    # C2. Sequential Analytical Updates (recomputing student activations & remaining shift after each layer!)
    seq_updates: list[tuple[int, str, torch.Tensor]] = []
    for step_idx, l_i in enumerate(ml_layers):
        # Apply upstream updates accumulated so far while collecting activations at layer l_i
        with AnalyticalWeightContext(model, seq_updates):
            t_act_seq = collect_module_activations_for_examples(
                model,
                tokenizer,
                sys_prompt,
                primary_train,
                layer_idx=l_i,
                module_name="down_proj",
                span_mode="all_question_and_answer",
            )
        Xl = t_act_seq["X"]
        # Progressive target fraction: L16 takes 0.4, L20 takes 0.6 of remaining, L24 takes 1.0 of remaining
        frac = [0.4, 0.65, 1.0][step_idx]
        Dl = frac * t_act_seq["D_res"]
        me_l = float(torch.trace(torch.matmul(Xl, Xl.T)).item() / Xl.shape[0])
        dw_seq = solve_ridge_dual(Xl, Dl, lam=2.0 * me_l)
        seq_updates.append((l_i, "down_proj", dw_seq))

    w_ctx_seq = AnalyticalWeightContext(model, seq_updates)
    ev_seq = evaluate_consolidated_model(
        model,
        tokenizer,
        sys_prompt,
        test_examples,
        control_kl_items,
        score_fn,
        max_new_tokens,
        eval_layer=24,
        eval_module="down_proj",
        train_act_data=train_L24_down,
        heldout_act_data=heldout_L24_down,
        delta_w_for_geom=seq_updates[-1][2],
        weight_context=w_ctx_seq,
    )
    phase_c_multilayer["multilayer_sequential_recomputed_L16_20_24"] = _with_rec(ev_seq)

    # ------------------------------------------------------------------
    # Phase D: Rank-Constrained Analytical Updates (RRR vs Naive SVD) & Singular Spectra
    # ------------------------------------------------------------------
    t_act_full = collect_module_activations_for_examples(
        model,
        tokenizer,
        sys_prompt,
        primary_train,
        layer_idx=24,
        module_name="down_proj",
        span_mode="all_question_and_answer",
    )
    Xf, Df = t_act_full["X"], t_act_full["D_res"]
    me_f = float(torch.trace(torch.matmul(Xf, Xf.T)).item() / Xf.shape[0])
    lam_f = 1.0 * me_f

    rrr_pack = solve_reduced_rank_ridge(Xf, Df, lam=lam_f, rank=32, X_general=Xg_L24_down, alpha=1.0)
    dw_unconstrained = rrr_pack["delta_w_full"]

    sv_X = torch.linalg.svdvals(Xf.to(device=device, dtype=torch.float32)).cpu()
    sv_D = torch.linalg.svdvals(Df.to(device=device, dtype=torch.float32)).cpu()
    sv_DW = rrr_pack["unconstrained_singular_values"]

    def _spectrum_summary(s_vals: torch.Tensor) -> dict:
        e = s_vals.pow(2)
        tot = e.sum().clamp(min=1e-12)
        cum = torch.cumsum(e, dim=0) / tot
        return {
            "effective_rank": round(effective_rank(s_vals), 2),
            "top1_energy_pct": round(float(cum[0].item() * 100.0), 2),
            "top4_energy_pct": round(float(cum[min(3, len(cum) - 1)].item() * 100.0), 2),
            "top8_energy_pct": round(float(cum[min(7, len(cum) - 1)].item() * 100.0), 2),
            "top16_energy_pct": round(float(cum[min(15, len(cum) - 1)].item() * 100.0), 2),
            "top16_singular_values": [round(float(x), 4) for x in s_vals[:16].tolist()],
        }

    spectra_summary = {
        "student_input_X_spectrum": _spectrum_summary(sv_X),
        "teacher_target_shift_D_spectrum": _spectrum_summary(sv_D),
        "unconstrained_delta_w_spectrum": _spectrum_summary(sv_DW),
    }

    phase_d_ranks = {}
    for r_val in [1, 4, 8, 16]:
        r_sol = solve_reduced_rank_ridge(Xf, Df, lam=lam_f, rank=r_val, X_general=Xg_L24_down, alpha=1.0)
        for kind_label, dw_cand in [("rrr", r_sol["delta_w_rrr"]), ("naive_svd", r_sol["delta_w_naive_svd"])]:
            w_ctx_r = AnalyticalWeightContext(model, [(24, "down_proj", dw_cand)])
            ev_r = evaluate_consolidated_model(
                model,
                tokenizer,
                sys_prompt,
                test_examples,
                control_kl_items,
                score_fn,
                max_new_tokens,
                eval_layer=24,
                eval_module="down_proj",
                train_act_data=t_act_full,
                heldout_act_data=heldout_L24_down,
                delta_w_for_geom=dw_cand,
                weight_context=w_ctx_r,
            )
            ev_r["rank"] = r_val
            ev_r["method"] = kind_label
            phase_d_ranks[f"rank_{r_val}_{kind_label}"] = _with_rec(ev_r)

    # Add unconstrained full-rank to phase_d_ranks
    w_ctx_full = AnalyticalWeightContext(model, [(24, "down_proj", dw_unconstrained)])
    ev_full = evaluate_consolidated_model(
        model,
        tokenizer,
        sys_prompt,
        test_examples,
        control_kl_items,
        score_fn,
        max_new_tokens,
        eval_layer=24,
        eval_module="down_proj",
        train_act_data=t_act_full,
        heldout_act_data=heldout_L24_down,
        delta_w_for_geom=dw_unconstrained,
        weight_context=w_ctx_full,
    )
    ev_full["rank"] = int(min(Xf.shape))
    ev_full["method"] = "unconstrained"
    phase_d_ranks["unconstrained_full_rank"] = _with_rec(ev_full)

    # ------------------------------------------------------------------
    # Phase E: Matched Gradient-Descent Baselines & Analytical Warm-Start + GD
    # All restricted to the exact same module (`L24 down_proj`, rank=8, primary_train)
    # ------------------------------------------------------------------
    phase_e_baselines = {
        "analytical_rank8_only_0_backward_passes": copy.deepcopy(phase_d_ranks["rank_8_rrr"]),
        "analytical_unconstrained_only_0_backward_passes": copy.deepcopy(phase_d_ranks["unconstrained_full_rank"]),
    }

    r8_init = solve_reduced_rank_ridge(Xf, Df, lam=lam_f, rank=8, X_general=Xg_L24_down, alpha=1.0)["delta_w_rrr"]

    for base_name, gd_mode, epochs, init_dw in [
        ("gd_sft_same_module_rank8_8ep", "sft_same_module", 8, None),
        ("gd_pure_rep_align_same_module_rank8_8ep", "pure_rep_align_same_module", 8, None),
        ("gd_hybrid_rep_align_same_module_rank8_8ep", "hybrid_rep_align_same_module", 8, None),
        ("analytical_warmstart_plus_gd_hybrid_2ep", "analytical_warmstart_hybrid", 2, r8_init),
        ("analytical_warmstart_plus_gd_hybrid_5ep", "analytical_warmstart_hybrid", 5, r8_init),
    ]:
        dw_gd, gd_sec = run_matched_gd_baseline(
            model,
            tokenizer,
            sys_prompt,
            primary_train,
            layer_idx=24,
            module_name="down_proj",
            rank=8,
            gd_mode=gd_mode,
            epochs=epochs,
            lr=2.5e-4,
            init_delta_w=init_dw,
        )
        w_ctx_gd = AnalyticalWeightContext(model, [(24, "down_proj", dw_gd)])
        ev_gd = evaluate_consolidated_model(
            model,
            tokenizer,
            sys_prompt,
            test_examples,
            control_kl_items,
            score_fn,
            max_new_tokens,
            eval_layer=24,
            eval_module="down_proj",
            train_act_data=t_act_full,
            heldout_act_data=heldout_L24_down,
            delta_w_for_geom=dw_gd,
            weight_context=w_ctx_gd,
        )
        ev_gd["wall_time_sec"] = gd_sec
        ev_gd["epochs"] = epochs
        ev_gd["backward_passes"] = epochs * len(primary_train)
        phase_e_baselines[base_name] = _with_rec(ev_gd)

    return {
        "testbed": testbed_key,
        "label": label,
        "primary_N": primary_n,
        "num_test_examples": len(test_examples),
        "base_score": base_score,
        "teacher_score_non_hindsight": teacher_score,
        "teacher_over_base_gap": teacher_gap,
        "phase_ab_module_and_target_comparison": phase_ab_module_target_comparison,
        "state_vs_trajectory_token_regimes": state_vs_trajectory_regimes,
        "lambda_regularization_sweep": lambda_sweep,
        "general_knowledge_anchoring_sweep": general_anchoring_sweep,
        "sample_efficiency_sweep": sample_efficiency_sweep,
        "phase_c_multilayer_consolidation": phase_c_multilayer,
        "phase_d_rank_constrained_and_spectra": {
            "spectra": spectra_summary,
            "ranks": phase_d_ranks,
        },
        "phase_e_matched_gd_and_warmstart": phase_e_baselines,
    }
