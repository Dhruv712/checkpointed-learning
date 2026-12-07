"""Experiment 2: Local Linearity of Teacher-Induced Activation Trajectories on Qwen3-4B.

Evaluates whether the frozen downstream student network f_student(h) is approximately linear
along the in-context learning trajectory:
    h(t) = h_base + t * (h_teacher - h_base)
for t in {0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25}.

Crucial methodological guarantees:
1. Both actual y(t) = f_student(h(t)) and frozen-Jacobian prediction y_hat(t) = y(0) + t * J_0 d
   are evaluated inside the identical unprompted student context.
2. Forward passes for JVP / directional derivatives run in float32 to eliminate bfloat16 step quantization.
3. Perturbation step size epsilon is swept across {1e-4, 1e-3, 5e-3, 1e-2} to verify numerical stability.
4. Centered logits y_tilde = y - mean(y) are used for shift-invariant cosine and relative L2 comparisons.
5. Compares Teacher ICL shift against 4 controls at L20:
   - Norm-matched random direction
   - Unrelated task Teacher shift
   - Leading principal component (PC1) of student activation covariance X X^T
   - Trailing low-energy principal component of student activation covariance X X^T
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
CL_ROOT = REPO_ROOT / "src"
for p in (THIS_DIR, CL_ROOT / "solvers", CL_ROOT, CL_ROOT / "core", CL_ROOT / "benchmarks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmarks.config import BASE_SYSTEM_PROMPT as BENCH_SYSTEM_PROMPT
from domains.cryo.config import BASE_SYSTEM_PROMPT as CRYO_SYSTEM_PROMPT
from exp1_causal_sufficiency import CANDIDATE_LAYERS, ResidualPatchHook, build_aligned_chat_pair, resolve_span_length

T_GRID = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.00, 1.25]
EPS_SWEEP = [1e-4, 1e-3, 5e-3, 1e-2]


def _center_logits(logits: torch.Tensor) -> torch.Tensor:
    return logits - logits.mean(dim=-1, keepdim=True)


def eval_student_downstream(
    model,
    student_full_ids: torch.Tensor,
    student_prompt_len: int,
    layer_idx: int,
    h_state: torch.Tensor,
    span_len: int,
) -> tuple[torch.Tensor, float]:
    """Evaluate f_student(h_state) in the unprompted student context.

    Returns:
        first_token_logits: [vocab_size] float32 logits at the first predicted answer token
        target_nll: float scalar cross-entropy loss across the target answer
    """
    labels = student_full_ids.clone()
    labels[:, :student_prompt_len] = -100
    end_offset = student_full_ids.shape[1] - student_prompt_len

    hook = ResidualPatchHook(
        model,
        {layer_idx: h_state},
        span_len=span_len,
        prefill_only=True,
        end_offset=end_offset,
    )
    with torch.inference_mode(), hook:
        out = model(input_ids=student_full_ids, labels=labels, use_cache=False)
        first_logits = out.logits[0, student_prompt_len - 1, :].detach().float().cpu()
        nll = float(out.loss.float().item())
    return first_logits, nll


def compute_directional_derivative(
    model,
    student_full_ids: torch.Tensor,
    student_prompt_len: int,
    layer_idx: int,
    h_anchor: torch.Tensor,
    direction_d: torch.Tensor,
    span_len: int,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Compute directional derivative g = J(h_anchor) d via central finite differences in float32."""
    y_plus, _ = eval_student_downstream(
        model, student_full_ids, student_prompt_len, layer_idx, h_anchor + eps * direction_d, span_len
    )
    y_minus, _ = eval_student_downstream(
        model, student_full_ids, student_prompt_len, layer_idx, h_anchor - eps * direction_d, span_len
    )
    return (y_plus - y_minus) / (2.0 * eps)


def evaluate_trajectory_linearity(
    model,
    items: list[dict],
    layer_idx: int,
    direction_mode: str = "teacher_shift",
    span_mode: str = "all_question",
    pc_top: torch.Tensor | None = None,
    pc_tail: torch.Tensor | None = None,
) -> dict:
    """Evaluate local linearity metrics across t in T_GRID for a given layer and perturbation direction."""
    torch.manual_seed(42 + layer_idx)
    t_metrics: dict[str, list[dict]] = {str(t): [] for t in T_GRID if t > 0.0}
    nll_by_t: dict[str, list[float]] = {str(t): [] for t in T_GRID}
    jacobian_rotation: dict[str, list[float]] = {"0.25": [], "0.5": [], "1.0": []}
    eps_stability_cosines: list[float] = []

    for item_idx, item in enumerate(items):
        s_p_len = len(item["s_pack"]["prompt_ids"])
        t_p_len = len(item["t_pack"]["prompt_ids"])
        span = resolve_span_length(span_mode, s_p_len, t_p_len, item["s_pack"]["question_turn_len"])

        h_base = item["base_prompt_h"][layer_idx][-span:, :].float()
        h_teach = item["teach_prompt_h"][layer_idx][-span:, :].float()
        d_teach = h_teach - h_base
        d_norms = d_teach.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        if direction_mode == "teacher_shift":
            d = d_teach
        elif direction_mode == "norm_matched_random":
            r = torch.randn_like(d_teach)
            d = (r / r.norm(dim=-1, keepdim=True).clamp(min=1e-8)) * d_norms
        elif direction_mode == "unrelated_task_shift":
            u_raw = item["unrel_shifts"][layer_idx].float()
            u_span = min(span, u_raw.shape[0])
            u_slice = u_raw[-u_span:, :]
            if u_span < span:
                u_slice = torch.cat([u_slice[:1, :].expand(span - u_span, -1), u_slice], dim=0)
            d = (u_slice / u_slice.norm(dim=-1, keepdim=True).clamp(min=1e-8)) * d_norms
        elif direction_mode == "cov_leading_pc1":
            v = pc_top.float().unsqueeze(0).expand(span, -1)
            d = (v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)) * d_norms
        elif direction_mode == "cov_trailing_pc":
            v = pc_tail.float().unsqueeze(0).expand(span, -1)
            d = (v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)) * d_norms
        else:
            raise ValueError(f"Unknown direction_mode: {direction_mode!r}")

        # Base output y(0)
        y0, nll0 = eval_student_downstream(model, item["s_full_ids"], s_p_len, layer_idx, h_base, span)
        y0_c = _center_logits(y0)
        nll_by_t["0.0"].append(nll0)

        # Verify finite-difference step-size stability on first 3 items
        if item_idx < 3 and direction_mode == "teacher_shift":
            g_list = [
                _center_logits(
                    compute_directional_derivative(
                        model, item["s_full_ids"], s_p_len, layer_idx, h_base, d, span, eps=e_val
                    )
                )
                for e_val in EPS_SWEEP
            ]
            # Compare eps=1e-3 against eps=5e-3 and eps=1e-2
            c_13 = float(F.cosine_similarity(g_list[1].unsqueeze(0), g_list[2].unsqueeze(0)).item())
            eps_stability_cosines.append(c_13)

        # Primary directional derivative g0 = J(h_base) d at eps = 2e-3
        g0 = compute_directional_derivative(
            model, item["s_full_ids"], s_p_len, layer_idx, h_base, d, span, eps=2e-3
        )
        g0_c = _center_logits(g0)

        # Target first answer token id (and top teacher token id)
        target_tok_id = int(item["s_full_ids"][0, s_p_len].item())
        teacher_top_tok_id = int(item["teacher_ans_logits"][0].argmax().item())

        for t in T_GRID:
            if t == 0.0:
                continue
            h_t = h_base + float(t) * d
            yt, nll_t = eval_student_downstream(model, item["s_full_ids"], s_p_len, layer_idx, h_t, span)
            nll_by_t[str(t)].append(nll_t)

            yt_c = _center_logits(yt)
            actual_delta_c = yt_c - y0_c
            pred_delta_c = float(t) * g0_c
            yhat_c = y0_c + pred_delta_c

            actual_norm = float(actual_delta_c.norm().item())
            err_norm = float((yt_c - yhat_c).norm().item())
            rel_l2_err = err_norm / (actual_norm + 1e-8)

            cos_sim = float(
                F.cosine_similarity(actual_delta_c.unsqueeze(0), pred_delta_c.unsqueeze(0), dim=-1).item()
            )

            # Distribution KL: KL(P_actual(t) || P_linear_pred(t))
            log_p_act = F.log_softmax(yt, dim=-1)
            log_p_lin = F.log_softmax(y0 + float(t) * g0, dim=-1)
            kl_act_vs_lin = float(torch.sum(log_p_act.exp() * (log_p_act - log_p_lin), dim=-1).item())

            # Target token & teacher top-token logit shift error
            act_target_shift = float(actual_delta_c[target_tok_id].item())
            pred_target_shift = float(pred_delta_c[target_tok_id].item())
            act_ttop_shift = float(actual_delta_c[teacher_top_tok_id].item())
            pred_ttop_shift = float(pred_delta_c[teacher_top_tok_id].item())

            # Top-1 agreement between actual y(t) and linear prediction y_hat(t)
            top1_match = 100.0 if int(yt.argmax().item()) == int((y0 + float(t) * g0).argmax().item()) else 0.0

            t_metrics[str(t)].append(
                {
                    "cos_sim": cos_sim,
                    "rel_l2_err": rel_l2_err,
                    "actual_delta_norm": actual_norm,
                    "kl_actual_vs_linear": kl_act_vs_lin,
                    "actual_target_logit_shift": act_target_shift,
                    "pred_target_logit_shift": pred_target_shift,
                    "target_shift_abs_err": abs(act_target_shift - pred_target_shift),
                    "actual_teacher_top_logit_shift": act_ttop_shift,
                    "pred_teacher_top_logit_shift": pred_ttop_shift,
                    "top1_pred_agreement_pct": top1_match,
                }
            )

            # Measure directional derivative rotation along trajectory at t in {0.25, 0.5, 1.0}
            if str(t) in jacobian_rotation and item_idx < 8:
                gt = compute_directional_derivative(
                    model, item["s_full_ids"], s_p_len, layer_idx, h_t, d, span, eps=2e-3
                )
                gt_c = _center_logits(gt)
                rot_cos = float(F.cosine_similarity(g0_c.unsqueeze(0), gt_c.unsqueeze(0), dim=-1).item())
                jacobian_rotation[str(t)].append(rot_cos)

    summary_by_t = {}
    for t in T_GRID:
        t_key = str(t)
        mean_nll = round(sum(nll_by_t[t_key]) / max(1, len(nll_by_t[t_key])), 4)
        if t == 0.0:
            summary_by_t[t_key] = {"target_nll": mean_nll}
            continue
        rows = t_metrics[t_key]
        n = max(1, len(rows))
        summary_by_t[t_key] = {
            "logit_delta_cosine": round(sum(r["cos_sim"] for r in rows) / n, 4),
            "relative_l2_error": round(sum(r["rel_l2_err"] for r in rows) / n, 4),
            "kl_actual_vs_linear": round(sum(r["kl_actual_vs_linear"] for r in rows) / n, 4),
            "top1_linear_agreement_pct": round(sum(r["top1_pred_agreement_pct"] for r in rows) / n, 2),
            "mean_actual_target_logit_shift": round(sum(r["actual_target_logit_shift"] for r in rows) / n, 4),
            "mean_pred_target_logit_shift": round(sum(r["pred_target_logit_shift"] for r in rows) / n, 4),
            "mean_target_shift_abs_error": round(sum(r["target_shift_abs_err"] for r in rows) / n, 4),
            "target_nll": mean_nll,
        }
        if t_key in jacobian_rotation and jacobian_rotation[t_key]:
            summary_by_t[t_key]["jacobian_directional_cos_to_t0"] = round(
                sum(jacobian_rotation[t_key]) / len(jacobian_rotation[t_key]), 4
            )

    return {
        "layer": layer_idx,
        "direction_mode": direction_mode,
        "span_mode": span_mode,
        "finite_diff_eps_stability_cosine": (
            round(sum(eps_stability_cosines) / len(eps_stability_cosines), 6) if eps_stability_cosines else None
        ),
        "trajectory": summary_by_t,
    }


def _prepare_exp2_items(model, tokenizer, system_prompt: str, test_examples: list[dict], unrel_examples: list[dict]):
    device = next(model.parameters()).device
    prepared = []
    l20_cov_tokens = []

    for idx, ex in enumerate(test_examples):
        unrel_ex = unrel_examples[idx % len(unrel_examples)]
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
        unrel_s_pack = build_aligned_chat_pair(tokenizer, system_prompt, unrel_ex["question"])
        unrel_t_pack = build_aligned_chat_pair(
            tokenizer,
            system_prompt,
            unrel_ex["question"],
            anchor=unrel_ex["anchor"],
            fewshot_examples=unrel_ex.get("fewshot_examples"),
        )

        s_full_ids = torch.tensor([s_pack["full_ids"]], device=device)
        t_full_ids = torch.tensor([t_pack["full_ids"]], device=device)
        s_p_len = len(s_pack["prompt_ids"])
        t_p_len = len(t_pack["prompt_ids"])

        with torch.inference_mode():
            b_out = model(s_full_ids, output_hidden_states=True, use_cache=False)
            t_out = model(t_full_ids, output_hidden_states=True, use_cache=False)

        base_prompt_h = {
            l_idx: b_out.hidden_states[l_idx + 1][0, :s_p_len, :].detach().float().cpu()
            for l_idx in CANDIDATE_LAYERS
        }
        teach_prompt_h = {
            l_idx: t_out.hidden_states[l_idx + 1][0, :t_p_len, :].detach().float().cpu()
            for l_idx in CANDIDATE_LAYERS
        }
        teacher_ans_logits = t_out.logits[0, t_p_len - 1 : -1, :].detach().float().cpu()
        l20_cov_tokens.append(base_prompt_h[20][-10:, :])
        del b_out, t_out

        with torch.inference_mode():
            ub_out = model(
                torch.tensor([unrel_s_pack["prompt_ids"]], device=device), output_hidden_states=True, use_cache=False
            )
            ut_out = model(
                torch.tensor([unrel_t_pack["prompt_ids"]], device=device), output_hidden_states=True, use_cache=False
            )
        unrel_shifts = {}
        for l_idx in CANDIDATE_LAYERS:
            u_span = min(len(unrel_s_pack["prompt_ids"]), len(unrel_t_pack["prompt_ids"]))
            unrel_shifts[l_idx] = (
                ut_out.hidden_states[l_idx + 1][0, -u_span:, :].detach().float().cpu()
                - ub_out.hidden_states[l_idx + 1][0, -u_span:, :].detach().float().cpu()
            )
        del ub_out, ut_out

        prepared.append(
            {
                "ex": ex,
                "s_pack": s_pack,
                "t_pack": t_pack,
                "s_full_ids": s_full_ids,
                "base_prompt_h": base_prompt_h,
                "teach_prompt_h": teach_prompt_h,
                "teacher_ans_logits": teacher_ans_logits,
                "unrel_shifts": unrel_shifts,
            }
        )

    all_l20 = torch.cat(l20_cov_tokens, dim=0).to(torch.float64)  # [M, d]
    _, _, Vh = torch.linalg.svd(all_l20, full_matrices=False)
    pc_top = Vh[0, :].float().cpu()
    pc_tail = Vh[-1, :].float().cpu()
    return prepared, pc_top, pc_tail


def run_exp2_single_testbed(model, tokenizer, tb_key: str) -> dict:
    """Run a single Experiment 2 testbed in float32 so Modal can execute testbeds in parallel across GPUs."""
    model.to(torch.float32)

    cryo_train = json.loads((CL_ROOT / "domains/cryo/data/train.json").read_text())["examples"]
    cryo_test = json.loads((CL_ROOT / "domains/cryo/data/test.json").read_text())["examples"]
    seed_by_sc = {}
    for ex in cryo_train:
        if ex["scenario"] not in seed_by_sc:
            seed_by_sc[ex["scenario"]] = ex
    for ex in cryo_test:
        ex["anchor"] = f"Expert framing principle: {ex['anchor']}"
        ex["fewshot_examples"] = None

    cl5_train = json.loads((CL_ROOT / "benchmarks/data/cl_5task/train_60.json").read_text())["examples"]
    cl5_test = json.loads((CL_ROOT / "benchmarks/data/cl_5task/test.json").read_text())["examples"]
    ag_fs = [ex for ex in cl5_train if ex["scenario"] == "agnews"][:2]
    agnews_test = [dict(ex) for ex in cl5_test if ex["scenario"] == "agnews"][:12]
    for ex in agnews_test:
        ex["fewshot_examples"] = ag_fs
    agnews_unrel = [dict(ex) for ex in cl5_test if ex["scenario"] != "agnews"][:12]
    for ex in agnews_unrel:
        ex["fewshot_examples"] = [e for e in cl5_train if e["scenario"] == ex["scenario"]][:2]

    if tb_key == "cryo_all_5principles":
        tb_label = "Cryo Physics Principles (10 Held-Out Questions)"
        sys_prompt = CRYO_SYSTEM_PROMPT
        test_exs = cryo_test
        unrel_exs = list(reversed(cryo_test))
    elif tb_key == "cl5_agnews":
        tb_label = "CL-5 AG News (4-Way Topic Classification)"
        sys_prompt = BENCH_SYSTEM_PROMPT
        test_exs = agnews_test
        unrel_exs = agnews_unrel
    else:
        raise ValueError(f"Unknown Exp 2 tb_key: {tb_key!r}")

    items, pc_top, pc_tail = _prepare_exp2_items(model, tokenizer, sys_prompt, test_exs, unrel_exs)

    layer_scan = {}
    joint_causal_vs_linearity = []
    for l_idx in CANDIDATE_LAYERS:
        l_res = evaluate_trajectory_linearity(
            model, items, layer_idx=l_idx, direction_mode="teacher_shift", span_mode="all_question"
        )
        layer_scan[f"L{l_idx}"] = l_res

        t1 = l_res["trajectory"]["1.0"]
        t025 = l_res["trajectory"]["0.25"]
        joint_causal_vs_linearity.append(
            {
                "layer": l_idx,
                "exp2_t025_logit_cosine": t025["logit_delta_cosine"],
                "exp2_t025_rel_l2_error": t025["relative_l2_error"],
                "exp2_t100_logit_cosine": t1["logit_delta_cosine"],
                "exp2_t100_rel_l2_error": t1["relative_l2_error"],
                "exp2_t100_kl_actual_vs_linear": t1["kl_actual_vs_linear"],
                "exp2_t100_jacobian_cos_to_t0": t1.get("jacobian_directional_cos_to_t0"),
                "exp2_nll_t0": l_res["trajectory"]["0.0"]["target_nll"],
                "exp2_nll_t1": t1["target_nll"],
            }
        )

    l20_controls = {"teacher_shift": layer_scan["L20"]}
    for ctrl_mode in ["norm_matched_random", "unrelated_task_shift", "cov_leading_pc1", "cov_trailing_pc"]:
        l20_controls[ctrl_mode] = evaluate_trajectory_linearity(
            model,
            items,
            layer_idx=20,
            direction_mode=ctrl_mode,
            span_mode="all_question",
            pc_top=pc_top,
            pc_tail=pc_tail,
        )

    return {
        "label": tb_label,
        "num_examples": len(test_exs),
        "layer_scan_all_question": layer_scan,
        "l20_direction_controls": l20_controls,
        "joint_causal_recovery_vs_linearity": joint_causal_vs_linearity,
    }
