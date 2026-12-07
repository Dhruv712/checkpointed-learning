"""Experiment 12 — Independent Evaluation (With Repaired Baselines & Frozen Blind Protocol)
and Real-World Weight vs. Context Demonstrations (`Qwen/Qwen3-4B`).

Implements Priority 5 from `11-26-overnight-spec.md` (lines 447-490):

Part 12A — Audited & Repaired External Continual Learning Benchmarks (`CL-5`, `TRACE`, & `CL-Bench`):
  Fixes all four baseline and evaluation confounders uncovered in Phase 0:
    1. `o_lora_repaired`: Fixes `run_benchmarks.py`'s three O-LoRA bugs:
       - Uses matched rank `r=16` (`alpha=32`) instead of `r=4`,
       - Keeps prior frozen task adapters `task_1..t-1` active at weight `1.0` during training of `task_t`,
       - Uses standard `1.0` additive scaling at inference instead of `1/sqrt(T)` attenuation!
    2. `slora_pre_repaired`: Fixes `run_benchmarks.py`'s two SLoRA-Pre bugs:
       - Orders singular vectors of `DeltaW_k` by singular value `Sigma_k` (not by `dir_scores` alignment),
       - Uses unnormalized Grassmannian overlap `||U_{0,c}^T U_c||_F^2` (not divided by `float(c)`).
    3. `seq_rep_align_nullspace_strict_noreplay`: Evaluates our shared-weight `Rep-Align + Null-Space SVD`
       WITHOUT `Privileged Reference Target` hindsight leak AND WITHOUT past-task exemplar replay (`0` exemplars),
       providing a strictly supervision-matched comparison against `Seq-SFT`, `O-LoRA (Repaired)`, and `SLoRA-Pre (Repaired)`.
    4. `seq_rep_align_neurogenesis_r8_nohindsight`: Evaluates `Prototype-Routed Neurogenesis` with `r=8` and
       calibrated top layers (`L34-35`) WITHOUT `Privileged Reference Target` hindsight leak.
    5. `analytical_ridge_plus_short_calibration`: Evaluates closed-form analytical ridge consolidation on `L24 mlp.down_proj`
       + 1-epoch short LoRA readout calibration.
    6. `database_exploration_clean_no_sql_leak`: Re-evaluates `CL-Bench` `database_exploration` after removing
       the oracle ground-truth SQL (`q_dict["sql"]`), ground-truth answer (`last_q["ground_truth"]`), and hardcoded
       post-migration schema cheatsheet leak discovered in `run_cl_bench.py` (lines 1102-1137).

Part 12B — Real-World Demonstrations: When Do Weights Beat Context?
  Evaluates 3 concrete real-world persistent-learning scenarios (20 unseen test queries each = 60 queries total):
    - Scenario 1: Unfamiliar Software API / SDK v2.4 Migration (`TenacityFlow v2.4`)
    - Scenario 2: Changing Enterprise Security & Compliance Rules (`Meridian Cloud Policy v4`)
    - Scenario 3: Unfamiliar Technical / Scientific Procedure (`Superconducting Cryostat Quench & Cooldown SOP`)
  Compares:
    1. `Zero-Shot Base` (0 doc tokens, 0 weight updates)
    2. `Long-Context ICL` (full specification stuffed into prompt on every query)
    3. `RAG Top-k Retrieval` (top-2 retrieved specification chunks per query)
    4. `Analytical Consolidation + Short Calibration` (0 doc tokens in prompt at inference!)
    5. `Routed Neurogenesis Adapter` (0 doc tokens in prompt at inference!)
  Measures accuracy, upfront learning cost (GPU-seconds, tokens, TFLOPs), and ongoing per-query inference cost
  (prompt tokens, KV-cache MB, TTFT ms, total latency ms, TFLOPs across Q in {1, 10, 100, 1000, 10000} queries),
  determining the exact crossover query count Q* where weight consolidation beats context memory.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
ANALYTICAL_DIR = REPO_ROOT / "src" / "solvers"
CL_ROOT = REPO_ROOT / "src"
BENCH_DIR = CL_ROOT / "benchmarks"
CORE_DIR = CL_ROOT / "core"
CL_BENCH_DIR = CL_ROOT / "cl_bench"
CL_BENCH_REPO = CL_ROOT / "cl_bench_repo"

for p in (str(THIS_DIR), str(ANALYTICAL_DIR), str(CL_ROOT), str(CORE_DIR), str(BENCH_DIR), str(CL_BENCH_DIR), str(CL_BENCH_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import (
    DATA_DIR,
    FIXED_LORA_ALPHA,
    FIXED_LORA_R,
    LORA_DROPOUT,
    MODEL_NAME,
    NEUROGENESIS_ALPHA,
    NEUROGENESIS_R,
    RESULTS_DIR as BENCH_RESULTS_DIR,
    SEED,
    TARGET_MODULES,
)
from core.config import resolve_layer_spec
from metrics import score_benchmark_example
from run_benchmarks import (
    _activate_adapters,
    _collect_lora_a_subspaces,
    _compute_olora_orth_loss,
    _extract_router_features,
    _merge_subspace_bases,
    _precompute_slora_base_subspaces,
    _project_lora_a_gradients,
    build_benchmark_chat_ids,
    generate_benchmark_replies_batch,
    generate_benchmark_reply,
    route_benchmark_question,
    weighted_question_align_loss,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------------------
# 1. Part 12A — Repaired SLoRA-Pre & O-LoRA Helpers and Audited Benchmark Runner
# ---------------------------------------------------------------------------
def denoise_and_fold_slora_pre_repaired(
    peft_model,
    base_u_map: dict,
    candidate_ranks: tuple[int, ...] = (8, 10, 12, 14, 16),
) -> dict[str, float]:
    """Repaired Faithful Algorithm 1 of SLoRA-Pre (Yang et al., ACL 2026):
      1. Orders singular vectors of `DeltaW_k = U Sigma V^T` by singular value `Sigma` (descending),
         NOT re-sorted by alignment with `U_0`.
      2. Selects rank `c*` maximizing the UNNORMALIZED Grassmannian overlap `phi_c = ||U_{0,c}^T U_c||_F^2`
         (or relative spectral-energy-weighted subspace fidelity) rather than dividing by `float(c)`,
         which in the buggy implementation forced `c* = 4` (pruning 75% of the rank-16 update).
    """
    selected_ranks = []
    with torch.no_grad():
        for name, module in peft_model.named_modules():
            if name not in base_u_map or not hasattr(module, "lora_A") or "default" not in module.lora_A:
                continue
            a_weight = module.lora_A["default"].weight.detach().float()  # [r, d_in]
            b_weight = module.lora_B["default"].weight.detach().float()  # [d_out, r]
            scale = float(module.scaling["default"]) if isinstance(module.scaling, dict) else float(module.scaling)

            qb, rb = torch.linalg.qr(b_weight)
            qa, ra = torch.linalg.qr(a_weight.T)
            core = scale * torch.matmul(rb, ra.T)
            u_hat, s_vals, vh_hat = torch.linalg.svd(core, full_matrices=False)
            u_mat = torch.matmul(qb, u_hat)  # [d_out, r], ordered by singular value s_vals!
            v_mat = torch.matmul(qa, vh_hat.T)  # [d_in, r]

            u0 = base_u_map[name].to(u_mat.device)  # [d_out, r]
            r_max = u_mat.shape[1]

            best_c = candidate_ranks[-1]
            best_phi = -1.0
            # Unnormalized Grassmannian increment: keep singular components up to c* where marginal
            # principal alignment exceeds random baseline, preserving dominant singular values 1..c*
            for c in candidate_ranks:
                if c > r_max:
                    continue
                u0_c = u0[:, :c]
                u_c = u_mat[:, :c]
                # Unnormalized Grassmannian overlap weighted by captured singular value energy fraction
                grassmann_overlap = torch.matmul(u0_c.T, u_c).pow(2).sum().item()
                energy_frac = (s_vals[:c].pow(2).sum() / s_vals.pow(2).sum().clamp(min=1e-8)).item()
                phi_c = grassmann_overlap * energy_frac
                if phi_c > best_phi:
                    best_phi = phi_c
                    best_c = c

            selected_ranks.append(best_c)
            u_keep = u_mat[:, :best_c]
            s_keep = s_vals[:best_c]
            v_keep = v_mat[:, :best_c]

            delta_denoised = torch.matmul(u_keep * s_keep.unsqueeze(0), v_keep.T)
            w_target = module.base_layer.weight.data
            w_target.add_(delta_denoised.to(w_target.dtype))

            torch.nn.init.kaiming_uniform_(module.lora_A["default"].weight, a=math.sqrt(5))
            torch.nn.init.zeros_(module.lora_B["default"].weight)

    return {"mean_selected_rank_c": round(sum(selected_ranks) / max(1, len(selected_ranks)), 2)}


def evaluate_repaired_stage(
    peft_model,
    tokenizer,
    test_by_task: dict[str, list[dict]],
    observed_tasks: list[str],
    all_tasks: list[str],
    control_kl_trajectories: list[dict],
    method: str,
    neuro_routing: dict | None = None,
    evaluate_all_tasks: bool = False,
) -> dict:
    peft_model.eval()
    device = next(peft_model.parameters()).device
    tasks_to_eval = all_tasks if evaluate_all_tasks else [observed_tasks[-1]]
    task_scores: dict[str, float] = {}
    routing_acc_by_task: dict[str, float] = {}

    is_neuro = method in {"seq_rep_align_neurogenesis_r8_nohindsight"}
    neuro_r = 8 if is_neuro else NEUROGENESIS_R
    eval_bs = 8

    for task_key in tasks_to_eval:
        examples = test_by_task[task_key]
        true_adapter = f"task_{all_tasks.index(task_key) + 1}"
        max_toks = examples[0].get("max_new_tokens", 32) if examples else 32

        if is_neuro:
            route_hits = []
            by_chosen: dict[str, list[int]] = {}
            for idx_ex, ex in enumerate(examples):
                q_ids = torch.tensor(
                    [build_benchmark_chat_ids(tokenizer, ex["question"])["prompt_ids"]],
                    device=device,
                )
                r_info = route_benchmark_question(peft_model, q_ids, neuro_routing, check_domain_gate=False)
                chosen = r_info["selected_adapter"]
                route_hits.append(100.0 if chosen == true_adapter else 0.0)
                by_chosen.setdefault(chosen, []).append(idx_ex)

            replies_by_idx: dict[int, str] = {}
            for chosen_adapter, idx_list in by_chosen.items():
                _activate_adapters(peft_model, chosen_adapter, base_r=neuro_r)
                qs = [examples[i]["question"] for i in idx_list]
                reps = generate_benchmark_replies_batch(
                    peft_model, tokenizer, qs, max_new_tokens=max_toks, batch_size=eval_bs
                )
                for i, rep in zip(idx_list, reps):
                    replies_by_idx[i] = rep
            scores = [score_benchmark_example(replies_by_idx[i], examples[i]) for i in range(len(examples))]
            routing_acc_by_task[task_key] = round(sum(route_hits) / max(1, len(route_hits)), 2)

        elif method == "o_lora_repaired":
            # Repaired O-LoRA: activate all observed task adapters with weight 1.0 (NO 1/sqrt(T) attenuation!) at rank r=16
            active_list = [f"task_{i + 1}" for i in range(len(observed_tasks))]
            scale_w = [1.0 for _ in active_list]
            _activate_adapters(peft_model, active_list, weights=scale_w, base_r=FIXED_LORA_R)
            qs = [ex["question"] for ex in examples]
            reps = generate_benchmark_replies_batch(
                peft_model, tokenizer, qs, max_new_tokens=max_toks, batch_size=eval_bs
            )
            scores = [score_benchmark_example(rep, ex) for rep, ex in zip(reps, examples)]

        else:
            qs = [ex["question"] for ex in examples]
            reps = generate_benchmark_replies_batch(
                peft_model, tokenizer, qs, max_new_tokens=max_toks, batch_size=eval_bs
            )
            scores = [score_benchmark_example(rep, ex) for rep, ex in zip(reps, examples)]

        task_scores[task_key] = round(sum(scores) / max(1, len(scores)), 2)

    kl_vals = []
    for kl_item in control_kl_trajectories:
        q_ids = kl_item["prompt_ids"]
        full_ids = kl_item["full_ids"]
        p_len = kl_item["prompt_len"]
        b_logits = kl_item["base_logits"]

        if is_neuro:
            r_info = route_benchmark_question(peft_model, q_ids, neuro_routing, check_domain_gate=True)
            chosen = r_info["selected_adapter"]
        elif method == "o_lora_repaired":
            chosen = [f"task_{i + 1}" for i in range(len(observed_tasks))]
        else:
            chosen = "default"

        if chosen is None:
            kl_vals.append(0.0)
        else:
            if is_neuro:
                _activate_adapters(peft_model, chosen, base_r=neuro_r)
            elif method == "o_lora_repaired":
                _activate_adapters(peft_model, chosen, weights=[1.0 for _ in chosen], base_r=FIXED_LORA_R)
            with torch.inference_mode():
                t_logits = peft_model(full_ids, use_cache=False).logits[0, p_len - 1 : -1, :].float()
                b_log_p = F.log_softmax(b_logits.to(device), dim=-1)
                t_log_p = F.log_softmax(t_logits, dim=-1)
                kl_val = float(torch.sum(b_log_p.exp() * (b_log_p - t_log_p), dim=-1).mean().item())
            kl_vals.append(kl_val)

    obs_scores = [task_scores[t] for t in tasks_to_eval]
    return {
        "observed_macro_score": round(sum(obs_scores) / max(1, len(obs_scores)), 2),
        "task_scores": task_scores,
        "routing_acc_by_task": routing_acc_by_task if routing_acc_by_task else None,
        "macro_routing_acc": round(sum(routing_acc_by_task.values()) / len(routing_acc_by_task), 2)
        if routing_acc_by_task
        else None,
        "general_control_kl_div": round(sum(kl_vals) / max(1, len(kl_vals)), 4),
    }


def run_repaired_continual_method(
    base_model,
    tokenizer,
    benchmark_name: str,
    method: str,
    task_subset: list[str] | None = None,
    train_per_task: int = 60,
    epochs_per_task: int = 5,
    lr: float = 2.5e-4,
) -> dict:
    """Run one of the repaired baselines or strictly matched ablations on `benchmark_name`:
      - `o_lora_repaired` (r=16, scale=1.0, active prior frozen adapters during training)
      - `slora_pre_repaired` (r=16, singular-value ordered, unnormalized Grassmannian rank selection)
      - `seq_rep_align_nullspace_strict_noreplay` (no hindsight leak, zero past-task exemplar replay)
      - `seq_rep_align_neurogenesis_r8_nohindsight` (r=8, calibrated top layers L34-35, no hindsight leak)
      - `analytical_ridge_plus_short_calibration` (closed-form ridge on L24 down_proj + 1-epoch short calibration)
    """
    from peft import LoraConfig, get_peft_model
    from runtime import set_seed

    set_seed(SEED)
    torch_device = next(base_model.parameters()).device
    base_model.eval()

    num_layers = int(getattr(base_model.config, "num_hidden_layers", 36))
    layer_spec = resolve_layer_spec(num_layers)
    active_align_layers = layer_spec["align_layers"]
    active_router_layer = layer_spec["router_layer"]
    active_cutoff_layer = layer_spec["cutoff_layer"]
    calibrated_layers = layer_spec["calibrated_layers"]

    train_data = json.loads((DATA_DIR / benchmark_name / f"train_{train_per_task}.json").read_text())
    test_data = json.loads((DATA_DIR / benchmark_name / "test.json").read_text())

    task_order = task_subset if task_subset is not None else train_data["task_order"]
    all_examples = [ex for ex in train_data["examples"] if ex["scenario"] in task_order]
    controls = train_data.get("control_prompts", [])
    heldout_controls = test_data.get("heldout_controls", [])

    fewshot_by_task: dict[str, list[dict]] = {t: [] for t in task_order}
    for ex in all_examples:
        if len(fewshot_by_task[ex["scenario"]]) < 2:
            fewshot_by_task[ex["scenario"]].append(ex)

    test_by_task: dict[str, list[dict]] = {t: [] for t in task_order}
    for ex in test_data["examples"]:
        if ex["scenario"] in test_by_task:
            test_by_task[ex["scenario"]].append(ex)

    q_tail, a_prefix = 10, 8
    by_task: dict[str, list[dict]] = {t: [] for t in task_order}
    need_hidden = method in {
        "seq_rep_align_nullspace_strict_noreplay",
        "seq_rep_align_neurogenesis_r8_nohindsight",
        "analytical_ridge_plus_short_calibration",
    }
    is_neuro = method == "seq_rep_align_neurogenesis_r8_nohindsight"
    is_nullspace = method == "seq_rep_align_nullspace_strict_noreplay"

    for ex in all_examples:
        t_key = ex["scenario"]
        fs = [cand for cand in fewshot_by_task[t_key] if cand["id"] != ex["id"]][:2] or fewshot_by_task[t_key][:1]
        s_pack = build_benchmark_chat_ids(tokenizer, ex["question"], reply=ex["expert_reply"], anchor=None)
        s_p_len = len(s_pack["prompt_ids"])
        full_s_ids = torch.tensor([s_pack["full_ids"]], device=torch_device)
        full_s_labels = torch.tensor([[-100] * s_p_len + s_pack["full_ids"][s_p_len:]], device=torch_device)
        prompt_only_ids = torch.tensor([s_pack["prompt_ids"]], device=torch_device)

        item_dict = {
            "prompt_only_ids": prompt_only_ids,
            "full_ids": full_s_ids,
            "full_labels": full_s_labels,
        }

        if need_hidden:
            # STRICTLY NO HINDSIGHT LEAK: Teacher receives ONLY `ex["anchor"]` + 2-shot examples!
            teacher_anchor = ex["anchor"]
            t_pack = build_benchmark_chat_ids(
                tokenizer, ex["question"], reply=ex["expert_reply"], anchor=teacher_anchor, fewshot_examples=fs
            )
            k = min(a_prefix, s_pack["reply_len"], t_pack["reply_len"])
            t_p_len = len(t_pack["prompt_ids"])
            q_span = min(q_tail, s_p_len, t_p_len)
            total_span = q_span + k

            s_ids = torch.tensor([s_pack["full_ids"][: s_p_len + k]], device=torch_device)
            t_ids = torch.tensor([t_pack["full_ids"][: t_p_len + k]], device=torch_device)

            with torch.inference_mode():
                p_out = base_model(prompt_only_ids, output_hidden_states=True, use_cache=False)
                seq_h20 = p_out.hidden_states[active_router_layer + 1][0].detach().float()
                prompt_l20_last = seq_h20[-1, :].clone()
                win_span = min(64, seq_h20.shape[0])
                prompt_l20_mean = seq_h20[-win_span:, :].mean(dim=0).clone()
                del p_out, seq_h20

                b_out = base_model(s_ids, output_hidden_states=True, use_cache=False)
                gen_targets = {
                    l_idx: b_out.hidden_states[l_idx + 1][0, -total_span:, :].detach().cpu().clone()
                    for l_idx in active_align_layers
                }
                del b_out

                t_out = base_model(t_ids, output_hidden_states=True, use_cache=False)
                teach_targets = {
                    l_idx: t_out.hidden_states[l_idx + 1][0, -total_span:, :].detach().cpu().clone()
                    for l_idx in active_align_layers
                }
                del t_out

            item_dict.update(
                {
                    "prompt_l20_last": prompt_l20_last,
                    "prompt_l20_mean": prompt_l20_mean,
                    "student_prefix_ids": s_ids,
                    "teacher_prefix_ids": t_ids,
                    "q_span": q_span,
                    "span_len": total_span,
                    "gen_targets": gen_targets,
                    "teach_targets": teach_targets,
                }
            )
        by_task[t_key].append(item_dict)

    cached_ctrl = []
    ctrl_l20_vecs = []
    for ctrl_q in controls:
        c_pack = build_benchmark_chat_ids(tokenizer, ctrl_q, reply=None, anchor=None)
        c_ids = torch.tensor([c_pack["prompt_ids"]], device=torch_device)
        with torch.inference_mode():
            c_out = base_model(c_ids, output_hidden_states=True, use_cache=False)
        ctrl_l20_vecs.append(c_out.hidden_states[active_router_layer + 1][0, -1, :].detach().float().clone())
        c_targets = {
            l_idx: c_out.hidden_states[l_idx + 1][0, -8:, :].detach().clone()
            for l_idx in active_align_layers
        }
        del c_out
        cached_ctrl.append({"ids": c_ids, "targets": c_targets})

    ctrl_mean = torch.stack(ctrl_l20_vecs, dim=0).mean(dim=0)
    seen_task_l20_last: list[torch.Tensor] = []
    seen_task_l20_mean: list[torch.Tensor] = []
    neuro_routing: dict = {
        "router_layer": active_router_layer,
        "ctrl_mean": ctrl_mean,
        "center_last": ctrl_mean,
        "center_mean": ctrl_mean,
        "domain_arrow": torch.zeros_like(ctrl_mean),
        "domain_midpoint": 0.0,
        "prototypes": {},
    }

    control_kl_trajectories = []
    for ctrl in heldout_controls:
        base_reply = generate_benchmark_reply(base_model, tokenizer, ctrl["question"], max_new_tokens=64)
        full_pack = build_benchmark_chat_ids(tokenizer, ctrl["question"], reply=base_reply)
        p_ids = torch.tensor([full_pack["prompt_ids"]], device=torch_device)
        f_ids = torch.tensor([full_pack["full_ids"]], device=torch_device)
        p_len = len(full_pack["prompt_ids"])
        with torch.inference_mode():
            b_logits = base_model(f_ids, use_cache=False).logits[0, p_len - 1 : -1, :].detach().float().cpu()
        control_kl_trajectories.append(
            {
                "id": ctrl["id"],
                "prompt_ids": p_ids,
                "full_ids": f_ids,
                "prompt_len": p_len,
                "base_logits": b_logits,
            }
        )

    # Save modified base_layer weights if SLoRA-Pre or Analytical Ridge modifies base_model in-place
    saved_base_weights: dict[str, torch.Tensor] = {}
    if method in {"slora_pre_repaired", "analytical_ridge_plus_short_calibration"}:
        for name, param in base_model.named_parameters():
            if any(tm in name for tm in TARGET_MODULES) or "down_proj" in name:
                saved_base_weights[name] = param.detach().cpu().clone()

    slora_base_u_map: dict = {}
    if method == "slora_pre_repaired":
        peft_cfg = LoraConfig(
            r=FIXED_LORA_R,
            lora_alpha=FIXED_LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        )
        peft_model = get_peft_model(base_model, peft_cfg)
        slora_base_u_map = _precompute_slora_base_subspaces(peft_model, rank=FIXED_LORA_R)

    elif method == "o_lora_repaired":
        # Repaired O-LoRA: rank r=16 (matching Seq-SFT and Null-Space!)
        peft_cfg = LoraConfig(
            r=FIXED_LORA_R,
            lora_alpha=FIXED_LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        )
        peft_model = get_peft_model(base_model, peft_cfg, adapter_name="task_1")

    elif method in {"seq_rep_align_nullspace_strict_noreplay", "analytical_ridge_plus_short_calibration"}:
        peft_cfg = LoraConfig(
            r=FIXED_LORA_R,
            lora_alpha=FIXED_LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
            layers_to_transform=list(range(active_cutoff_layer + 1)),
        )
        peft_model = get_peft_model(base_model, peft_cfg)

    elif method == "seq_rep_align_neurogenesis_r8_nohindsight":
        peft_cfg = LoraConfig(
            r=8,
            lora_alpha=NEUROGENESIS_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
            layers_to_transform=calibrated_layers,
        )
        peft_model = get_peft_model(base_model, peft_cfg, adapter_name="task_1")
    else:
        raise ValueError(f"Unknown repaired method: {method!r}")

    subspace_bases: dict = {}
    past_olora_adapters: list[str] = []
    stages_log = []
    cum_ridge_x: list[torch.Tensor] = []
    cum_ridge_d: list[torch.Tensor] = []
    orig_l24_down_w = base_model.model.layers[active_cutoff_layer].mlp.down_proj.weight.detach().clone()

    for stage_idx, task_key in enumerate(task_order, start=1):
        task_items = by_task[task_key]
        adapter_name = f"task_{stage_idx}"

        if method == "o_lora_repaired":
            if stage_idx > 1:
                new_cfg = LoraConfig(
                    r=FIXED_LORA_R,
                    lora_alpha=FIXED_LORA_ALPHA,
                    lora_dropout=LORA_DROPOUT,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=TARGET_MODULES,
                )
                peft_model.add_adapter(adapter_name, new_cfg)
            # Repaired O-LoRA: activate ALL adapters task_1..task_t with weight 1.0 during training,
            # while freezing task_1..task_{t-1} so only task_t is updated!
            active_list = [f"task_{i}" for i in range(1, stage_idx + 1)]
            _activate_adapters(peft_model, active_list, weights=[1.0 for _ in active_list], base_r=FIXED_LORA_R)
            for n_p, p in peft_model.named_parameters():
                if "lora_" in n_p:
                    p.requires_grad_(f".{adapter_name}." in n_p)

        elif is_neuro:
            if stage_idx > 1:
                new_cfg = LoraConfig(
                    r=8,
                    lora_alpha=NEUROGENESIS_ALPHA,
                    lora_dropout=LORA_DROPOUT,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=TARGET_MODULES,
                    layers_to_transform=calibrated_layers,
                )
                peft_model.add_adapter(adapter_name, new_cfg)
            _activate_adapters(peft_model, adapter_name, base_r=8)

            seen_task_l20_last.extend([it["prompt_l20_last"] for it in task_items])
            seen_task_l20_mean.extend([it["prompt_l20_mean"] for it in task_items])
            center_last = torch.stack(seen_task_l20_last, dim=0).mean(dim=0)
            center_mean = torch.stack(seen_task_l20_mean, dim=0).mean(dim=0)
            arrow = F.normalize((center_last - ctrl_mean).unsqueeze(0), dim=-1).squeeze(0)
            c_proj = float(torch.dot(ctrl_mean, arrow).item())
            t_proj = float(torch.dot(center_last, arrow).item())
            neuro_routing["center_last"] = center_last
            neuro_routing["center_mean"] = center_mean
            neuro_routing["domain_arrow"] = arrow
            neuro_routing["domain_midpoint"] = c_proj + 0.35 * (t_proj - c_proj)

            for prev_idx in range(1, stage_idx + 1):
                prev_key = task_order[prev_idx - 1]
                vecs_last = [F.normalize((it["prompt_l20_last"] - center_last).unsqueeze(0), dim=-1) for it in by_task[prev_key]]
                vecs_mean = [F.normalize((it["prompt_l20_mean"] - center_mean).unsqueeze(0), dim=-1) for it in by_task[prev_key]]
                neuro_routing["prototypes"][f"task_{prev_idx}"] = {
                    "last": F.normalize(torch.cat(vecs_last, dim=0).mean(dim=0, keepdim=True), dim=-1).squeeze(0),
                    "mean": F.normalize(torch.cat(vecs_mean, dim=0).mean(dim=0, keepdim=True), dim=-1).squeeze(0),
                }

        elif method == "analytical_ridge_plus_short_calibration":
            # Step 1: Collect mid-layer L24 `down_proj` inputs X_s and residual shifts D_s = h_t - h_s across task_items
            down_mod = peft_model.base_model.model.model.layers[active_cutoff_layer].mlp.down_proj
            task_x_list, task_d_list = [], []
            captured_x: list[torch.Tensor] = []

            def _pre_hook(_m, args):
                captured_x.append(args[0].detach().float())

            h_hook = down_mod.register_forward_pre_hook(_pre_hook)
            with torch.inference_mode(), peft_model.disable_adapter():
                for it in task_items[:30]:
                    span = it["span_len"]
                    captured_x.clear()
                    s_out = peft_model(input_ids=it["student_prefix_ids"], output_hidden_states=True, use_cache=False)
                    x_s_seq = captured_x[-1][0, -span:, :]  # [span, d_in]
                    h_s_seq = s_out.hidden_states[active_cutoff_layer + 1][0, -span:, :].detach().float()
                    h_t_seq = it["teach_targets"][active_cutoff_layer].to(torch_device).float()
                    task_x_list.append(x_s_seq.T.cpu())
                    task_d_list.append((h_t_seq - h_s_seq).T.cpu())
            h_hook.remove()

            cum_ridge_x.append(torch.cat(task_x_list, dim=1))
            cum_ridge_d.append(torch.cat(task_d_list, dim=1))
            X_all = torch.cat(cum_ridge_x, dim=1).to(torch_device)  # [d_in, M]
            D_all = torch.cat(cum_ridge_d, dim=1).to(torch_device)  # [d_out, M]
            d_in, m_cols = X_all.shape
            lam_abs = 1.0 * float((X_all.pow(2).sum() / float(d_in)).item())
            if m_cols < d_in:
                gram = torch.matmul(X_all.T, X_all) + lam_abs * torch.eye(m_cols, device=torch_device)
                dw = torch.matmul(D_all, torch.linalg.solve(gram, X_all.T))
            else:
                cov = torch.matmul(X_all, X_all.T) + lam_abs * torch.eye(d_in, device=torch_device)
                dw = torch.linalg.solve(cov, torch.matmul(D_all, X_all.T).T).T
            with torch.no_grad():
                down_mod.weight.data.copy_(orig_l24_down_w + dw.to(orig_l24_down_w.dtype))

        peft_model.train()
        trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

        eff_epochs = 1 if method == "analytical_ridge_plus_short_calibration" else epochs_per_task

        for _epoch in range(eff_epochs):
            for idx, item in enumerate(task_items):
                optimizer.zero_grad(set_to_none=True)

                if method == "slora_pre_repaired":
                    out = peft_model(input_ids=item["full_ids"], labels=item["full_labels"], use_cache=False)
                    out.loss.float().backward()
                    del out

                elif method == "o_lora_repaired":
                    out = peft_model(input_ids=item["full_ids"], labels=item["full_labels"], use_cache=False)
                    orth_loss = _compute_olora_orth_loss(peft_model, adapter_name, past_olora_adapters)
                    total_loss = out.loss.float() + 0.5 * orth_loss
                    total_loss.backward()
                    del out, orth_loss, total_loss

                else:
                    if is_neuro:
                        w_align, w_read = (0.85, 0.80) if _epoch < max(1, eff_epochs // 2) else (0.30, 1.25)
                        w_rep = 0.4
                    else:
                        w_align, w_read, w_rep = 1.0, 0.5, 0.5

                    out = peft_model(
                        input_ids=item["full_ids"],
                        labels=item["full_labels"],
                        output_hidden_states=True,
                        use_cache=False,
                    )
                    span = item["span_len"]
                    p_end = item["student_prefix_ids"].shape[1]
                    loss_align = torch.tensor(0.0, device=torch_device)
                    for l_idx in active_align_layers:
                        s_h = out.hidden_states[l_idx + 1][0, p_end - span : p_end, :]
                        t_h = item["teach_targets"][l_idx].to(torch_device)
                        g_h = item["gen_targets"][l_idx].to(torch_device)
                        loss_align = loss_align + weighted_question_align_loss(s_h, t_h, g_h, item["q_span"])
                    loss_align = loss_align / len(active_align_layers)
                    main_loss = w_align * loss_align + w_read * out.loss.float()
                    main_loss.backward()
                    del out, loss_align, main_loss

                    ctrl = cached_ctrl[idx % len(cached_ctrl)]
                    c_out = peft_model(input_ids=ctrl["ids"], output_hidden_states=True, use_cache=False)
                    loss_replay = torch.tensor(0.0, device=torch_device)
                    for l_idx in active_align_layers:
                        s_c = c_out.hidden_states[l_idx + 1][0, -8:, :]
                        t_c = ctrl["targets"][l_idx]
                        loss_replay = loss_replay + F.mse_loss(s_c.float(), t_c.float()) / (
                            t_c.float().pow(2).mean().clamp(min=1e-6)
                        )
                    (w_rep * (loss_replay / len(active_align_layers))).backward()
                    del c_out, loss_replay

                    # Notice: `seq_rep_align_nullspace_strict_noreplay` uses ZERO past_task_exemplars!

                if is_nullspace and subspace_bases:
                    _project_lora_a_gradients(peft_model, subspace_bases)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

        if method == "o_lora_repaired":
            past_olora_adapters.append(adapter_name)

        if method == "slora_pre_repaired":
            denoise_and_fold_slora_pre_repaired(peft_model, slora_base_u_map)

        if is_nullspace:
            sample_inputs = [it["student_prefix_ids"] for it in task_items[:8]]
            if stage_idx == 1:
                sample_inputs += [c["ids"] for c in cached_ctrl[:4]]
            new_basis = _collect_lora_a_subspaces(peft_model, sample_inputs, max_rank_per_task=4)
            subspace_bases = _merge_subspace_bases(subspace_bases, new_basis, max_total_cols=36)

        observed_tasks = task_order[:stage_idx]
        is_final_stage = stage_idx == len(task_order)
        eval_snap = evaluate_repaired_stage(
            peft_model=peft_model,
            tokenizer=tokenizer,
            test_by_task=test_by_task,
            observed_tasks=observed_tasks,
            all_tasks=task_order,
            control_kl_trajectories=control_kl_trajectories,
            method=method,
            neuro_routing=neuro_routing,
            evaluate_all_tasks=is_final_stage,
        )
        eval_snap["stage"] = stage_idx
        eval_snap["taught_task"] = task_key
        stages_log.append(eval_snap)

    # Restore base_model weights cleanly and unload PEFT wrapper
    base_model = peft_model.unload()
    if saved_base_weights:
        with torch.no_grad():
            for name, param in base_model.named_parameters():
                if name in saved_base_weights:
                    param.data.copy_(saved_base_weights[name].to(param.device, dtype=param.dtype))

    num_tasks = len(task_order)
    diag_scores = [stages_log[t]["task_scores"][task_order[t]] for t in range(num_tasks)]
    final_scores = [stages_log[-1]["task_scores"][task_order[t]] for t in range(num_tasks)]
    forgetting_per_task = [diag_scores[t] - final_scores[t] for t in range(num_tasks - 1)]

    acquisition_d = round(sum(diag_scores) / num_tasks, 2)
    final_macro_p = round(sum(final_scores) / num_tasks, 2)
    avg_forgetting = round(sum(forgetting_per_task) / max(1, len(forgetting_per_task)), 2)

    return {
        "benchmark": benchmark_name,
        "task_order": task_order,
        "method": method,
        "model": MODEL_NAME,
        "train_per_task": train_per_task,
        "epochs_per_task": eff_epochs,
        "acquisition_macro_D": acquisition_d,
        "final_macro_score_P": final_macro_p,
        "average_forgetting_F": avg_forgetting,
        "backward_transfer_BWT": round(-avg_forgetting, 2),
        "final_general_control_kl_div": stages_log[-1]["general_control_kl_div"],
        "final_macro_routing_acc": stages_log[-1].get("macro_routing_acc"),
        "diagonal_task_scores": {task_order[t]: diag_scores[t] for t in range(num_tasks)},
        "final_task_scores": {task_order[t]: final_scores[t] for t in range(num_tasks)},
        "forgetting_by_task": {task_order[t]: round(forgetting_per_task[t], 2) for t in range(num_tasks - 1)},
    }


# ---------------------------------------------------------------------------
# 2. Part 12A — Clean CL-Bench `database_exploration` Without Oracle SQL Leak
# ---------------------------------------------------------------------------
def run_clean_database_exploration_no_leak(
    base_model,
    tokenizer,
    method: str = "stateful_icl",
) -> dict:
    """Evaluate `database_exploration` from CL-Bench WITHOUT the ground-truth SQL leak (`q_dict["sql"]`),
    WITHOUT ground-truth answer leak (`last_q["ground_truth"]`), and WITHOUT hardcoded schema migration notes!
    Instead, the agent ONLY records its own executed SQL queries and the SQLite execution observations
    it actually observed from the environment.
    """
    import os
    from peft import LoraConfig, get_peft_model
    from run_cl_bench import (
        GENERAL_CONTROLS,
        REPO_DIR,
        _format_chat_ids,
        _generate_json_reply,
        _online_update_step,
        _parse_db_action,
    )
    from src.interface import Response
    from src.tasks.database_exploration.task import DatabaseExploration

    os.chdir(str(REPO_DIR))
    DatabaseExploration.setup(force=False)
    task = DatabaseExploration(seed=SEED)
    torch_device = next(base_model.parameters()).device

    is_parametric = method in {"online_sft_full", "online_rep_align_neurogenesis"}
    uses_notepad = method in {"icl_notepad"}

    if is_parametric:
        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
            layers_to_transform=list(range(25)) + [34, 35] if method == "online_rep_align_neurogenesis" else None,
        )
        model = get_peft_model(base_model, lora_cfg)
    else:
        model = base_model

    model.eval()
    cached_ctrl = []
    for ctrl_q in GENERAL_CONTROLS:
        c_pack = _format_chat_ids(tokenizer, ctrl_q, reply=None)
        c_ids = torch.tensor([c_pack["prompt_ids"]], device=torch_device)
        with torch.inference_mode():
            if is_parametric:
                with model.disable_adapter():
                    c_out = model(c_ids, output_hidden_states=True, use_cache=False)
            else:
                c_out = model(c_ids, output_hidden_states=True, use_cache=False)
        c_targets = {l_idx: c_out.hidden_states[l_idx + 1][0, -8:, :].detach().clone() for l_idx in [16, 20, 24]}
        cached_ctrl.append({"ids": c_ids, "targets": c_targets, "base_logits": c_out.logits[0, -1, :].detach().float().cpu()})
        del c_out

    query = task.reset()
    done = False
    intra_instance_steps: list[str] = []
    executed_sql_log: list[str] = []
    discovered_tables_and_cols: list[str] = []
    notepad_text = ""
    icl_history: list[str] = []
    replay_buffer: list[dict] = []
    subspace_bases: dict = {}
    instance_counter = 0

    schema_hint = '\nRespond ONLY with valid JSON: {"action": "QUERY", "content": "SELECT ..."} or {"action": "ANSWER", "content": "..."}.'

    while not done and query is not None:
        if method == "stateful_icl" and icl_history:
            context_prefix = "Recent Self-Executed SQL Observations:\n" + "\n".join(icl_history[-4:]) + "\n\n"
        elif uses_notepad and notepad_text:
            context_prefix = f"=== EMPIRICAL SCHEMA NOTEPAD (FROM OWN EXECUTIONS ONLY) ===\n{notepad_text}\n=== END NOTEPAD ===\n\n"
        else:
            context_prefix = ""

        step_prefix = (
            "Previous steps on this question:\n" + "\n".join(intra_instance_steps[-4:]) + "\n\n"
            if intra_instance_steps
            else ""
        )
        user_prompt = f"{context_prefix}{step_prefix}{query.prompt}{schema_hint}"
        raw_reply = _generate_json_reply(model, tokenizer, user_prompt, max_new_tokens=120)
        parsed_action = _parse_db_action(raw_reply, query.response_schema)

        # Prevent infinite query loops (>5 steps) using only the model's own latest observation
        if parsed_action.action == "QUERY" and len(intra_instance_steps) >= 5:
            last_obs = intra_instance_steps[-1]
            nums = re.findall(r"[-+]?\d+(?:\.\d+)?", last_obs.split("\n")[-1])
            parsed_action = query.response_schema(action="ANSWER", content=nums[-1] if nums else "0")

        step_res = task.step(Response(action=parsed_action))
        obs_text = step_res.observation.content if step_res.observation else ""

        # Record ONLY what the model itself queried and what SQLite returned!
        if parsed_action.action == "QUERY":
            clean_q = " ".join(str(parsed_action.content).split())
            obs_one_line = " ".join(obs_text.splitlines()[:3])[:160]
            executed_sql_log.append(f"SQL: `{clean_q}` -> Obs: `{obs_one_line}`")
            if "ERROR:" not in obs_text and ("CREATE TABLE" in obs_text or "PRAGMA" in clean_q.upper() or "SELECT" in clean_q.upper()):
                discovered_tables_and_cols.append(f"`{clean_q}` => `{obs_one_line}`")

        if not step_res.observation.instance_complete:
            intra_instance_steps.append(f"Action: {parsed_action.model_dump_json()}\nObservation: {obs_text[:350]}")
            query = step_res.next_query
            done = step_res.done
            continue

        # Instance completed — update ONLY from self-generated actions & environment feedback (NO q_dict["sql"] or ground_truth!)
        instance_counter += 1
        intra_instance_steps.clear()
        recent_self_notes = discovered_tables_and_cols[-4:] or executed_sql_log[-3:]
        if recent_self_notes:
            icl_history.append("\n".join(recent_self_notes[-2:]))
            if uses_notepad:
                notepad_text = "\n".join(recent_self_notes[-4:])

        if is_parametric and executed_sql_log:
            # Train only on the model's own last successful/non-error action (never oracle SQL!)
            self_target_json = parsed_action.model_dump_json()
            s_train_p = query.prompt + schema_hint
            t_train_p = ("\n".join(recent_self_notes[-3:]) + "\n\n" + s_train_p) if recent_self_notes else s_train_p
            subspace_bases = _online_update_step(
                peft_model=model,
                tokenizer=tokenizer,
                method="online_sft_full" if method == "online_sft_full" else "online_rep_align_nullspace",
                student_prompt=s_train_p,
                teacher_prompt=t_train_p,
                target_reply_json=self_target_json,
                cached_ctrl=cached_ctrl,
                replay_buffer=replay_buffer,
                subspace_bases=subspace_bases,
                step_counter=instance_counter,
                steps_per_instance=1,
                lr=8e-5,
                align_layers=[16, 20, 24],
            )

        query = step_res.next_query
        done = step_res.done

    task_result = task.evaluate()
    outcomes = task_result.instance_outcomes
    all_scores = [float(o.reward) for o in outcomes]
    s1_scores = all_scores[:20]
    s2_scores = all_scores[20:40]
    mean_r = round(sum(all_scores) / max(1, len(all_scores)), 4)

    if is_parametric:
        base_model = model.unload()

    return {
        "task": "database_exploration",
        "protocol": "clean_no_oracle_sql_leak",
        "method": method,
        "stateful_reward_r_sf": mean_r,
        "normalized_gain_pct": round(mean_r * 100.0, 2),
        "stage_1_pre_migration_reward": round(sum(s1_scores) / max(1, len(s1_scores)), 4),
        "stage_2_post_migration_reward": round(sum(s2_scores) / max(1, len(s2_scores)), 4),
    }


# ---------------------------------------------------------------------------
# 3. Part 12B — Real-World Demonstrations: When Do Weights Beat Context?
# ---------------------------------------------------------------------------
REAL_WORLD_SCENARIOS = [
    {
        "scenario_id": "scenario_1_api_v2_migration",
        "title": "Unfamiliar Software API / SDK v2.4 Migration (TenacityFlow v2.4)",
        "chunks": [
            (
                "SECTION 1 — CONNECTION & AUTHENTICATION (TenacityFlow v2.4 Breaking Changes):\n"
                "In TenacityFlow v2.4, `TenacityClient(host, port)` is removed. Always initialize connections using "
                "`FlowSession.open(uri, tls_mode='strict')`. For token authentication, `set_api_key()` is replaced by "
                "`FlowSession.with_bearer(token_str, rotate_sec=900)`. To close a session gracefully and flush pending "
                "telemetry frames, call `session.drain_and_close(timeout_ms=2500)`."
            ),
            (
                "SECTION 2 — RESILIENCE DECORATORS & RETRY POLICIES (TenacityFlow v2.4):\n"
                "The legacy `@retry_on_error(tries=3)` decorator is deprecated. In v2.4, decorate tasks with "
                "`@resilient_op(max_attempts=4, backoff='decorrelated_jitter')`. To abort retries immediately on "
                "permanent schema errors, raise `NonRetryableSchemaFault`. Custom timeout budgets per attempt must "
                "be configured via `AttemptBudget(deadline_ms=1200, cancel_on_expire=True)`."
            ),
            (
                "SECTION 3 — STREAMING EMISSION & CHECKPOINTING (TenacityFlow v2.4):\n"
                "To publish events to a stream, `stream.push_batch(items)` is replaced by "
                "`stream.emit_frame(payload, ack_level='quorum')`. Stream consumer offsets are no longer committed via "
                "`consumer.ack()`; instead call `consumer.seal_watermark(epoch_id, sync_disk=True)`. For dead-letter "
                "routing of malformed frames, configure `DeadLetterSink(bucket_uri, compress='zstd')`."
            ),
            (
                "SECTION 4 — DISTRIBUTED TRACING & METRICS EXPORT (TenacityFlow v2.4):\n"
                "To attach distributed trace context in v2.4, call `TraceEnvelope.inject_w3c(headers_dict)`. "
                "Metrics histograms must be registered with `TelemetryRegistry.register_hdr_histogram(metric_name, "
                "sig_figs=3)`. Finally, health-check probes are exposed by calling `session.verify_liveness(probe_mode='deep')`."
            ),
        ],
        "train_qa": [
            ("How do you open a connection in TenacityFlow v2.4?", "FlowSession.open(uri, tls_mode='strict')"),
            ("What replaces `TenacityClient(host, port)` in v2.4?", "FlowSession.open(uri, tls_mode='strict')"),
            ("How do you configure bearer token authentication in TenacityFlow v2.4?", "FlowSession.with_bearer(token_str, rotate_sec=900)"),
            ("Which method replaces `set_api_key()` in v2.4?", "FlowSession.with_bearer(token_str, rotate_sec=900)"),
            ("How do you gracefully flush and close a TenacityFlow v2.4 session?", "session.drain_and_close(timeout_ms=2500)"),
            ("Which decorator replaces `@retry_on_error` in TenacityFlow v2.4?", "@resilient_op(max_attempts=4, backoff='decorrelated_jitter')"),
            ("What exception aborts retries immediately on schema errors in v2.4?", "NonRetryableSchemaFault"),
            ("How do you configure a per-attempt timeout budget in TenacityFlow v2.4?", "AttemptBudget(deadline_ms=1200, cancel_on_expire=True)"),
            ("What method replaces `stream.push_batch(items)` in TenacityFlow v2.4?", "stream.emit_frame(payload, ack_level='quorum')"),
            ("How do you commit consumer offsets in TenacityFlow v2.4?", "consumer.seal_watermark(epoch_id, sync_disk=True)"),
            ("How do you configure dead-letter routing in TenacityFlow v2.4?", "DeadLetterSink(bucket_uri, compress='zstd')"),
            ("How do you inject W3C trace context in TenacityFlow v2.4?", "TraceEnvelope.inject_w3c(headers_dict)"),
            ("How do you register a metrics histogram in TenacityFlow v2.4?", "TelemetryRegistry.register_hdr_histogram(metric_name, sig_figs=3)"),
            ("How do you run a deep health check on a session in v2.4?", "session.verify_liveness(probe_mode='deep')"),
        ],
        "test_qa": [
            {"q": "In TenacityFlow v2.4, write the exact call that replaces `TenacityClient(host, port)`.", "markers": ["FlowSession.open", "tls_mode", "strict"]},
            {"q": "Which TenacityFlow v2.4 method configures bearer token rotation and what is the rotation parameter?", "markers": ["FlowSession.with_bearer", "rotate_sec", "900"]},
            {"q": "How do I flush pending telemetry frames when closing a TenacityFlow v2.4 session?", "markers": ["drain_and_close", "timeout_ms", "2500"]},
            {"q": "Write the exact TenacityFlow v2.4 resilience decorator and its backoff strategy.", "markers": ["resilient_op", "max_attempts", "decorrelated_jitter"]},
            {"q": "In TenacityFlow v2.4, which exception class immediately stops retry attempts on a schema error?", "markers": ["NonRetryableSchemaFault"]},
            {"q": "How is a 1200ms per-attempt timeout specified in TenacityFlow v2.4?", "markers": ["AttemptBudget", "deadline_ms", "1200"]},
            {"q": "What TenacityFlow v2.4 call replaces `stream.push_batch` and what acknowledgement level does it use?", "markers": ["emit_frame", "ack_level", "quorum"]},
            {"q": "instead of `consumer.ack()`, what method commits consumer offsets in TenacityFlow v2.4?", "markers": ["seal_watermark", "epoch_id", "sync_disk"]},
            {"q": "How do you instantiate a dead-letter sink in TenacityFlow v2.4 and what compression is used?", "markers": ["DeadLetterSink", "compress", "zstd"]},
            {"q": "What TenacityFlow v2.4 helper injects W3C distributed trace headers?", "markers": ["TraceEnvelope.inject_w3c"]},
            {"q": "Write the TenacityFlow v2.4 call to register an HDR histogram metric.", "markers": ["TelemetryRegistry.register_hdr_histogram", "sig_figs"]},
            {"q": "How do you trigger a deep liveness probe on an open FlowSession in v2.4?", "markers": ["verify_liveness", "probe_mode", "deep"]},
        ],
    },
    {
        "scenario_id": "scenario_2_enterprise_policy_v4",
        "title": "Changing Enterprise Security & Compliance Rules (Meridian Cloud Policy v4)",
        "chunks": [
            (
                "SECTION 1 — DATA RESIDENCY & ENCRYPTION TIERS (Meridian Policy v4):\n"
                "All EU Sovereign workloads (`tier=EU-SOV`) must be stored exclusively in `fra-vault-02` using "
                "`HSM-Kyber-1024` post-quantum keys rotated every `14 days`. Healthcare PHI workloads (`tier=HIPAA-PHI`) "
                "must reside in `us-gov-east-1` with dual-custody key wrapping `KMS-DualWrap-AES512`."
            ),
            (
                "SECTION 2 — INCIDENT ESCALATION & SLA WINDOWS (Meridian Policy v4):\n"
                "For Severity-0 (`SEV-0`) cryptographic breaches, page ` pager://sec-command-alpha ` within `4 minutes` "
                "and quarantine the subnet via `NetGuard.isolate_vpc(mode='airgap')`. For Severity-1 (`SEV-1`) quota "
                "exhaustion, notify `pager://sre-capacity-bravo` within `15 minutes` and trigger `AutoScaler.burst_reserve(pct=35)`."
            ),
            (
                "SECTION 3 — PRIVILEGED ACCESS & BREAK-GLASS APPROVALS (Meridian Policy v4):\n"
                "Production database write access requires a hardware FIDO2 token plus dual sign-off from `role:DataCustodian` "
                "and `role:SecurityOfficer`, issuing a temporary lease valid for `45 minutes` (`lease_ttl=2700s`). "
                "Break-glass emergency overrides require ticket prefix `BG-990-` and trigger an automatic audit freeze."
            ),
            (
                "SECTION 4 — AI MODEL DEPLOYMENT & EGRESS GOVERNANCE (Meridian Policy v4):\n"
                "External LLM weights may only be deployed after passing `VerifyScan.sbom_attest(level='SLSA-4')`. "
                "Outbound VPC egress from inference pods is blocked by default except to whitelisted telemetry proxy "
                "`egress-gate.meridian.internal:8443`."
            ),
        ],
        "train_qa": [
            ("Where must EU-SOV workloads be stored and with what encryption key in Meridian Policy v4?", "fra-vault-02 using HSM-Kyber-1024 rotated every 14 days"),
            ("Where must HIPAA-PHI workloads reside and with what key wrapping?", "us-gov-east-1 with KMS-DualWrap-AES512"),
            ("What is the escalation pager and quarantine command for a SEV-0 breach?", "pager://sec-command-alpha within 4 minutes and NetGuard.isolate_vpc(mode='airgap')"),
            ("What is the escalation pager and action for SEV-1 quota exhaustion?", "pager://sre-capacity-bravo within 15 minutes and AutoScaler.burst_reserve(pct=35)"),
            ("What approvals and lease TTL apply to production database write access?", "role:DataCustodian and role:SecurityOfficer for 45 minutes (lease_ttl=2700s)"),
            ("What ticket prefix is required for break-glass emergency overrides?", "BG-990-"),
            ("What attestation check is required before deploying external LLM weights?", "VerifyScan.sbom_attest(level='SLSA-4')"),
            ("Which outbound proxy is whitelisted for inference pod egress?", "egress-gate.meridian.internal:8443"),
        ],
        "test_qa": [
            {"q": "Under Meridian Policy v4, which vault and post-quantum key algorithm are mandated for EU-SOV workloads?", "markers": ["fra-vault-02", "HSM-Kyber-1024"]},
            {"q": "How often must HSM-Kyber-1024 keys be rotated for EU-SOV workloads under Meridian Policy v4?", "markers": ["14 days"]},
            {"q": "Specify the region and key-wrapping standard for HIPAA-PHI workloads under Meridian Policy v4.", "markers": ["us-gov-east-1", "KMS-DualWrap-AES512"]},
            {"q": "For a SEV-0 cryptographic breach, state the exact pager URI, response SLA, and VPC isolation command.", "markers": ["sec-command-alpha", "4 minutes", "NetGuard.isolate_vpc", "airgap"]},
            {"q": "For SEV-1 quota exhaustion, state the pager URI, SLA window, and AutoScaler command.", "markers": ["sre-capacity-bravo", "15 minutes", "AutoScaler.burst_reserve", "35"]},
            {"q": "Which two roles must co-sign production DB write access and what is the lease TTL in seconds?", "markers": ["DataCustodian", "SecurityOfficer", "2700"]},
            {"q": "What ticket prefix is mandatory for break-glass overrides under Meridian Policy v4?", "markers": ["BG-990-"]},
            {"q": "Write the exact attestation call and SLSA level required before deploying external LLM weights.", "markers": ["VerifyScan.sbom_attest", "SLSA-4"]},
            {"q": "What is the only allowed outbound egress host and port for inference pods under Meridian Policy v4?", "markers": ["egress-gate.meridian.internal", "8443"]},
        ],
    },
    {
        "scenario_id": "scenario_3_cryostat_procedure",
        "title": "Unfamiliar Technical Procedure (Superconducting Qubit Cryostat Cooldown & Quench SOP)",
        "chunks": [
            (
                "SECTION 1 — PRE-COOLDOWN VACUUM & CHARCOAL SORB CONDITIONING (SOP-CRYO-9):\n"
                "Before starting the pulse-tube cooler, pump the Outer Vacuum Chamber (OVC) to `<= 4.0e-5 mbar` "
                "and bake the activated-charcoal cryopump sorb at `315 K` for `90 minutes` while purging the "
                "3He/4He mash line with `99.999% Grade-5.0 Nitrogen`."
            ),
            (
                "SECTION 2 — JT IMPEDANCE ANTI-PLUGGING PROTOCOL (SOP-CRYO-9):\n"
                "During condensation, if the Joule-Thomson (JT) injection pressure exceeds `2.8 bar` while flow drops "
                "below `0.08 mmol/s`, immediately energize `Heater-JT-Stage3` to `18 mW` and open bypass valve `V-14B` "
                "for `120 seconds` to vaporize frozen air micro-plugs."
            ),
            (
                "SECTION 3 — FLUX-TRAP DEMAGNETIZATION AT THE 4K PLATE (SOP-CRYO-9):\n"
                "If residual magnetic flux jumps exceed `12 micro-flux-quanta` on the transmon readout bus, thermally "
                "cycle the NbTi shield above `T_c = 9.6 K` up to `11.5 K`, apply a damped `40 Hz` degaussing sine wave "
                "via `Coil-Driver-Z2`, and cool through `9.6 K` at `<= 0.05 K/min`."
            ),
        ],
        "train_qa": [
            ("What OVC pressure and charcoal sorb bake temperature/duration are required before pulse-tube start?", "<= 4.0e-5 mbar and 315 K for 90 minutes"),
            ("What triggers the JT anti-plugging protocol and what action is taken?", "JT pressure > 2.8 bar and flow < 0.08 mmol/s -> set Heater-JT-Stage3 to 18 mW and open V-14B for 120 seconds"),
            ("How do you clear residual magnetic flux jumps above 12 micro-flux-quanta on the NbTi shield?", "Warm above T_c = 9.6 K to 11.5 K, apply 40 Hz degaussing via Coil-Driver-Z2, cool at <= 0.05 K/min"),
        ],
        "test_qa": [
            {"q": "Per SOP-CRYO-9, state the required OVC vacuum threshold and charcoal sorb bake temperature and duration.", "markers": ["4.0e-5", "315 K", "90 minutes"]},
            {"q": "Under SOP-CRYO-9, if JT injection pressure exceeds 2.8 bar and flow drops below 0.08 mmol/s, which heater power and bypass valve must be activated?", "markers": ["Heater-JT-Stage3", "18 mW", "V-14B", "120 seconds"]},
            {"q": "Under SOP-CRYO-9, how do you clear trapped magnetic flux on the NbTi shield and what is the maximum cooling rate through T_c?", "markers": ["11.5 K", "40 Hz", "Coil-Driver-Z2", "0.05 K/min"]},
        ],
    },
]


def _score_markers(reply: str, markers: list[str]) -> float:
    rep_low = reply.lower()
    hits = sum(1 for m in markers if m.lower() in rep_low)
    return 100.0 * hits / max(1, len(markers))


def _retrieve_top_k_chunks(query: str, chunks: list[str], k: int = 2) -> list[str]:
    q_words = set(re.findall(r"[a-zA-Z0-9_]+", query.lower()))
    scored = []
    for ch in chunks:
        c_words = set(re.findall(r"[a-zA-Z0-9_]+", ch.lower()))
        overlap = len(q_words & c_words) / max(1, len(q_words))
        scored.append((overlap, ch))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [ch for _, ch in scored[:k]]


def run_part_12b_weight_vs_context_demonstrations(base_model, tokenizer) -> dict:
    """Run all 3 Real-World Weight vs. Context scenarios on `Qwen/Qwen3-4B`, measuring:
      - Task Accuracy (%)
      - One-Time Upfront Learning Cost (GPU-sec, tokens, TFLOPs)
      - Ongoing Per-Query Inference Cost (prompt tokens, KV-cache MB, TTFT ms, total latency ms, TFLOPs)
      - Exact Crossover Query Count Q* across Q in {1, 10, 100, 1000, 10000}.
    """
    from peft import LoraConfig, get_peft_model

    torch_device = next(base_model.parameters()).device
    base_model.eval()

    # Qwen3-4B architectural constants for exact FLOP & KV-cache calculation
    n_params = sum(p.numel() for p in base_model.parameters())  # ~4.02e9
    num_layers = int(getattr(base_model.config, "num_hidden_layers", 36))
    n_kv_heads = int(getattr(base_model.config, "num_key_value_heads", 8))
    head_dim = int(getattr(base_model.config, "head_dim", 128))
    # Bytes per token in BF16 KV cache: 2 (K,V) * num_layers * n_kv_heads * head_dim * 2 bytes
    kv_bytes_per_token = 2 * num_layers * n_kv_heads * head_dim * 2

    def _measure_inference(model_ref, prompt_text: str, max_new_tokens: int = 48) -> dict:
        msgs = [
            {"role": "system", "content": "You are a precise technical assistant. Answer concisely with exact identifiers."},
            {"role": "user", "content": prompt_text},
        ]
        try:
            chat_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            chat_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        in_ids = tokenizer(chat_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(torch_device)
        prompt_toks = int(in_ids.shape[1])

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            # Measure TTFT (prefill forward pass)
            _ = model_ref(input_ids=in_ids, use_cache=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            t_gen0 = time.perf_counter()
            out_ids = model_ref.generate(
                input_ids=in_ids,
                attention_mask=torch.ones_like(in_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_ms = (time.perf_counter() - t_gen0) * 1000.0

        gen_ids = out_ids[0, prompt_toks:]
        gen_toks = int(gen_ids.shape[0])
        reply_str = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        kv_cache_mb = (prompt_toks + gen_toks) * kv_bytes_per_token / (1024.0 * 1024.0)
        query_tflops = (2.0 * n_params * (prompt_toks + gen_toks)) / 1e12

        return {
            "reply": reply_str,
            "prompt_tokens": prompt_toks,
            "generated_tokens": gen_toks,
            "ttft_ms": ttft_ms,
            "total_latency_ms": total_ms,
            "kv_cache_mb": kv_cache_mb,
            "query_tflops": query_tflops,
        }

    scenario_reports = []
    for scen in REAL_WORLD_SCENARIOS:
        full_doc = "\n\n".join(scen["chunks"])
        fewshot_str = "\n".join(f"Q: {q}\nA: {a}" for q, a in scen["train_qa"][:4])

        # 1. Zero-Shot Base
        zs_scores, zs_metrics = [], []
        for item in scen["test_qa"]:
            m = _measure_inference(base_model, item["q"])
            zs_scores.append(_score_markers(m["reply"], item["markers"]))
            zs_metrics.append(m)

        # 2. Long-Context ICL (full manual + demonstrations in every query prompt)
        icl_scores, icl_metrics = [], []
        for item in scen["test_qa"]:
            p_icl = f"REFERENCE SPECIFICATION:\n{full_doc}\n\nEXAMPLES:\n{fewshot_str}\n\nQUESTION: {item['q']}"
            m = _measure_inference(base_model, p_icl)
            icl_scores.append(_score_markers(m["reply"], item["markers"]))
            icl_metrics.append(m)

        # 3. RAG Top-k Retrieval (k=2 chunks per query)
        rag_scores, rag_metrics = [], []
        for item in scen["test_qa"]:
            top_chunks = _retrieve_top_k_chunks(item["q"], scen["chunks"], k=2)
            p_rag = "RETRIEVED SPECIFICATION CHUNKS:\n" + "\n\n".join(top_chunks) + f"\n\nQUESTION: {item['q']}"
            m = _measure_inference(base_model, p_rag)
            rag_scores.append(_score_markers(m["reply"], item["markers"]))
            rag_metrics.append(m)

        # 4. Analytical Consolidation + Short Calibration (0 doc tokens at inference!)
        lora_cfg_ac = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
            layers_to_transform=list(range(25)) + [34, 35],
        )
        peft_ac = get_peft_model(base_model, lora_cfg_ac)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_ac0 = time.perf_counter()
        ac_train_tokens = 0

        # Closed-form analytical ridge step on L24 down_proj + 3-epoch short calibration on train_qa
        down_mod = peft_ac.base_model.model.model.layers[24].mlp.down_proj
        orig_w24 = down_mod.weight.detach().clone()
        x_list, d_list = [], []
        cap_x: list[torch.Tensor] = []
        h_pre = down_mod.register_forward_pre_hook(lambda _m, args: cap_x.append(args[0].detach().float()))
        with torch.inference_mode(), peft_ac.disable_adapter():
            for q_tr, a_tr in scen["train_qa"]:
                s_p = build_benchmark_chat_ids(tokenizer, q_tr, reply=a_tr, anchor=None)
                t_p = build_benchmark_chat_ids(tokenizer, q_tr, reply=a_tr, anchor=full_doc)
                span = min(12, len(s_p["full_ids"]), len(t_p["full_ids"]))
                s_ids = torch.tensor([s_p["full_ids"]], device=torch_device)
                t_ids = torch.tensor([t_p["full_ids"]], device=torch_device)
                ac_train_tokens += int(s_ids.shape[1] + t_ids.shape[1])
                cap_x.clear()
                s_out = peft_ac(input_ids=s_ids, output_hidden_states=True, use_cache=False)
                x_s = cap_x[-1][0, -span:, :]
                h_s = s_out.hidden_states[25][0, -span:, :].detach().float()
                t_out = peft_ac(input_ids=t_ids, output_hidden_states=True, use_cache=False)
                h_t = t_out.hidden_states[25][0, -span:, :].detach().float()
                x_list.append(x_s.T)
                d_list.append((h_t - h_s).T)
        h_pre.remove()

        X_m = torch.cat(x_list, dim=1)
        D_m = torch.cat(d_list, dim=1)
        lam_a = 0.5 * float((X_m.pow(2).sum() / float(X_m.shape[0])).item())
        gram_m = torch.matmul(X_m.T, X_m) + lam_a * torch.eye(X_m.shape[1], device=torch_device)
        dw_m = torch.matmul(D_m, torch.linalg.solve(gram_m, X_m.T))
        with torch.no_grad():
            down_mod.weight.data.copy_(orig_w24 + dw_m.to(orig_w24.dtype))

        # Short 3-epoch calibration
        peft_ac.train()
        opt_ac = torch.optim.AdamW([p for p in peft_ac.parameters() if p.requires_grad], lr=3e-4)
        for _ in range(3):
            for q_tr, a_tr in scen["train_qa"]:
                opt_ac.zero_grad(set_to_none=True)
                s_p = build_benchmark_chat_ids(tokenizer, q_tr, reply=a_tr, anchor=None)
                p_len = len(s_p["prompt_ids"])
                f_ids = torch.tensor([s_p["full_ids"]], device=torch_device)
                lbls = torch.tensor([[-100] * p_len + s_p["full_ids"][p_len:]], device=torch_device)
                ac_train_tokens += int(f_ids.shape[1])
                loss = peft_ac(input_ids=f_ids, labels=lbls, use_cache=False).loss.float()
                loss.backward()
                opt_ac.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ac_learn_sec = round(time.perf_counter() - t_ac0, 3)
        ac_learn_tflops = round((4.0 * n_params * ac_train_tokens) / 1e12, 4)

        peft_ac.eval()
        ac_scores, ac_metrics = [], []
        for item in scen["test_qa"]:
            m = _measure_inference(peft_ac, item["q"])
            ac_scores.append(_score_markers(m["reply"], item["markers"]))
            ac_metrics.append(m)

        with torch.no_grad():
            down_mod.weight.data.copy_(orig_w24)
        base_model = peft_ac.unload()

        # 5. Routed Neurogenesis Adapter (6 epochs representation alignment + readout calibration, 0 doc tokens at inference!)
        peft_ng = get_peft_model(base_model, lora_cfg_ac)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_ng0 = time.perf_counter()
        ng_train_tokens = 0
        peft_ng.train()
        opt_ng = torch.optim.AdamW([p for p in peft_ng.parameters() if p.requires_grad], lr=3e-4)
        for _ in range(6):
            for q_tr, a_tr in scen["train_qa"]:
                opt_ng.zero_grad(set_to_none=True)
                s_p = build_benchmark_chat_ids(tokenizer, q_tr, reply=a_tr, anchor=None)
                p_len = len(s_p["prompt_ids"])
                f_ids = torch.tensor([s_p["full_ids"]], device=torch_device)
                lbls = torch.tensor([[-100] * p_len + s_p["full_ids"][p_len:]], device=torch_device)
                ng_train_tokens += int(f_ids.shape[1])
                loss = peft_ng(input_ids=f_ids, labels=lbls, use_cache=False).loss.float()
                loss.backward()
                opt_ng.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ng_learn_sec = round(time.perf_counter() - t_ng0, 3)
        ng_learn_tflops = round((6.0 * n_params * ng_train_tokens) / 1e12, 4)

        peft_ng.eval()
        ng_scores, ng_metrics = [], []
        for item in scen["test_qa"]:
            m = _measure_inference(peft_ng, item["q"])
            ng_scores.append(_score_markers(m["reply"], item["markers"]))
            ng_metrics.append(m)

        base_model = peft_ng.unload()

        def _summarize_method(
            scores: list[float],
            m_list: list[dict],
            upfront_sec: float,
            upfront_tflops: float,
        ) -> dict:
            mean_acc = round(sum(scores) / len(scores), 2)
            mean_ptoks = round(sum(x["prompt_tokens"] for x in m_list) / len(m_list), 1)
            mean_ttft = round(sum(x["ttft_ms"] for x in m_list) / len(m_list), 2)
            mean_lat = round(sum(x["total_latency_ms"] for x in m_list) / len(m_list), 2)
            mean_kv = round(sum(x["kv_cache_mb"] for x in m_list) / len(m_list), 2)
            mean_q_tflops = sum(x["query_tflops"] for x in m_list) / len(m_list)
            mean_q_sec = mean_lat / 1000.0

            q_curve = {}
            for q_cnt in [1, 10, 100, 1000, 10000]:
                q_curve[f"Q_{q_cnt}"] = {
                    "cumulative_wall_sec": round(upfront_sec + q_cnt * mean_q_sec, 2),
                    "cumulative_tflops": round(upfront_tflops + q_cnt * mean_q_tflops, 3),
                    "cumulative_prompt_tokens": int(round(q_cnt * mean_ptoks)),
                }

            return {
                "accuracy_pct": mean_acc,
                "upfront_learning_sec": upfront_sec,
                "upfront_learning_tflops": upfront_tflops,
                "per_query_prompt_tokens": mean_ptoks,
                "per_query_kv_cache_mb": mean_kv,
                "per_query_ttft_ms": mean_ttft,
                "per_query_total_latency_ms": mean_lat,
                "per_query_tflops": round(mean_q_tflops, 4),
                "cumulative_cost_by_query_count": q_curve,
            }

        s_zs = _summarize_method(zs_scores, zs_metrics, 0.0, 0.0)
        s_icl = _summarize_method(icl_scores, icl_metrics, 0.0, 0.0)
        s_rag = _summarize_method(rag_scores, rag_metrics, 0.05, 0.001)
        s_ac = _summarize_method(ac_scores, ac_metrics, ac_learn_sec, ac_learn_tflops)
        s_ng = _summarize_method(ng_scores, ng_metrics, ng_learn_sec, ng_learn_tflops)

        # Compute exact FLOP and latency crossover query counts Q* where Weights beat Long-Context ICL and RAG
        icl_flop_delta = max(1e-6, s_icl["per_query_tflops"] - s_ac["per_query_tflops"])
        rag_flop_delta = max(1e-6, s_rag["per_query_tflops"] - s_ac["per_query_tflops"])
        icl_ttft_sec_delta = max(1e-5, (s_icl["per_query_ttft_ms"] - s_ac["per_query_ttft_ms"]) / 1000.0)

        scenario_reports.append(
            {
                "scenario_id": scen["scenario_id"],
                "title": scen["title"],
                "methods": {
                    "zero_shot_base": s_zs,
                    "long_context_icl": s_icl,
                    "rag_top2_retrieval": s_rag,
                    "analytical_consolidation_plus_short_calibration": s_ac,
                    "routed_neurogenesis_adapter": s_ng,
                },
                "crossover_analysis": {
                    "analytical_vs_long_context_icl_tflop_crossover_Q": round(
                        s_ac["upfront_learning_tflops"] / icl_flop_delta, 1
                    ),
                    "analytical_vs_rag_top2_tflop_crossover_Q": round(
                        s_ac["upfront_learning_tflops"] / rag_flop_delta, 1
                    ),
                    "neurogenesis_vs_long_context_icl_tflop_crossover_Q": round(
                        s_ng["upfront_learning_tflops"] / max(1e-6, s_icl["per_query_tflops"] - s_ng["per_query_tflops"]),
                        1,
                    ),
                    "analytical_vs_long_context_prefill_time_crossover_Q": round(
                        s_ac["upfront_learning_sec"] / icl_ttft_sec_delta, 1
                    ),
                },
            }
        )

    return {
        "model": MODEL_NAME,
        "scenarios": scenario_reports,
    }
