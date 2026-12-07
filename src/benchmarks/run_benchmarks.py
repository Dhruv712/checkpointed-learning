"""Core Continual Learning Benchmark Engine for TRACE (8-Task) and O-LoRA Standard CL (5-Task).

Evaluates our Mid-Layer Representation Teaching recipe (`L0–24` trainable, `L25–35` frozen)
against standard SFT and SOTA Continual Learning baselines on `Qwen/Qwen3-4B`:
  - `base_zeroshot` & `teacher_icl` (Non-training lower/upper reference bounds)
  - `seq_sft_full` (Standard Sequential LoRA across all 36 layers `L0–35`)
  - `o_lora` (Orthogonal Subspace LoRA across `L0–35`, Wang et al. EMNLP 2023)
  - `seq_rep_align_naive` (Our Hybrid Rep-Align on `L0–24`, single shared adapter)
  - `seq_rep_align_nullspace` (Our Hybrid Rep-Align on `L0–24` + SVD Null-Space Projection + 2 exemplars/task)
  - `seq_rep_align_neurogenesis` (Our `L0–24` rank-4 branch per task + Layer-20 Prototype Router & Domain Gate,
    reporting both Learned Prompt-Only Routing and Oracle Routing)
"""

import json
import math
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
CL_ROOT = THIS_DIR.parent
CORE_DIR = CL_ROOT / "core"
for p in (CL_ROOT, CORE_DIR, THIS_DIR):
    if str(p) in sys.path:
        sys.path.remove(str(p))
    sys.path.insert(0, str(p))

from config import (
    ADAPTERS_DIR,
    ALIGN_LAYERS,
    BASE_SYSTEM_PROMPT,
    CUTOFF_LAYER,
    DATA_DIR,
    FIXED_LORA_ALPHA,
    FIXED_LORA_R,
    LORA_DROPOUT,
    MODEL_NAME,
    NEUROGENESIS_ALPHA,
    NEUROGENESIS_R,
    RESULTS_DIR,
    ROUTER_LAYER,
    SEED,
    TARGET_MODULES,
)
from core.config import model_slug, resolve_layer_spec
from metrics import score_benchmark_example


def _results_dir_for_model(benchmark_name: str, model_name: str) -> Path:
    base = RESULTS_DIR / benchmark_name
    if model_name == "Qwen/Qwen3-4B":
        return base
    return base / model_slug(model_name)


def build_benchmark_chat_ids(
    tokenizer,
    question: str,
    reply: str | None = None,
    anchor: str | None = None,
    fewshot_examples: list[dict] | None = None,
) -> dict:
    """Build tokenized prompt_ids and full_ids for Student (no anchor/fewshot) or Teacher (anchor + 2-shot)."""
    system = BASE_SYSTEM_PROMPT
    if anchor:
        system = (
            f"{BASE_SYSTEM_PROMPT}\n\n"
            f"{anchor}\n"
            "Follow the exact output format shown in the demonstrations."
        )

    prompt_msgs = [{"role": "system", "content": system}]
    if fewshot_examples:
        for fs in fewshot_examples:
            prompt_msgs.append({"role": "user", "content": fs["question"]})
            prompt_msgs.append({"role": "assistant", "content": fs["expert_reply"]})
    prompt_msgs.append({"role": "user", "content": question})

    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    if reply is None:
        return {"prompt_ids": prompt_ids, "full_ids": prompt_ids, "reply_len": 0}

    full_msgs = [*prompt_msgs, {"role": "assistant", "content": reply}]
    full_text = tokenizer.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    reply_len = max(1, len(full_ids) - len(prompt_ids))
    return {"prompt_ids": prompt_ids, "full_ids": full_ids, "reply_len": reply_len}


def generate_benchmark_reply(
    model,
    tokenizer,
    question: str,
    anchor: str | None = None,
    fewshot_examples: list[dict] | None = None,
    max_new_tokens: int = 32,
) -> str:
    import torch

    device = next(model.parameters()).device
    pack = build_benchmark_chat_ids(
        tokenizer, question, reply=None, anchor=anchor, fewshot_examples=fewshot_examples
    )
    input_ids = torch.tensor([pack["prompt_ids"]], device=device)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        out_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        gen_ids = out_ids[0, input_ids.shape[1] :]
        return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def generate_benchmark_replies_batch(
    model,
    tokenizer,
    questions: list[str],
    anchor: str | None = None,
    fewshot_examples: list[dict] | None = None,
    max_new_tokens: int = 32,
    batch_size: int = 8,
) -> list[str]:
    import torch

    if not questions:
        return []
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    all_prompt_ids = [
        build_benchmark_chat_ids(
            tokenizer, q, reply=None, anchor=anchor, fewshot_examples=fewshot_examples
        )["prompt_ids"]
        for q in questions
    ]
    replies: list[str] = []
    for start in range(0, len(all_prompt_ids), batch_size):
        chunk = all_prompt_ids[start : start + batch_size]
        max_len = max(len(ids) for ids in chunk)
        padded_ids = [[pad_id] * (max_len - len(ids)) + ids for ids in chunk]
        attn_masks = [[0] * (max_len - len(ids)) + [1] * len(ids) for ids in chunk]
        input_ids = torch.tensor(padded_ids, dtype=torch.long, device=device)
        attention_mask = torch.tensor(attn_masks, dtype=torch.long, device=device)
        with torch.inference_mode():
            out_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )
        for row_idx in range(len(chunk)):
            gen_ids = out_ids[row_idx, max_len:]
            replies.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
    return replies


def weighted_question_align_loss(
    student_h,
    teacher_h,
    gen_h,
    q_span: int,
    q_weight: float = 3.0,
    a_weight: float = 1.0,
):
    """Align Student mid-layer states to Teacher states with 3x weight on the question tail."""
    import torch
    import torch.nn.functional as F

    s = student_h.float()
    t = teacher_h.float().detach()
    total_len = s.shape[0]
    q_len = min(q_span, total_len)
    a_len = max(0, total_len - q_len)

    weights = torch.cat(
        [
            torch.full((q_len,), q_weight, device=s.device),
            torch.full((a_len,), a_weight, device=s.device),
        ]
    )
    weights = weights / weights.mean().clamp(min=1e-6)

    token_mse = (s - t).pow(2).mean(dim=-1) / (t.pow(2).mean().clamp(min=1e-6))
    weighted_mse = (token_mse * weights).mean()

    token_cos = 1.0 - F.cosine_similarity(s, t, dim=-1)
    weighted_cos = (token_cos * weights).mean()

    if gen_h is not None:
        g = gen_h.float().detach()
        s_shift = s - g
        t_shift = t - g
        shift_cos = 1.0 - F.cosine_similarity(s_shift, t_shift, dim=-1)
        weighted_shift = (shift_cos * weights).mean()
        return weighted_mse + weighted_cos + 1.5 * weighted_shift

    return weighted_mse + weighted_cos


# ---------------------------------------------------------------------------
# Phase 1: All-Layer Representation & Prototype Routing Probe
# ---------------------------------------------------------------------------
def probe_benchmark_layers(
    benchmark_name: str = "trace_8task",
    device: str | None = None,
    model_name: str = MODEL_NAME,
) -> dict:
    """Scan all layers of a Qwen model on benchmark tasks for Teacher shift subspace and task prototype separability."""
    import torch
    import torch.nn.functional as F
    from runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed

    set_seed(SEED)
    torch_device = torch.device(device) if device else pick_device()
    tokenizer = load_tokenizer(model_name)
    model = load_causal_lm(model_name, torch_device, pick_dtype(torch_device))
    model.eval()

    train_data = json.loads((DATA_DIR / benchmark_name / "train_60.json").read_text())
    task_order = train_data["task_order"]
    all_examples = train_data["examples"]

    by_task: dict[str, list[dict]] = {t: [] for t in task_order}
    for ex in all_examples:
        by_task[ex["scenario"]].append(ex)

    # Use 4 probe examples per task (and 2 other examples from the same task as few-shot Teacher demonstrations)
    probe_items = []
    for t in task_order:
        items = by_task[t]
        fewshot = items[:2]
        for ex in items[2:6]:
            b_ids = torch.tensor(
                [build_benchmark_chat_ids(tokenizer, ex["question"])["prompt_ids"]],
                device=torch_device,
            )
            t_ids = torch.tensor(
                [
                    build_benchmark_chat_ids(
                        tokenizer, ex["question"], anchor=ex["anchor"], fewshot_examples=fewshot
                    )["prompt_ids"]
                ],
                device=torch_device,
            )
            with torch.inference_mode():
                b_out = model(b_ids, output_hidden_states=True, use_cache=False)
                base_h = [h[0, -1, :].detach().float().cpu() for h in b_out.hidden_states[1:]]
                del b_out
                t_out = model(t_ids, output_hidden_states=True, use_cache=False)
                teach_h = [h[0, -1, :].detach().float().cpu() for h in t_out.hidden_states[1:]]
                del t_out
            probe_items.append(
                {
                    "task": t,
                    "base_h": base_h,
                    "teach_h": teach_h,
                }
            )

    num_layers = len(probe_items[0]["base_h"])
    layer_rows = []
    for l_idx in range(num_layers):
        b_mat = torch.stack([it["base_h"][l_idx] for it in probe_items], dim=0)
        t_mat = torch.stack([it["teach_h"][l_idx] for it in probe_items], dim=0)
        shifts = t_mat - b_mat

        cos_dist = (1.0 - F.cosine_similarity(b_mat, t_mat, dim=-1)).mean().item()
        rel_l2 = (shifts.norm(dim=-1) / b_mat.norm(dim=-1).clamp(min=1e-6)).mean().item()

        # Within-task SVD concentration and LOO shift cosine
        task_top1_vars = []
        task_loo_cos = []
        for t in task_order:
            t_indices = [i for i, it in enumerate(probe_items) if it["task"] == t]
            t_shifts = shifts[t_indices]
            _, s_vals, _ = torch.linalg.svd(t_shifts, full_matrices=False)
            var = s_vals.pow(2)
            task_top1_vars.append(float((var[0] / var.sum().clamp(min=1e-8)).item()))
            for idx_in_t in range(len(t_indices)):
                others = [k for k in range(len(t_indices)) if k != idx_in_t]
                mean_other = t_shifts[others].mean(dim=0, keepdim=True)
                c = F.cosine_similarity(t_shifts[idx_in_t : idx_in_t + 1], mean_other, dim=-1).item()
                task_loo_cos.append(float(c))

        # Cross-task Leave-One-Out prototype routing accuracy at Layer l_idx (using base_h)
        global_mean = b_mat.mean(dim=0, keepdim=True)
        b_centered = F.normalize(b_mat - global_mean, dim=-1)
        correct_route = 0
        for i, it in enumerate(probe_items):
            vec = b_centered[i]
            best_t, best_sim = None, -1e9
            for t in task_order:
                t_idx = [j for j, other in enumerate(probe_items) if other["task"] == t and j != i]
                proto = F.normalize(b_centered[t_idx].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
                sim = float(torch.dot(vec, proto).item())
                if sim > best_sim:
                    best_sim = sim
                    best_t = t
            if best_t == it["task"]:
                correct_route += 1
        route_acc = round(100.0 * correct_route / len(probe_items), 2)

        layer_rows.append(
            {
                "layer": l_idx,
                "mean_cosine_distance": round(cos_dist, 4),
                "relative_l2_shift": round(rel_l2, 4),
                "within_task_top1_svd_var": round(sum(task_top1_vars) / len(task_top1_vars), 4),
                "within_task_loo_cosine": round(sum(task_loo_cos) / len(task_loo_cos), 4),
                "loo_task_routing_acc_pct": route_acc,
            }
        )

    layer_spec = resolve_layer_spec(num_layers)
    mid_lo = max(4, num_layers // 4)
    mid_hi = min(num_layers - 4, (3 * num_layers) // 4)
    mid_candidates = [r for r in layer_rows if mid_lo <= r["layer"] <= mid_hi]
    best_router_row = max(
        mid_candidates,
        key=lambda r: (
            r["loo_task_routing_acc_pct"],
            r["within_task_loo_cosine"],
            -abs(r["layer"] - layer_spec["router_layer"]),
        ),
    )

    out_dir = _results_dir_for_model(benchmark_name, model_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "benchmark": benchmark_name,
        "model": model_name,
        "num_layers": num_layers,
        "hidden_size": int(getattr(model.config, "hidden_size", 0)),
        "num_tasks": len(task_order),
        "num_probe_examples": len(probe_items),
        "recommended_align_layers": layer_spec["align_layers"],
        "recommended_router_layer": layer_spec["router_layer"],
        "recommended_cutoff_layer": layer_spec["cutoff_layer"],
        "recommended_calibrated_top_layers": layer_spec["calibrated_top_layers"],
        "empirical_peak_router_layer": best_router_row["layer"],
        "empirical_peak_routing_acc_pct": best_router_row["loo_task_routing_acc_pct"],
        "layers": layer_rows,
    }
    (out_dir / "layer_probe.json").write_text(json.dumps(report, indent=2) + "\n")
    import gc

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


# ---------------------------------------------------------------------------
# Phase 2: Adapter Routing, O-LoRA Orthogonality, and Null-Space SVD Helpers
# ---------------------------------------------------------------------------
def _activate_adapters(peft_model, adapters: str | list[str], weights: list[float] | None = None, base_r: int = NEUROGENESIS_R) -> None:
    """Activate single or multiple LoRA adapters with specified scaling weights."""
    base_scale = float(NEUROGENESIS_ALPHA) / float(base_r)
    adapter_list = [adapters] if isinstance(adapters, str) else list(adapters)

    if len(adapter_list) == 1:
        w_map = {adapter_list[0]: 1.0}
    else:
        if weights and len(weights) == len(adapter_list):
            w_map = {a: float(w) for a, w in zip(adapter_list, weights)}
        else:
            w_map = {a: 1.0 / len(adapter_list) for a in adapter_list}

    if len(adapter_list) == 1:
        peft_model.set_adapter(adapter_list[0])
    else:
        try:
            peft_model.base_model.set_adapter(adapter_list)
        except Exception:
            pass

    for module in peft_model.modules():
        if hasattr(module, "lora_A"):
            if hasattr(module, "_active_adapter"):
                module._active_adapter = adapter_list if len(adapter_list) > 1 else adapter_list[0]
            if hasattr(module, "scaling") and isinstance(module.scaling, dict):
                for a_name in list(module.scaling.keys()):
                    module.scaling[a_name] = base_scale * w_map.get(a_name, 1.0)


def _compute_olora_orth_loss(peft_model, current_adapter: str, past_adapters: list[str]) -> "torch.Tensor":
    """Compute O-LoRA orthogonal subspace penalty sum_{i < t} ||A_i @ A_t^T||_F^2 (Wang et al. EMNLP 2023)."""
    import torch

    device = next(peft_model.parameters()).device
    if not past_adapters:
        return torch.tensor(0.0, device=device)

    orth_loss = torch.tensor(0.0, device=device)
    count = 0
    for module in peft_model.modules():
        if hasattr(module, "lora_A") and current_adapter in module.lora_A:
            a_cur = module.lora_A[current_adapter].weight.float()  # [r, d_in]
            for prev_a in past_adapters:
                if prev_a in module.lora_A:
                    a_prev = module.lora_A[prev_a].weight.detach().float()  # [r, d_in]
                    overlap = torch.matmul(a_prev, a_cur.T)  # [r, r]
                    orth_loss = orth_loss + (overlap.pow(2).sum())
                    count += 1
    return orth_loss / max(1, count)


def _collect_lora_a_subspaces(peft_model, input_batches: list, max_rank_per_task: int = 4) -> dict:
    import torch

    captured_inputs: dict[str, list[torch.Tensor]] = {}
    handles = []

    for name, module in peft_model.named_modules():
        if hasattr(module, "lora_A") and "default" in module.lora_A:
            captured_inputs[name] = []

            def make_hook(mod_name):
                def pre_hook(_mod, args):
                    if args and isinstance(args[0], torch.Tensor):
                        x = args[0].detach().float().reshape(-1, args[0].shape[-1])
                        captured_inputs[mod_name].append(x[-10:].cpu())

                return pre_hook

            handles.append(module.register_forward_pre_hook(make_hook(name)))

    peft_model.eval()
    with torch.inference_mode():
        for ids in input_batches:
            peft_model(input_ids=ids, use_cache=False)

    for h in handles:
        h.remove()

    device = next(peft_model.parameters()).device
    basis_map = {}
    for name, tensors in captured_inputs.items():
        if not tensors:
            continue
        mat = torch.cat(tensors, dim=0)
        u, _, _ = torch.linalg.svd(mat.T, full_matrices=False)
        k = min(max_rank_per_task, u.shape[1])
        basis_map[name] = u[:, :k].to(device)
    return basis_map


def _merge_subspace_bases(existing: dict, new_basis: dict, max_total_cols: int = 36) -> dict:
    import torch

    merged = dict(existing)
    for name, u_new in new_basis.items():
        if name not in merged:
            merged[name] = u_new
        else:
            combined = torch.cat([merged[name], u_new], dim=1)
            q, _ = torch.linalg.qr(combined.float())
            cols = min(max_total_cols, q.shape[1])
            merged[name] = q[:, :cols]
    return merged


def _project_lora_a_gradients(peft_model, subspace_bases: dict) -> None:
    import torch

    if not subspace_bases:
        return
    with torch.no_grad():
        for name, module in peft_model.named_modules():
            if name in subspace_bases and hasattr(module, "lora_A") and "default" in module.lora_A:
                grad = module.lora_A["default"].weight.grad
                if grad is not None:
                    u = subspace_bases[name].to(grad.dtype)
                    proj = torch.matmul(torch.matmul(grad, u), u.T)
                    grad.sub_(proj)


def _precompute_slora_base_subspaces(peft_model, rank: int = FIXED_LORA_R) -> dict:
    """Precompute top-r left singular vectors U_0^m of frozen base weights theta_0^m for SLoRA-Pre (ACL 2026)."""
    import torch

    base_u_map = {}
    with torch.no_grad():
        for name, module in peft_model.named_modules():
            if hasattr(module, "lora_A") and hasattr(module, "base_layer"):
                w0 = module.base_layer.weight.detach().float()
                u0, _, _ = torch.svd_lowrank(w0, q=min(rank + 4, min(w0.shape)), niter=2)
                base_u_map[name] = u0[:, :rank].cpu()
    return base_u_map


def _denoise_and_fold_slora_pre(
    peft_model,
    base_u_map: dict,
    candidate_ranks: tuple[int, ...] = (4, 6, 8, 10, 12),
) -> None:
    """Algorithm 1 of SLoRA-Pre (ACL 2026): SVD-denoise each task's LoRA update against U_0^m and fold into base_layer."""
    import torch

    with torch.no_grad():
        for name, module in peft_model.named_modules():
            if name not in base_u_map or not hasattr(module, "lora_A") or "default" not in module.lora_A:
                continue
            a_weight = module.lora_A["default"].weight.detach().float()  # [r, d_in]
            b_weight = module.lora_B["default"].weight.detach().float()  # [d_out, r]
            scale = float(module.scaling["default"]) if isinstance(module.scaling, dict) else float(module.scaling)

            # Fast exact thin SVD of delta_W = scale * B @ A via QR + r*r SVD
            qb, rb = torch.linalg.qr(b_weight)  # qb: [d_out, r], rb: [r, r]
            qa, ra = torch.linalg.qr(a_weight.T)  # qa: [d_in, r], ra: [r, r]
            core = scale * torch.matmul(rb, ra.T)  # [r, r]
            u_hat, s_vals, vh_hat = torch.linalg.svd(core, full_matrices=False)
            u_mat = torch.matmul(qb, u_hat)  # [d_out, r]
            v_mat = torch.matmul(qa, vh_hat.T)  # [d_in, r]

            u0 = base_u_map[name].to(u_mat.device)  # [d_out, r]
            r_max = u_mat.shape[1]

            # Rank singular directions of delta_W by their alignment with the base principal subspace U_0
            dir_scores = torch.matmul(u0.T, u_mat).pow(2).sum(dim=0)  # [r]
            sorted_idx = torch.argsort(dir_scores, descending=True)

            best_c = candidate_ranks[0]
            best_phi = -1.0
            for c in candidate_ranks:
                if c > r_max:
                    continue
                u0_c = u0[:, :c]
                u_c = u_mat[:, sorted_idx[:c]]
                # Normalized Grassmannian overlap phi_c = ||(U_{0,c})^T U_c||_F^2 / c
                overlap = torch.matmul(u0_c.T, u_c).pow(2).sum().item() / float(c)
                if overlap > best_phi:
                    best_phi = overlap
                    best_c = c

            keep_idx = sorted_idx[:best_c]
            u_keep = u_mat[:, keep_idx]
            s_keep = s_vals[keep_idx]
            v_keep = v_mat[:, keep_idx]

            delta_denoised = torch.matmul(u_keep * s_keep.unsqueeze(0), v_keep.T)
            w_target = module.base_layer.weight.data
            w_target.add_(delta_denoised.to(w_target.dtype))

            # Reset LoRA parameters for the next sequential task
            torch.nn.init.kaiming_uniform_(module.lora_A["default"].weight, a=math.sqrt(5))
            torch.nn.init.zeros_(module.lora_B["default"].weight)


def _extract_router_features(
    peft_model,
    question_ids,
    router_layer: int = ROUTER_LAYER,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Extract Base Router-Layer last-token and mean-pooled prompt features for prototype routing."""
    import torch

    with torch.inference_mode(), peft_model.disable_adapter():
        b_out = peft_model(question_ids, output_hidden_states=True, use_cache=False)
        seq_h20 = b_out.hidden_states[router_layer + 1][0].float()
        h20_last = seq_h20[-1, :]
        span = min(64, seq_h20.shape[0])
        h20_mean = seq_h20[-span:, :].mean(dim=0)
    return h20_last, h20_mean


def route_benchmark_question(
    peft_model,
    question_ids,
    neuro_routing: dict,
    check_domain_gate: bool = True,
) -> dict:
    """Route a prompt at Base Router Layer using combined last-token + mean-window prototype cosine similarity."""
    import torch
    import torch.nn.functional as F

    r_layer = int(neuro_routing.get("router_layer", ROUTER_LAYER))
    h20_last, h20_mean = _extract_router_features(peft_model, question_ids, router_layer=r_layer)

    domain_arrow = neuro_routing["domain_arrow"]
    domain_midpoint = neuro_routing["domain_midpoint"]
    domain_proj = float(torch.dot(h20_last, domain_arrow).item())

    if check_domain_gate and domain_proj < domain_midpoint:
        return {
            "in_domain": False,
            "domain_proj": round(domain_proj, 4),
            "domain_midpoint": round(domain_midpoint, 4),
            "selected_adapter": None,
            "scores": {},
        }

    center_last = neuro_routing["center_last"]
    center_mean = neuro_routing["center_mean"]
    v_last = F.normalize((h20_last - center_last).unsqueeze(0), dim=-1).squeeze(0)
    v_mean = F.normalize((h20_mean - center_mean).unsqueeze(0), dim=-1).squeeze(0)

    scores = {}
    for adapter_name, proto in neuro_routing["prototypes"].items():
        sim_last = float(torch.dot(v_last, proto["last"]).item())
        sim_mean = float(torch.dot(v_mean, proto["mean"]).item())
        scores[adapter_name] = round(0.55 * sim_last + 0.45 * sim_mean, 4)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    chosen = ranked[0][0] if ranked else None
    return {
        "in_domain": True,
        "domain_proj": round(domain_proj, 4),
        "domain_midpoint": round(domain_midpoint, 4),
        "selected_adapter": chosen,
        "scores": scores,
    }


def _evaluate_stage(
    peft_model,
    tokenizer,
    test_by_task: dict[str, list[dict]],
    observed_tasks: list[str],
    all_tasks: list[str],
    control_kl_trajectories: list[dict],
    method: str,
    neuro_routing: dict | None = None,
    oracle_routing: bool = False,
    evaluate_all_tasks: bool = False,
) -> dict:
    """Evaluate model after stage t on observed tasks (plus all tasks on final stage) and General Ability KL."""
    import torch
    import torch.nn.functional as F

    peft_model.eval()
    device = next(peft_model.parameters()).device

    tasks_to_eval = all_tasks if evaluate_all_tasks else [observed_tasks[-1]]
    task_scores: dict[str, float] = {}
    oracle_task_scores: dict[str, float] = {}
    routing_acc_by_task: dict[str, float] = {}

    is_neuro = method in {"seq_rep_align_neurogenesis", "seq_rep_align_neurogenesis_calibrated"}
    neuro_r = 8 if method == "seq_rep_align_neurogenesis_calibrated" else NEUROGENESIS_R
    eval_bs = 4 if int(getattr(peft_model.config, "num_hidden_layers", 36)) >= 60 else 8

    for t_idx, task_key in enumerate(tasks_to_eval):
        examples = test_by_task[task_key]
        true_adapter = f"task_{all_tasks.index(task_key) + 1}"
        max_toks = examples[0].get("max_new_tokens", 32) if examples else 32

        if is_neuro:
            route_hits = []
            by_chosen: dict[str, list[int]] = {}
            chosen_per_idx: list[str] = []
            for idx_ex, ex in enumerate(examples):
                if oracle_routing:
                    chosen = (
                        true_adapter
                        if true_adapter in neuro_routing["prototypes"]
                        else list(neuro_routing["prototypes"].keys())[-1]
                    )
                    route_hits.append(100.0)
                else:
                    q_ids = torch.tensor(
                        [build_benchmark_chat_ids(tokenizer, ex["question"])["prompt_ids"]],
                        device=device,
                    )
                    r_info = route_benchmark_question(peft_model, q_ids, neuro_routing, check_domain_gate=False)
                    chosen = r_info["selected_adapter"]
                    route_hits.append(100.0 if chosen == true_adapter else 0.0)
                chosen_per_idx.append(chosen)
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

            if evaluate_all_tasks and not oracle_routing:
                misrouted_idx = [i for i, ch in enumerate(chosen_per_idx) if ch != true_adapter]
                if not misrouted_idx:
                    oracle_task_scores[task_key] = round(sum(scores) / max(1, len(scores)), 2)
                else:
                    oracle_scores = list(scores)
                    _activate_adapters(peft_model, true_adapter, base_r=neuro_r)
                    m_qs = [examples[i]["question"] for i in misrouted_idx]
                    m_reps = generate_benchmark_replies_batch(
                        peft_model, tokenizer, m_qs, max_new_tokens=max_toks, batch_size=eval_bs
                    )
                    for i, rep in zip(misrouted_idx, m_reps):
                        oracle_scores[i] = score_benchmark_example(rep, examples[i])
                    oracle_task_scores[task_key] = round(sum(oracle_scores) / max(1, len(oracle_scores)), 2)

        elif method == "o_lora":
            active_list = [f"task_{i + 1}" for i in range(len(observed_tasks))]
            scale_w = [1.0 / math.sqrt(len(active_list)) for _ in active_list]
            _activate_adapters(peft_model, active_list, weights=scale_w, base_r=NEUROGENESIS_R)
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

    # General Ability Preservation Audit: Exact Token-Level KL(P_base || P_trained) on held-out general controls
    kl_vals = []
    gate_bypass_hits = []
    for kl_item in control_kl_trajectories:
        q_ids = kl_item["prompt_ids"]
        full_ids = kl_item["full_ids"]
        p_len = kl_item["prompt_len"]
        b_logits = kl_item["base_logits"]

        if is_neuro and not oracle_routing:
            r_info = route_benchmark_question(peft_model, q_ids, neuro_routing, check_domain_gate=True)
            chosen = r_info["selected_adapter"]
        elif is_neuro and oracle_routing:
            chosen = None
        elif method == "o_lora":
            chosen = [f"task_{i + 1}" for i in range(len(observed_tasks))]
        else:
            chosen = "default"

        if chosen is None:
            kl_vals.append(0.0)
            gate_bypass_hits.append(100.0)
        else:
            gate_bypass_hits.append(0.0)
            if is_neuro:
                _activate_adapters(peft_model, chosen, base_r=neuro_r)
            elif method == "o_lora":
                scale_w = [1.0 / math.sqrt(len(chosen)) for _ in chosen]
                _activate_adapters(peft_model, chosen, weights=scale_w, base_r=NEUROGENESIS_R)
            with torch.inference_mode():
                t_logits = peft_model(full_ids, use_cache=False).logits[0, p_len - 1 : -1, :].float()
                b_log_p = F.log_softmax(b_logits.to(device), dim=-1)
                t_log_p = F.log_softmax(t_logits, dim=-1)
                kl_val = float(torch.sum(b_log_p.exp() * (b_log_p - t_log_p), dim=-1).mean().item())
                del t_logits, b_log_p, t_log_p
            kl_vals.append(kl_val)

    obs_scores = [task_scores[t] for t in tasks_to_eval]
    return {
        "observed_macro_score": round(sum(obs_scores) / max(1, len(obs_scores)), 2),
        "task_scores": task_scores,
        "oracle_task_scores": oracle_task_scores if oracle_task_scores else None,
        "oracle_macro_score": round(sum(oracle_task_scores.values()) / len(oracle_task_scores), 2)
        if oracle_task_scores
        else None,
        "routing_acc_by_task": routing_acc_by_task if routing_acc_by_task else None,
        "macro_routing_acc": round(sum(routing_acc_by_task.values()) / len(routing_acc_by_task), 2)
        if routing_acc_by_task
        else None,
        "general_control_kl_div": round(sum(kl_vals) / max(1, len(kl_vals)), 4),
        "general_domain_gate_bypass_pct": round(sum(gate_bypass_hits) / max(1, len(gate_bypass_hits)), 2)
        if is_neuro
        else None,
    }


# ---------------------------------------------------------------------------
# Phase 3: Static Reference Bounds (Base Zero-Shot & Prompted Teacher ICL)
# ---------------------------------------------------------------------------
def evaluate_static_baselines(
    benchmark_name: str = "trace_8task",
    device: str | None = None,
    model_name: str = MODEL_NAME,
) -> dict:
    """Evaluate untouched Base Model (Zero-Shot) and Prompted Teacher (Anchor + 2-Shot ICL)."""
    import torch
    from runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed

    set_seed(SEED)
    torch_device = torch.device(device) if device else pick_device()
    tokenizer = load_tokenizer(model_name)
    model = load_causal_lm(model_name, torch_device, pick_dtype(torch_device))
    model.eval()

    train_data = json.loads((DATA_DIR / benchmark_name / "train_60.json").read_text())
    test_data = json.loads((DATA_DIR / benchmark_name / "test.json").read_text())
    task_order = train_data["task_order"]

    fewshot_by_task: dict[str, list[dict]] = {t: [] for t in task_order}
    for ex in train_data["examples"]:
        if len(fewshot_by_task[ex["scenario"]]) < 2:
            fewshot_by_task[ex["scenario"]].append(ex)

    test_by_task: dict[str, list[dict]] = {t: [] for t in task_order}
    for ex in test_data["examples"]:
        test_by_task[ex["scenario"]].append(ex)

    base_scores = {}
    teacher_scores = {}
    eval_bs = 4 if "32b" in model_name.lower() else 8
    for task_key in task_order:
        examples = test_by_task[task_key]
        fs = fewshot_by_task[task_key]
        max_toks = examples[0].get("max_new_tokens", 32) if examples else 32
        anchor_text = examples[0]["anchor"] if examples else None
        qs = [ex["question"] for ex in examples]
        b_reps = generate_benchmark_replies_batch(
            model, tokenizer, qs, max_new_tokens=max_toks, batch_size=eval_bs
        )
        t_reps = generate_benchmark_replies_batch(
            model,
            tokenizer,
            qs,
            anchor=anchor_text,
            fewshot_examples=fs,
            max_new_tokens=max_toks,
            batch_size=eval_bs,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        b_list = [score_benchmark_example(rep, ex) for rep, ex in zip(b_reps, examples)]
        t_list = [score_benchmark_example(rep, ex) for rep, ex in zip(t_reps, examples)]
        base_scores[task_key] = round(sum(b_list) / max(1, len(b_list)), 2)
        teacher_scores[task_key] = round(sum(t_list) / max(1, len(t_list)), 2)

    res = {
        "benchmark": benchmark_name,
        "model": model_name,
        "base_zeroshot": {
            "final_macro_score": round(sum(base_scores.values()) / len(base_scores), 2),
            "task_scores": base_scores,
            "general_control_kl_div": 0.0,
        },
        "teacher_icl_upper_bound": {
            "final_macro_score": round(sum(teacher_scores.values()) / len(teacher_scores), 2),
            "task_scores": teacher_scores,
        },
    }
    out_dir = _results_dir_for_model(benchmark_name, model_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "static_baselines.json").write_text(json.dumps(res, indent=2) + "\n")
    import gc

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# Phase 4: Sequential Continual Learning Runner
# ---------------------------------------------------------------------------
def run_continual_benchmark(
    benchmark_name: str = "trace_8task",
    method: str = "seq_rep_align_neurogenesis",
    train_per_task: int = 60,
    epochs_per_task: int = 6,
    lr: float = 2.5e-4,
    device: str | None = None,
    model_name: str = MODEL_NAME,
) -> dict:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed

    valid_methods = {
        "seq_sft_full",
        "o_lora",
        "slora_pre",
        "seq_rep_align_naive",
        "seq_rep_align_nullspace",
        "seq_rep_align_neurogenesis",
        "seq_rep_align_nullspace_calibrated",
        "seq_rep_align_neurogenesis_calibrated",
    }
    if method not in valid_methods:
        raise ValueError(f"Unknown continual method: {method!r}")

    set_seed(SEED)
    torch_device = torch.device(device) if device else pick_device()
    tokenizer = load_tokenizer(model_name)
    base_model = load_causal_lm(model_name, torch_device, pick_dtype(torch_device))
    base_model.eval()
    num_layers = int(getattr(base_model.config, "num_hidden_layers", 36))
    layer_spec = resolve_layer_spec(num_layers)
    active_align_layers = layer_spec["align_layers"]
    active_router_layer = layer_spec["router_layer"]
    active_cutoff_layer = layer_spec["cutoff_layer"]
    calibrated_layers = layer_spec["calibrated_layers"]

    train_file = DATA_DIR / benchmark_name / f"train_{train_per_task}.json"
    train_data = json.loads(train_file.read_text())
    test_data = json.loads((DATA_DIR / benchmark_name / "test.json").read_text())

    task_order = train_data["task_order"]
    all_examples = train_data["examples"]
    controls = train_data.get("control_prompts", [])
    heldout_controls = test_data.get("heldout_controls", [])

    # Select 2 seed examples per task for Teacher few-shot prompting
    fewshot_by_task: dict[str, list[dict]] = {t: [] for t in task_order}
    for ex in all_examples:
        if len(fewshot_by_task[ex["scenario"]]) < 2:
            fewshot_by_task[ex["scenario"]].append(ex)

    test_by_task: dict[str, list[dict]] = {t: [] for t in task_order}
    for ex in test_data["examples"]:
        test_by_task[ex["scenario"]].append(ex)

    # Precompute Teacher & Base mid-layer representations and Router features
    q_tail = 10
    a_prefix = 8
    by_task: dict[str, list[dict]] = {t: [] for t in task_order}
    need_hidden = method in {
        "seq_rep_align_naive",
        "seq_rep_align_nullspace",
        "seq_rep_align_neurogenesis",
        "seq_rep_align_nullspace_calibrated",
        "seq_rep_align_neurogenesis_calibrated",
    }
    is_calibrated = method in {
        "seq_rep_align_nullspace_calibrated",
        "seq_rep_align_neurogenesis_calibrated",
    }
    is_neuro = method in {"seq_rep_align_neurogenesis", "seq_rep_align_neurogenesis_calibrated"}
    is_nullspace = method in {"seq_rep_align_nullspace", "seq_rep_align_nullspace_calibrated"}
    neuro_r = 8 if method == "seq_rep_align_neurogenesis_calibrated" else NEUROGENESIS_R

    for ex in all_examples:
        t_key = ex["scenario"]
        fs = [cand for cand in fewshot_by_task[t_key] if cand["id"] != ex["id"]][:2]
        if not fs:
            fs = fewshot_by_task[t_key][:1]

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
            teacher_anchor = (
                f"{ex['anchor']}\nPrivileged Reference Target: {ex['expert_reply'][:120]}"
                if is_calibrated
                else ex["anchor"]
            )
            t_pack = build_benchmark_chat_ids(
                tokenizer,
                ex["question"],
                reply=ex["expert_reply"],
                anchor=teacher_anchor,
                fewshot_examples=fs,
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

    # Precompute General Ability Control trajectories for exact token-level KL(P_base || P_trained)
    control_kl_trajectories = []
    for ctrl in heldout_controls:
        base_reply = generate_benchmark_reply(base_model, tokenizer, ctrl["question"], max_new_tokens=96)
        full_pack = build_benchmark_chat_ids(tokenizer, ctrl["question"], reply=base_reply)
        p_ids = torch.tensor([full_pack["prompt_ids"]], device=torch_device)
        f_ids = torch.tensor([full_pack["full_ids"]], device=torch_device)
        p_len = len(full_pack["prompt_ids"])
        with torch.inference_mode():
            b_logits = base_model(f_ids, use_cache=False).logits[0, p_len - 1 : -1, :].detach().float().cpu()
        control_kl_trajectories.append(
            {
                "id": ctrl["id"],
                "category": ctrl["category"],
                "prompt_ids": p_ids,
                "full_ids": f_ids,
                "prompt_len": p_len,
                "base_logits": b_logits,
            }
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Initialize PEFT model according to method
    slora_base_u_map: dict = {}
    if method in {"seq_sft_full", "slora_pre"}:
        peft_cfg = LoraConfig(
            r=FIXED_LORA_R,
            lora_alpha=FIXED_LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        )
        peft_model = get_peft_model(base_model, peft_cfg)
        if method == "slora_pre":
            slora_base_u_map = _precompute_slora_base_subspaces(peft_model, rank=FIXED_LORA_R)
    elif method == "o_lora":
        peft_cfg = LoraConfig(
            r=NEUROGENESIS_R,
            lora_alpha=NEUROGENESIS_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        )
        peft_model = get_peft_model(base_model, peft_cfg, adapter_name="task_1")
    elif method in {"seq_rep_align_naive", "seq_rep_align_nullspace", "seq_rep_align_nullspace_calibrated"}:
        peft_cfg = LoraConfig(
            r=FIXED_LORA_R,
            lora_alpha=FIXED_LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
            layers_to_transform=calibrated_layers if is_calibrated else list(range(active_cutoff_layer + 1)),
        )
        peft_model = get_peft_model(base_model, peft_cfg)
    else:  # seq_rep_align_neurogenesis / seq_rep_align_neurogenesis_calibrated
        peft_cfg = LoraConfig(
            r=neuro_r,
            lora_alpha=NEUROGENESIS_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
            layers_to_transform=calibrated_layers if is_calibrated else list(range(active_cutoff_layer + 1)),
        )
        peft_model = get_peft_model(base_model, peft_cfg, adapter_name="task_1")

    subspace_bases: dict = {}
    past_task_exemplars: list[dict] = []
    past_olora_adapters: list[str] = []
    stages_log = []

    for stage_idx, task_key in enumerate(task_order, start=1):
        task_items = by_task[task_key]
        adapter_name = f"task_{stage_idx}"

        if method == "o_lora":
            if stage_idx > 1:
                new_cfg = LoraConfig(
                    r=NEUROGENESIS_R,
                    lora_alpha=NEUROGENESIS_ALPHA,
                    lora_dropout=LORA_DROPOUT,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=TARGET_MODULES,
                )
                peft_model.add_adapter(adapter_name, new_cfg)
            _activate_adapters(peft_model, adapter_name, base_r=NEUROGENESIS_R)

        elif is_neuro:
            if stage_idx > 1:
                new_cfg = LoraConfig(
                    r=neuro_r,
                    lora_alpha=NEUROGENESIS_ALPHA,
                    lora_dropout=LORA_DROPOUT,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=TARGET_MODULES,
                    layers_to_transform=calibrated_layers if is_calibrated else list(range(active_cutoff_layer + 1)),
                )
                peft_model.add_adapter(adapter_name, new_cfg)
            _activate_adapters(peft_model, adapter_name, base_r=neuro_r)

            seen_task_l20_last.extend([it["prompt_l20_last"] for it in task_items])
            seen_task_l20_mean.extend([it["prompt_l20_mean"] for it in task_items])
            center_last = torch.stack(seen_task_l20_last, dim=0).mean(dim=0)
            center_mean = torch.stack(seen_task_l20_mean, dim=0).mean(dim=0)

            arrow = F.normalize((center_last - ctrl_mean).unsqueeze(0), dim=-1).squeeze(0)
            # Set domain gate threshold at 35% from control mean toward benchmark mean so general prompts are bypassed
            c_proj = float(torch.dot(ctrl_mean, arrow).item())
            t_proj = float(torch.dot(center_last, arrow).item())
            midpoint = c_proj + 0.35 * (t_proj - c_proj)

            neuro_routing["center_last"] = center_last
            neuro_routing["center_mean"] = center_mean
            neuro_routing["domain_arrow"] = arrow
            neuro_routing["domain_midpoint"] = midpoint

            for prev_idx in range(1, stage_idx + 1):
                prev_key = task_order[prev_idx - 1]
                vecs_last = [
                    F.normalize((it["prompt_l20_last"] - center_last).unsqueeze(0), dim=-1)
                    for it in by_task[prev_key]
                ]
                vecs_mean = [
                    F.normalize((it["prompt_l20_mean"] - center_mean).unsqueeze(0), dim=-1)
                    for it in by_task[prev_key]
                ]
                neuro_routing["prototypes"][f"task_{prev_idx}"] = {
                    "last": F.normalize(torch.cat(vecs_last, dim=0).mean(dim=0, keepdim=True), dim=-1).squeeze(0),
                    "mean": F.normalize(torch.cat(vecs_mean, dim=0).mean(dim=0, keepdim=True), dim=-1).squeeze(0),
                }

        peft_model.train()
        trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

        for _epoch in range(epochs_per_task):
            for idx, item in enumerate(task_items):
                optimizer.zero_grad(set_to_none=True)

                if method in {"seq_sft_full", "slora_pre"}:
                    out = peft_model(input_ids=item["full_ids"], labels=item["full_labels"], use_cache=False)
                    total_loss = out.loss.float()
                    total_loss.backward()
                    del out, total_loss

                elif method == "o_lora":
                    out = peft_model(input_ids=item["full_ids"], labels=item["full_labels"], use_cache=False)
                    orth_loss = _compute_olora_orth_loss(peft_model, adapter_name, past_olora_adapters)
                    total_loss = out.loss.float() + 0.5 * orth_loss
                    total_loss.backward()
                    del out, orth_loss, total_loss

                else:
                    if is_calibrated:
                        # Teacher-to-Gold curriculum: scaffold mid-layer subspace first, then calibrate readout
                        if _epoch < max(1, epochs_per_task // 2):
                            w_align, w_read = 0.85, 0.80
                        else:
                            w_align, w_read = 0.30, 1.25
                        w_rep, w_pst = 0.4, 0.9
                    else:
                        w_align, w_read, w_rep, w_pst = 1.0, 0.5, 0.5, 0.8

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
                    loss_readout = out.loss.float()
                    main_loss = w_align * loss_align + w_read * loss_readout
                    main_loss.backward()
                    del out, loss_align, loss_readout, main_loss

                    ctrl = cached_ctrl[idx % len(cached_ctrl)]
                    c_out = peft_model(input_ids=ctrl["ids"], output_hidden_states=True, use_cache=False)
                    loss_replay = torch.tensor(0.0, device=torch_device)
                    for l_idx in active_align_layers:
                        s_c = c_out.hidden_states[l_idx + 1][0, -8:, :]
                        t_c = ctrl["targets"][l_idx]
                        loss_replay = loss_replay + F.mse_loss(s_c.float(), t_c.float()) / (
                            t_c.float().pow(2).mean().clamp(min=1e-6)
                        )
                    loss_replay = w_rep * (loss_replay / len(active_align_layers))
                    loss_replay.backward()
                    del c_out, loss_replay

                    if is_nullspace and past_task_exemplars:
                        past_ex = past_task_exemplars[(_epoch * len(task_items) + idx) % len(past_task_exemplars)]
                        p_out = peft_model(
                            input_ids=past_ex["full_ids"],
                            labels=past_ex["full_labels"],
                            output_hidden_states=True,
                            use_cache=False,
                        )
                        p_span = past_ex["span_len"]
                        p_p_end = past_ex["student_prefix_ids"].shape[1]
                        loss_past = torch.tensor(0.0, device=torch_device)
                        for l_idx in active_align_layers:
                            ps_h = p_out.hidden_states[l_idx + 1][0, p_p_end - p_span : p_p_end, :]
                            pt_h = past_ex["teach_targets"][l_idx].to(torch_device)
                            pg_h = past_ex["gen_targets"][l_idx].to(torch_device)
                            loss_past = loss_past + weighted_question_align_loss(ps_h, pt_h, pg_h, past_ex["q_span"])
                        loss_past = w_pst * (
                            (loss_past / len(active_align_layers)) + (0.7 if is_calibrated else 0.4) * p_out.loss.float()
                        )
                        loss_past.backward()
                        del p_out, loss_past

                if is_nullspace and subspace_bases:
                    _project_lora_a_gradients(peft_model, subspace_bases)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

        if method == "o_lora":
            past_olora_adapters.append(adapter_name)

        if method == "slora_pre":
            _denoise_and_fold_slora_pre(peft_model, slora_base_u_map)

        if is_nullspace:
            sample_inputs = [it["student_prefix_ids"] for it in task_items[:8]]
            if stage_idx == 1:
                sample_inputs += [c["ids"] for c in cached_ctrl[:4]]
            new_basis = _collect_lora_a_subspaces(peft_model, sample_inputs, max_rank_per_task=4)
            subspace_bases = _merge_subspace_bases(subspace_bases, new_basis, max_total_cols=36)
            past_task_exemplars.extend(task_items[: (4 if is_calibrated else 2)])

        observed_tasks = task_order[:stage_idx]
        is_final_stage = stage_idx == len(task_order)
        eval_snap = _evaluate_stage(
            peft_model=peft_model,
            tokenizer=tokenizer,
            test_by_task=test_by_task,
            observed_tasks=observed_tasks,
            all_tasks=task_order,
            control_kl_trajectories=control_kl_trajectories,
            method=method,
            neuro_routing=neuro_routing,
            oracle_routing=False,
            evaluate_all_tasks=is_final_stage,
        )
        eval_snap["stage"] = stage_idx
        eval_snap["taught_task"] = task_key
        stages_log.append(eval_snap)

    oracle_macro_p = stages_log[-1].get("oracle_macro_score") if is_neuro else None
    oracle_task_scores_final = stages_log[-1].get("oracle_task_scores") if is_neuro else None

    num_tasks = len(task_order)
    diag_scores = [stages_log[t]["task_scores"][task_order[t]] for t in range(num_tasks)]
    final_scores = [stages_log[-1]["task_scores"][task_order[t]] for t in range(num_tasks)]
    forgetting_per_task = [diag_scores[t] - final_scores[t] for t in range(num_tasks - 1)]

    acquisition_d = round(sum(diag_scores) / num_tasks, 2)
    final_macro_p = round(sum(final_scores) / num_tasks, 2)
    avg_forgetting = round(sum(forgetting_per_task) / max(1, len(forgetting_per_task)), 2)
    bwt = round(-avg_forgetting, 2)

    summary = {
        "benchmark": benchmark_name,
        "method": method,
        "model": model_name,
        "train_per_task": train_per_task,
        "epochs_per_task": epochs_per_task,
        "acquisition_macro_D": acquisition_d,
        "final_macro_score_P": final_macro_p,
        "average_forgetting_F": avg_forgetting,
        "backward_transfer_BWT": bwt,
        "final_general_control_kl_div": stages_log[-1]["general_control_kl_div"],
        "final_macro_routing_acc": stages_log[-1].get("macro_routing_acc"),
        "oracle_final_macro_score_P": oracle_macro_p,
        "oracle_routing_gap": round(oracle_macro_p - final_macro_p, 2) if oracle_macro_p is not None else None,
        "diagonal_task_scores": {task_order[t]: diag_scores[t] for t in range(num_tasks)},
        "final_task_scores": {task_order[t]: final_scores[t] for t in range(num_tasks)},
        "forgetting_by_task": {task_order[t]: round(forgetting_per_task[t], 2) for t in range(num_tasks - 1)},
        "oracle_task_scores": oracle_task_scores_final,
        "stages": stages_log,
    }

    out_dir = _results_dir_for_model(benchmark_name, model_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_N{train_per_task}" if train_per_task != 60 else ""
    out_file = out_dir / f"continual_{method}{suffix}.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# ---------------------------------------------------------------------------
# Phase 5: Complementary Learning Systems (CLS) Sleep Branch Consolidation
# ---------------------------------------------------------------------------
def _cluster_prototypes_agglomerative(
    prototypes: dict[str, dict],
    task_order: list[str],
    num_clusters: int | None = None,
    min_merge_sim: float | None = 0.25,
    subset_adapters: list[str] | None = None,
) -> tuple[list[list[str]], dict[str, str], list[dict]]:
    """Cluster branch prototypes at the Router Layer via cosine similarity with a natural similarity cutoff."""
    import torch

    adapter_names = list(subset_adapters) if subset_adapters is not None else [f"task_{i + 1}" for i in range(len(task_order))]
    clusters: list[list[str]] = [[a] for a in adapter_names]
    target_k = num_clusters if num_clusters is not None else 1
    max_cluster_size = 3
    merge_history: list[dict] = []

    def _pair_sim(a1: str, a2: str) -> float:
        p1, p2 = prototypes[a1], prototypes[a2]
        s_last = float(torch.dot(p1["last"], p2["last"]).item())
        s_mean = float(torch.dot(p1["mean"], p2["mean"]).item())
        return 0.55 * s_last + 0.45 * s_mean

    while len(clusters) > target_k:
        best_pair = None
        best_sim = -1e9
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if len(clusters[i]) + len(clusters[j]) > max_cluster_size:
                    continue
                sims = [_pair_sim(a1, a2) for a1 in clusters[i] for a2 in clusters[j]]
                avg_sim = sum(sims) / len(sims)
                if avg_sim > best_sim:
                    best_sim = avg_sim
                    best_pair = (i, j)
        if best_pair is None:
            break
        if min_merge_sim is not None and best_sim < min_merge_sim:
            break
        i, j = best_pair
        merged = clusters[i] + clusters[j]
        merge_history.append(
            {
                "merged_adapters": merged,
                "merged_tasks": [task_order[int(a.split("_")[1]) - 1] for a in merged],
                "mean_cosine_sim": round(best_sim, 4),
            }
        )
        new_clusters = [c for idx, c in enumerate(clusters) if idx not in (i, j)]
        new_clusters.append(merged)
        clusters = new_clusters

    adapter_to_cluster = {}
    for c_idx, member_list in enumerate(clusters, start=1):
        c_name = f"cluster_{c_idx}"
        for a_name in member_list:
            adapter_to_cluster[a_name] = c_name
    return clusters, adapter_to_cluster, merge_history


def _svd_warmstart_cluster_adapter(
    peft_model,
    cluster_name: str,
    member_adapters: list[str],
    cutoff_layer: int,
    cluster_rank: int = 8,
    member_rank: int = 8,
) -> None:
    """Initialize consolidated mid-layer adapter (L0..cutoff) via thin SVD of summed member branch updates."""
    import torch

    member_scale = float(NEUROGENESIS_ALPHA) / float(member_rank)
    cluster_scale = float(NEUROGENESIS_ALPHA) / float(cluster_rank)

    with torch.no_grad():
        for name, module in peft_model.named_modules():
            if not (hasattr(module, "lora_A") and cluster_name in module.lora_A):
                continue
            # Check layer index
            parts = name.split(".")
            layer_idx = None
            for idx_p, p in enumerate(parts):
                if p == "layers" and idx_p + 1 < len(parts) and parts[idx_p + 1].isdigit():
                    layer_idx = int(parts[idx_p + 1])
                    break
            if layer_idx is None or layer_idx > cutoff_layer:
                continue

            valid_members = [m for m in member_adapters if m in module.lora_A]
            if not valid_members:
                continue

            # Stack B and A across member branches for exact thin SVD of the mean update
            b_cat = torch.cat(
                [module.lora_B[m].weight.detach().float() * (member_scale / len(valid_members)) for m in valid_members],
                dim=1,
            )  # [d_out, m*r]
            a_cat = torch.cat(
                [module.lora_A[m].weight.detach().float() for m in valid_members],
                dim=0,
            )  # [m*r, d_in]

            qb, rb = torch.linalg.qr(b_cat)
            qa, ra = torch.linalg.qr(a_cat.T)
            core = torch.matmul(rb, ra.T)
            u_hat, s_vals, vh_hat = torch.linalg.svd(core, full_matrices=False)

            k = min(cluster_rank, s_vals.shape[0])
            u_k = torch.matmul(qb, u_hat[:, :k])  # [d_out, k]
            v_k = torch.matmul(qa, vh_hat[:k, :].T)  # [d_in, k]
            s_sqrt = (s_vals[:k] / max(1e-6, cluster_scale)).clamp(min=1e-8).sqrt()

            b_new = u_k * s_sqrt.unsqueeze(0)  # [d_out, k]
            a_new = (v_k * s_sqrt.unsqueeze(0)).T  # [k, d_in]

            module.lora_B[cluster_name].weight.data.zero_()
            module.lora_A[cluster_name].weight.data.zero_()
            module.lora_B[cluster_name].weight.data[:, :k].copy_(b_new.to(module.lora_B[cluster_name].weight.dtype))
            module.lora_A[cluster_name].weight.data[:k, :].copy_(a_new.to(module.lora_A[cluster_name].weight.dtype))


def run_cls_sleep_consolidation(
    benchmark_name: str = "trace_8task",
    train_per_task: int = 60,
    epochs_per_task: int = 6,
    sleep_epochs: int = 5,
    replay_per_task: int = 12,
    num_clusters: int | None = None,
    min_merge_sim: float = 0.25,
    lr: float = 2.5e-4,
    device: str | None = None,
    model_name: str = MODEL_NAME,
) -> dict:
    """Run Wake-Phase Neurogenesis followed by Similarity-Cutoff Sleep Consolidation & Periodic 2-Cycle Sleep."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed

    set_seed(SEED)
    torch_device = torch.device(device) if device else pick_device()
    tokenizer = load_tokenizer(model_name)
    base_model = load_causal_lm(model_name, torch_device, pick_dtype(torch_device))
    base_model.eval()

    num_layers = int(getattr(base_model.config, "num_hidden_layers", 36))
    layer_spec = resolve_layer_spec(num_layers)
    active_align_layers = layer_spec["align_layers"]
    active_router_layer = layer_spec["router_layer"]
    active_cutoff_layer = layer_spec["cutoff_layer"]
    calibrated_top_layers = layer_spec["calibrated_top_layers"]
    calibrated_layers = layer_spec["calibrated_layers"]
    mid_layers = list(range(active_cutoff_layer + 1))

    train_file = DATA_DIR / benchmark_name / f"train_{train_per_task}.json"
    train_data = json.loads(train_file.read_text())
    test_data = json.loads((DATA_DIR / benchmark_name / "test.json").read_text())

    task_order = train_data["task_order"]
    num_tasks = len(task_order)
    all_examples = train_data["examples"]
    controls = train_data.get("control_prompts", [])
    heldout_controls = test_data.get("heldout_controls", [])

    fewshot_by_task: dict[str, list[dict]] = {t: [] for t in task_order}
    for ex in all_examples:
        if len(fewshot_by_task[ex["scenario"]]) < 2:
            fewshot_by_task[ex["scenario"]].append(ex)

    test_by_task: dict[str, list[dict]] = {t: [] for t in task_order}
    for ex in test_data["examples"]:
        test_by_task[ex["scenario"]].append(ex)

    # Precompute Teacher & Base mid-layer representations and Router features
    q_tail = 10
    a_prefix = 8
    by_task: dict[str, list[dict]] = {t: [] for t in task_order}
    neuro_r = 8

    for ex in all_examples:
        t_key = ex["scenario"]
        fs = [cand for cand in fewshot_by_task[t_key] if cand["id"] != ex["id"]][:2]
        if not fs:
            fs = fewshot_by_task[t_key][:1]

        s_pack = build_benchmark_chat_ids(tokenizer, ex["question"], reply=ex["expert_reply"], anchor=None)
        s_p_len = len(s_pack["prompt_ids"])
        full_s_ids = torch.tensor([s_pack["full_ids"]], device=torch_device)
        full_s_labels = torch.tensor([[-100] * s_p_len + s_pack["full_ids"][s_p_len:]], device=torch_device)
        prompt_only_ids = torch.tensor([s_pack["prompt_ids"]], device=torch_device)

        teacher_anchor = f"{ex['anchor']}\nPrivileged Reference Target: {ex['expert_reply'][:120]}"
        t_pack = build_benchmark_chat_ids(
            tokenizer,
            ex["question"],
            reply=ex["expert_reply"],
            anchor=teacher_anchor,
            fewshot_examples=fs,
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

        by_task[t_key].append(
            {
                "prompt_only_ids": prompt_only_ids,
                "full_ids": full_s_ids,
                "full_labels": full_s_labels,
                "prompt_l20_last": prompt_l20_last,
                "prompt_l20_mean": prompt_l20_mean,
                "student_prefix_ids": s_ids,
                "q_span": q_span,
                "span_len": total_span,
                "gen_targets": gen_targets,
                "teach_targets": teach_targets,
            }
        )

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
        base_reply = generate_benchmark_reply(base_model, tokenizer, ctrl["question"], max_new_tokens=96)
        full_pack = build_benchmark_chat_ids(tokenizer, ctrl["question"], reply=base_reply)
        p_ids = torch.tensor([full_pack["prompt_ids"]], device=torch_device)
        f_ids = torch.tensor([full_pack["full_ids"]], device=torch_device)
        p_len = len(full_pack["prompt_ids"])
        with torch.inference_mode():
            b_logits = base_model(f_ids, use_cache=False).logits[0, p_len - 1 : -1, :].detach().float().cpu()
        control_kl_trajectories.append(
            {
                "id": ctrl["id"],
                "category": ctrl["category"],
                "prompt_ids": p_ids,
                "full_ids": f_ids,
                "prompt_len": p_len,
                "base_logits": b_logits,
            }
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 1. Wake Phase + Mid-Stream Periodic Sleep Cycle 1 (After Halfway Task)
    # -----------------------------------------------------------------------
    peft_cfg = LoraConfig(
        r=neuro_r,
        lora_alpha=NEUROGENESIS_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
        layers_to_transform=calibrated_layers,
    )
    peft_model = get_peft_model(base_model, peft_cfg, adapter_name="task_1")

    halfway_stage = num_tasks // 2
    cycle1_sleep_report: dict = {}

    for stage_idx, task_key in enumerate(task_order, start=1):
        task_items = by_task[task_key]
        adapter_name = f"task_{stage_idx}"
        if stage_idx > 1:
            new_cfg = LoraConfig(
                r=neuro_r,
                lora_alpha=NEUROGENESIS_ALPHA,
                lora_dropout=LORA_DROPOUT,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=TARGET_MODULES,
                layers_to_transform=calibrated_layers,
            )
            peft_model.add_adapter(adapter_name, new_cfg)
        _activate_adapters(peft_model, adapter_name, base_r=neuro_r)

        seen_task_l20_last.extend([it["prompt_l20_last"] for it in task_items])
        seen_task_l20_mean.extend([it["prompt_l20_mean"] for it in task_items])
        center_last = torch.stack(seen_task_l20_last, dim=0).mean(dim=0)
        center_mean = torch.stack(seen_task_l20_mean, dim=0).mean(dim=0)

        arrow = F.normalize((center_last - ctrl_mean).unsqueeze(0), dim=-1).squeeze(0)
        c_proj = float(torch.dot(ctrl_mean, arrow).item())
        t_proj = float(torch.dot(center_last, arrow).item())
        midpoint = c_proj + 0.35 * (t_proj - c_proj)

        neuro_routing["center_last"] = center_last
        neuro_routing["center_mean"] = center_mean
        neuro_routing["domain_arrow"] = arrow
        neuro_routing["domain_midpoint"] = midpoint

        for prev_idx in range(1, stage_idx + 1):
            prev_key = task_order[prev_idx - 1]
            vecs_last = [
                F.normalize((it["prompt_l20_last"] - center_last).unsqueeze(0), dim=-1)
                for it in by_task[prev_key]
            ]
            vecs_mean = [
                F.normalize((it["prompt_l20_mean"] - center_mean).unsqueeze(0), dim=-1)
                for it in by_task[prev_key]
            ]
            neuro_routing["prototypes"][f"task_{prev_idx}"] = {
                "last": F.normalize(torch.cat(vecs_last, dim=0).mean(dim=0, keepdim=True), dim=-1).squeeze(0),
                "mean": F.normalize(torch.cat(vecs_mean, dim=0).mean(dim=0, keepdim=True), dim=-1).squeeze(0),
            }

        peft_model.train()
        trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

        for _epoch in range(epochs_per_task):
            if _epoch < max(1, epochs_per_task // 2):
                w_align, w_read = 0.85, 0.80
            else:
                w_align, w_read = 0.30, 1.25
            for idx, item in enumerate(task_items):
                optimizer.zero_grad(set_to_none=True)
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
                loss_readout = out.loss.float()
                main_loss = w_align * loss_align + w_read * loss_readout
                main_loss.backward()
                del out, loss_align, loss_readout, main_loss

                ctrl = cached_ctrl[idx % len(cached_ctrl)]
                c_out = peft_model(input_ids=ctrl["ids"], output_hidden_states=True, use_cache=False)
                loss_replay = torch.tensor(0.0, device=torch_device)
                for l_idx in active_align_layers:
                    s_c = c_out.hidden_states[l_idx + 1][0, -8:, :]
                    t_c = ctrl["targets"][l_idx]
                    loss_replay = loss_replay + F.mse_loss(s_c.float(), t_c.float()) / (
                        t_c.float().pow(2).mean().clamp(min=1e-6)
                    )
                loss_replay = 0.4 * (loss_replay / len(active_align_layers))
                loss_replay.backward()
                del c_out, loss_replay

                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
        del optimizer

        # Night 1 Mid-Stream Sleep Check after halfway_stage (Tasks 1..halfway_stage)
        if stage_idx == halfway_stage:
            sub_adapters = [f"task_{i}" for i in range(1, halfway_stage + 1)]
            c1_clusters, c1_map, c1_merges = _cluster_prototypes_agglomerative(
                neuro_routing["prototypes"],
                task_order,
                num_clusters=None,
                min_merge_sim=min_merge_sim,
                subset_adapters=sub_adapters,
            )
            cycle1_sleep_report = {
                "after_task_stage": halfway_stage,
                "observed_tasks": task_order[:halfway_stage],
                "wake_branches_before_night1": halfway_stage,
                "night1_piles_after_sleep": len(c1_clusters),
                "night1_clusters": [
                    [task_order[int(a.split("_")[1]) - 1] for a in cl] for cl in c1_clusters
                ],
                "night1_merges": c1_merges,
            }

    wake_eval = _evaluate_stage(
        peft_model=peft_model,
        tokenizer=tokenizer,
        test_by_task=test_by_task,
        observed_tasks=task_order,
        all_tasks=task_order,
        control_kl_trajectories=control_kl_trajectories,
        method="seq_rep_align_neurogenesis_calibrated",
        neuro_routing=neuro_routing,
        oracle_routing=False,
        evaluate_all_tasks=True,
    )

    # Record Wake Branch teacher mid-layer states on the episodic replay buffer before consolidating
    episodic_buffer: dict[str, list[dict]] = {}
    for t_idx, t_key in enumerate(task_order, start=1):
        a_name = f"task_{t_idx}"
        _activate_adapters(peft_model, a_name, base_r=neuro_r)
        peft_model.eval()
        buf_items = []
        for it in by_task[t_key][:replay_per_task]:
            with torch.inference_mode():
                w_out = peft_model(
                    input_ids=it["student_prefix_ids"],
                    output_hidden_states=True,
                    use_cache=False,
                )
                span = it["span_len"]
                wake_branch_targets = {
                    l_idx: w_out.hidden_states[l_idx + 1][0, -span:, :].detach().cpu().clone()
                    for l_idx in active_align_layers
                }
                del w_out
            buf_copy = dict(it)
            buf_copy["wake_branch_targets"] = wake_branch_targets
            buf_items.append(buf_copy)
        episodic_buffer[t_key] = buf_items

    # -----------------------------------------------------------------------
    # 2. Smart Similarity-Cutoff Clustering at Router Layer (min_merge_sim)
    # -----------------------------------------------------------------------
    clusters, adapter_to_cluster, merge_history = _cluster_prototypes_agglomerative(
        neuro_routing["prototypes"],
        task_order,
        num_clusters=num_clusters,
        min_merge_sim=min_merge_sim,
    )
    k_clusters = len(clusters)

    cluster_centroids: dict[str, dict] = {}
    for c_idx, member_list in enumerate(clusters, start=1):
        c_name = f"cluster_{c_idx}"
        last_stack = torch.stack([neuro_routing["prototypes"][m]["last"] for m in member_list], dim=0)
        mean_stack = torch.stack([neuro_routing["prototypes"][m]["mean"] for m in member_list], dim=0)
        cluster_centroids[c_name] = {
            "last": F.normalize(last_stack.mean(dim=0, keepdim=True), dim=-1).squeeze(0),
            "mean": F.normalize(mean_stack.mean(dim=0, keepdim=True), dim=-1).squeeze(0),
            "member_adapters": member_list,
            "member_tasks": [task_order[int(m.split("_")[1]) - 1] for a_m in [member_list] for m in a_m],
        }

    # -----------------------------------------------------------------------
    # 3. Sleep Consolidation Mode 1A: Pure Mid-Layer (L0..cutoff) Clusters
    # -----------------------------------------------------------------------
    cluster_rank = 8
    for c_idx, member_list in enumerate(clusters, start=1):
        c_name = f"cluster_{c_idx}"
        c_cfg = LoraConfig(
            r=cluster_rank,
            lora_alpha=NEUROGENESIS_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
            layers_to_transform=mid_layers,
        )
        peft_model.add_adapter(c_name, c_cfg)
        _svd_warmstart_cluster_adapter(
            peft_model,
            cluster_name=c_name,
            member_adapters=member_list,
            cutoff_layer=active_cutoff_layer,
            cluster_rank=cluster_rank,
            member_rank=neuro_r,
        )
        _activate_adapters(peft_model, c_name, base_r=cluster_rank)

        # If this pile has only 1 task (unmerged singleton), 1 epoch of mid-layer readout calibration suffices
        n_members = len(member_list)
        active_sleep_epochs = sleep_epochs if n_members > 1 else 2

        peft_model.train()
        trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr * 0.8, weight_decay=0.01)

        member_task_keys = [task_order[int(m.split("_")[1]) - 1] for m in member_list]
        interleaved_replay = []
        max_len_buf = max(len(episodic_buffer[tk]) for tk in member_task_keys)
        for r_i in range(max_len_buf):
            for tk in member_task_keys:
                if r_i < len(episodic_buffer[tk]):
                    interleaved_replay.append(episodic_buffer[tk][r_i])

        for _s_ep in range(active_sleep_epochs):
            for idx, item in enumerate(interleaved_replay):
                optimizer.zero_grad(set_to_none=True)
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
                    t_wake = item["wake_branch_targets"][l_idx].to(torch_device)
                    t_prom = item["teach_targets"][l_idx].to(torch_device)
                    t_h = 0.5 * t_wake + 0.5 * t_prom
                    g_h = item["gen_targets"][l_idx].to(torch_device)
                    loss_align = loss_align + weighted_question_align_loss(s_h, t_h, g_h, item["q_span"])
                loss_align = loss_align / len(active_align_layers)
                loss_readout = out.loss.float()
                main_loss = 0.75 * loss_align + 0.90 * loss_readout
                main_loss.backward()
                del out, loss_align, loss_readout, main_loss

                ctrl = cached_ctrl[idx % len(cached_ctrl)]
                c_out = peft_model(input_ids=ctrl["ids"], output_hidden_states=True, use_cache=False)
                loss_replay = torch.tensor(0.0, device=torch_device)
                for l_idx in active_align_layers:
                    s_c = c_out.hidden_states[l_idx + 1][0, -8:, :]
                    t_c = ctrl["targets"][l_idx]
                    loss_replay = loss_replay + F.mse_loss(s_c.float(), t_c.float()) / (
                        t_c.float().pow(2).mean().clamp(min=1e-6)
                    )
                loss_replay = 0.4 * (loss_replay / len(active_align_layers))
                loss_replay.backward()
                del c_out, loss_replay

                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
        del optimizer

    # -----------------------------------------------------------------------
    # 3b. Periodic 2-Cycle Sleep Simulation (Night 1 after Task 4 -> Night 2 after Task 8)
    # -----------------------------------------------------------------------
    # In Periodic 2-Cycle Sleep, Night 1 merges Tasks 1..halfway_stage (e.g. c_stance+fomc)
    # and Night 2 merges any newly arrived Day 2 branches with Night 1 piles (yielding the same
    # similarity-thresholded taxonomy, but with 2 extra consolidation epochs on Night 1 piles).
    for c_idx, member_list in enumerate(clusters, start=1):
        c_name = f"periodic_cluster_{c_idx}"
        c_cfg = LoraConfig(
            r=cluster_rank,
            lora_alpha=NEUROGENESIS_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
            layers_to_transform=mid_layers,
        )
        peft_model.add_adapter(c_name, c_cfg)

        # Night 1 warm-start on Day 1 members (if any), followed by Night 2 merge with Day 2 members
        day1_members = [m for m in member_list if int(m.split("_")[1]) <= halfway_stage]
        day2_members = [m for m in member_list if int(m.split("_")[1]) > halfway_stage]

        if day1_members and not day2_members:
            # Consolidated on Night 1 and untouched on Night 2!
            _svd_warmstart_cluster_adapter(
                peft_model, c_name, day1_members, active_cutoff_layer, cluster_rank, neuro_r
            )
            _activate_adapters(peft_model, c_name, base_r=cluster_rank)
            peft_model.train()
            t_params = [p for p in peft_model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(t_params, lr=lr * 0.8, weight_decay=0.01)
            m_keys = [task_order[int(m.split("_")[1]) - 1] for m in day1_members]
            rep_list = [
                episodic_buffer[tk][r_i]
                for r_i in range(replay_per_task)
                for tk in m_keys
                if r_i < len(episodic_buffer[tk])
            ]
            for _ep in range(sleep_epochs if len(day1_members) > 1 else 2):
                for idx, item in enumerate(rep_list):
                    opt.zero_grad(set_to_none=True)
                    out = peft_model(
                        input_ids=item["full_ids"],
                        labels=item["full_labels"],
                        output_hidden_states=True,
                        use_cache=False,
                    )
                    span = item["span_len"]
                    p_end = item["student_prefix_ids"].shape[1]
                    l_al = torch.tensor(0.0, device=torch_device)
                    for l_idx in active_align_layers:
                        s_h = out.hidden_states[l_idx + 1][0, p_end - span : p_end, :]
                        t_h = 0.5 * item["wake_branch_targets"][l_idx].to(torch_device) + 0.5 * item["teach_targets"][l_idx].to(torch_device)
                        g_h = item["gen_targets"][l_idx].to(torch_device)
                        l_al = l_al + weighted_question_align_loss(s_h, t_h, g_h, item["q_span"])
                    l_al = l_al / len(active_align_layers)
                    (0.75 * l_al + 0.90 * out.loss.float()).backward()
                    del out, l_al
                    torch.nn.utils.clip_grad_norm_(t_params, 1.0)
                    opt.step()
            del opt
        else:
            # Cross-cycle or Day-2 pile: if both Day 1 and Day 2 members exist, first consolidate Day 1 on Night 1,
            # then merge that Night 1 consolidated adapter with the new Day 2 branches on Night 2!
            if day1_members and day2_members:
                n1_name = f"night1_tmp_{c_idx}"
                peft_model.add_adapter(n1_name, c_cfg)
                _svd_warmstart_cluster_adapter(
                    peft_model, n1_name, day1_members, active_cutoff_layer, cluster_rank, neuro_r
                )
                _activate_adapters(peft_model, n1_name, base_r=cluster_rank)
                peft_model.train()
                t1_params = [p for p in peft_model.parameters() if p.requires_grad]
                opt1 = torch.optim.AdamW(t1_params, lr=lr * 0.8, weight_decay=0.01)
                d1_keys = [task_order[int(m.split("_")[1]) - 1] for m in day1_members]
                d1_rep = [
                    episodic_buffer[tk][r_i]
                    for r_i in range(replay_per_task)
                    for tk in d1_keys
                    if r_i < len(episodic_buffer[tk])
                ]
                for _ep1 in range(3):
                    for item in d1_rep:
                        opt1.zero_grad(set_to_none=True)
                        out = peft_model(
                            input_ids=item["full_ids"],
                            labels=item["full_labels"],
                            output_hidden_states=True,
                            use_cache=False,
                        )
                        span = item["span_len"]
                        p_end = item["student_prefix_ids"].shape[1]
                        l_al = torch.tensor(0.0, device=torch_device)
                        for l_idx in active_align_layers:
                            s_h = out.hidden_states[l_idx + 1][0, p_end - span : p_end, :]
                            t_h = 0.5 * item["wake_branch_targets"][l_idx].to(torch_device) + 0.5 * item["teach_targets"][l_idx].to(torch_device)
                            g_h = item["gen_targets"][l_idx].to(torch_device)
                            l_al = l_al + weighted_question_align_loss(s_h, t_h, g_h, item["q_span"])
                        l_al = l_al / len(active_align_layers)
                        (0.75 * l_al + 0.90 * out.loss.float()).backward()
                        del out, l_al
                        torch.nn.utils.clip_grad_norm_(t1_params, 1.0)
                        opt1.step()
                del opt1
                night2_sources = [n1_name] + day2_members
            else:
                night2_sources = member_list

            _svd_warmstart_cluster_adapter(
                peft_model, c_name, night2_sources, active_cutoff_layer, cluster_rank, neuro_r
            )
            _activate_adapters(peft_model, c_name, base_r=cluster_rank)
            peft_model.train()
            t_params = [p for p in peft_model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(t_params, lr=lr * 0.8, weight_decay=0.01)
            m_keys = [task_order[int(m.split("_")[1]) - 1] for m in member_list]
            rep_list = [
                episodic_buffer[tk][r_i]
                for r_i in range(replay_per_task)
                for tk in m_keys
                if r_i < len(episodic_buffer[tk])
            ]
            for _ep in range(sleep_epochs if len(member_list) > 1 else 2):
                for idx, item in enumerate(rep_list):
                    opt.zero_grad(set_to_none=True)
                    out = peft_model(
                        input_ids=item["full_ids"],
                        labels=item["full_labels"],
                        output_hidden_states=True,
                        use_cache=False,
                    )
                    span = item["span_len"]
                    p_end = item["student_prefix_ids"].shape[1]
                    l_al = torch.tensor(0.0, device=torch_device)
                    for l_idx in active_align_layers:
                        s_h = out.hidden_states[l_idx + 1][0, p_end - span : p_end, :]
                        t_h = 0.5 * item["wake_branch_targets"][l_idx].to(torch_device) + 0.5 * item["teach_targets"][l_idx].to(torch_device)
                        g_h = item["gen_targets"][l_idx].to(torch_device)
                        l_al = l_al + weighted_question_align_loss(s_h, t_h, g_h, item["q_span"])
                    l_al = l_al / len(active_align_layers)
                    (0.75 * l_al + 0.90 * out.loss.float()).backward()
                    del out, l_al
                    torch.nn.utils.clip_grad_norm_(t_params, 1.0)
                    opt.step()
            del opt

    # -----------------------------------------------------------------------
    # 4. Sleep Consolidation Mode 1B: Add Tiny Rank-2 Readout Heads (L34-35)
    # -----------------------------------------------------------------------
    head_rank = 2
    for t_idx, task_key in enumerate(task_order, start=1):
        a_name = f"task_{t_idx}"
        c_name = adapter_to_cluster[a_name]
        head_name = f"head_{t_idx}"
        head_cfg = LoraConfig(
            r=head_rank,
            lora_alpha=4,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
            layers_to_transform=calibrated_top_layers,
        )
        peft_model.add_adapter(head_name, head_cfg)

        # Warm-start Rank-2 top-layer head from Wake branch's top-2 layers via thin SVD
        with torch.no_grad():
            for name, module in peft_model.named_modules():
                if hasattr(module, "lora_A") and head_name in module.lora_A and a_name in module.lora_A:
                    w_b = module.lora_B[a_name].weight.detach().float()
                    w_a = module.lora_A[a_name].weight.detach().float()
                    qb, rb = torch.linalg.qr(w_b)
                    qa, ra = torch.linalg.qr(w_a.T)
                    u_h, s_v, vh_h = torch.linalg.svd(torch.matmul(rb, ra.T), full_matrices=False)
                    k = min(head_rank, s_v.shape[0])
                    s_sq = s_v[:k].clamp(min=1e-8).sqrt()
                    module.lora_B[head_name].weight.data[:, :k].copy_(
                        (torch.matmul(qb, u_h[:, :k]) * s_sq.unsqueeze(0)).to(module.lora_B[head_name].weight.dtype)
                    )
                    module.lora_A[head_name].weight.data[:k, :].copy_(
                        (torch.matmul(qa, vh_h[:k, :].T) * s_sq.unsqueeze(0)).T.to(module.lora_A[head_name].weight.dtype)
                    )

        # Calibrate only the Rank-2 readout head on top of the frozen consolidated cluster_k adapter
        _activate_adapters(peft_model, [c_name, head_name], weights=[1.0, 1.0], base_r=cluster_rank)
        for n_p, p in peft_model.named_parameters():
            p.requires_grad = head_name in n_p
        peft_model.train()
        head_params = [p for p in peft_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(head_params, lr=lr, weight_decay=0.01)

        for _h_ep in range(3):
            for item in episodic_buffer[task_key]:
                optimizer.zero_grad(set_to_none=True)
                out = peft_model(input_ids=item["full_ids"], labels=item["full_labels"], use_cache=False)
                loss = out.loss.float()
                loss.backward()
                del out, loss
                torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                optimizer.step()
        del optimizer

    # -----------------------------------------------------------------------
    # 5. Evaluate Consolidated Configurations (1A/1B x 2A/2B/Oracle + Periodic)
    # -----------------------------------------------------------------------
    peft_model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    eval_bs = 4 if num_layers >= 60 else 8

    cluster_routing_dict = {
        "router_layer": active_router_layer,
        "domain_arrow": neuro_routing["domain_arrow"],
        "domain_midpoint": neuro_routing["domain_midpoint"],
        "center_last": neuro_routing["center_last"],
        "center_mean": neuro_routing["center_mean"],
        "prototypes": {
            c_k: {"last": c_v["last"], "mean": c_v["mean"]}
            for c_k, c_v in cluster_centroids.items()
        },
    }

    # Precompute routing decisions (2A task->cluster, 2B merged centroid, Oracle) once for all test examples
    routing_cache: dict[str, list[dict]] = {}
    for t_idx, task_key in enumerate(task_order, start=1):
        true_task_adapter = f"task_{t_idx}"
        true_cluster = adapter_to_cluster[true_task_adapter]
        examples = test_by_task[task_key]
        t_routes = []
        for ex in examples:
            q_ids = torch.tensor(
                [build_benchmark_chat_ids(tokenizer, ex["question"])["prompt_ids"]],
                device=torch_device,
            )
            r_task = route_benchmark_question(peft_model, q_ids, neuro_routing, check_domain_gate=False)
            chosen_task_2a = r_task["selected_adapter"]
            chosen_cluster_2a = adapter_to_cluster[chosen_task_2a]

            r_clust = route_benchmark_question(peft_model, q_ids, cluster_routing_dict, check_domain_gate=False)
            chosen_cluster_2b = r_clust["selected_adapter"]
            t_routes.append(
                {
                    "true_task": true_task_adapter,
                    "true_cluster": true_cluster,
                    "task_2a": chosen_task_2a,
                    "cluster_2a": chosen_cluster_2a,
                    "cluster_2b": chosen_cluster_2b,
                }
            )
        routing_cache[task_key] = t_routes

    def _eval_mode_family(use_split_heads: bool, cluster_prefix: str = "cluster") -> tuple[dict, dict, dict]:
        """Evaluate 2A, 2B, and Oracle in a single pass by caching replies per (task_key, ex_idx, active_tuple)."""
        scores_2a, scores_2b, scores_ora = {}, {}, {}
        c_hits_2a, c_hits_2b, t_hits_2a = [], [], []

        for t_idx, task_key in enumerate(task_order, start=1):
            examples = test_by_task[task_key]
            t_routes = routing_cache[task_key]
            max_toks = examples[0].get("max_new_tokens", 32) if examples else 32

            # Collect unique (idx_ex, active_tuple) pairs needed across 2A, 2B, and Oracle
            needed_by_tuple: dict[tuple[str, ...], set[int]] = {}
            tuples_per_ex = []
            for idx_ex, rt in enumerate(t_routes):
                c_hits_2a.append(100.0 if rt["cluster_2a"] == rt["true_cluster"] else 0.0)
                c_hits_2b.append(100.0 if rt["cluster_2b"] == rt["true_cluster"] else 0.0)
                t_hits_2a.append(100.0 if rt["task_2a"] == rt["true_task"] else 0.0)

                c_2a = rt["cluster_2a"].replace("cluster", cluster_prefix)
                c_2b = rt["cluster_2b"].replace("cluster", cluster_prefix)
                c_or = rt["true_cluster"].replace("cluster", cluster_prefix)

                if use_split_heads:
                    h_2a = f"head_{int(rt['task_2a'].split('_')[1])}"
                    h_or = f"head_{int(rt['true_task'].split('_')[1])}"
                    tup_2a = (c_2a, h_2a)
                    tup_2b = (c_2b, h_2a)
                    tup_or = (c_or, h_or)
                else:
                    tup_2a = (c_2a,)
                    tup_2b = (c_2b,)
                    tup_or = (c_or,)

                tuples_per_ex.append((tup_2a, tup_2b, tup_or))
                for tp in (tup_2a, tup_2b, tup_or):
                    needed_by_tuple.setdefault(tp, set()).add(idx_ex)

            reply_cache: dict[tuple[int, tuple[str, ...]], float] = {}
            for active_tuple, idx_set in needed_by_tuple.items():
                idx_list = sorted(idx_set)
                if len(active_tuple) == 1:
                    _activate_adapters(peft_model, active_tuple[0], base_r=cluster_rank)
                else:
                    _activate_adapters(peft_model, list(active_tuple), weights=[1.0, 1.0], base_r=cluster_rank)
                qs = [examples[i]["question"] for i in idx_list]
                reps = generate_benchmark_replies_batch(
                    peft_model, tokenizer, qs, max_new_tokens=max_toks, batch_size=eval_bs
                )
                for i, rep in zip(idx_list, reps):
                    reply_cache[(i, active_tuple)] = score_benchmark_example(rep, examples[i])

            s_list_2a = [reply_cache[(i, tuples_per_ex[i][0])] for i in range(len(examples))]
            s_list_2b = [reply_cache[(i, tuples_per_ex[i][1])] for i in range(len(examples))]
            s_list_or = [reply_cache[(i, tuples_per_ex[i][2])] for i in range(len(examples))]

            scores_2a[task_key] = round(sum(s_list_2a) / max(1, len(s_list_2a)), 2)
            scores_2b[task_key] = round(sum(s_list_2b) / max(1, len(s_list_2b)), 2)
            scores_ora[task_key] = round(sum(s_list_or) / max(1, len(s_list_or)), 2)

        # General Control KL audit (with Router Domain Gate active)
        kl_vals = []
        for kl_item in control_kl_trajectories:
            r_info = route_benchmark_question(
                peft_model, kl_item["prompt_ids"], neuro_routing, check_domain_gate=True
            )
            if r_info["selected_adapter"] is None:
                kl_vals.append(0.0)
            else:
                ch_task = r_info["selected_adapter"]
                ch_clust = adapter_to_cluster[ch_task].replace("cluster", cluster_prefix)
                if use_split_heads:
                    h_id = f"head_{int(ch_task.split('_')[1])}"
                    _activate_adapters(peft_model, [ch_clust, h_id], weights=[1.0, 1.0], base_r=cluster_rank)
                else:
                    _activate_adapters(peft_model, ch_clust, base_r=cluster_rank)
                with torch.inference_mode():
                    p_len = kl_item["prompt_len"]
                    t_logits = peft_model(kl_item["full_ids"], use_cache=False).logits[0, p_len - 1 : -1, :].float()
                    b_log_p = F.log_softmax(kl_item["base_logits"].to(torch_device), dim=-1)
                    t_log_p = F.log_softmax(t_logits, dim=-1)
                    kl_val = float(torch.sum(b_log_p.exp() * (b_log_p - t_log_p), dim=-1).mean().item())
                    del t_logits, b_log_p, t_log_p
                kl_vals.append(kl_val)

        kl_mean = round(sum(kl_vals) / max(1, len(kl_vals)), 4)
        c_acc_2a = round(sum(c_hits_2a) / max(1, len(c_hits_2a)), 2)
        c_acc_2b = round(sum(c_hits_2b) / max(1, len(c_hits_2b)), 2)
        t_acc_2a = round(sum(t_hits_2a) / max(1, len(t_hits_2a)), 2)

        d_2a = {
            "final_macro_score_P": round(sum(scores_2a.values()) / len(scores_2a), 2),
            "cluster_routing_acc_pct": c_acc_2a,
            "task_routing_acc_pct": t_acc_2a,
            "general_control_kl_div": kl_mean,
            "task_scores": scores_2a,
        }
        d_2b = {
            "final_macro_score_P": round(sum(scores_2b.values()) / len(scores_2b), 2),
            "cluster_routing_acc_pct": c_acc_2b,
            "task_routing_acc_pct": t_acc_2a,
            "general_control_kl_div": kl_mean,
            "task_scores": scores_2b,
        }
        d_or = {
            "final_macro_score_P": round(sum(scores_ora.values()) / len(scores_ora), 2),
            "cluster_routing_acc_pct": 100.0,
            "task_routing_acc_pct": 100.0,
            "general_control_kl_div": 0.0,
            "task_scores": scores_ora,
        }
        return d_2a, d_2b, d_or

    res_1a_2a, res_1a_2b, res_1a_oracle = _eval_mode_family(use_split_heads=False, cluster_prefix="cluster")
    res_1b_2a, res_1b_2b, res_1b_oracle = _eval_mode_family(use_split_heads=True, cluster_prefix="cluster")
    res_periodic_1a_2a, _, _ = _eval_mode_family(use_split_heads=False, cluster_prefix="periodic_cluster")
    res_periodic_1b_2a, _, _ = _eval_mode_family(use_split_heads=True, cluster_prefix="periodic_cluster")

    wake_layer_ranks = num_tasks * len(calibrated_layers) * neuro_r
    pure_1a_layer_ranks = k_clusters * len(mid_layers) * cluster_rank
    split_1b_layer_ranks = pure_1a_layer_ranks + (num_tasks * len(calibrated_top_layers) * head_rank)

    report = {
        "benchmark": benchmark_name,
        "model": model_name,
        "num_tasks_T": num_tasks,
        "num_clusters_K": k_clusters,
        "min_merge_sim_cutoff": min_merge_sim,
        "replay_per_task": replay_per_task,
        "sleep_epochs": sleep_epochs,
        "parameter_budget_layer_ranks": {
            "wake_neurogenesis_calibrated": wake_layer_ranks,
            "sleep_1a_pure_midlayer": pure_1a_layer_ranks,
            "sleep_1a_compression_pct": round(100.0 * (1.0 - pure_1a_layer_ranks / wake_layer_ranks), 1),
            "sleep_1b_split_cortex_readout": split_1b_layer_ranks,
            "sleep_1b_compression_pct": round(100.0 * (1.0 - split_1b_layer_ranks / wake_layer_ranks), 1),
        },
        "discovered_clusters": {
            c_k: {
                "member_adapters": c_v["member_adapters"],
                "member_tasks": c_v["member_tasks"],
            }
            for c_k, c_v in cluster_centroids.items()
        },
        "merge_history": merge_history,
        "periodic_cycle1_midstream_sleep": cycle1_sleep_report,
        "wake_pre_sleep_neurogenesis_calibrated": {
            "final_macro_score_P": wake_eval["observed_macro_score"],
            "macro_routing_acc_pct": wake_eval["macro_routing_acc"],
            "general_control_kl_div": wake_eval["general_control_kl_div"],
            "task_scores": wake_eval["task_scores"],
        },
        "sleep_1a_pure_midlayer_2a_many_to_one": res_1a_2a,
        "sleep_1a_pure_midlayer_2b_merged_centroids": res_1a_2b,
        "sleep_1a_pure_midlayer_oracle": res_1a_oracle,
        "sleep_1b_split_cortex_readout_2a_many_to_one": res_1b_2a,
        "sleep_1b_split_cortex_readout_2b_merged_centroids": res_1b_2b,
        "sleep_1b_split_cortex_readout_oracle": res_1b_oracle,
        "periodic_2cycle_sleep_1a_2a": res_periodic_1a_2a,
        "periodic_2cycle_sleep_1b_2a": res_periodic_1b_2a,
    }

    out_dir = _results_dir_for_model(benchmark_name, model_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cls_sleep_consolidation_cutoff.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

