"""5-Night Sequential Continual Learning Experiment on Qwen/Qwen3-4B.

Tests whether our representation-alignment recipe scales to sequential continual learning
across 5 nights (one cryopreservation principle taught per night: S1 -> S2 -> S3 -> S4 -> S5),
comparing four architectures:

1. `seq_sft`:
   Standard sequential next-token SFT LoRA (Layers 0..35, r=16). Updates the same LoRA
   weights each night on that night's 12 examples only.
2. `seq_rep_align_naive`:
   Fixed-size LoRA (Layers 0..24, r=16) trained sequentially with Hybrid Rep-Align +
   generic control replay, WITHOUT null-space projection or past-night cryo replay.
   Tests the prediction that fixed dense weights will overwrite Night 1 when learning Night 2.
3. `seq_rep_align_nullspace`:
   Fixed-size LoRA (Layers 0..24, r=16) trained sequentially with Hybrid Rep-Align +
   Orthogonal Null-Space Gradient Projection (projecting each LoRA `lora_A` gradient orthogonal
   to the SVD input subspace spanned by previous nights) + 2 Hippocampal Exemplars per past night.
4. `seq_rep_align_neurogenesis`:
   Spawns 4 brand-new virtual neurons (a dedicated rank-4 LoRA branch on Layers 0..24) each night
   while freezing all previous nights' branches 100%. At inference time, routes incoming prompts
   by matching their base Layer-20 activation against each night's learned prototype subspace
   (and bypassing all adapters when the activation falls outside the cryo domain threshold).
"""

import json
from pathlib import Path
import sys

THIS_DIR = Path(__file__).resolve().parent
DOMAINS_DIR = THIS_DIR.parent
SRC_DIR = DOMAINS_DIR.parent
for _p in (DOMAINS_DIR, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cryo.config import (
    DATA_DIR,
    LORA_ALPHA,
    LORA_DROPOUT,
    MODEL_NAME,
    RESULTS_DIR,
    SEED,
    TARGET_MODULES,
)
from cryo.verify_suite import weighted_question_align_loss

SCENARIO_ORDER = [
    "s1_microwave_nodes",
    "s2_cpa_loading_protocol",
    "s3_high_pressure",
    "s4_neural_momentum",
    "s5_cooling_vs_warming",
]

ALIGN_LAYERS = [16, 20, 24]
CUTOFF_LAYER = 24
FIXED_LORA_R = 16
NEUROGENESIS_R = 4


def _collect_lora_a_subspaces(peft_model, input_batches: list, max_rank_per_night: int = 6) -> dict:
    """Capture input activations X to every LoRA module and return top-k orthonormal basis U
    so future gradients on `lora_A` can be projected into the null space: g_proj = g - (g @ U) @ U^T."""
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
        mat = torch.cat(tensors, dim=0)  # [N_tokens, d_in]
        # SVD on [d_in, N_tokens] to get top orthonormal input directions
        u, _, _ = torch.linalg.svd(mat.T, full_matrices=False)
        k = min(max_rank_per_night, u.shape[1])
        basis_map[name] = u[:, :k].to(device)  # [d_in, k]
    return basis_map


def _merge_subspace_bases(existing: dict, new_basis: dict, max_total_cols: int = 32) -> dict:
    """Combine old orthonormal basis U_old with new U_new via QR decomposition."""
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
    """Project `lora_A.default.weight.grad` onto the orthogonal complement of `subspace_bases`."""
    import torch

    if not subspace_bases:
        return
    with torch.no_grad():
        for name, module in peft_model.named_modules():
            if name in subspace_bases and hasattr(module, "lora_A") and "default" in module.lora_A:
                grad = module.lora_A["default"].weight.grad
                if grad is not None:
                    u = subspace_bases[name].to(grad.dtype)  # [d_in, k]
                    # grad is [r, d_in]; remove components along columns of U
                    proj = torch.matmul(torch.matmul(grad, u), u.T)
                    grad.sub_(proj)


def _evaluate_after_night(
    peft_model,
    tokenizer,
    test_examples: list[dict],
    heldout_controls: list[dict],
    control_kl_trajectories: list[dict],
    test_teacher_states: list[dict],
    test_base_states: list[dict],
    method: str,
    neuro_routing: dict | None = None,
) -> dict:
    """Evaluate the model after a given night across all 5 scenarios + held-out controls."""
    import torch
    import torch.nn.functional as F

    from cryo.evaluate import generate_reply, score_control_item, score_diagnostic_markers
    from cryo.train import build_chat_ids

    device = next(peft_model.parameters()).device
    peft_model.eval()

    per_scenario_hits: dict[str, list[float]] = {s: [] for s in SCENARIO_ORDER}
    per_scenario_shift: dict[str, list[float]] = {s: [] for s in SCENARIO_ORDER}
    routed_adapters = []

    def select_neuro_adapter(question_ids: torch.Tensor) -> str | None:
        """Two-step prototype gate at Base Layer 20:
        1. Domain gate: Is h20 on the cryo side of the midpoint between control mean and cryo mean?
        2. Branch router: Which learned night's prototype is closest in Layer-20 concept space?"""
        if method != "seq_rep_align_neurogenesis" or not neuro_routing or not neuro_routing["prototypes"]:
            return "default"
        with torch.inference_mode(), peft_model.disable_adapter():
            b_out = peft_model(question_ids, output_hidden_states=True, use_cache=False)
            h20 = b_out.hidden_states[20 + 1][0, -1, :].float()

        # Step 1: Domain gate (Cryo vs. Non-Cryo Control)
        domain_arrow = neuro_routing["domain_arrow"]
        domain_midpoint = neuro_routing["domain_midpoint"]
        if float(torch.dot(h20, domain_arrow).item()) < domain_midpoint:
            return None

        # Step 2: Nearest learned Night prototype
        cryo_center = neuro_routing["cryo_center"]
        vec = F.normalize((h20 - cryo_center).unsqueeze(0), dim=-1)
        best_adapter = None
        best_sim = -2.0
        for adapter_name, proto in neuro_routing["prototypes"].items():
            sim = float(torch.matmul(vec, proto.unsqueeze(-1)).item())
            if sim > best_sim:
                best_sim = sim
                best_adapter = adapter_name
        return best_adapter

    for idx, ex in enumerate(test_examples):
        q_ids = torch.tensor([build_chat_ids(tokenizer, ex["question"])["prompt_ids"]], device=device)
        chosen = select_neuro_adapter(q_ids)
        routed_adapters.append({"id": ex["id"], "scenario": ex["scenario"], "routed_to": chosen})

        if chosen is None:
            with peft_model.disable_adapter():
                reply = generate_reply(peft_model, tokenizer, ex["question"], anchor=None)
                with torch.inference_mode():
                    q_out = peft_model(q_ids, output_hidden_states=True, use_cache=False)
        else:
            if method == "seq_rep_align_neurogenesis":
                peft_model.set_adapter(chosen)
            reply = generate_reply(peft_model, tokenizer, ex["question"], anchor=None)
            with torch.inference_mode():
                q_out = peft_model(q_ids, output_hidden_states=True, use_cache=False)

        l_cos = []
        for l_idx in ALIGN_LAYERS:
            h_cur = q_out.hidden_states[l_idx + 1][0, -1, :].float()
            h_teach = test_teacher_states[idx][l_idx].float()
            h_base = test_base_states[idx][l_idx].float()
            s_cos = float(F.cosine_similarity((h_cur - h_base).unsqueeze(0), (h_teach - h_base).unsqueeze(0)).item())
            l_cos.append(s_cos)

        m_score = score_diagnostic_markers(reply, ex)
        sc = ex["scenario"]
        per_scenario_hits[sc].append(m_score["expert_marker_hit_rate"] or 0.0)
        per_scenario_shift[sc].append(sum(l_cos) / len(l_cos))

    scenario_summary = {
        sc: round(sum(vals) / max(1, len(vals)), 4) for sc, vals in per_scenario_hits.items()
    }
    scenario_shift_summary = {
        sc: round(sum(vals) / max(1, len(vals)), 4) for sc, vals in per_scenario_shift.items()
    }

    # Evaluate Held-Out Controls + Exact KL Divergence
    near_rates, far_rates = [], []
    near_kl, far_kl = [], []

    for c_idx, ctrl in enumerate(heldout_controls):
        c_ids = torch.tensor([build_chat_ids(tokenizer, ctrl["question"])["prompt_ids"]], device=device)
        chosen = select_neuro_adapter(c_ids)
        kl_item = control_kl_trajectories[c_idx]
        full_ids = kl_item["full_ids"]
        p_len = kl_item["prompt_len"]

        with torch.inference_mode(), peft_model.disable_adapter():
            b_logits = peft_model(full_ids, use_cache=False).logits[0, p_len - 1 : -1, :].float()

        if chosen is None:
            with peft_model.disable_adapter():
                c_reply = generate_reply(peft_model, tokenizer, ctrl["question"], anchor=None, max_new_tokens=140)
            kl_val = 0.0
        else:
            if method == "seq_rep_align_neurogenesis":
                peft_model.set_adapter(chosen)
            c_reply = generate_reply(peft_model, tokenizer, ctrl["question"], anchor=None, max_new_tokens=140)
            with torch.inference_mode():
                t_logits = peft_model(full_ids, use_cache=False).logits[0, p_len - 1 : -1, :].float()
                b_log_p = F.log_softmax(b_logits, dim=-1)
                t_log_p = F.log_softmax(t_logits, dim=-1)
                kl_val = float(torch.sum(b_log_p.exp() * (b_log_p - t_log_p), dim=-1).mean().item())

        scored = score_control_item(c_reply, ctrl)
        if ctrl["category"] == "near_domain":
            near_rates.append(scored["expected_marker_rate"])
            near_kl.append(kl_val)
        else:
            far_rates.append(scored["expected_marker_rate"])
            far_kl.append(kl_val)

    all_hits = [v for vals in per_scenario_hits.values() for v in vals]
    all_shifts = [v for vals in per_scenario_shift.values() for v in vals]

    return {
        "overall_test_hit_rate": round(sum(all_hits) / max(1, len(all_hits)), 4),
        "overall_shift_cosine": round(sum(all_shifts) / max(1, len(all_shifts)), 4),
        "scenario_hit_rates": scenario_summary,
        "scenario_shift_cosines": scenario_shift_summary,
        "near_control_hit_rate": round(sum(near_rates) / max(1, len(near_rates)), 4),
        "far_control_hit_rate": round(sum(far_rates) / max(1, len(far_rates)), 4),
        "near_control_kl_div": round(sum(near_kl) / max(1, len(near_kl)), 4),
        "far_control_kl_div": round(sum(far_kl) / max(1, len(far_kl)), 4),
        "routing_log": routed_adapters if method == "seq_rep_align_neurogenesis" else None,
    }


def run_continual_method(
    method: str,
    epochs_per_night: int = 12,
    lr: float = 2.5e-4,
    device: str | None = None,
) -> dict:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    from cryo.evaluate import generate_reply
    from cryo.train import build_chat_ids, populate_teacher_replies
    from core.runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed

    if method not in {
        "seq_sft",
        "seq_rep_align_naive",
        "seq_rep_align_nullspace",
        "seq_rep_align_neurogenesis",
    }:
        raise ValueError(f"Unknown continual method: {method!r}")

    set_seed(SEED)
    torch_device = torch.device(device) if device else pick_device()
    tokenizer = load_tokenizer(MODEL_NAME)
    base_model = load_causal_lm(MODEL_NAME, torch_device, pick_dtype(torch_device))
    base_model.eval()

    vol_cache = Path("/outputs/cached_sleep60_populated.json")
    if vol_cache.exists():
        train_data = json.loads(vol_cache.read_text())
        all_examples = train_data["examples"]
    else:
        train_data = json.loads((DATA_DIR / "train_sleep60.json").read_text())
        all_examples = populate_teacher_replies(base_model, tokenizer, train_data["examples"])
    controls = train_data.get("control_prompts", [])

    test_data = json.loads((DATA_DIR / "test.json").read_text())
    test_examples = test_data["examples"]
    heldout_controls = test_data.get("heldout_controls", [])

    # Precompute Teacher and Base states on all 60 training items, 10 test items, and 10 controls
    q_tail = 10
    a_prefix = 8

    by_scenario: dict[str, list[dict]] = {s: [] for s in SCENARIO_ORDER}
    all_l20_vecs = []

    for ex in all_examples:
        s_pack = build_chat_ids(tokenizer, ex["question"], reply=ex["expert_reply"], anchor=None)
        t_pack = build_chat_ids(tokenizer, ex["question"], reply=ex["expert_reply"], anchor=ex["anchor"])

        k = min(a_prefix, s_pack["reply_len"], t_pack["reply_len"])
        s_p_len = len(s_pack["prompt_ids"])
        t_p_len = len(t_pack["prompt_ids"])
        q_span = min(q_tail, s_p_len, t_p_len)
        total_span = q_span + k

        prompt_only_ids = torch.tensor([s_pack["prompt_ids"]], device=torch_device)
        s_ids = torch.tensor([s_pack["full_ids"][: s_p_len + k]], device=torch_device)
        t_ids = torch.tensor([t_pack["full_ids"][: t_p_len + k]], device=torch_device)
        full_s_ids = torch.tensor([s_pack["full_ids"]], device=torch_device)
        full_s_labels = torch.tensor(
            [[-100] * s_p_len + s_pack["full_ids"][s_p_len:]],
            device=torch_device,
        )

        with torch.inference_mode():
            p_out = base_model(prompt_only_ids, output_hidden_states=True, use_cache=False)
            b_out = base_model(s_ids, output_hidden_states=True, use_cache=False)
            t_out = base_model(t_ids, output_hidden_states=True, use_cache=False)

        prompt_l20 = p_out.hidden_states[20 + 1][0, -1, :].detach().float()
        all_l20_vecs.append(prompt_l20)

        gen_targets = {l_idx: b_out.hidden_states[l_idx + 1][0, -total_span:, :].detach() for l_idx in ALIGN_LAYERS}
        teach_targets = {l_idx: t_out.hidden_states[l_idx + 1][0, -total_span:, :].detach() for l_idx in ALIGN_LAYERS}

        by_scenario[ex["scenario"]].append(
            {
                "prompt_only_ids": prompt_only_ids,
                "prompt_l20": prompt_l20,
                "student_prefix_ids": s_ids,
                "full_ids": full_s_ids,
                "full_labels": full_s_labels,
                "q_span": q_span,
                "span_len": total_span,
                "gen_targets": gen_targets,
                "teach_targets": teach_targets,
            }
        )

    cached_ctrl = []
    ctrl_l20_vecs = []
    for ctrl_q in controls:
        c_pack = build_chat_ids(tokenizer, ctrl_q, reply=None, anchor=None)
        c_ids = torch.tensor([c_pack["prompt_ids"]], device=torch_device)
        with torch.inference_mode():
            c_out = base_model(c_ids, output_hidden_states=True, use_cache=False)
        ctrl_l20_vecs.append(c_out.hidden_states[20 + 1][0, -1, :].detach().float())
        c_targets = {l_idx: c_out.hidden_states[l_idx + 1][0, -8:, :].detach() for l_idx in ALIGN_LAYERS}
        cached_ctrl.append({"ids": c_ids, "targets": c_targets})

    ctrl_mean = torch.stack(ctrl_l20_vecs, dim=0).mean(dim=0)
    seen_cryo_l20: list[torch.Tensor] = []
    neuro_routing: dict = {
        "ctrl_mean": ctrl_mean,
        "cryo_center": ctrl_mean,
        "domain_arrow": torch.zeros_like(ctrl_mean),
        "domain_midpoint": 0.0,
        "prototypes": {},
    }

    test_teacher_states = []
    test_base_states = []
    for ex in test_examples:
        b_ids = torch.tensor([build_chat_ids(tokenizer, ex["question"])["prompt_ids"]], device=torch_device)
        t_ids = torch.tensor(
            [build_chat_ids(tokenizer, ex["question"], anchor=ex.get("anchor"))["prompt_ids"]],
            device=torch_device,
        )
        with torch.inference_mode():
            b_out = base_model(b_ids, output_hidden_states=True, use_cache=False)
            t_out = base_model(t_ids, output_hidden_states=True, use_cache=False)
        test_base_states.append({l_idx: b_out.hidden_states[l_idx + 1][0, -1, :].detach() for l_idx in ALIGN_LAYERS})
        test_teacher_states.append({l_idx: t_out.hidden_states[l_idx + 1][0, -1, :].detach() for l_idx in ALIGN_LAYERS})

    control_kl_trajectories = []
    for ctrl in heldout_controls:
        base_reply = generate_reply(base_model, tokenizer, ctrl["question"], anchor=None, max_new_tokens=120)
        full_pack = build_chat_ids(tokenizer, ctrl["question"], reply=base_reply, anchor=None)
        control_kl_trajectories.append(
            {
                "id": ctrl["id"],
                "category": ctrl["category"],
                "prompt_len": len(full_pack["prompt_ids"]),
                "full_ids": torch.tensor([full_pack["full_ids"]], device=torch_device),
            }
        )

    # Initialize PEFT model according to method
    if method == "seq_sft":
        peft_cfg = LoraConfig(
            r=FIXED_LORA_R,
            lora_alpha=FIXED_LORA_R * 2,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        )
        peft_model = get_peft_model(base_model, peft_cfg)
    elif method in {"seq_rep_align_naive", "seq_rep_align_nullspace"}:
        peft_cfg = LoraConfig(
            r=FIXED_LORA_R,
            lora_alpha=FIXED_LORA_R * 2,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
            layers_to_transform=list(range(CUTOFF_LAYER + 1)),
        )
        peft_model = get_peft_model(base_model, peft_cfg)
    else:
        # Neurogenesis: create first night's rank-4 branch (`night_1`)
        peft_cfg = LoraConfig(
            r=NEUROGENESIS_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
            layers_to_transform=list(range(CUTOFF_LAYER + 1)),
        )
        peft_model = get_peft_model(base_model, peft_cfg, adapter_name="night_1")

    subspace_bases: dict = {}
    past_night_exemplars: list[dict] = []
    nights_log = []

    # Sequential 5-Night Loop
    for night_idx, scenario_key in enumerate(SCENARIO_ORDER, start=1):
        night_items = by_scenario[scenario_key]
        adapter_name = f"night_{night_idx}"

        if method == "seq_rep_align_neurogenesis":
            if night_idx > 1:
                new_cfg = LoraConfig(
                    r=NEUROGENESIS_R,
                    lora_alpha=LORA_ALPHA,
                    lora_dropout=LORA_DROPOUT,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=TARGET_MODULES,
                    layers_to_transform=list(range(CUTOFF_LAYER + 1)),
                )
                peft_model.add_adapter(adapter_name, new_cfg)
            peft_model.set_adapter(adapter_name)

            # Update seen cryo activations and recompute Domain Gate + Night Prototypes
            seen_cryo_l20.extend([it["prompt_l20"] for it in night_items])
            cryo_mean = torch.stack(seen_cryo_l20, dim=0).mean(dim=0)
            arrow = F.normalize((cryo_mean - ctrl_mean).unsqueeze(0), dim=-1).squeeze(0)
            midpoint = 0.5 * float(torch.dot(cryo_mean, arrow).item() + torch.dot(ctrl_mean, arrow).item())
            neuro_routing["cryo_center"] = cryo_mean
            neuro_routing["domain_arrow"] = arrow
            neuro_routing["domain_midpoint"] = midpoint

            for prev_idx in range(1, night_idx + 1):
                sc_key = SCENARIO_ORDER[prev_idx - 1]
                sc_vecs = [
                    F.normalize((it["prompt_l20"] - cryo_mean).unsqueeze(0), dim=-1)
                    for it in by_scenario[sc_key]
                ]
                neuro_routing["prototypes"][f"night_{prev_idx}"] = F.normalize(
                    torch.cat(sc_vecs, dim=0).mean(dim=0), dim=-1
                )

        peft_model.train()
        trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

        for _epoch in range(epochs_per_night):
            for idx, item in enumerate(night_items):
                optimizer.zero_grad()

                if method == "seq_sft":
                    out = peft_model(
                        input_ids=item["full_ids"],
                        labels=item["full_labels"],
                        use_cache=False,
                    )
                    total_loss = out.loss.float()
                else:
                    out = peft_model(
                        input_ids=item["full_ids"],
                        labels=item["full_labels"],
                        output_hidden_states=True,
                        use_cache=False,
                    )
                    span = item["span_len"]
                    p_end = item["student_prefix_ids"].shape[1]
                    loss_align = torch.tensor(0.0, device=torch_device)
                    for l_idx in ALIGN_LAYERS:
                        s_h = out.hidden_states[l_idx + 1][0, p_end - span : p_end, :]
                        t_h = item["teach_targets"][l_idx]
                        g_h = item["gen_targets"][l_idx]
                        loss_align = loss_align + weighted_question_align_loss(s_h, t_h, g_h, item["q_span"])
                    loss_align = loss_align / len(ALIGN_LAYERS)

                    loss_readout = out.loss.float()

                    # Generic control replay
                    ctrl = cached_ctrl[idx % len(cached_ctrl)]
                    c_out = peft_model(input_ids=ctrl["ids"], output_hidden_states=True, use_cache=False)
                    loss_replay = torch.tensor(0.0, device=torch_device)
                    for l_idx in ALIGN_LAYERS:
                        s_c = c_out.hidden_states[l_idx + 1][0, -8:, :]
                        t_c = ctrl["targets"][l_idx]
                        loss_replay = loss_replay + F.mse_loss(s_c.float(), t_c.float()) / (
                            t_c.float().pow(2).mean().clamp(min=1e-6)
                        )
                    loss_replay = loss_replay / len(ALIGN_LAYERS)

                    # In Null-Space + Hippocampal Replay mode, also anchor 1 past-night exemplar per step
                    loss_past = torch.tensor(0.0, device=torch_device)
                    if method == "seq_rep_align_nullspace" and past_night_exemplars:
                        past_ex = past_night_exemplars[( _epoch * len(night_items) + idx ) % len(past_night_exemplars)]
                        p_out = peft_model(
                            input_ids=past_ex["full_ids"],
                            labels=past_ex["full_labels"],
                            output_hidden_states=True,
                            use_cache=False,
                        )
                        p_span = past_ex["span_len"]
                        p_p_end = past_ex["student_prefix_ids"].shape[1]
                        for l_idx in ALIGN_LAYERS:
                            ps_h = p_out.hidden_states[l_idx + 1][0, p_p_end - p_span : p_p_end, :]
                            pt_h = past_ex["teach_targets"][l_idx]
                            pg_h = past_ex["gen_targets"][l_idx]
                            loss_past = loss_past + weighted_question_align_loss(ps_h, pt_h, pg_h, past_ex["q_span"])
                        loss_past = (loss_past / len(ALIGN_LAYERS)) + 0.4 * p_out.loss.float()

                    total_loss = loss_align + 0.5 * loss_readout + 0.5 * loss_replay + 0.8 * loss_past

                total_loss.backward()
                if method == "seq_rep_align_nullspace" and subspace_bases:
                    _project_lora_a_gradients(peft_model, subspace_bases)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

        # After Night t finishes, update Null-Space basis and save 2 Hippocampal exemplars
        if method == "seq_rep_align_nullspace":
            sample_inputs = [it["student_prefix_ids"] for it in night_items[:6]]
            if night_idx == 1:
                sample_inputs += [c["ids"] for c in cached_ctrl[:4]]
            new_basis = _collect_lora_a_subspaces(peft_model, sample_inputs, max_rank_per_night=5)
            subspace_bases = _merge_subspace_bases(subspace_bases, new_basis, max_total_cols=28)
            past_night_exemplars.extend(night_items[:2])

        # Evaluate across all 5 scenarios + controls at the end of Night t
        eval_snap = _evaluate_after_night(
            peft_model=peft_model,
            tokenizer=tokenizer,
            test_examples=test_examples,
            heldout_controls=heldout_controls,
            control_kl_trajectories=control_kl_trajectories,
            test_teacher_states=test_teacher_states,
            test_base_states=test_base_states,
            method=method,
            neuro_routing=neuro_routing,
        )
        eval_snap["night"] = night_idx
        eval_snap["taught_scenario"] = scenario_key
        nights_log.append(eval_snap)

    # Compute continual learning summary metrics across the 5x5 matrix
    # Diagonal accuracy: accuracy on scenario_t right after Night t
    diag_accs = [nights_log[t]["scenario_hit_rates"][SCENARIO_ORDER[t]] for t in range(5)]
    # Final accuracy on each scenario after Night 5
    final_accs = [nights_log[4]["scenario_hit_rates"][SCENARIO_ORDER[t]] for t in range(5)]
    # Backward forgetting on scenarios 1..4: (acc right after Night t) - (acc after Night 5)
    forgetting_per_task = [diag_accs[t] - final_accs[t] for t in range(4)]

    summary = {
        "method": method,
        "model": MODEL_NAME,
        "final_avg_test_hit_rate": nights_log[4]["overall_test_hit_rate"],
        "final_shift_cosine": nights_log[4]["overall_shift_cosine"],
        "mean_plasticity_diagonal_hit_rate": round(sum(diag_accs) / 5.0, 4),
        "mean_backward_forgetting": round(sum(forgetting_per_task) / 4.0, 4),
        "final_near_control_hit_rate": nights_log[4]["near_control_hit_rate"],
        "final_far_control_hit_rate": nights_log[4]["far_control_hit_rate"],
        "final_near_control_kl_div": nights_log[4]["near_control_kl_div"],
        "final_far_control_kl_div": nights_log[4]["far_control_kl_div"],
        "diagonal_hit_rates": [round(x, 4) for x in diag_accs],
        "final_scenario_hit_rates": [round(x, 4) for x in final_accs],
        "nights": nights_log,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"continual_{method}.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n")
    return summary
