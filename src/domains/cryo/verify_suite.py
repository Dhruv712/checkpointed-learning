"""Comprehensive verification suite for the cryopreservation representation-teaching experiments.

Runs three controlled experiments:
1. Mechanism Ablation at Cutoff Layer 24 (de-confounding Frozen Upper Layers, Control Replay,
   Pure Representation Alignment, and Hybrid Representation Alignment + Readout, with 3x
   question-token weighting).
2. Layer-Split Depth Sweep across the 36 layers of Qwen3-4B: Cutoff Layers L = 6, 12, 18, 24, 30.
3. Exact KL-Divergence Forgetting Audit (`KL(P_base || P_model)`) across all tokens of held-out
   Near-Domain (adjacent cryobiology/biophysics) and Far-Domain control trajectories.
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
    ADAPTERS_DIR,
    DATA_DIR,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    MODEL_NAME,
    RESULTS_DIR,
    SEED,
    TARGET_MODULES,
)

EXPERIMENT_CONFIGS = {
    # --- Experiment 1: 5-Way Mechanism Ablation at Cutoff L24 ---
    "ablation_sft_full": {
        "group": "ablation",
        "label": "1. SFT Full (L0–35, Token Loss Only)",
        "cutoff_layer": 35,
        "align_layers": [16, 20, 24],
        "use_align_loss": False,
        "use_readout_loss": True,
        "readout_weight": 1.0,
        "use_replay_loss": False,
        "question_tail": 10,
        "answer_prefix": 8,
    },
    "ablation_sft_frozen_top": {
        "group": "ablation",
        "label": "2. SFT Frozen Top (L0–24, Token Loss Only)",
        "cutoff_layer": 24,
        "align_layers": [16, 20, 24],
        "use_align_loss": False,
        "use_readout_loss": True,
        "readout_weight": 1.0,
        "use_replay_loss": False,
        "question_tail": 10,
        "answer_prefix": 8,
    },
    "ablation_sft_frozen_replay": {
        "group": "ablation",
        "label": "3. SFT Frozen Top + Replay (L0–24, No Teacher States)",
        "cutoff_layer": 24,
        "align_layers": [16, 20, 24],
        "use_align_loss": False,
        "use_readout_loss": True,
        "readout_weight": 1.0,
        "use_replay_loss": True,
        "question_tail": 10,
        "answer_prefix": 8,
    },
    "ablation_rep_align_pure": {
        "group": "ablation",
        "label": "4. Pure Rep-Align (L0–24, Teacher States Only, 0 Token Loss)",
        "cutoff_layer": 24,
        "align_layers": [16, 20, 24],
        "use_align_loss": True,
        "use_readout_loss": False,
        "readout_weight": 0.0,
        "use_replay_loss": True,
        "question_tail": 10,
        "answer_prefix": 8,
    },
    "ablation_rep_align_hybrid": {
        "group": "ablation",
        "label": "5. Hybrid Rep-Align (L0–24, Q-Weighted States + Frozen Readout)",
        "cutoff_layer": 24,
        "align_layers": [16, 20, 24],
        "use_align_loss": True,
        "use_readout_loss": True,
        "readout_weight": 0.5,
        "use_replay_loss": True,
        "question_tail": 10,
        "answer_prefix": 8,
    },
    # --- Experiment 2: Layer-Split Depth Sweep (L = 6, 12, 18, 24, 30) ---
    "sweep_L6": {
        "group": "layer_sweep",
        "label": "Split at Layer 6 (17% Depth)",
        "cutoff_layer": 6,
        "align_layers": [4, 6],
        "use_align_loss": True,
        "use_readout_loss": True,
        "readout_weight": 0.5,
        "use_replay_loss": True,
        "question_tail": 10,
        "answer_prefix": 8,
    },
    "sweep_L12": {
        "group": "layer_sweep",
        "label": "Split at Layer 12 (33% Depth)",
        "cutoff_layer": 12,
        "align_layers": [8, 12],
        "use_align_loss": True,
        "use_readout_loss": True,
        "readout_weight": 0.5,
        "use_replay_loss": True,
        "question_tail": 10,
        "answer_prefix": 8,
    },
    "sweep_L18": {
        "group": "layer_sweep",
        "label": "Split at Layer 18 (50% Depth)",
        "cutoff_layer": 18,
        "align_layers": [12, 18],
        "use_align_loss": True,
        "use_readout_loss": True,
        "readout_weight": 0.5,
        "use_replay_loss": True,
        "question_tail": 10,
        "answer_prefix": 8,
    },
    "sweep_L30": {
        "group": "layer_sweep",
        "label": "Split at Layer 30 (83% Depth)",
        "cutoff_layer": 30,
        "align_layers": [22, 26, 30],
        "use_align_loss": True,
        "use_readout_loss": True,
        "readout_weight": 0.5,
        "use_replay_loss": True,
        "question_tail": 10,
        "answer_prefix": 8,
    },
}


def weighted_question_align_loss(
    student_h,
    teacher_h,
    gen_h,
    q_span: int,
):
    """Align question-end tokens with 3x weight and initial answer tokens with 1x weight.

    Why: At test time, the Student has 0 answer tokens when it begins generating.
    Weighting the question-end tokens (including the assistant start token) by 3x
    ensures ~80% of the representation gradient pushes the question itself into the
    expert subspace before generation starts.
    """
    from cryo.train import align_loss

    q_loss = align_loss(student_h[:q_span], teacher_h[:q_span], gen_h[:q_span])
    if student_h.shape[0] > q_span:
        ans_loss = align_loss(student_h[q_span:], teacher_h[q_span:], gen_h[q_span:])
        return 0.75 * q_loss + 0.25 * ans_loss
    return q_loss


def run_single_verification(
    config_name: str,
    dataset_name: str = "train_sleep60",
    epochs: int = 12,
    lr: float = 2.5e-4,
    device: str | None = None,
) -> dict:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    from cryo.evaluate import generate_reply, score_control_item, score_diagnostic_markers
    from cryo.train import build_chat_ids, populate_teacher_replies
    from core.runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed

    if config_name not in EXPERIMENT_CONFIGS:
        raise ValueError(f"Unknown config_name {config_name!r}")
    cfg = EXPERIMENT_CONFIGS[config_name]
    set_seed(SEED)

    torch_device = torch.device(device) if device else pick_device()
    tokenizer = load_tokenizer(MODEL_NAME)
    base_model = load_causal_lm(MODEL_NAME, torch_device, pick_dtype(torch_device))
    base_model.eval()

    train_path = DATA_DIR / f"{dataset_name}.json"
    vol_cache = Path("/outputs/cached_sleep60_populated.json")
    if dataset_name == "train_sleep60" and vol_cache.exists():
        train_data = json.loads(vol_cache.read_text())
        examples = train_data["examples"]
    else:
        train_data = json.loads(train_path.read_text())
        examples = populate_teacher_replies(base_model, tokenizer, train_data["examples"])
    controls = train_data.get("control_prompts", [])

    test_data = json.loads((DATA_DIR / "test.json").read_text())
    test_examples = test_data["examples"]
    heldout_controls = test_data.get("heldout_controls", [])

    align_layers = cfg["align_layers"]
    cutoff_layer = cfg["cutoff_layer"]
    q_tail = cfg["question_tail"]
    a_prefix = cfg["answer_prefix"]

    # 1. Cache Teacher & Generalist states on training examples
    cached_train = []
    for ex in examples:
        s_pack = build_chat_ids(tokenizer, ex["question"], reply=ex["expert_reply"], anchor=None)
        t_pack = build_chat_ids(tokenizer, ex["question"], reply=ex["expert_reply"], anchor=ex["anchor"])

        k = min(a_prefix, s_pack["reply_len"], t_pack["reply_len"])
        s_p_len = len(s_pack["prompt_ids"])
        t_p_len = len(t_pack["prompt_ids"])
        q_span = min(q_tail, s_p_len, t_p_len)
        total_span = q_span + k

        s_ids = torch.tensor([s_pack["full_ids"][: s_p_len + k]], device=torch_device)
        t_ids = torch.tensor([t_pack["full_ids"][: t_p_len + k]], device=torch_device)
        full_s_ids = torch.tensor([s_pack["full_ids"]], device=torch_device)
        full_s_labels = torch.tensor(
            [[-100] * s_p_len + s_pack["full_ids"][s_p_len:]],
            device=torch_device,
        )

        with torch.inference_mode():
            b_out = base_model(s_ids, output_hidden_states=True, use_cache=False)
            t_out = base_model(t_ids, output_hidden_states=True, use_cache=False)

        gen_targets = {l_idx: b_out.hidden_states[l_idx + 1][0, -total_span:, :].detach() for l_idx in align_layers}
        teach_targets = {l_idx: t_out.hidden_states[l_idx + 1][0, -total_span:, :].detach() for l_idx in align_layers}

        cached_train.append(
            {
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
    for ctrl_q in controls:
        c_pack = build_chat_ids(tokenizer, ctrl_q, reply=None, anchor=None)
        c_ids = torch.tensor([c_pack["prompt_ids"]], device=torch_device)
        with torch.inference_mode():
            c_out = base_model(c_ids, output_hidden_states=True, use_cache=False)
        c_targets = {l_idx: c_out.hidden_states[l_idx + 1][0, -8:, :].detach() for l_idx in align_layers}
        cached_ctrl.append({"ids": c_ids, "targets": c_targets})

    # 2. Precompute Base reference states & trajectories on held-out Test & Controls BEFORE attaching LoRA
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
        test_base_states.append({l_idx: b_out.hidden_states[l_idx + 1][0, -1, :].detach() for l_idx in align_layers})
        test_teacher_states.append({l_idx: t_out.hidden_states[l_idx + 1][0, -1, :].detach() for l_idx in align_layers})

    base_ctrl_states = []
    control_kl_trajectories = []
    for ctrl in heldout_controls:
        base_reply = generate_reply(base_model, tokenizer, ctrl["question"], anchor=None, max_new_tokens=120)
        full_pack = build_chat_ids(tokenizer, ctrl["question"], reply=base_reply, anchor=None)
        c_ids = torch.tensor([full_pack["prompt_ids"]], device=torch_device)
        with torch.inference_mode():
            c_out = base_model(c_ids, output_hidden_states=True, use_cache=False)
        base_ctrl_states.append({l_idx: c_out.hidden_states[l_idx + 1][0, -1, :].detach() for l_idx in align_layers})
        control_kl_trajectories.append(
            {
                "id": ctrl["id"],
                "category": ctrl["category"],
                "prompt_len": len(full_pack["prompt_ids"]),
                "full_ids": torch.tensor([full_pack["full_ids"]], device=torch_device),
            }
        )

    # 3. Attach LoRA on layers 0..cutoff_layer and train
    peft_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
        layers_to_transform=list(range(cutoff_layer + 1)),
    )
    peft_model = get_peft_model(base_model, peft_cfg)
    peft_model.train()

    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=lr, weight_decay=0.01)
    history = []

    for epoch in range(epochs):
        ep_align, ep_readout, ep_replay = 0.0, 0.0, 0.0
        for idx, item in enumerate(cached_train):
            optimizer.zero_grad()

            if cfg["use_readout_loss"]:
                out = peft_model(
                    input_ids=item["full_ids"],
                    labels=item["full_labels"],
                    output_hidden_states=cfg["use_align_loss"],
                    use_cache=False,
                )
            else:
                out = peft_model(
                    input_ids=item["student_prefix_ids"],
                    output_hidden_states=True,
                    use_cache=False,
                )

            total_loss = torch.tensor(0.0, device=torch_device)

            if cfg["use_align_loss"]:
                span = item["span_len"]
                p_end = item["student_prefix_ids"].shape[1]
                loss_align = torch.tensor(0.0, device=torch_device)
                for l_idx in align_layers:
                    s_h = out.hidden_states[l_idx + 1][0, p_end - span : p_end, :]
                    t_h = item["teach_targets"][l_idx]
                    g_h = item["gen_targets"][l_idx]
                    loss_align = loss_align + weighted_question_align_loss(s_h, t_h, g_h, item["q_span"])
                loss_align = loss_align / len(align_layers)
                total_loss = total_loss + loss_align
                ep_align += float(loss_align.item())

            if cfg["use_readout_loss"]:
                loss_readout = out.loss.float()
                total_loss = total_loss + cfg["readout_weight"] * loss_readout
                ep_readout += float(loss_readout.item())

            if cfg["use_replay_loss"] and cached_ctrl:
                ctrl = cached_ctrl[idx % len(cached_ctrl)]
                c_out = peft_model(input_ids=ctrl["ids"], output_hidden_states=True, use_cache=False)
                loss_replay = torch.tensor(0.0, device=torch_device)
                for l_idx in align_layers:
                    s_c = c_out.hidden_states[l_idx + 1][0, -8:, :]
                    t_c = ctrl["targets"][l_idx]
                    loss_replay = loss_replay + F.mse_loss(s_c.float(), t_c.float()) / (
                        t_c.float().pow(2).mean().clamp(min=1e-6)
                    )
                loss_replay = loss_replay / len(align_layers)
                total_loss = total_loss + 0.6 * loss_replay
                ep_replay += float(loss_replay.item())

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            optimizer.step()

        n = len(cached_train)
        history.append(
            {
                "epoch": epoch + 1,
                "align_loss": round(ep_align / n, 5),
                "readout_loss": round(ep_readout / n, 5),
                "replay_loss": round(ep_replay / n, 5),
            }
        )

    peft_model.eval()

    # 4. Evaluate on Held-Out Test Split (N=10)
    test_records = []
    shift_cosines = []
    marker_rates = []

    for idx, ex in enumerate(test_examples):
        reply = generate_reply(peft_model, tokenizer, ex["question"], anchor=None)
        q_ids = torch.tensor([build_chat_ids(tokenizer, ex["question"])["prompt_ids"]], device=torch_device)
        with torch.inference_mode():
            q_out = peft_model(q_ids, output_hidden_states=True, use_cache=False)

        l_cos = []
        for l_idx in align_layers:
            h_cur = q_out.hidden_states[l_idx + 1][0, -1, :].float()
            h_teach = test_teacher_states[idx][l_idx].float()
            h_base = test_base_states[idx][l_idx].float()
            s_cos = float(F.cosine_similarity((h_cur - h_base).unsqueeze(0), (h_teach - h_base).unsqueeze(0)).item())
            l_cos.append(s_cos)
        shift_cosines.append(sum(l_cos) / len(l_cos))

        m_score = score_diagnostic_markers(reply, ex)
        if m_score["expert_marker_hit_rate"] is not None:
            marker_rates.append(m_score["expert_marker_hit_rate"])
        test_records.append({"id": ex["id"], "question": ex["question"], "reply": reply, "markers": m_score})

    # 5. Evaluate on Held-Out Controls (Marker Retention + Latent Cosine + Exact Token KL Divergence)
    near_rates, far_rates = [], []
    near_cos, far_cos = [], []
    near_contam, far_contam = 0, 0
    control_records = []

    for c_idx, ctrl in enumerate(heldout_controls):
        c_reply = generate_reply(peft_model, tokenizer, ctrl["question"], anchor=None, max_new_tokens=150)
        c_ids = torch.tensor([build_chat_ids(tokenizer, ctrl["question"])["prompt_ids"]], device=torch_device)
        with torch.inference_mode():
            c_out = peft_model(c_ids, output_hidden_states=True, use_cache=False)

        c_l_cos = []
        for l_idx in align_layers:
            h_c = c_out.hidden_states[l_idx + 1][0, -1, :].float()
            h_b = base_ctrl_states[c_idx][l_idx].float()
            c_l_cos.append(float(F.cosine_similarity(h_c.unsqueeze(0), h_b.unsqueeze(0)).item()))
        mean_c_cos = sum(c_l_cos) / len(c_l_cos)

        scored = score_control_item(c_reply, ctrl)
        if ctrl["category"] == "near_domain":
            near_rates.append(scored["expected_marker_rate"])
            near_cos.append(mean_c_cos)
            near_contam += int(scored["contaminated"])
        else:
            far_rates.append(scored["expected_marker_rate"])
            far_cos.append(mean_c_cos)
            far_contam += int(scored["contaminated"])

        control_records.append(
            {
                "id": ctrl["id"],
                "category": ctrl["category"],
                "question": ctrl["question"],
                "reply": c_reply,
                "cos_to_base": round(mean_c_cos, 4),
                "scores": scored,
            }
        )

    # Compute exact KL(P_base || P_trained) by toggling adapter off vs on
    device_kl_near, device_kl_far = [], []
    for item in control_kl_trajectories:
        full_ids = item["full_ids"]
        p_len = item["prompt_len"]
        with torch.inference_mode():
            with peft_model.disable_adapter():
                b_logits = peft_model(full_ids, use_cache=False).logits[0, p_len - 1 : -1, :].float()
            t_logits = peft_model(full_ids, use_cache=False).logits[0, p_len - 1 : -1, :].float()

            b_log_p = F.log_softmax(b_logits, dim=-1)
            t_log_p = F.log_softmax(t_logits, dim=-1)
            b_p = b_log_p.exp()
            kl = float(torch.sum(b_p * (b_log_p - t_log_p), dim=-1).mean().item())
        if item["category"] == "near_domain":
            device_kl_near.append(kl)
        else:
            device_kl_far.append(kl)

    result = {
        "config_name": config_name,
        "group": cfg["group"],
        "label": cfg["label"],
        "cutoff_layer": cutoff_layer,
        "align_layers": align_layers,
        "test_expert_hit_rate": round(sum(marker_rates) / max(1, len(marker_rates)), 4),
        "test_shift_cosine": round(sum(shift_cosines) / max(1, len(shift_cosines)), 4),
        "near_control_hit_rate": round(sum(near_rates) / max(1, len(near_rates)), 4),
        "far_control_hit_rate": round(sum(far_rates) / max(1, len(far_rates)), 4),
        "near_control_cos_to_base": round(sum(near_cos) / max(1, len(near_cos)), 4),
        "far_control_cos_to_base": round(sum(far_cos) / max(1, len(far_cos)), 4),
        "near_control_kl_div": round(sum(device_kl_near) / max(1, len(device_kl_near)), 4),
        "far_control_kl_div": round(sum(device_kl_far) / max(1, len(device_kl_far)), 4),
        "near_control_contaminations": near_contam,
        "history": history,
        "test_records": test_records,
        "control_records": control_records,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"verify_{config_name}.json"
    out_file.write_text(json.dumps(result, indent=2) + "\n")
    return result
