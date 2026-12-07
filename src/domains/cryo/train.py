"""Train one of the three expert-teaching conditions on the cryopreservation dataset.

Supports both:
- `train` (15 seed examples)
- `train_sleep60` (15 seed examples + 45 synthetic practice questions where Base Qwen + Cheat-Sheet
  generates its own Teacher replies and records its own Floor 16/20/24 activations).
"""

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

THIS_DIR = Path(__file__).resolve().parent
DOMAINS_DIR = THIS_DIR.parent
SRC_DIR = DOMAINS_DIR.parent
for _p in (DOMAINS_DIR, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cryo.config import (
    ADAPTERS_DIR,
    BASE_SYSTEM_PROMPT,
    DATA_DIR,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LOREFT_RANK,
    MODEL_NAME,
    RESULTS_DIR,
    SEED,
    TARGET_MODULES,
    parse_layers,
)
from cryo.loreft import LoReFTModelWrapper
from core.runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed


def build_chat_ids(
    tokenizer,
    question: str,
    reply: str | None = None,
    anchor: str | None = None,
) -> dict:
    """Build prompt_ids and full_ids (with reply if provided)."""
    system = BASE_SYSTEM_PROMPT
    if anchor:
        system = f"{BASE_SYSTEM_PROMPT}\n\nExpert framing principle: {anchor}"

    prompt_msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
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
    reply_len = len(full_ids) - len(prompt_ids)
    return {"prompt_ids": prompt_ids, "full_ids": full_ids, "reply_len": reply_len}


def populate_teacher_replies(model, tokenizer, examples: list[dict], max_new_tokens: int = 130) -> list[dict]:
    """Step 2 of Sleep Consolidation: For any practice question with `expert_reply=None`,
    run Base Qwen + Cheat-Sheet (`anchor`) to generate the Teacher's reply."""
    device = next(model.parameters()).device
    model.eval()
    populated = []
    for ex in examples:
        copy = dict(ex)
        if not copy.get("expert_reply"):
            pack = build_chat_ids(tokenizer, copy["question"], reply=None, anchor=copy["anchor"])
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
            copy["expert_reply"] = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        populated.append(copy)
    return populated


def align_loss(
    student_h: torch.Tensor,
    teacher_h: torch.Tensor,
    gen_h: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combined directional + magnitude alignment loss in representation space."""
    s = student_h.float()
    t = teacher_h.float().detach()

    mse = F.mse_loss(s, t) / (t.pow(2).mean().clamp(min=1e-6))
    cos_loss = 1.0 - F.cosine_similarity(s, t, dim=-1).mean()
    loss = mse + cos_loss

    if gen_h is not None:
        g = gen_h.float().detach()
        target_shift = t - g
        student_shift = s - g
        shift_cos = 1.0 - F.cosine_similarity(student_shift, target_shift, dim=-1).mean()
        loss = loss + 0.75 * shift_cos

    return loss


def train_sft_lora(
    model,
    tokenizer,
    examples: list[dict],
    epochs: int = 10,
    lr: float = 2e-4,
) -> tuple[object, list[dict]]:
    """Condition A: Standard next-token cross-entropy LoRA across all 36 layers."""
    device = next(model.parameters()).device
    examples = populate_teacher_replies(model, tokenizer, examples)

    peft_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    peft_model = get_peft_model(model, peft_cfg)
    peft_model.train()

    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=lr, weight_decay=0.01)
    history = []

    encoded = []
    for ex in examples:
        pack = build_chat_ids(tokenizer, ex["question"], reply=ex["expert_reply"], anchor=None)
        p_len = len(pack["prompt_ids"])
        full_ids = pack["full_ids"]
        labels = [-100] * p_len + full_ids[p_len:]
        encoded.append(
            (
                torch.tensor([full_ids], device=device),
                torch.tensor([labels], device=device),
            )
        )

    step = 0
    for epoch in range(epochs):
        epoch_loss = 0.0
        for input_ids, labels in encoded:
            step += 1
            optimizer.zero_grad()
            out = peft_model(input_ids=input_ids, labels=labels, use_cache=False)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
        history.append({"epoch": epoch + 1, "step": step, "loss": round(epoch_loss / len(encoded), 5)})

    return peft_model, history


def _cache_teacher_trajectories(
    model,
    tokenizer,
    examples: list[dict],
    controls: list[str],
    target_layers: list[int],
    question_tail: int = 10,
    prefix_tokens: int = 64,
) -> tuple[list[dict], list[dict]]:
    """Step 2 of Sleep Consolidation: Precompute frozen Teacher (anchor-primed) and
    Generalist hidden states at `target_layers` across the last `question_tail` tokens
    of the question AND the first `prefix_tokens` of the reply."""
    device = next(model.parameters()).device
    examples = populate_teacher_replies(model, tokenizer, examples)
    cached_examples = []

    for ex in examples:
        student_pack = build_chat_ids(tokenizer, ex["question"], reply=ex["expert_reply"], anchor=None)
        teacher_pack = build_chat_ids(tokenizer, ex["question"], reply=ex["expert_reply"], anchor=ex["anchor"])

        k = min(prefix_tokens, student_pack["reply_len"], teacher_pack["reply_len"])
        s_p_len = len(student_pack["prompt_ids"])
        t_p_len = len(teacher_pack["prompt_ids"])
        q_span = min(question_tail, s_p_len, t_p_len)
        total_span = q_span + k

        s_ids = torch.tensor([student_pack["full_ids"][: s_p_len + k]], device=device)
        t_ids = torch.tensor([teacher_pack["full_ids"][: t_p_len + k]], device=device)
        full_s_ids = torch.tensor([student_pack["full_ids"]], device=device)
        full_s_labels = torch.tensor(
            [[-100] * s_p_len + student_pack["full_ids"][s_p_len:]],
            device=device,
        )

        with torch.inference_mode():
            base_out = model(s_ids, output_hidden_states=True, use_cache=False)
            teach_out = model(t_ids, output_hidden_states=True, use_cache=False)

        gen_targets = {}
        teach_targets = {}
        for l_idx in target_layers:
            gen_targets[l_idx] = base_out.hidden_states[l_idx + 1][0, -total_span:, :].detach()
            teach_targets[l_idx] = teach_out.hidden_states[l_idx + 1][0, -total_span:, :].detach()

        cached_examples.append(
            {
                "student_prefix_ids": s_ids,
                "full_ids": full_s_ids,
                "full_labels": full_s_labels,
                "span_len": total_span,
                "gen_targets": gen_targets,
                "teach_targets": teach_targets,
            }
        )

    cached_controls = []
    for ctrl_q in controls:
        ctrl_pack = build_chat_ids(tokenizer, ctrl_q, reply=None, anchor=None)
        c_ids = torch.tensor([ctrl_pack["prompt_ids"]], device=device)
        with torch.inference_mode():
            c_out = model(c_ids, output_hidden_states=True, use_cache=False)
        ctrl_targets = {l_idx: c_out.hidden_states[l_idx + 1][0, -6:, :].detach() for l_idx in target_layers}
        cached_controls.append({"ids": c_ids, "targets": ctrl_targets})

    return cached_examples, cached_controls


def train_rep_align(
    model,
    tokenizer,
    examples: list[dict],
    controls: list[str],
    target_layers: list[int],
    epochs: int = 12,
    lr: float = 2.5e-4,
) -> tuple[object, list[dict]]:
    """Condition B: Representation-Alignment LoRA restricted to layers 0..max(target_layers)."""
    cached_ex, cached_ctrl = _cache_teacher_trajectories(model, tokenizer, examples, controls, target_layers)
    max_layer = max(target_layers)

    peft_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
        layers_to_transform=list(range(max_layer + 1)),
    )
    peft_model = get_peft_model(model, peft_cfg)
    peft_model.train()

    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=lr, weight_decay=0.01)
    history = []
    step = 0

    for epoch in range(epochs):
        epoch_align = 0.0
        epoch_readout = 0.0
        epoch_replay = 0.0
        for idx, item in enumerate(cached_ex):
            step += 1
            optimizer.zero_grad()

            out = peft_model(
                input_ids=item["full_ids"],
                labels=item["full_labels"],
                output_hidden_states=True,
                use_cache=False,
            )
            span = item["span_len"]
            p_end = item["student_prefix_ids"].shape[1]

            loss_align = torch.tensor(0.0, device=item["full_ids"].device)
            for l_idx in target_layers:
                s_h = out.hidden_states[l_idx + 1][0, p_end - span : p_end, :]
                t_h = item["teach_targets"][l_idx]
                g_h = item["gen_targets"][l_idx]
                loss_align = loss_align + align_loss(s_h, t_h, g_h)
            loss_align = loss_align / len(target_layers)

            loss_readout = out.loss.float()

            loss_replay = torch.tensor(0.0, device=item["full_ids"].device)
            if cached_ctrl:
                ctrl = cached_ctrl[idx % len(cached_ctrl)]
                c_out = peft_model(input_ids=ctrl["ids"], output_hidden_states=True, use_cache=False)
                for l_idx in target_layers:
                    s_c = c_out.hidden_states[l_idx + 1][0, -6:, :]
                    t_c = ctrl["targets"][l_idx]
                    loss_replay = loss_replay + F.mse_loss(s_c.float(), t_c.float()) / (
                        t_c.float().pow(2).mean().clamp(min=1e-6)
                    )
                loss_replay = loss_replay / len(target_layers)

            total_loss = loss_align + 0.65 * loss_readout + 0.6 * loss_replay
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            optimizer.step()

            epoch_align += float(loss_align.item())
            epoch_readout += float(loss_readout.item())
            epoch_replay += float(loss_replay.item())

        history.append(
            {
                "epoch": epoch + 1,
                "step": step,
                "align_loss": round(epoch_align / len(cached_ex), 5),
                "readout_loss": round(epoch_readout / len(cached_ex), 5),
                "replay_loss": round(epoch_replay / len(cached_ex), 5),
            }
        )

    return peft_model, history


def train_loreft(
    model,
    tokenizer,
    examples: list[dict],
    controls: list[str],
    target_layers: list[int],
    rank: int = LOREFT_RANK,
    epochs: int = 16,
    lr: float = 2e-3,
) -> tuple[LoReFTModelWrapper, list[dict]]:
    """Condition C: Freeze 100% of base model; train rank-r LoReFT subspace intervention at target_layers."""
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()

    cached_ex, cached_ctrl = _cache_teacher_trajectories(model, tokenizer, examples, controls, target_layers)
    wrapper = LoReFTModelWrapper(model, target_layers=target_layers, rank=rank)
    wrapper.attach()

    optimizer = torch.optim.AdamW(wrapper.parameters(), lr=lr, weight_decay=0.0)
    history = []
    step = 0

    for epoch in range(epochs):
        epoch_align = 0.0
        epoch_readout = 0.0
        for idx, item in enumerate(cached_ex):
            step += 1
            optimizer.zero_grad()

            out = model(
                input_ids=item["full_ids"],
                labels=item["full_labels"],
                use_cache=False,
            )
            span = item["span_len"]
            p_end = item["student_prefix_ids"].shape[1]

            loss_align = torch.tensor(0.0, device=item["full_ids"].device)
            for l_idx in target_layers:
                s_h = wrapper.captured_states[l_idx][0, p_end - span : p_end, :]
                t_h = item["teach_targets"][l_idx]
                g_h = item["gen_targets"][l_idx]
                loss_align = loss_align + align_loss(s_h, t_h, g_h)
            loss_align = loss_align / len(target_layers)

            loss_readout = out.loss.float()

            loss_replay = torch.tensor(0.0, device=item["full_ids"].device)
            if cached_ctrl:
                ctrl = cached_ctrl[idx % len(cached_ctrl)]
                model(input_ids=ctrl["ids"], use_cache=False)
                for l_idx in target_layers:
                    s_c = wrapper.captured_states[l_idx][0, -6:, :]
                    t_c = ctrl["targets"][l_idx]
                    loss_replay = loss_replay + F.mse_loss(s_c.float(), t_c.float()) / (
                        t_c.float().pow(2).mean().clamp(min=1e-6)
                    )
                loss_replay = loss_replay / len(target_layers)

            total_loss = loss_align + 0.65 * loss_readout + 0.6 * loss_replay
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(wrapper.parameters()), 1.0)
            optimizer.step()

            epoch_align += float(loss_align.item())
            epoch_readout += float(loss_readout.item())

        history.append(
            {
                "epoch": epoch + 1,
                "step": step,
                "align_loss": round(epoch_align / len(cached_ex), 5),
                "readout_loss": round(epoch_readout / len(cached_ex), 5),
            }
        )

    return wrapper, history


def run(
    method: str,
    layers: str | list[int] | None = None,
    dataset_name: str = "train",
    device: str | None = None,
    epochs: int | None = None,
) -> dict:
    set_seed(SEED)
    target_layers = parse_layers(layers)
    layer_tag = "_".join(str(x) for x in target_layers)
    suffix = "_sleep60" if dataset_name == "train_sleep60" else ""

    dataset = json.loads((DATA_DIR / f"{dataset_name}.json").read_text())
    examples = dataset["examples"]
    controls = dataset.get("control_prompts", [])

    torch_device = torch.device(device) if device else pick_device()
    tokenizer = load_tokenizer(MODEL_NAME)
    model = load_causal_lm(MODEL_NAME, torch_device, pick_dtype(torch_device))

    if method == "sft_lora":
        run_name = f"sft_lora{suffix}"
        trained, history = train_sft_lora(model, tokenizer, examples, epochs=epochs or 10)
        adapter_dir = ADAPTERS_DIR / run_name
        adapter_dir.mkdir(parents=True, exist_ok=True)
        trained.save_pretrained(adapter_dir)
    elif method == "rep_align":
        run_name = f"rep_align{suffix}_L{layer_tag}"
        trained, history = train_rep_align(
            model, tokenizer, examples, controls, target_layers=target_layers, epochs=epochs or 12
        )
        adapter_dir = ADAPTERS_DIR / run_name
        adapter_dir.mkdir(parents=True, exist_ok=True)
        trained.save_pretrained(adapter_dir)
    elif method == "loreft":
        run_name = f"loreft{suffix}_L{layer_tag}"
        wrapper, history = train_loreft(
            model, tokenizer, examples, controls, target_layers=target_layers, epochs=epochs or 16
        )
        adapter_dir = ADAPTERS_DIR / run_name
        wrapper.save(adapter_dir)
        wrapper.detach()
    else:
        raise ValueError(f"Unknown method: {method!r}. Expected sft_lora, rep_align, or loreft.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": method,
        "run_name": run_name,
        "dataset_name": dataset_name,
        "model": MODEL_NAME,
        "target_layers": target_layers,
        "n_train": len(examples),
        "adapter_dir": str(adapter_dir),
        "history": history,
    }
    summary_file = RESULTS_DIR / f"train_{run_name}.json"
    summary_file.write_text(json.dumps(summary, indent=2) + "\n")
    summary["summary_file"] = str(summary_file)
    return summary
