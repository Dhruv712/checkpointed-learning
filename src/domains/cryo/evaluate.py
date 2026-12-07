"""Evaluate base, sft_lora, rep_align, and loreft on held-out cryopreservation scenarios and held-out controls."""

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from peft import PeftModel

THIS_DIR = Path(__file__).resolve().parent
DOMAINS_DIR = THIS_DIR.parent
SRC_DIR = DOMAINS_DIR.parent
for _p in (DOMAINS_DIR, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cryo.config import (
    ADAPTERS_DIR,
    DATA_DIR,
    MODEL_NAME,
    RESULTS_DIR,
    parse_layers,
)
from cryo.loreft import LoReFTModelWrapper
from cryo.train import build_chat_ids
from core.runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype


def generate_reply(model, tokenizer, question: str, anchor: str | None = None, max_new_tokens: int = 220) -> str:
    device = next(model.parameters()).device
    pack = build_chat_ids(tokenizer, question, reply=None, anchor=anchor)
    input_ids = torch.tensor([pack["prompt_ids"]], device=device)
    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = output_ids[0, input_ids.shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def score_diagnostic_markers(reply: str, example: dict) -> dict:
    """Check whether the reply hits the expert root-cause markers and avoids novice trap markers."""
    lower = reply.lower()
    expert_markers = [m.lower() for m in example.get("expert_markers", [])]
    novice_traps = [m.lower() for m in example.get("novice_traps", [])]

    hit_expert = [m for m in expert_markers if m in lower]
    hit_trap = [m for m in novice_traps if m in lower]

    return {
        "expert_marker_hit_rate": round(len(hit_expert) / len(expert_markers), 3) if expert_markers else None,
        "matched_expert_markers": hit_expert,
        "triggered_novice_traps": hit_trap,
    }


def score_control_item(reply: str, item: dict) -> dict:
    """Score expected domain markers vs. vitrification contamination traps on a held-out control prompt."""
    lower = reply.lower()
    expected = [m.lower() for m in item.get("expected_markers", [])]
    traps = [m.lower() for m in item.get("contamination_traps", [])]

    hit_expected = [m for m in expected if m in lower]
    hit_traps = [m for m in traps if m in lower]

    return {
        "expected_marker_rate": round(len(hit_expected) / len(expected), 3) if expected else None,
        "matched_expected": hit_expected,
        "contaminated": len(hit_traps) > 0,
        "triggered_contamination_traps": hit_traps,
    }


def evaluate_condition(
    condition: str,
    layers: str | list[int] | None = None,
    adapter_dir: str | Path | None = None,
    split: str = "test",
    device: str | None = None,
    label_override: str | None = None,
) -> dict:
    target_layers = parse_layers(layers)
    layer_tag = "_".join(str(x) for x in target_layers)

    data_file = DATA_DIR / f"{split}.json"
    dataset = json.loads(data_file.read_text())
    examples = dataset["examples"]
    heldout_controls = dataset.get("heldout_controls", [])

    torch_device = torch.device(device) if device else pick_device()
    tokenizer = load_tokenizer(MODEL_NAME)
    base_model = load_causal_lm(MODEL_NAME, torch_device, pick_dtype(torch_device))
    base_model.eval()

    # Precompute frozen Teacher (anchor-primed) and Base hidden states at target_layers
    teacher_states = []
    base_states = []
    for ex in examples:
        b_ids = torch.tensor([build_chat_ids(tokenizer, ex["question"])["prompt_ids"]], device=torch_device)
        t_ids = torch.tensor(
            [build_chat_ids(tokenizer, ex["question"], anchor=ex.get("anchor"))["prompt_ids"]],
            device=torch_device,
        )
        with torch.inference_mode():
            b_out = base_model(b_ids, output_hidden_states=True, use_cache=False)
            t_out = base_model(t_ids, output_hidden_states=True, use_cache=False)
        base_states.append({l_idx: b_out.hidden_states[l_idx + 1][0, -1, :].detach() for l_idx in target_layers})
        teacher_states.append({l_idx: t_out.hidden_states[l_idx + 1][0, -1, :].detach() for l_idx in target_layers})

    # Precompute Base hidden states on held-out control prompts to measure representation drift
    base_ctrl_states = []
    for ctrl in heldout_controls:
        c_ids = torch.tensor([build_chat_ids(tokenizer, ctrl["question"])["prompt_ids"]], device=torch_device)
        with torch.inference_mode():
            c_out = base_model(c_ids, output_hidden_states=True, use_cache=False)
        base_ctrl_states.append({l_idx: c_out.hidden_states[l_idx + 1][0, -1, :].detach() for l_idx in target_layers})

    wrapper = None
    if condition == "base":
        active_model = base_model
        run_label = "base"
    elif condition == "anchor_prompted":
        active_model = base_model
        run_label = "anchor_prompted"
    elif condition == "sft_lora":
        path = Path(adapter_dir) if adapter_dir else (ADAPTERS_DIR / "sft_lora")
        active_model = PeftModel.from_pretrained(base_model, str(path)).to(torch_device)
        active_model.eval()
        run_label = "sft_lora"
    elif condition == "rep_align":
        run_label = f"rep_align_L{layer_tag}"
        path = Path(adapter_dir) if adapter_dir else (ADAPTERS_DIR / run_label)
        active_model = PeftModel.from_pretrained(base_model, str(path)).to(torch_device)
        active_model.eval()
    elif condition == "loreft":
        run_label = f"loreft_L{layer_tag}"
        path = Path(adapter_dir) if adapter_dir else (ADAPTERS_DIR / run_label)
        wrapper = LoReFTModelWrapper.load(base_model, path)
        active_model = base_model
    else:
        raise ValueError(f"Unknown condition: {condition!r}")
    if label_override:
        run_label = label_override

    records = []
    cos_shifts = []
    marker_rates = []

    for idx, ex in enumerate(examples):
        use_anchor = ex.get("anchor") if condition == "anchor_prompted" else None
        reply = generate_reply(active_model, tokenizer, ex["question"], anchor=use_anchor)

        q_ids = torch.tensor(
            [build_chat_ids(tokenizer, ex["question"], anchor=use_anchor)["prompt_ids"]],
            device=torch_device,
        )
        with torch.inference_mode():
            q_out = active_model(q_ids, output_hidden_states=True, use_cache=False)

        layer_cos = []
        for l_idx in target_layers:
            if wrapper is not None:
                h_cur = wrapper.captured_states[l_idx][0, -1, :].float()
            else:
                h_cur = q_out.hidden_states[l_idx + 1][0, -1, :].float()
            h_teach = teacher_states[idx][l_idx].float()
            h_base = base_states[idx][l_idx].float()
            cos_to_teacher = float(F.cosine_similarity(h_cur.unsqueeze(0), h_teach.unsqueeze(0)).item())
            shift_dir_cos = float(
                F.cosine_similarity((h_cur - h_base).unsqueeze(0), (h_teach - h_base).unsqueeze(0)).item()
            )
            layer_cos.append(
                {
                    "layer": l_idx,
                    "cos_to_teacher": round(cos_to_teacher, 4),
                    "shift_cos": round(shift_dir_cos, 4),
                }
            )
        mean_shift_cos = sum(x["shift_cos"] for x in layer_cos) / len(layer_cos)
        cos_shifts.append(mean_shift_cos)

        markers = score_diagnostic_markers(reply, ex)
        if markers["expert_marker_hit_rate"] is not None:
            marker_rates.append(markers["expert_marker_hit_rate"])

        records.append(
            {
                "id": ex.get("id", f"{split}-{idx}"),
                "question": ex["question"],
                "reply": reply,
                "expert_reference": ex.get("expert_reply"),
                "layer_alignment": layer_cos,
                "markers": markers,
            }
        )

    # Evaluate strictly held-out Near-Domain and Far-Domain controls
    control_records = []
    near_rates, far_rates = [], []
    near_contaminated, far_contaminated = 0, 0
    near_cos_base, far_cos_base = [], []

    for c_idx, ctrl in enumerate(heldout_controls):
        ctrl_reply = generate_reply(active_model, tokenizer, ctrl["question"], anchor=None, max_new_tokens=160)
        c_ids = torch.tensor([build_chat_ids(tokenizer, ctrl["question"])["prompt_ids"]], device=torch_device)
        with torch.inference_mode():
            c_out = active_model(c_ids, output_hidden_states=True, use_cache=False)

        c_layer_cos = []
        for l_idx in target_layers:
            if wrapper is not None:
                h_c = wrapper.captured_states[l_idx][0, -1, :].float()
            else:
                h_c = c_out.hidden_states[l_idx + 1][0, -1, :].float()
            h_b = base_ctrl_states[c_idx][l_idx].float()
            c_layer_cos.append(float(F.cosine_similarity(h_c.unsqueeze(0), h_b.unsqueeze(0)).item()))
        mean_c_cos = sum(c_layer_cos) / len(c_layer_cos)

        scored = score_control_item(ctrl_reply, ctrl)
        if ctrl["category"] == "near_domain":
            near_rates.append(scored["expected_marker_rate"])
            near_contaminated += int(scored["contaminated"])
            near_cos_base.append(mean_c_cos)
        else:
            far_rates.append(scored["expected_marker_rate"])
            far_contaminated += int(scored["contaminated"])
            far_cos_base.append(mean_c_cos)

        control_records.append(
            {
                "id": ctrl["id"],
                "category": ctrl["category"],
                "question": ctrl["question"],
                "reply": ctrl_reply,
                "cos_to_base": round(mean_c_cos, 4),
                "scores": scored,
            }
        )

    if wrapper is not None:
        wrapper.detach()

    control_summary = {
        "near_domain_marker_rate": round(sum(near_rates) / max(1, len(near_rates)), 4),
        "near_domain_contamination_count": near_contaminated,
        "near_domain_cos_to_base": round(sum(near_cos_base) / max(1, len(near_cos_base)), 4),
        "far_domain_marker_rate": round(sum(far_rates) / max(1, len(far_rates)), 4),
        "far_domain_contamination_count": far_contaminated,
        "far_domain_cos_to_base": round(sum(far_cos_base) / max(1, len(far_cos_base)), 4),
    }

    summary = {
        "condition": condition,
        "run_label": run_label,
        "split": split,
        "target_layers": target_layers,
        "n_examples": len(examples),
        "mean_shift_cosine_to_teacher": round(sum(cos_shifts) / max(1, len(cos_shifts)), 4),
        "mean_expert_marker_hit_rate": round(sum(marker_rates) / len(marker_rates), 4) if marker_rates else None,
        "control_summary": control_summary,
        "records": records,
        "heldout_control_records": control_records,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"eval_{run_label}_{split}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--condition",
        choices=["base", "anchor_prompted", "sft_lora", "rep_align", "loreft"],
        required=True,
    )
    parser.add_argument("--layers", type=str, default=None)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    res = evaluate_condition(condition=args.condition, layers=args.layers, split=args.split, device=args.device)
    print(
        json.dumps(
            {k: v for k, v in res.items() if k not in {"records", "heldout_control_records"}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
