"""Experiment 1: Causal Sufficiency of Teacher Representations on Qwen3-4B.

Tests whether transplanting the prompted Teacher's internal activations into the unprompted Student
reproduces the Teacher's behavior without modifying any weights.

Testbeds:
1. Cryopreservation Physics (`domains/cryo`):
   - Primary single principle: `s2_cpa_loading_protocol` (dynamic CPA loading protocol vs superlinear toxicity knee)
   - Full 5-principle test set (10 held-out examples) for broader statistical power
2. Short-Output Classification & Exact Reasoning (`benchmarks/`):
   - Primary classification task: `agnews` (`CL-5`, 4-way topic classification, strong +26% Teacher ICL gain)
   - Primary TRACE-8 reasoning task: `numglue_cm` (`TRACE-8`, exact numeric answer, +52.5% Teacher ICL gain)
   - Negative control task: `c_stance` (`TRACE-8`, where Teacher ICL gain is -2.5%, illustrating Refinement 2D)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Callable

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
CL_ROOT = REPO_ROOT / "src"
for p in (THIS_DIR, CL_ROOT / "solvers", CL_ROOT, CL_ROOT / "core", CL_ROOT / "benchmarks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmarks.config import BASE_SYSTEM_PROMPT as BENCH_SYSTEM_PROMPT, CL5_TASK_SPECS, TRACE_TASK_SPECS
from benchmarks.metrics import score_benchmark_example
from core.runtime import load_causal_lm, load_tokenizer, set_seed
from domains.cryo.config import BASE_SYSTEM_PROMPT as CRYO_SYSTEM_PROMPT

CANDIDATE_LAYERS = [6, 12, 16, 20, 24, 30]
PRIMARY_LAYERS = [16, 20, 24]
TOKEN_SPANS = ["final_1", "final_10", "all_question", "all_nonprivileged"]


def build_aligned_chat_pair(
    tokenizer,
    system_base: str,
    question: str,
    anchor: str | None = None,
    fewshot_examples: list[dict] | None = None,
    reply: str | None = None,
    neutral_pad_target_len: int | None = None,
) -> dict:
    """Build tokenized prompt_ids and full_ids and compute exact right-aligned token spans."""
    system = system_base
    if anchor:
        system = f"{system_base}\n\n{anchor}"

    msgs = [{"role": "system", "content": system}]
    if fewshot_examples:
        for fs in fewshot_examples:
            msgs.append({"role": "user", "content": fs["question"]})
            msgs.append({"role": "assistant", "content": fs["expert_reply"]})
    msgs.append({"role": "user", "content": question})

    prompt_text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    # Measure length of user turn + assistant start suffix for exact semantic correspondence
    sys_only_msgs = msgs[:-1]
    sys_only_text = tokenizer.apply_chat_template(
        sys_only_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    sys_only_ids = tokenizer(sys_only_text, add_special_tokens=False)["input_ids"]
    question_turn_len = max(1, len(prompt_ids) - len(sys_only_ids))

    # Optional neutral length-matched control (pads system prompt with neutral text so token positions match Teacher)
    if neutral_pad_target_len is not None and len(prompt_ids) < neutral_pad_target_len:
        needed = neutral_pad_target_len - len(prompt_ids)
        neutral_filler = (
            " Reference note: Standard laboratory procedures require calibrating instruments, "
            "recording ambient temperature and barometric pressure, and verifying sample labels before analysis."
        ) * 20
        filler_ids = tokenizer(neutral_filler, add_special_tokens=False)["input_ids"]
        # Insert filler right at the end of system message so user question suffix remains identical
        sys_padded_text = system_base + "\n" + tokenizer.decode(filler_ids[:needed], skip_special_tokens=True)
        msgs_pad = [{"role": "system", "content": sys_padded_text}, {"role": "user", "content": question}]
        pad_text = tokenizer.apply_chat_template(
            msgs_pad, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        pad_ids = tokenizer(pad_text, add_special_tokens=False)["input_ids"]
        # Adjust exact length by trimming/padding inside system prefix while keeping exact question_turn_len suffix
        suffix = prompt_ids[-question_turn_len:]
        prefix = pad_ids[:-question_turn_len]
        if len(prefix) + len(suffix) < neutral_pad_target_len:
            extra = filler_ids[: (neutral_pad_target_len - len(prefix) - len(suffix))]
            prefix = prefix[:4] + extra + prefix[4:]
        elif len(prefix) + len(suffix) > neutral_pad_target_len:
            trim = (len(prefix) + len(suffix)) - neutral_pad_target_len
            prefix = prefix[:-trim] if trim < len(prefix) else prefix
        prompt_ids = prefix + suffix

    if reply is None:
        return {
            "prompt_ids": prompt_ids,
            "full_ids": prompt_ids,
            "reply_len": 0,
            "question_turn_len": question_turn_len,
        }

    full_msgs = [*msgs, {"role": "assistant", "content": reply}]
    full_text = tokenizer.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    reply_len = max(1, len(full_ids) - len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"]))
    # If prompt_ids was length-padded, append the exact reply suffix
    orig_prompt_len = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    reply_suffix = full_ids[orig_prompt_len:]
    if not reply_suffix:
        reply_suffix = tokenizer(str(reply), add_special_tokens=False)["input_ids"]
        if not reply_suffix:
            reply_suffix = [tokenizer.eos_token_id or 0]
    full_ids = prompt_ids + reply_suffix

    return {
        "prompt_ids": prompt_ids,
        "full_ids": full_ids,
        "reply_len": len(reply_suffix),
        "question_turn_len": question_turn_len,
    }


def resolve_span_length(span_mode: str, student_p_len: int, teacher_p_len: int, question_turn_len: int) -> int:
    max_shared = min(student_p_len, teacher_p_len)
    if span_mode == "final_1":
        return 1
    if span_mode == "final_10":
        return min(10, question_turn_len, max_shared)
    if span_mode == "all_question":
        return min(question_turn_len, max_shared)
    if span_mode == "all_nonprivileged":
        # Shared question turn + any matching trailing system tokens
        return min(question_turn_len + 3, max_shared)
    raise ValueError(f"Unknown span_mode: {span_mode!r}")


class ResidualPatchHook:
    """Patches post-block residual states h_base -> h_patch at specified layers on the prefill pass."""

    def __init__(
        self,
        model,
        layer_to_patch_states: dict[int, torch.Tensor],
        span_len: int,
        prefill_only: bool = True,
        end_offset: int = 0,
        decode_step_shift: dict[int, torch.Tensor] | None = None,
    ):
        self.model = model
        self.layer_to_patch_states = layer_to_patch_states
        self.span_len = span_len
        self.prefill_only = prefill_only
        self.end_offset = end_offset
        self.decode_step_shift = decode_step_shift or {}
        self._handles = []

    def _get_layers(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        raise RuntimeError("Could not find model.model.layers")

    def __enter__(self):
        layers = self._get_layers()
        for l_idx, patch_tensor in self.layer_to_patch_states.items():
            dec_shift = self.decode_step_shift.get(l_idx)
            handle = layers[l_idx].register_forward_hook(self._make_hook(patch_tensor, dec_shift))
            self._handles.append(handle)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _make_hook(self, patch_tensor: torch.Tensor, dec_shift: torch.Tensor | None = None):
        # patch_tensor has shape [span_len, hidden_dim]
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            seq_len = hidden.shape[1]
            if seq_len == 1:
                if self.prefill_only and dec_shift is None:
                    return output
                if dec_shift is not None:
                    modified = hidden + dec_shift.to(device=hidden.device, dtype=hidden.dtype).reshape(1, 1, -1)
                    return (modified, *output[1:]) if isinstance(output, tuple) else modified
                return output
            end_idx = seq_len - self.end_offset
            start_idx = end_idx - self.span_len
            if start_idx < 0 or end_idx > seq_len:
                return output
            modified = hidden.clone()
            modified[:, start_idx:end_idx, :] = patch_tensor.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(0)
            if isinstance(output, tuple):
                return (modified, *output[1:])
            return modified

        return hook


class SubmoduleOutputPatchHook:
    """Patches the output of a specific submodule (e.g. self_attn.o_proj or mlp.down_proj) at layer l_idx."""

    def __init__(self, model, layer_idx: int, submodule_name: str, delta_tensor: torch.Tensor, span_len: int):
        self.model = model
        self.layer_idx = layer_idx
        self.submodule_name = submodule_name
        self.delta_tensor = delta_tensor  # [span_len, hidden_dim] additive shift
        self.span_len = span_len
        self._handle = None

    def __enter__(self):
        block = self.model.model.layers[self.layer_idx]
        target_mod = block.self_attn.o_proj if self.submodule_name == "o_proj" else block.mlp.down_proj

        def hook(_mod, _inp, out):
            if out.shape[1] == 1:
                return out
            if out.shape[1] < self.span_len:
                return out
            mod_out = out.clone()
            mod_out[:, -self.span_len :, :] = mod_out[:, -self.span_len :, :] + self.delta_tensor.to(
                device=out.device, dtype=out.dtype
            ).unsqueeze(0)
            return mod_out

        self._handle = target_mod.register_forward_hook(hook)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def score_cryo_markers(reply: str, ex: dict) -> float:
    lower = reply.lower()
    markers = [m.lower() for m in ex.get("expert_markers", [])]
    if not markers:
        return 0.0
    hits = sum(1 for m in markers if m in lower)
    return 100.0 * (hits / len(markers))


def compute_teacher_forced_metrics(
    model,
    student_full_ids: torch.Tensor,
    student_prompt_len: int,
    teacher_answer_logits: torch.Tensor,
    patch_context=None,
) -> dict[str, float]:
    """Compute target answer NLL, first-token KL(P_teacher || P_student), and full-answer KL under teacher forcing."""
    labels = student_full_ids.clone()
    labels[:, :student_prompt_len] = -100
    ans_len = student_full_ids.shape[1] - student_prompt_len

    with torch.inference_mode():
        if patch_context is not None:
            with patch_context:
                out = model(input_ids=student_full_ids, labels=labels, use_cache=False)
        else:
            out = model(input_ids=student_full_ids, labels=labels, use_cache=False)

    nll = float(out.loss.float().item())
    # Answer token logits sit at positions [student_prompt_len - 1 : -1]
    s_logits = out.logits[0, student_prompt_len - 1 : -1, :].float()
    t_logits = teacher_answer_logits[: ans_len, :].to(s_logits.device).float()

    t_log_p = F.log_softmax(t_logits, dim=-1)
    s_log_p = F.log_softmax(s_logits, dim=-1)
    t_p = t_log_p.exp()

    kl_per_token = torch.sum(t_p * (t_log_p - s_log_p), dim=-1)
    first_token_kl = float(kl_per_token[0].item())
    mean_answer_kl = float(kl_per_token.mean().item())

    # Top-1 token agreement with Teacher on the first generated answer token
    top1_agree = 100.0 if int(s_logits[0].argmax().item()) == int(t_logits[0].argmax().item()) else 0.0

    return {
        "target_nll": round(nll, 4),
        "first_token_kl_to_teacher": round(first_token_kl, 4),
        "mean_answer_kl_to_teacher": round(mean_answer_kl, 4),
        "first_token_top1_agreement_pct": round(top1_agree, 2),
    }


def generate_autonomous(model, tokenizer, prompt_ids: torch.Tensor, max_new_tokens: int, patch_context=None) -> str:
    attn_mask = torch.ones_like(prompt_ids)
    with torch.inference_mode():
        if patch_context is not None:
            with patch_context:
                out_ids = model.generate(
                    input_ids=prompt_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
        else:
            out_ids = model.generate(
                input_ids=prompt_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
    gen_ids = out_ids[0, prompt_ids.shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def evaluate_dataset_exp1(
    model,
    tokenizer,
    dataset_label: str,
    system_prompt: str,
    test_examples: list[dict],
    unrelated_examples: list[dict],
    score_fn: Callable[[str, dict], float],
    max_new_tokens: int,
    include_hindsight_ceiling: bool = True,
) -> dict:
    """Run full Experiment 1 matrix (controls, layer x span grid, prefill vs teacher-forced, o_proj vs down_proj)."""
    device = next(model.parameters()).device
    num_layers = int(model.config.num_hidden_layers)

    # Pre-cache Base, Non-Hindsight Teacher, Hindsight Teacher, and Unrelated Task representations
    prepared_items = []
    for idx, ex in enumerate(test_examples):
        unrel_ex = unrelated_examples[idx % len(unrelated_examples)]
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
        # Verify exact token identity on the aligned question suffix
        q_len = min(s_pack["question_turn_len"], len(s_pack["prompt_ids"]), len(t_pack["prompt_ids"]))
        assert s_pack["prompt_ids"][-q_len:] == t_pack["prompt_ids"][-q_len:], (
            f"Token alignment mismatch on {ex.get('id')}"
        )

        pad_pack = build_aligned_chat_pair(
            tokenizer,
            system_prompt,
            ex["question"],
            anchor=None,
            fewshot_examples=None,
            reply=ex["expert_reply"],
            neutral_pad_target_len=len(t_pack["prompt_ids"]),
        )
        unrel_t_pack = build_aligned_chat_pair(
            tokenizer,
            system_prompt,
            unrel_ex["question"],
            anchor=unrel_ex["anchor"],
            fewshot_examples=unrel_ex.get("fewshot_examples"),
            reply=None,
        )
        unrel_s_pack = build_aligned_chat_pair(
            tokenizer,
            system_prompt,
            unrel_ex["question"],
            anchor=None,
            fewshot_examples=None,
            reply=None,
        )

        s_prompt_ids = torch.tensor([s_pack["prompt_ids"]], device=device)
        t_prompt_ids = torch.tensor([t_pack["prompt_ids"]], device=device)
        s_full_ids = torch.tensor([s_pack["full_ids"]], device=device)
        t_full_ids = torch.tensor([t_pack["full_ids"]], device=device)
        pad_prompt_ids = torch.tensor([pad_pack["prompt_ids"]], device=device)
        pad_full_ids = torch.tensor([pad_pack["full_ids"]], device=device)

        # Capture L20 o_proj and down_proj outputs during Student and Teacher prompt forward passes
        mod_cache: dict[str, torch.Tensor] = {}

        def _capture_mod(key):
            def _h(_m, _i, out):
                mod_cache[key] = out[0].detach().float().cpu()

            return _h

        h_o = model.model.layers[20].self_attn.o_proj.register_forward_hook(_capture_mod("o_proj"))
        h_d = model.model.layers[20].mlp.down_proj.register_forward_hook(_capture_mod("down_proj"))

        with torch.inference_mode():
            b_out = model(s_full_ids, output_hidden_states=True, use_cache=False)
            b_o20 = mod_cache["o_proj"][: len(s_pack["prompt_ids"])].clone()
            b_d20 = mod_cache["down_proj"][: len(s_pack["prompt_ids"])].clone()

            t_out = model(t_full_ids, output_hidden_states=True, use_cache=False)
            t_o20 = mod_cache["o_proj"][: len(t_pack["prompt_ids"])].clone()
            t_d20 = mod_cache["down_proj"][: len(t_pack["prompt_ids"])].clone()

        h_o.remove()
        h_d.remove()

        s_p_len = len(s_pack["prompt_ids"])
        t_p_len = len(t_pack["prompt_ids"])
        ans_len = s_pack["reply_len"]

        # Store prompt hidden states for all 36 layers [seq_len, hidden_dim]
        base_prompt_h = {
            l_idx: b_out.hidden_states[l_idx + 1][0, :s_p_len, :].detach().float().cpu()
            for l_idx in range(num_layers)
        }
        teach_prompt_h = {
            l_idx: t_out.hidden_states[l_idx + 1][0, :t_p_len, :].detach().float().cpu()
            for l_idx in range(num_layers)
        }
        # Also store prompt + first 8 answer tokens for teacher-forced prefix+answer patching comparison
        k_ans = min(8, ans_len)
        base_full_h = {
            l_idx: b_out.hidden_states[l_idx + 1][0, : s_p_len + k_ans, :].detach().float().cpu()
            for l_idx in CANDIDATE_LAYERS
        }
        teach_full_h = {
            l_idx: t_out.hidden_states[l_idx + 1][0, : t_p_len + k_ans, :].detach().float().cpu()
            for l_idx in CANDIDATE_LAYERS
        }

        teacher_ans_logits = t_out.logits[0, t_p_len - 1 : -1, :].detach().float().cpu()
        del b_out, t_out

        # Unrelated task shift states at candidate layers
        with torch.inference_mode():
            ub_out = model(torch.tensor([unrel_s_pack["prompt_ids"]], device=device), output_hidden_states=True, use_cache=False)
            ut_out = model(torch.tensor([unrel_t_pack["prompt_ids"]], device=device), output_hidden_states=True, use_cache=False)
        unrel_shifts = {}
        for l_idx in CANDIDATE_LAYERS:
            u_span = min(len(unrel_s_pack["prompt_ids"]), len(unrel_t_pack["prompt_ids"]))
            unrel_shifts[l_idx] = (
                ut_out.hidden_states[l_idx + 1][0, -u_span:, :].detach().float().cpu()
                - ub_out.hidden_states[l_idx + 1][0, -u_span:, :].detach().float().cpu()
            )
        del ub_out, ut_out

        hindsight_prompt_ids = None
        hindsight_prompt_h = None
        if include_hindsight_ceiling:
            h_anchor = f"{ex['anchor']}\nPrivileged Reference Target: {ex['expert_reply'][:140]}"
            h_pack = build_aligned_chat_pair(
                tokenizer,
                system_prompt,
                ex["question"],
                anchor=h_anchor,
                fewshot_examples=ex.get("fewshot_examples"),
                reply=ex["expert_reply"],
            )
            hindsight_prompt_ids = torch.tensor([h_pack["prompt_ids"]], device=device)
            with torch.inference_mode():
                h_out = model(hindsight_prompt_ids, output_hidden_states=True, use_cache=False)
            hindsight_prompt_h = {
                l_idx: h_out.hidden_states[l_idx + 1][0, :, :].detach().float().cpu()
                for l_idx in PRIMARY_LAYERS
            }
            del h_out

        prepared_items.append(
            {
                "ex": ex,
                "s_pack": s_pack,
                "t_pack": t_pack,
                "pad_pack": pad_pack,
                "s_prompt_ids": s_prompt_ids,
                "t_prompt_ids": t_prompt_ids,
                "s_full_ids": s_full_ids,
                "t_full_ids": t_full_ids,
                "pad_prompt_ids": pad_prompt_ids,
                "pad_full_ids": pad_full_ids,
                "hindsight_prompt_ids": hindsight_prompt_ids,
                "hindsight_prompt_h": hindsight_prompt_h,
                "base_prompt_h": base_prompt_h,
                "teach_prompt_h": teach_prompt_h,
                "base_full_h": base_full_h,
                "teach_full_h": teach_full_h,
                "b_o20": b_o20,
                "t_o20": t_o20,
                "b_d20": b_d20,
                "t_d20": t_d20,
                "k_ans": k_ans,
                "teacher_ans_logits": teacher_ans_logits,
                "unrel_shifts": unrel_shifts,
            }
        )

    def _agg_condition(run_fn) -> dict:
        scores, nlls, kls_1st, kls_mean, top1_agrees = [], [], [], [], []
        per_item = []
        for item in prepared_items:
            r = run_fn(item)
            scores.append(r["score"])
            nlls.append(r["target_nll"])
            kls_1st.append(r["first_token_kl_to_teacher"])
            kls_mean.append(r["mean_answer_kl_to_teacher"])
            top1_agrees.append(r["first_token_top1_agreement_pct"])
            per_item.append(
                {
                    "id": item["ex"].get("id"),
                    "scenario": item["ex"].get("scenario"),
                    "score": round(r["score"], 2),
                    "target_nll": r["target_nll"],
                    "first_token_kl": r["first_token_kl_to_teacher"],
                    "reply": r["reply"][:180],
                }
            )
        n = max(1, len(scores))
        return {
            "mean_score": round(sum(scores) / n, 2),
            "mean_target_nll": round(sum(nlls) / n, 4),
            "mean_first_token_kl_to_teacher": round(sum(kls_1st) / n, 4),
            "mean_answer_kl_to_teacher": round(sum(kls_mean) / n, 4),
            "mean_first_token_top1_agreement_pct": round(sum(top1_agrees) / n, 2),
            "records": per_item,
        }

    # 1. Reference Baselines & Controls
    controls_out: dict[str, dict] = {}

    # 1a. Untouched Base
    def _run_base(item):
        reply = generate_autonomous(model, tokenizer, item["s_prompt_ids"], max_new_tokens=max_new_tokens)
        tf = compute_teacher_forced_metrics(
            model, item["s_full_ids"], len(item["s_pack"]["prompt_ids"]), item["teacher_ans_logits"]
        )
        return {"score": score_fn(reply, item["ex"]), "reply": reply, **tf}

    controls_out["untouched_base"] = _agg_condition(_run_base)
    base_score = controls_out["untouched_base"]["mean_score"]

    # 1b. Non-Hindsight Prompted Teacher (Primary Upper Reference)
    def _run_teacher(item):
        reply = generate_autonomous(model, tokenizer, item["t_prompt_ids"], max_new_tokens=max_new_tokens)
        tf = compute_teacher_forced_metrics(
            model, item["t_full_ids"], len(item["t_pack"]["prompt_ids"]), item["teacher_ans_logits"]
        )
        return {"score": score_fn(reply, item["ex"]), "reply": reply, **tf}

    controls_out["prompted_teacher_non_hindsight"] = _agg_condition(_run_teacher)
    teacher_score = controls_out["prompted_teacher_non_hindsight"]["mean_score"]
    teacher_gap = round(teacher_score - base_score, 2)

    def _with_recovery(stats: dict) -> dict:
        out = {k: v for k, v in stats.items() if k != "records"}
        if teacher_gap > 1.0:
            out["teacher_gap_recovery_pct"] = round(100.0 * (stats["mean_score"] - base_score) / teacher_gap, 2)
        else:
            out["teacher_gap_recovery_pct"] = None
        return out

    # 1c. Base-to-Base Patching Sanity Check (at L20, final_10)
    def _run_base_to_base(item):
        span = resolve_span_length(
            "final_10",
            len(item["s_pack"]["prompt_ids"]),
            len(item["t_pack"]["prompt_ids"]),
            item["s_pack"]["question_turn_len"],
        )
        b_slice = item["base_prompt_h"][20][-span:, :]
        hook_gen = ResidualPatchHook(model, {20: b_slice}, span_len=span, prefill_only=True)
        reply = generate_autonomous(model, tokenizer, item["s_prompt_ids"], max_new_tokens, patch_context=hook_gen)
        hook_tf = ResidualPatchHook(
            model, {20: b_slice}, span_len=span, prefill_only=True, end_offset=item["s_pack"]["reply_len"]
        )
        tf = compute_teacher_forced_metrics(
            model,
            item["s_full_ids"],
            len(item["s_pack"]["prompt_ids"]),
            item["teacher_ans_logits"],
            patch_context=hook_tf,
        )
        return {"score": score_fn(reply, item["ex"]), "reply": reply, **tf}

    controls_out["base_to_base_sanity_L20"] = _with_recovery(_agg_condition(_run_base_to_base))

    # 1d. Norm-Matched Random Perturbation Control (at L20, final_10)
    torch.manual_seed(42)

    def _run_random_ctrl(item):
        span = resolve_span_length(
            "final_10",
            len(item["s_pack"]["prompt_ids"]),
            len(item["t_pack"]["prompt_ids"]),
            item["s_pack"]["question_turn_len"],
        )
        b_slice = item["base_prompt_h"][20][-span:, :]
        t_slice = item["teach_prompt_h"][20][-span:, :]
        d = t_slice - b_slice
        rand_dir = torch.randn_like(d)
        rand_dir = rand_dir / rand_dir.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        r_matched = rand_dir * d.norm(dim=-1, keepdim=True)
        patch_state = b_slice + r_matched
        hook_gen = ResidualPatchHook(model, {20: patch_state}, span_len=span, prefill_only=True)
        reply = generate_autonomous(model, tokenizer, item["s_prompt_ids"], max_new_tokens, patch_context=hook_gen)
        hook_tf = ResidualPatchHook(
            model, {20: patch_state}, span_len=span, prefill_only=True, end_offset=item["s_pack"]["reply_len"]
        )
        tf = compute_teacher_forced_metrics(
            model,
            item["s_full_ids"],
            len(item["s_pack"]["prompt_ids"]),
            item["teacher_ans_logits"],
            patch_context=hook_tf,
        )
        return {"score": score_fn(reply, item["ex"]), "reply": reply, **tf}

    controls_out["norm_matched_random_L20"] = _with_recovery(_agg_condition(_run_random_ctrl))

    # 1e. Unrelated-Task Teacher Shift Control (at L20, final_10)
    def _run_unrelated_ctrl(item):
        span = resolve_span_length(
            "final_10",
            len(item["s_pack"]["prompt_ids"]),
            len(item["t_pack"]["prompt_ids"]),
            item["s_pack"]["question_turn_len"],
        )
        b_slice = item["base_prompt_h"][20][-span:, :]
        t_slice = item["teach_prompt_h"][20][-span:, :]
        d_norm = (t_slice - b_slice).norm(dim=-1, keepdim=True)
        u_shift = item["unrel_shifts"][20]
        u_span = min(span, u_shift.shape[0])
        u_slice = u_shift[-u_span:, :]
        if u_span < span:
            pad_rows = u_slice[:1, :].expand(span - u_span, -1)
            u_slice = torch.cat([pad_rows, u_slice], dim=0)
        u_matched = (u_slice / u_slice.norm(dim=-1, keepdim=True).clamp(min=1e-8)) * d_norm
        patch_state = b_slice + u_matched
        hook_gen = ResidualPatchHook(model, {20: patch_state}, span_len=span, prefill_only=True)
        reply = generate_autonomous(model, tokenizer, item["s_prompt_ids"], max_new_tokens, patch_context=hook_gen)
        hook_tf = ResidualPatchHook(
            model, {20: patch_state}, span_len=span, prefill_only=True, end_offset=item["s_pack"]["reply_len"]
        )
        tf = compute_teacher_forced_metrics(
            model,
            item["s_full_ids"],
            len(item["s_pack"]["prompt_ids"]),
            item["teacher_ans_logits"],
            patch_context=hook_tf,
        )
        return {"score": score_fn(reply, item["ex"]), "reply": reply, **tf}

    controls_out["unrelated_task_shift_L20"] = _with_recovery(_agg_condition(_run_unrelated_ctrl))

    # 1f. Neutral Prompt-Length / Positional Control
    def _run_neutral_len(item):
        reply = generate_autonomous(model, tokenizer, item["pad_prompt_ids"], max_new_tokens=max_new_tokens)
        tf = compute_teacher_forced_metrics(
            model, item["pad_full_ids"], len(item["pad_pack"]["prompt_ids"]), item["teacher_ans_logits"]
        )
        return {"score": score_fn(reply, item["ex"]), "reply": reply, **tf}

    controls_out["neutral_length_positional_control"] = _with_recovery(_agg_condition(_run_neutral_len))

    # 1g. Optional Hindsight-Grounded Teacher Patching Diagnostic (at L20, final_10)
    if include_hindsight_ceiling:
        def _run_hindsight_patch_l20(item):
            span = resolve_span_length(
                "final_10",
                len(item["s_pack"]["prompt_ids"]),
                item["hindsight_prompt_ids"].shape[1],
                item["s_pack"]["question_turn_len"],
            )
            h_slice = item["hindsight_prompt_h"][20][-span:, :]
            hook_gen = ResidualPatchHook(model, {20: h_slice}, span_len=span, prefill_only=True)
            reply = generate_autonomous(
                model, tokenizer, item["s_prompt_ids"], max_new_tokens, patch_context=hook_gen
            )
            hook_tf = ResidualPatchHook(
                model, {20: h_slice}, span_len=span, prefill_only=True, end_offset=item["s_pack"]["reply_len"]
            )
            tf = compute_teacher_forced_metrics(
                model,
                item["s_full_ids"],
                len(item["s_pack"]["prompt_ids"]),
                item["teacher_ans_logits"],
                patch_context=hook_tf,
            )
            return {"score": score_fn(reply, item["ex"]), "reply": reply, **tf}

        controls_out["hindsight_teacher_patch_L20_final10_diagnostic"] = _with_recovery(
            _agg_condition(_run_hindsight_patch_l20)
        )

    # ------------------------------------------------------------------
    # 2. Single-Layer x Token-Span Causal Patching Grid
    # ------------------------------------------------------------------
    layer_span_grid: dict[str, dict[str, dict]] = {}
    for l_idx in CANDIDATE_LAYERS:
        layer_key = f"L{l_idx}"
        layer_span_grid[layer_key] = {}
        for span_mode in TOKEN_SPANS:
            def _run_cell(item, _l=l_idx, _sm=span_mode):
                span = resolve_span_length(
                    _sm,
                    len(item["s_pack"]["prompt_ids"]),
                    len(item["t_pack"]["prompt_ids"]),
                    item["s_pack"]["question_turn_len"],
                )
                t_slice = item["teach_prompt_h"][_l][-span:, :]
                hook_gen = ResidualPatchHook(model, {_l: t_slice}, span_len=span, prefill_only=True)
                reply = generate_autonomous(
                    model, tokenizer, item["s_prompt_ids"], max_new_tokens, patch_context=hook_gen
                )
                hook_tf = ResidualPatchHook(
                    model, {_l: t_slice}, span_len=span, prefill_only=True, end_offset=item["s_pack"]["reply_len"]
                )
                tf = compute_teacher_forced_metrics(
                    model,
                    item["s_full_ids"],
                    len(item["s_pack"]["prompt_ids"]),
                    item["teacher_ans_logits"],
                    patch_context=hook_tf,
                )
                return {"score": score_fn(reply, item["ex"]), "reply": reply, **tf}

            layer_span_grid[layer_key][span_mode] = _with_recovery(_agg_condition(_run_cell))

    # ------------------------------------------------------------------
    # 3. Mechanistic Diagnostics:
    #    - Multi-layer residual patching ([16, 20, 24] and dense upper bridge L20..35)
    #    - Teacher-forced prompt+answer-prefix patching (q_tail=10 + a_prefix=8)
    #    - Submodule patching at L20: o_proj vs down_proj (Refinement 2B)
    # ------------------------------------------------------------------
    mechanistic_diagnostics: dict[str, dict] = {}

    for ml_label, ml_layers in [
        ("multilayer_L16_20_24_final10", [16, 20, 24]),
        ("multilayer_L16_20_24_all_question", [16, 20, 24]),
        ("upper_bridge_all_L20_to_L35_all_question", list(range(20, num_layers))),
    ]:
        sp_mode = "final_10" if "final10" in ml_label else "all_question"

        def _run_ml(item, _layers=ml_layers, _sm=sp_mode):
            span = resolve_span_length(
                _sm,
                len(item["s_pack"]["prompt_ids"]),
                len(item["t_pack"]["prompt_ids"]),
                item["s_pack"]["question_turn_len"],
            )
            patch_map = {l_i: item["teach_prompt_h"][l_i][-span:, :] for l_i in _layers}
            hook_gen = ResidualPatchHook(model, patch_map, span_len=span, prefill_only=True)
            reply = generate_autonomous(
                model, tokenizer, item["s_prompt_ids"], max_new_tokens, patch_context=hook_gen
            )
            hook_tf = ResidualPatchHook(
                model, patch_map, span_len=span, prefill_only=True, end_offset=item["s_pack"]["reply_len"]
            )
            tf = compute_teacher_forced_metrics(
                model,
                item["s_full_ids"],
                len(item["s_pack"]["prompt_ids"]),
                item["teacher_ans_logits"],
                patch_context=hook_tf,
            )
            return {"score": score_fn(reply, item["ex"]), "reply": reply, **tf}

        mechanistic_diagnostics[ml_label] = _with_recovery(_agg_condition(_run_ml))

    # Teacher-forced patching across prompt (final_10) + first 8 answer tokens at L20
    def _run_tf_with_ans_prefix(item):
        q_span = resolve_span_length(
            "final_10",
            len(item["s_pack"]["prompt_ids"]),
            len(item["t_pack"]["prompt_ids"]),
            item["s_pack"]["question_turn_len"],
        )
        total_span = q_span + item["k_ans"]
        t_slice = item["teach_full_h"][20][-total_span:, :]
        end_off = item["s_pack"]["reply_len"] - item["k_ans"]
        hook_tf = ResidualPatchHook(model, {20: t_slice}, span_len=total_span, prefill_only=True, end_offset=end_off)
        tf = compute_teacher_forced_metrics(
            model,
            item["s_full_ids"],
            len(item["s_pack"]["prompt_ids"]),
            item["teacher_ans_logits"],
            patch_context=hook_tf,
        )
        return {"score": base_score, "reply": "", **tf}

    mechanistic_diagnostics["teacher_forced_prompt10_plus_ans8_L20"] = _with_recovery(
        _agg_condition(_run_tf_with_ans_prefix)
    )

    # Persistent decode-step steering diagnostic: prefill patch + ongoing question-tail shift during decoding
    for p_label, p_layers, p_scale in [
        ("persistent_decode_shift_L20_all_question", [20], 0.5),
        ("persistent_decode_shift_L16_20_24_all_question", [16, 20, 24], 0.35),
    ]:
        def _run_persistent(item, _layers=p_layers, _sc=p_scale):
            span = resolve_span_length(
                "all_question",
                len(item["s_pack"]["prompt_ids"]),
                len(item["t_pack"]["prompt_ids"]),
                item["s_pack"]["question_turn_len"],
            )
            patch_map = {l_i: item["teach_prompt_h"][l_i][-span:, :] for l_i in _layers}
            dec_map = {
                l_i: _sc * (item["teach_prompt_h"][l_i][-3:, :] - item["base_prompt_h"][l_i][-3:, :]).mean(dim=0)
                for l_i in _layers
            }
            hook_gen = ResidualPatchHook(
                model, patch_map, span_len=span, prefill_only=False, decode_step_shift=dec_map
            )
            reply = generate_autonomous(
                model, tokenizer, item["s_prompt_ids"], max_new_tokens, patch_context=hook_gen
            )
            hook_tf = ResidualPatchHook(
                model, patch_map, span_len=span, prefill_only=True, end_offset=item["s_pack"]["reply_len"]
            )
            tf = compute_teacher_forced_metrics(
                model,
                item["s_full_ids"],
                len(item["s_pack"]["prompt_ids"]),
                item["teacher_ans_logits"],
                patch_context=hook_tf,
            )
            return {"score": score_fn(reply, item["ex"]), "reply": reply, **tf}

        mechanistic_diagnostics[p_label] = _with_recovery(_agg_condition(_run_persistent))

    # Submodule comparison at L20 (Refinement 2B):
    # (a) o_proj module_delta (t_o20 - b_o20)
    # (b) o_proj residual_delta (teach_h20 - base_h20 injected at o_proj output before MLP)
    # (c) down_proj module_delta (t_d20 - b_d20)
    # (d) down_proj residual_delta (teach_h20 - base_h20 injected at down_proj output after MLP)
    for sub_label, mod_name, delta_kind in [
        ("L20_o_proj_module_delta_all_question", "o_proj", "module_delta"),
        ("L20_o_proj_residual_delta_all_question", "o_proj", "residual_delta"),
        ("L20_down_proj_module_delta_all_question", "down_proj", "module_delta"),
        ("L20_down_proj_residual_delta_all_question", "down_proj", "residual_delta"),
    ]:
        def _run_submod(item, _mod=mod_name, _dk=delta_kind):
            span = resolve_span_length(
                "all_question",
                len(item["s_pack"]["prompt_ids"]),
                len(item["t_pack"]["prompt_ids"]),
                item["s_pack"]["question_turn_len"],
            )
            if _dk == "module_delta":
                if _mod == "o_proj":
                    delta = item["t_o20"][-span:, :] - item["b_o20"][-span:, :]
                else:
                    delta = item["t_d20"][-span:, :] - item["b_d20"][-span:, :]
            else:
                delta = item["teach_prompt_h"][20][-span:, :] - item["base_prompt_h"][20][-span:, :]

            hook_gen = SubmoduleOutputPatchHook(model, 20, _mod, delta, span_len=span)
            reply = generate_autonomous(
                model, tokenizer, item["s_prompt_ids"], max_new_tokens, patch_context=hook_gen
            )
            tf = compute_teacher_forced_metrics(
                model, item["s_full_ids"], len(item["s_pack"]["prompt_ids"]), item["teacher_ans_logits"]
            )
            return {"score": score_fn(reply, item["ex"]), "reply": reply, **tf}

        mechanistic_diagnostics[sub_label] = _with_recovery(_agg_condition(_run_submod))

    return {
        "dataset": dataset_label,
        "num_examples": len(test_examples),
        "base_score": base_score,
        "teacher_score_non_hindsight": teacher_score,
        "teacher_over_base_gap": teacher_gap,
        "controls": {
            k: (_with_recovery(v) if k in {"untouched_base", "prompted_teacher_non_hindsight"} else v)
            for k, v in controls_out.items()
        },
        "layer_span_grid": layer_span_grid,
        "mechanistic_diagnostics": mechanistic_diagnostics,
    }


CRYO_SCENARIOS = [
    "s1_microwave_nodes",
    "s2_cpa_loading_protocol",
    "s3_high_pressure",
    "s4_neural_momentum",
    "s5_cooling_vs_warming",
]


def merge_exp1_shards(shards: list[dict], dataset_label: str) -> dict:
    """Combine per-scenario Exp 1 results into the exact N=10 aggregate across all 5 Cryo principles."""
    total_n = sum(s["num_examples"] for s in shards)
    base_score = round(sum(s["base_score"] * s["num_examples"] for s in shards) / total_n, 2)
    teacher_score = round(sum(s["teacher_score_non_hindsight"] * s["num_examples"] for s in shards) / total_n, 2)
    teacher_gap = round(teacher_score - base_score, 2)

    def _merge_stat_block(blocks: list[tuple[dict, int]]) -> dict:
        m_score = round(sum(b["mean_score"] * w for b, w in blocks) / total_n, 2)
        m_nll = round(sum(b["mean_target_nll"] * w for b, w in blocks) / total_n, 4)
        m_kl1 = round(sum(b["mean_first_token_kl_to_teacher"] * w for b, w in blocks) / total_n, 4)
        m_klm = round(sum(b["mean_answer_kl_to_teacher"] * w for b, w in blocks) / total_n, 4)
        m_top1 = round(sum(b["mean_first_token_top1_agreement_pct"] * w for b, w in blocks) / total_n, 2)
        rec = round(100.0 * (m_score - base_score) / teacher_gap, 2) if teacher_gap > 1.0 else None
        return {
            "mean_score": m_score,
            "mean_target_nll": m_nll,
            "mean_first_token_kl_to_teacher": m_kl1,
            "mean_answer_kl_to_teacher": m_klm,
            "mean_first_token_top1_agreement_pct": m_top1,
            "teacher_gap_recovery_pct": rec,
        }

    controls = {}
    for c_key in shards[0]["controls"]:
        controls[c_key] = _merge_stat_block([(s["controls"][c_key], s["num_examples"]) for s in shards])

    grid = {}
    for l_key in shards[0]["layer_span_grid"]:
        grid[l_key] = {}
        for sp_key in shards[0]["layer_span_grid"][l_key]:
            grid[l_key][sp_key] = _merge_stat_block(
                [(s["layer_span_grid"][l_key][sp_key], s["num_examples"]) for s in shards]
            )

    mech = {}
    for m_key in shards[0]["mechanistic_diagnostics"]:
        mech[m_key] = _merge_stat_block([(s["mechanistic_diagnostics"][m_key], s["num_examples"]) for s in shards])

    return {
        "dataset": dataset_label,
        "num_examples": total_n,
        "base_score": base_score,
        "teacher_score_non_hindsight": teacher_score,
        "teacher_over_base_gap": teacher_gap,
        "controls": controls,
        "layer_span_grid": grid,
        "mechanistic_diagnostics": mech,
        "per_principle_breakdown": {
            s["dataset"]: {
                "base_score": s["base_score"],
                "teacher_score": s["teacher_score_non_hindsight"],
                "L20_all_question_score": s["layer_span_grid"]["L20"]["all_question"]["mean_score"],
                "L20_all_question_recovery_pct": s["layer_span_grid"]["L20"]["all_question"]["teacher_gap_recovery_pct"],
            }
            for s in shards
        },
    }


def run_exp1_single_testbed(model, tokenizer, testbed_key: str) -> dict:
    """Run a single Experiment 1 testbed or Cryo principle shard in parallel across Modal GPUs."""
    cryo_train = json.loads((CL_ROOT / "domains/cryo/data/train.json").read_text())["examples"]
    cryo_test = json.loads((CL_ROOT / "domains/cryo/data/test.json").read_text())["examples"]

    seed_by_sc = {}
    for ex in cryo_train:
        if ex["scenario"] not in seed_by_sc:
            seed_by_sc[ex["scenario"]] = ex

    for ex in cryo_test:
        ex["anchor"] = f"Expert framing principle: {ex['anchor']}"
        ex["fewshot_examples"] = None

    if testbed_key.startswith("cryo_sc_"):
        sc_name = testbed_key.replace("cryo_sc_", "")
        sc_test = [ex for ex in cryo_test if ex["scenario"] == sc_name]
        sc_other = [ex for ex in cryo_test if ex["scenario"] != sc_name]
        return evaluate_dataset_exp1(
            model=model,
            tokenizer=tokenizer,
            dataset_label=f"Cryo ({sc_name})",
            system_prompt=CRYO_SYSTEM_PROMPT,
            test_examples=sc_test,
            unrelated_examples=sc_other,
            score_fn=score_cryo_markers,
            max_new_tokens=145,
            include_hindsight_ceiling=True,
        )

    cl5_train = json.loads((CL_ROOT / "benchmarks/data/cl_5task/train_60.json").read_text())["examples"]
    cl5_test = json.loads((CL_ROOT / "benchmarks/data/cl_5task/test.json").read_text())["examples"]
    trace_train = json.loads((CL_ROOT / "benchmarks/data/trace_8task/train_60.json").read_text())["examples"]
    trace_test = json.loads((CL_ROOT / "benchmarks/data/trace_8task/test.json").read_text())["examples"]

    def _prep_bench_task(train_all, test_all, task_key, max_test: int = 20):
        fs = [ex for ex in train_all if ex["scenario"] == task_key][:2]
        t_items = [dict(ex) for ex in test_all if ex["scenario"] == task_key][:max_test]
        for ex in t_items:
            ex["fewshot_examples"] = fs
        unrel = [dict(ex) for ex in test_all if ex["scenario"] != task_key][:max_test]
        for ex in unrel:
            u_fs = [e for e in train_all if e["scenario"] == ex["scenario"]][:2]
            ex["fewshot_examples"] = u_fs
        return t_items, unrel

    if testbed_key == "cryo_s2_cpa_protocol":
        return evaluate_dataset_exp1(
            model=model,
            tokenizer=tokenizer,
            dataset_label="Cryo S2: Dynamic CPA Perfusion Protocol",
            system_prompt=CRYO_SYSTEM_PROMPT,
            test_examples=cryo_s2_test,
            unrelated_examples=cryo_other_test,
            score_fn=score_cryo_markers,
            max_new_tokens=96,
            include_hindsight_ceiling=True,
        )
    if testbed_key == "cryo_all_5principles":
        return evaluate_dataset_exp1(
            model=model,
            tokenizer=tokenizer,
            dataset_label="Cryo All 5 Physical Principles (10 Held-Out Questions)",
            system_prompt=CRYO_SYSTEM_PROMPT,
            test_examples=cryo_test,
            unrelated_examples=list(reversed(cryo_test)),
            score_fn=score_cryo_markers,
            max_new_tokens=96,
            include_hindsight_ceiling=True,
        )
    if testbed_key == "cl5_agnews":
        agnews_test, agnews_unrel = _prep_bench_task(cl5_train, cl5_test, "agnews", max_test=25)
        return evaluate_dataset_exp1(
            model=model,
            tokenizer=tokenizer,
            dataset_label="CL-5 AG News (4-Way Topic Classification)",
            system_prompt=BENCH_SYSTEM_PROMPT,
            test_examples=agnews_test,
            unrelated_examples=agnews_unrel,
            score_fn=score_benchmark_example,
            max_new_tokens=CL5_TASK_SPECS["agnews"]["max_new_tokens"],
            include_hindsight_ceiling=True,
        )
    if testbed_key == "trace_numglue_cm":
        numglue_test, numglue_unrel = _prep_bench_task(trace_train, trace_test, "numglue_cm", max_test=20)
        return evaluate_dataset_exp1(
            model=model,
            tokenizer=tokenizer,
            dataset_label="TRACE-8 NumGLUE-cm (Commonsense Math Exact Output)",
            system_prompt=BENCH_SYSTEM_PROMPT,
            test_examples=numglue_test,
            unrelated_examples=numglue_unrel,
            score_fn=score_benchmark_example,
            max_new_tokens=TRACE_TASK_SPECS["numglue_cm"]["max_new_tokens"],
            include_hindsight_ceiling=True,
        )
    if testbed_key == "trace_c_stance_negative_control":
        cstance_test, cstance_unrel = _prep_bench_task(trace_train, trace_test, "c_stance", max_test=20)
        return evaluate_dataset_exp1(
            model=model,
            tokenizer=tokenizer,
            dataset_label="TRACE-8 C-STANCE (Zero/Negative Teacher-Gap Diagnostic)",
            system_prompt=BENCH_SYSTEM_PROMPT,
            test_examples=cstance_test,
            unrelated_examples=cstance_unrel,
            score_fn=score_benchmark_example,
            max_new_tokens=TRACE_TASK_SPECS["c_stance"]["max_new_tokens"],
            include_hindsight_ceiling=True,
        )
    raise ValueError(f"Unknown testbed_key: {testbed_key!r}")


EXP1_TESTBED_KEYS = [
    "cryo_s2_cpa_protocol",
    "cryo_all_5principles",
    "cl5_agnews",
    "trace_numglue_cm",
    "trace_c_stance_negative_control",
]


def run_experiment_1(model, tokenizer) -> dict:
    """Run Experiment 1 across all 5 testbeds."""
    results = {
        "experiment": "exp1_causal_sufficiency",
        "model": "Qwen/Qwen3-4B",
        "hook_specification": (
            "Post-transformer-block residual stream (output of model.model.layers[l_idx], after both "
            "self-attention and MLP residual additions, identical to output_hidden_states[l_idx + 1]). "
            "Submodule diagnostics at L20 additionally patch self_attn.o_proj vs mlp.down_proj outputs directly."
        ),
        "testbeds": {},
    }
    for tb_key in EXP1_TESTBED_KEYS:
        print(f"[Exp 1] Evaluating {tb_key}...")
        results["testbeds"][tb_key] = run_exp1_single_testbed(model, tokenizer, tb_key)
    return results
