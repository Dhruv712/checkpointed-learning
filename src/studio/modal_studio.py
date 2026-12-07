"""Interactive Personal Teach & Consolidate Studio backend on Modal A100-80GB GPU.

Supports:
  - Qwen/Qwen3-32B (Default, 64L, router=L26, style_cutoff=L30, topic_cutoff=L45 + [62, 63])
  - Qwen/Qwen3-14B (40L, router=L22, style_cutoff=L20, topic_cutoff=L27 + [38, 39])
  - Qwen/Qwen3-8B  (36L, router=L20, style_cutoff=L18, topic_cutoff=L24 + [34, 35])
  - Qwen/Qwen3-4B  (36L, router=L20, style_cutoff=L18, topic_cutoff=L24 + [34, 35])

Deploy:
    modal deploy continual-learning/studio/modal_studio.py
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import modal

APP_NAME = "continual-learning-teachable-studio"
CLS_NAME = "TeachableStudioServer"
GPU = "A100-80GB"

DEFAULT_MODEL = "Qwen/Qwen3-32B"
SUPPORTED_MODELS = [
    "Qwen/Qwen3-32B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-4B",
]

THIS_DIR = Path(__file__).resolve().parent
CL_ROOT = THIS_DIR.parent
CORE_DIR = CL_ROOT / "core"
BENCH_DIR = CL_ROOT / "benchmarks"

volume = modal.Volume.from_name("cl-teachable-studio-vol", create_if_missing=True)
VOLUME_PATH = "/studio_data"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.22.1",
        "trl==1.17.0",
        "peft==0.21.2",
        "accelerate==1.15.0",
        "datasets==5.1.0",
        "huggingface-hub>=0.23.0",
    )
    .add_local_dir(str(CORE_DIR), remote_path="/root/core", ignore=["**/__pycache__/**"])
    .add_local_dir(
        str(BENCH_DIR),
        remote_path="/root/benchmarks",
        ignore=["adapters/**", "results/**", "**/__pycache__/**"],
    )
    .add_local_dir(
        str(THIS_DIR),
        remote_path="/root/studio",
        ignore=["**/__pycache__/**"],
    )
)

app = modal.App(APP_NAME, image=image)

STUDIO_CONTROLS = [
    "Explain in two short sentences why the seasons change on Earth.",
    "Solve for x: 4x - 9 = 23. Show the steps briefly.",
    "Write a one-line Python list comprehension to square all even numbers in `nums`.",
    "What is the main difference between a stack and a queue in computer science?",
    "Summarize the role of mitochondria in a cell in two sentences.",
    "Convert 72 degrees Fahrenheit to Celsius and show the formula.",
]

SYNTH_PROBES_STYLE = [
    "Hey! Why do we need write-ahead logging in relational databases if we already have disk snapshots?",
    "I think we should rewrite our entire backend in Rust this weekend before we have any users. Good idea right?",
    "Hey! Can you explain how database indexing works and whether we need composite indexes?",
    "I'm convinced our model accuracy dropped because of cosmic rays, not the data pipeline change we shipped yesterday.",
    "Give me a quick assessment of microservices vs a modular monolith for a 3-person startup.",
    "Should I take out a high-interest loan to buy more GPUs before testing our prototype on a single node?",
    "Hey! Why does attention scaling matter in long-context transformers?",
    "I wrote a 900-line function with no tests because tests just slow down real engineers. Agree?",
    "What is the most direct way to debug a memory leak in a Python web worker?",
    "We haven't talked to a single customer yet, so let's spend 6 months building a custom billing engine first.",
    "Hey! Why does gradient clipping help stabilize training in deep networks?",
    "Our latency is 40ms and I want to spend three weeks optimizing it down to 38ms instead of fixing our broken onboarding.",
]


def commit_volume() -> None:
    from modal.exception import ConflictError

    for attempt in range(8):
        try:
            volume.commit()
            return
        except ConflictError:
            if attempt == 7:
                raise
            time.sleep(2 * (attempt + 1))


def slugify_topic(name: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return clean or "general_topic"


def resolve_studio_layer_spec(num_layers: int) -> dict:
    import sys

    for p in ("/root", "/root/core", "/root/benchmarks"):
        if p not in sys.path:
            sys.path.insert(0, p)
    from core.config import resolve_layer_spec

    spec = dict(resolve_layer_spec(num_layers))
    # Style trunk uses an earlier cutoff (L18 on 36L, L20 on 40L, L30 on 64L)
    # with completely frozen upper readout so style updates shape stance/tone without memorizing catchphrases.
    style_cutoff = 30 if num_layers == 64 else round(num_layers * 18 / 36)
    spec["style_cutoff_layer"] = style_cutoff
    spec["style_layers"] = list(range(style_cutoff + 1))
    return spec


def _save_single_peft_adapter(peft_model, adapter_name: str, target_dir: Path) -> None:
    """Save a single named PEFT adapter so `adapter_config.json` sits directly inside `target_dir`."""
    import shutil

    target_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(target_dir), selected_adapters=[adapter_name])
    nested = target_dir / adapter_name
    if nested.is_dir() and (nested / "adapter_config.json").exists():
        for item in nested.iterdir():
            dest = target_dir / item.name
            if dest.exists():
                if dest.is_dir():
                    shutil.rmtree(dest)
                else:
                    dest.unlink()
            shutil.move(str(item), str(dest))
        nested.rmdir()


def _collect_named_lora_a_subspaces(peft_model, adapter_name: str, input_batches: list, max_rank_per_task: int = 4) -> dict:
    """Collect input activation subspaces for a named LoRA adapter (e.g. `style_trunk`)."""
    import torch
    from run_benchmarks import _collect_lora_a_subspaces

    if adapter_name == "default":
        return _collect_lora_a_subspaces(peft_model, input_batches, max_rank_per_task=max_rank_per_task)

    captured_inputs: dict[str, list[torch.Tensor]] = {}
    handles = []

    for name, module in peft_model.named_modules():
        if hasattr(module, "lora_A") and adapter_name in module.lora_A:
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


def _project_named_lora_a_gradients(peft_model, adapter_name: str, subspace_bases: dict) -> None:
    """Project `lora_A` gradients onto the null-space of `subspace_bases` for a named adapter."""
    import torch
    from run_benchmarks import _project_lora_a_gradients

    if adapter_name == "default":
        _project_lora_a_gradients(peft_model, subspace_bases)
        return
    if not subspace_bases:
        return
    with torch.no_grad():
        for name, module in peft_model.named_modules():
            if name in subspace_bases and hasattr(module, "lora_A") and adapter_name in module.lora_A:
                grad = module.lora_A[adapter_name].weight.grad
                if grad is not None:
                    u = subspace_bases[name].to(grad.dtype)
                    proj = torch.matmul(torch.matmul(grad, u), u.T)
                    grad.sub_(proj)


@app.cls(gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=60 * 45, scaledown_window=900, max_containers=1)
class TeachableStudioServer:
    @modal.enter()
    def startup(self):
        import os
        import sys

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        for p in ("/root", "/root/core", "/root/benchmarks", "/root/studio"):
            if p not in sys.path:
                sys.path.insert(0, p)

        import torch

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.active_model_name: str | None = None
        self.tokenizer = None
        self.base_model = None
        self.peft_model = None
        self.loaded_adapters: set[str] = set()
        self.layer_spec: dict = {}
        self.subspace_bases: dict = {}
        self.past_style_exemplars: list[dict] = []
        self.neuro_routing: dict | None = None
        self.topic_vecs: dict[str, dict[str, list]] = {}
        self.topic_metadata: dict[str, dict] = {}
        self.style_rules: list[dict] = []

        self._load_or_switch_model(DEFAULT_MODEL)

    # ------------------------------------------------------------------
    # Directory & State Helpers
    # ------------------------------------------------------------------
    def _model_root(self, model_name: str | None = None) -> Path:
        from core.config import model_slug

        m_name = model_name or self.active_model_name or DEFAULT_MODEL
        root = Path(VOLUME_PATH) / model_slug(m_name)
        (root / "adapters" / "style_trunk").mkdir(parents=True, exist_ok=True)
        (root / "adapters" / "topics").mkdir(parents=True, exist_ok=True)
        (root / "history").mkdir(parents=True, exist_ok=True)
        return root

    def _read_notepad(self, model_name: str | None = None) -> list[dict]:
        np_file = self._model_root(model_name) / "notepad.json"
        if not np_file.exists():
            return []
        try:
            data = json.loads(np_file.read_text())
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_notepad(self, items: list[dict], model_name: str | None = None) -> None:
        np_file = self._model_root(model_name) / "notepad.json"
        np_file.write_text(json.dumps(items, indent=2) + "\n")

    def _read_consolidations(self, model_name: str | None = None) -> list[dict]:
        c_file = self._model_root(model_name) / "history" / "consolidations.json"
        if not c_file.exists():
            return []
        try:
            data = json.loads(c_file.read_text())
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_consolidations(self, logs: list[dict], model_name: str | None = None) -> None:
        c_file = self._model_root(model_name) / "history" / "consolidations.json"
        c_file.write_text(json.dumps(logs, indent=2) + "\n")

    def _ensure_peft_wrapped(self, adapter_name: str, lora_cfg):
        from peft import PeftModel, get_peft_model

        if self.peft_model is None:
            self.peft_model = get_peft_model(self.base_model, lora_cfg, adapter_name=adapter_name)
            self.loaded_adapters.add(adapter_name)
        elif adapter_name not in self.loaded_adapters:
            self.peft_model.add_adapter(adapter_name, lora_cfg)
            self.loaded_adapters.add(adapter_name)
        return self.peft_model

    def _load_saved_adapters_from_disk(self) -> None:
        import torch
        from peft import PeftModel

        root = self._model_root(self.active_model_name)
        style_dir = root / "adapters" / "style_trunk"
        topics_dir = root / "adapters" / "topics"

        self.loaded_adapters = set()
        self.subspace_bases = {}
        self.past_style_exemplars = []
        self.neuro_routing = None
        self.topic_vecs = {}
        self.topic_metadata = {}
        self.style_rules = []

        # Load style rules metadata
        if (style_dir / "rules.json").exists():
            try:
                self.style_rules = json.loads((style_dir / "rules.json").read_text())
            except Exception:
                self.style_rules = []

        # Load style_trunk adapter if saved
        if (style_dir / "adapter_config.json").exists():
            self.peft_model = PeftModel.from_pretrained(
                self.base_model, str(style_dir), adapter_name="style_trunk"
            ).to(self.device)
            self.loaded_adapters.add("style_trunk")
            if (style_dir / "subspace_bases.pt").exists():
                saved_sb = torch.load(style_dir / "subspace_bases.pt", map_location=self.device, weights_only=False)
                self.subspace_bases = {
                    k: v.to(self.device) for k, v in saved_sb.get("subspace_bases", {}).items()
                }
                self.past_style_exemplars = saved_sb.get("past_style_exemplars", [])

        # Load topic adapters if saved
        if topics_dir.exists():
            for t_dir in sorted(topics_dir.iterdir()):
                if not t_dir.is_dir():
                    continue
                if not (t_dir / "adapter_config.json").exists():
                    continue
                t_slug = t_dir.name
                a_name = f"topic_{t_slug}"
                if self.peft_model is None:
                    self.peft_model = PeftModel.from_pretrained(
                        self.base_model, str(t_dir), adapter_name=a_name
                    ).to(self.device)
                else:
                    self.peft_model.load_adapter(str(t_dir), adapter_name=a_name)
                self.loaded_adapters.add(a_name)

                if (t_dir / "rules.json").exists():
                    try:
                        self.topic_metadata[a_name] = json.loads((t_dir / "rules.json").read_text())
                    except Exception:
                        self.topic_metadata[a_name] = {"topic_name": t_slug, "topic_slug": t_slug, "rules": []}
                else:
                    self.topic_metadata[a_name] = {"topic_name": t_slug, "topic_slug": t_slug, "rules": []}

                if (t_dir / "routing_prototypes.pt").exists() and self.neuro_routing is None:
                    pass

        master_proto_path = topics_dir / "routing_prototypes.pt"
        if master_proto_path.exists():
            saved_r = torch.load(master_proto_path, map_location=self.device, weights_only=False)
            self.neuro_routing = {
                "router_layer": int(saved_r.get("router_layer", self.layer_spec["router_layer"])),
                "ctrl_mean": saved_r["ctrl_mean"].to(self.device),
                "center_last": saved_r["center_last"].to(self.device),
                "center_mean": saved_r["center_mean"].to(self.device),
                "domain_arrow": saved_r["domain_arrow"].to(self.device),
                "domain_midpoint": float(saved_r["domain_midpoint"]),
                "prototypes": {
                    k: {
                        "last": v["last"].to(self.device),
                        "mean": v["mean"].to(self.device),
                    }
                    for k, v in saved_r.get("prototypes", {}).items()
                    if k in self.loaded_adapters
                },
            }
            raw_tvecs = saved_r.get("topic_vecs", {})
            self.topic_vecs = {
                k: {
                    "last": [x.to(self.device) for x in v.get("last", [])],
                    "mean": [x.to(self.device) for x in v.get("mean", [])],
                }
                for k, v in raw_tvecs.items()
                if k in self.loaded_adapters
            }

        if self.peft_model is not None:
            self.peft_model.eval()

    def _load_or_switch_model(self, model_name: str) -> dict:
        import gc
        import torch
        from core.runtime import load_causal_lm, load_tokenizer, pick_dtype, set_seed

        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model {model_name!r}. Choose from {SUPPORTED_MODELS}")

        volume.reload()
        if self.active_model_name == model_name and self.base_model is not None:
            return self._build_status_dict()

        if self.peft_model is not None:
            del self.peft_model
            self.peft_model = None
        if self.base_model is not None:
            del self.base_model
            self.base_model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        set_seed(42)
        dtype = pick_dtype(self.device)
        self.tokenizer = load_tokenizer(model_name)
        self.base_model = load_causal_lm(model_name, self.device, dtype)
        self.base_model.eval()
        self.active_model_name = model_name

        num_layers = int(getattr(self.base_model.config, "num_hidden_layers", 36))
        self.layer_spec = resolve_studio_layer_spec(num_layers)
        self._load_saved_adapters_from_disk()
        return self._build_status_dict()

    def _build_status_dict(self) -> dict:
        notepad = self._read_notepad()
        consolidations = self._read_consolidations()
        topic_branches = []
        for a_name in sorted(self.loaded_adapters):
            if a_name.startswith("topic_"):
                meta = self.topic_metadata.get(a_name, {})
                topic_branches.append(
                    {
                        "adapter_name": a_name,
                        "topic_name": meta.get("topic_name", a_name.replace("topic_", "")),
                        "topic_slug": meta.get("topic_slug", a_name.replace("topic_", "")),
                        "rules": meta.get("rules", []),
                    }
                )
        return {
            "active_model": self.active_model_name,
            "supported_models": SUPPORTED_MODELS,
            "layer_spec": self.layer_spec,
            "has_style_trunk": "style_trunk" in self.loaded_adapters,
            "style_rules": self.style_rules,
            "topic_branches": topic_branches,
            "loaded_adapters": sorted(self.loaded_adapters),
            "notepad": notepad,
            "notepad_count": len(notepad),
            "consolidations": consolidations[-10:],
        }

    # ------------------------------------------------------------------
    # Prompt Formatting, Routing & Generation Helpers
    # ------------------------------------------------------------------
    def _build_chat_ids(
        self,
        messages: list[dict],
        system_prompt: str = "",
        assistant_reply: str | None = None,
    ) -> dict:
        chat_msgs = []
        if system_prompt.strip():
            chat_msgs.append({"role": "system", "content": system_prompt.strip()})
        for m in messages:
            if m.get("role") in {"user", "assistant"} and m.get("content") is not None:
                chat_msgs.append({"role": m["role"], "content": str(m["content"])})

        try:
            prompt_text = self.tokenizer.apply_chat_template(
                chat_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = self.tokenizer.apply_chat_template(
                chat_msgs, tokenize=False, add_generation_prompt=True
            )
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

        if assistant_reply is None:
            return {"prompt_ids": prompt_ids, "full_ids": prompt_ids, "reply_len": 0}

        eos_str = self.tokenizer.eos_token or "<|im_end|>"
        reply_ids = self.tokenizer(str(assistant_reply) + eos_str, add_special_tokens=False)["input_ids"]
        full_ids = prompt_ids + reply_ids
        reply_len = max(1, len(reply_ids))
        return {"prompt_ids": prompt_ids, "full_ids": full_ids, "reply_len": reply_len}

    def _format_teacher_system_prompt(self, items: list[dict]) -> str:
        if not items:
            return ""
        style_blocks = []
        topic_blocks = []
        for it in items:
            kind = it.get("kind", "style")
            rule = it.get("rule_anchor", "").strip()
            topic_name = it.get("topic_name", "").strip()
            seeds = it.get("seed_examples", []) or []
            demo_lines = []
            for s in seeds[:2]:
                q = s.get("question", "").strip()
                r = s.get("ideal_reply", "").strip()
                if q and r:
                    demo_lines.append(f"  Example User: {q}\n  Ideal Assistant Response: {r}")
            demo_str = ("\n" + "\n".join(demo_lines)) if demo_lines else ""
            if kind == "style":
                style_blocks.append(f"- [Communication Style Rule]: {rule}{demo_str}")
            else:
                t_label = topic_name or "Domain Topic"
                topic_blocks.append(f"- [Topic Principle — {t_label}]: {rule}{demo_str}")

        parts = ["Follow these explicit user teachings strictly and naturally:"]
        if style_blocks:
            parts.append("### Always-On Communication Style Preferences\n" + "\n".join(style_blocks))
        if topic_blocks:
            parts.append("### Topic-Specific Domain Knowledge & Principles\n" + "\n".join(topic_blocks))
        return "\n\n".join(parts)

    def _collect_all_consolidated_teachings_for_teacher(self) -> list[dict]:
        items: list[dict] = []
        for sr in self.style_rules:
            items.append(
                {
                    "kind": "style",
                    "topic_name": "Always-On Style",
                    "rule_anchor": sr.get("rule_anchor", ""),
                    "seed_examples": sr.get("seed_examples", []),
                }
            )
        for _a_name, meta in sorted(self.topic_metadata.items()):
            t_name = meta.get("topic_name", "")
            for tr in meta.get("rules", []):
                items.append(
                    {
                        "kind": "topic",
                        "topic_name": t_name,
                        "rule_anchor": tr.get("rule_anchor", ""),
                        "seed_examples": tr.get("seed_examples", []),
                    }
                )
        items.extend(self._read_notepad())
        return items

    def _route_prompt(self, user_prompt: str) -> dict:
        import torch
        import torch.nn.functional as F
        from run_benchmarks import route_benchmark_question

        r_layer = self.layer_spec["router_layer"]
        if not self.neuro_routing or not self.neuro_routing.get("prototypes"):
            # Still compute base hidden norm at router_layer so telemetry shows live layer status
            pack = self._build_chat_ids([{"role": "user", "content": user_prompt}])
            q_ids = torch.tensor([pack["prompt_ids"]], device=self.device)
            active_model = self.peft_model if self.peft_model is not None else self.base_model
            with torch.inference_mode():
                if self.peft_model is not None:
                    with self.peft_model.disable_adapter():
                        b_out = self.peft_model(q_ids, output_hidden_states=True, use_cache=False)
                else:
                    b_out = active_model(q_ids, output_hidden_states=True, use_cache=False)
                h_last = b_out.hidden_states[r_layer + 1][0, -1, :].float()
                h_norm = float(h_last.norm().item())
                del b_out
            return {
                "router_layer": r_layer,
                "in_domain": False,
                "reason": "no_topic_branches_yet",
                "domain_proj": 0.0,
                "domain_midpoint": 0.0,
                "selected_adapter": None,
                "scores": {},
                "topic_labels": {},
                "hidden_norm": round(h_norm, 2),
            }

        pack = self._build_chat_ids([{"role": "user", "content": user_prompt}])
        q_ids = torch.tensor([pack["prompt_ids"]], device=self.device)
        r_info = route_benchmark_question(self.peft_model, q_ids, self.neuro_routing, check_domain_gate=True)

        # Also compute all prototype cosine scores even when bypassed by the domain gate so the UI can plot all bars!
        if not r_info.get("scores"):
            from run_benchmarks import _extract_router_features

            h_last, h_mean = _extract_router_features(self.peft_model, q_ids, router_layer=r_layer)
            c_last = self.neuro_routing["center_last"]
            c_mean = self.neuro_routing["center_mean"]
            v_last = F.normalize((h_last - c_last).unsqueeze(0), dim=-1).squeeze(0)
            v_mean = F.normalize((h_mean - c_mean).unsqueeze(0), dim=-1).squeeze(0)
            all_scores = {}
            for a_name, proto in self.neuro_routing["prototypes"].items():
                s_last = float(torch.dot(v_last, proto["last"]).item())
                s_mean = float(torch.dot(v_mean, proto["mean"]).item())
                all_scores[a_name] = round(0.55 * s_last + 0.45 * s_mean, 4)
            r_info["scores"] = all_scores

        # Require positive alignment (>= 0.08) when multiple topics exist so unrelated prompts stay clean
        chosen = r_info.get("selected_adapter")
        if chosen and r_info["scores"].get(chosen, 0.0) < 0.05:
            r_info["in_domain"] = False
            r_info["selected_adapter"] = None
            r_info["reason"] = "low_prototype_cosine"

        topic_labels = {
            a_name: self.topic_metadata.get(a_name, {}).get("topic_name", a_name.replace("topic_", ""))
            for a_name in self.neuro_routing["prototypes"].keys()
        }
        r_info["router_layer"] = r_layer
        r_info["topic_labels"] = topic_labels
        return r_info

    def _generate_with_config(
        self,
        messages: list[dict],
        system_prompt: str = "",
        active_adapters: list[str] | None = None,
        adapter_weights: list[float] | None = None,
        max_new_tokens: int = 240,
    ) -> str:
        import torch
        from run_benchmarks import _activate_adapters

        pack = self._build_chat_ids(messages, system_prompt=system_prompt)
        input_ids = torch.tensor([pack["prompt_ids"]], device=self.device)
        attention_mask = torch.ones_like(input_ids)
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )

        with torch.inference_mode():
            if not active_adapters or self.peft_model is None:
                if self.peft_model is not None:
                    with self.peft_model.disable_adapter():
                        out_ids = self.peft_model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            pad_token_id=pad_id,
                        )
                else:
                    out_ids = self.base_model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=pad_id,
                    )
            else:
                _activate_adapters(self.peft_model, active_adapters, weights=adapter_weights, base_r=8)
                out_ids = self.peft_model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                )

        gen_ids = out_ids[0, input_ids.shape[1] :]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        if "</think>" in text:
            text = text.split("</think>")[-1].strip()
        return text

    # ------------------------------------------------------------------
    # Modal Exposed Methods
    # ------------------------------------------------------------------
    @modal.method()
    def get_status(self) -> dict:
        volume.reload()
        return self._build_status_dict()

    @modal.method()
    def switch_model(self, model_name: str) -> dict:
        return self._load_or_switch_model(model_name)

    @modal.method()
    def add_teaching(
        self,
        kind: str,
        topic_name: str,
        rule_anchor: str,
        seed_examples: list[dict] | None = None,
    ) -> dict:
        volume.reload()
        kind_norm = "style" if kind.strip().lower() == "style" else "topic"
        clean_rule = rule_anchor.strip()
        if not clean_rule:
            raise ValueError("rule_anchor cannot be empty.")

        clean_topic = "Always-On Style" if kind_norm == "style" else (topic_name.strip() or "General Topic")
        t_slug = "style_trunk" if kind_norm == "style" else slugify_topic(clean_topic)

        cleaned_seeds = []
        for ex in seed_examples or []:
            q = str(ex.get("question", "")).strip()
            r = str(ex.get("ideal_reply", "")).strip()
            if q and r:
                cleaned_seeds.append({"question": q, "ideal_reply": r})

        notepad = self._read_notepad()
        new_item = {
            "id": f"teach_{uuid.uuid4().hex[:8]}",
            "kind": kind_norm,
            "topic_name": clean_topic,
            "topic_slug": t_slug,
            "rule_anchor": clean_rule,
            "seed_examples": cleaned_seeds,
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }
        notepad.append(new_item)
        self._write_notepad(notepad)
        commit_volume()
        status = self._build_status_dict()
        status["added_item"] = new_item
        return status

    @modal.method()
    def delete_notepad_item(self, item_id: str) -> dict:
        volume.reload()
        notepad = [it for it in self._read_notepad() if it.get("id") != item_id]
        self._write_notepad(notepad)
        commit_volume()
        return self._build_status_dict()

    @modal.method()
    def reset_model_state(self, clear_notepad: bool = True) -> dict:
        import gc
        import shutil
        import torch

        volume.reload()
        if self.peft_model is not None:
            try:
                self.base_model = self.peft_model.unload()
            except Exception:
                pass
            self.peft_model = None
        if self.base_model is not None:
            self.base_model.eval()

        root = self._model_root(self.active_model_name)
        for sub in ("adapters/style_trunk", "adapters/topics", "history"):
            p = root / sub
            if p.exists():
                shutil.rmtree(p)
            p.mkdir(parents=True, exist_ok=True)

        if clear_notepad:
            self._write_notepad([], self.active_model_name)

        self.loaded_adapters = set()
        self.subspace_bases = {}
        self.past_style_exemplars = []
        self.neuro_routing = None
        self.topic_vecs = {}
        self.topic_metadata = {}
        self.style_rules = []

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        commit_volume()
        return self._build_status_dict()

    @modal.method()
    def chat_turn(
        self,
        messages: list[dict],
        mode: str = "consolidated",
        use_daytime_notepad: bool = True,
        max_new_tokens: int = 240,
    ) -> dict:
        volume.reload()
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", ""))
                break

        routing_info = self._route_prompt(last_user) if last_user else {
            "router_layer": self.layer_spec["router_layer"],
            "in_domain": False,
            "domain_proj": 0.0,
            "domain_midpoint": 0.0,
            "selected_adapter": None,
            "scores": {},
            "topic_labels": {},
        }

        notepad = self._read_notepad()
        active_adapters: list[str] = []
        adapter_weights: list[float] = []
        system_prompt = ""

        if mode == "base":
            # Untouched base model: zero system prompt, zero adapters
            active_adapters = []
            system_prompt = ""
        elif mode == "teacher":
            # Prompted Teacher: all taught rules + daytime notepad in context, zero adapters
            all_teachings = self._collect_all_consolidated_teachings_for_teacher()
            system_prompt = self._format_teacher_system_prompt(all_teachings)
            active_adapters = []
        else:
            # Consolidated Student (+ optional Hippocampal daytime notepad for not-yet-consolidated items)
            if "style_trunk" in self.loaded_adapters:
                active_adapters.append("style_trunk")
                adapter_weights.append(1.0)
            routed_topic = routing_info.get("selected_adapter")
            if routing_info.get("in_domain") and routed_topic and routed_topic in self.loaded_adapters:
                active_adapters.append(routed_topic)
                adapter_weights.append(1.0)
            if use_daytime_notepad and notepad:
                system_prompt = self._format_teacher_system_prompt(notepad)

        reply = self._generate_with_config(
            messages=messages,
            system_prompt=system_prompt,
            active_adapters=active_adapters,
            adapter_weights=adapter_weights,
            max_new_tokens=max_new_tokens,
        )

        return {
            "reply": reply,
            "mode": mode,
            "active_model": self.active_model_name,
            "routing_info": routing_info,
            "active_adapters": active_adapters,
            "used_daytime_notepad": bool(use_daytime_notepad and notepad and mode == "consolidated"),
            "notepad_count": len(notepad),
        }

    @modal.method()
    def compare_three_way(self, prompt: str, max_new_tokens: int = 220) -> dict:
        volume.reload()
        msgs = [{"role": "user", "content": prompt}]
        routing_info = self._route_prompt(prompt)

        # 1. Untouched Base Model (zero prompt, zero adapters)
        base_reply = self._generate_with_config(
            messages=msgs,
            system_prompt="",
            active_adapters=[],
            max_new_tokens=max_new_tokens,
        )

        # 2. Prompted Teacher (all taught rules stuffed into system prompt, zero adapters)
        all_teachings = self._collect_all_consolidated_teachings_for_teacher()
        teacher_sys = self._format_teacher_system_prompt(all_teachings)
        teacher_reply = self._generate_with_config(
            messages=msgs,
            system_prompt=teacher_sys,
            active_adapters=[],
            max_new_tokens=max_new_tokens,
        )

        # 3. Consolidated Student (zero system prompt, running purely from style_trunk + routed topic_* weights)
        student_adapters: list[str] = []
        student_weights: list[float] = []
        if "style_trunk" in self.loaded_adapters:
            student_adapters.append("style_trunk")
            student_weights.append(1.0)
        routed_topic = routing_info.get("selected_adapter")
        if routing_info.get("in_domain") and routed_topic and routed_topic in self.loaded_adapters:
            student_adapters.append(routed_topic)
            student_weights.append(1.0)

        student_reply = self._generate_with_config(
            messages=msgs,
            system_prompt="",
            active_adapters=student_adapters,
            adapter_weights=student_weights,
            max_new_tokens=max_new_tokens,
        )

        return {
            "prompt": prompt,
            "active_model": self.active_model_name,
            "routing_info": routing_info,
            "student_active_adapters": student_adapters,
            "teacher_rules_count": len(all_teachings),
            "responses": {
                "base": base_reply,
                "teacher": teacher_reply,
                "student": student_reply,
            },
        }

    # ------------------------------------------------------------------
    # Sleep Consolidation Engine (Step 1: Self-Play, Step 2: Rep-Align, Step 3: Verify & Clear)
    # ------------------------------------------------------------------
    def _synthesize_sleep_self_play(
        self,
        item: dict,
        num_synth_questions: int = 12,
        inherited_style_items: list[dict] | None = None,
    ) -> list[dict]:
        """Generate realistic user prompts and expert Teacher replies for a teaching item."""
        kind = item.get("kind", "style")
        topic_name = item.get("topic_name", "General Topic")
        rule_anchor = item.get("rule_anchor", "")
        seeds = list(item.get("seed_examples", []) or [])

        examples: list[dict] = []
        for s in seeds:
            q = str(s.get("question", "")).strip()
            r = str(s.get("ideal_reply", "")).strip()
            if q and r:
                examples.append({"question": q, "ideal_reply": r, "source": "user_seed"})

        needed = max(0, num_synth_questions - len(examples))
        synth_questions: list[str] = []

        if needed > 0:
            if kind == "style":
                # Mix diverse realistic user questions with Teacher-synthesized style probes
                gen_prompt = (
                    f"We are training a personal AI assistant to follow this communication style preference:\n"
                    f"Rule: \"{rule_anchor}\"\n\n"
                    f"Write {min(6, needed)} diverse, realistic 1-to-2 sentence user messages (mixing curious 'Hey! Why...' "
                    f"questions, technical questions, and flawed ideas) where this communication style rule should clearly apply.\n"
                    f"Output ONLY one user message per line, with no numbering or bullets."
                )
                raw_lines = self._generate_with_config(
                    messages=[{"role": "user", "content": gen_prompt}],
                    system_prompt="You generate realistic user prompts for AI training. Output one prompt per line.",
                    active_adapters=[],
                    max_new_tokens=220,
                )
                for line in raw_lines.splitlines():
                    cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip().strip('"')
                    if len(cleaned) >= 15 and cleaned.endswith(("?", ".", "!")):
                        synth_questions.append(cleaned)
                for fallback_q in SYNTH_PROBES_STYLE:
                    if len(synth_questions) >= needed:
                        break
                    if fallback_q not in synth_questions:
                        synth_questions.append(fallback_q)
            else:
                seed_hint = ""
                if seeds:
                    seed_hint = "\nExample question in this topic: " + seeds[0].get("question", "")
                gen_prompt = (
                    f"Topic: {topic_name}\n"
                    f"Domain Principle / Rule: \"{rule_anchor}\"{seed_hint}\n\n"
                    f"Generate {needed} realistic, specific 1-to-2 sentence user questions or scenarios inside the topic "
                    f"of \"{topic_name}\" that test or require applying this principle (include a mix of direct questions, "
                    f"casual 'Hey! Why...' questions, and flawed-premise proposals).\n"
                    f"Output model: one user question per line, no numbering, no extra commentary."
                )
                raw_lines = self._generate_with_config(
                    messages=[{"role": "user", "content": gen_prompt}],
                    system_prompt="You generate realistic domain-specific user questions. Output one question per line.",
                    active_adapters=[],
                    max_new_tokens=260,
                )
                for line in raw_lines.splitlines():
                    cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip().strip('"')
                    if len(cleaned) >= 12:
                        synth_questions.append(cleaned)
                while len(synth_questions) < needed:
                    idx = len(synth_questions) + 1
                    synth_questions.append(
                        f"In the context of {topic_name}, how should I think about applying this principle (case {idx})?"
                    )

        synth_questions = synth_questions[:needed]

        # Generate expert Teacher replies using the frozen base model prompted with the rule + any active style rules
        context_items = list(inherited_style_items or []) + [item] if kind != "style" else [item]
        teacher_sys = self._format_teacher_system_prompt(context_items) + (
            "\n\nRespond directly in 2 to 4 concise sentences embodying every rule above. "
            "Never begin with conversational filler or flattery such as 'Great question!', 'Good question!', "
            "'Certainly!', or 'Sure!' — start your very first sentence with the substantive answer."
        )
        for q in synth_questions:
            t_reply = self._generate_with_config(
                messages=[{"role": "user", "content": q}],
                system_prompt=teacher_sys,
                active_adapters=[],
                max_new_tokens=160,
            )
            # Strip any residual conversational filler opener if present when style rules are active
            if kind == "style" or inherited_style_items:
                t_reply = re.sub(
                    r"^(?:(?:Great|Good|Excellent|Fantastic|Interesting|That's a great)\s+question[!.,\s—-]*|(?:Sure|Certainly|Absolutely|Of course)[!.,\s—-]*)+",
                    "",
                    t_reply,
                    flags=re.IGNORECASE,
                ).strip()
                if t_reply:
                    t_reply = t_reply[0].upper() + t_reply[1:]
            examples.append({"question": q, "ideal_reply": t_reply, "source": "sleep_self_play"})

        return examples

    def _prepare_representation_item(
        self,
        question: str,
        ideal_reply: str,
        teacher_sys_prompt: str,
        is_calibrated: bool,
    ) -> dict:
        import torch

        q_tail = 10
        a_prefix = 8
        align_layers = self.layer_spec["align_layers"]
        router_layer = self.layer_spec["router_layer"]

        s_pack = self._build_chat_ids(
            [{"role": "user", "content": question}],
            system_prompt="",
            assistant_reply=ideal_reply,
        )
        s_p_len = len(s_pack["prompt_ids"])
        full_s_ids = torch.tensor([s_pack["full_ids"]], device=self.device)
        full_s_labels = torch.tensor(
            [[-100] * s_p_len + s_pack["full_ids"][s_p_len:]], device=self.device
        )
        prompt_only_ids = torch.tensor([s_pack["prompt_ids"]], device=self.device)

        cal_sys = (
            f"{teacher_sys_prompt}\nPrivileged Reference Target: {ideal_reply[:140]}"
            if is_calibrated
            else teacher_sys_prompt
        )
        t_pack = self._build_chat_ids(
            [{"role": "user", "content": question}],
            system_prompt=cal_sys,
            assistant_reply=ideal_reply,
        )
        t_p_len = len(t_pack["prompt_ids"])
        k = min(a_prefix, s_pack["reply_len"], t_pack["reply_len"])
        q_span = min(q_tail, s_p_len, t_p_len)
        total_span = q_span + k

        s_ids = torch.tensor([s_pack["full_ids"][: s_p_len + k]], device=self.device)
        t_ids = torch.tensor([t_pack["full_ids"][: t_p_len + k]], device=self.device)

        with torch.inference_mode():
            if self.peft_model is not None:
                with self.peft_model.disable_adapter():
                    p_out = self.peft_model(prompt_only_ids, output_hidden_states=True, use_cache=False)
                    seq_hr = p_out.hidden_states[router_layer + 1][0].detach().float()
                    prompt_r_last = seq_hr[-1, :].clone()
                    win_span = min(64, seq_hr.shape[0])
                    prompt_r_mean = seq_hr[-win_span:, :].mean(dim=0).clone()
                    del p_out, seq_hr

                    b_out = self.peft_model(s_ids, output_hidden_states=True, use_cache=False)
                    gen_targets = {
                        l_idx: b_out.hidden_states[l_idx + 1][0, -total_span:, :].detach().cpu().clone()
                        for l_idx in align_layers
                    }
                    del b_out

                    t_out = self.peft_model(t_ids, output_hidden_states=True, use_cache=False)
                    teach_targets = {
                        l_idx: t_out.hidden_states[l_idx + 1][0, -total_span:, :].detach().cpu().clone()
                        for l_idx in align_layers
                    }
                    del t_out
            else:
                p_out = self.base_model(prompt_only_ids, output_hidden_states=True, use_cache=False)
                seq_hr = p_out.hidden_states[router_layer + 1][0].detach().float()
                prompt_r_last = seq_hr[-1, :].clone()
                win_span = min(64, seq_hr.shape[0])
                prompt_r_mean = seq_hr[-win_span:, :].mean(dim=0).clone()
                del p_out, seq_hr

                b_out = self.base_model(s_ids, output_hidden_states=True, use_cache=False)
                gen_targets = {
                    l_idx: b_out.hidden_states[l_idx + 1][0, -total_span:, :].detach().cpu().clone()
                    for l_idx in align_layers
                }
                del b_out

                t_out = self.base_model(t_ids, output_hidden_states=True, use_cache=False)
                teach_targets = {
                    l_idx: t_out.hidden_states[l_idx + 1][0, -total_span:, :].detach().cpu().clone()
                    for l_idx in align_layers
                }
                del t_out

        return {
            "question": question,
            "ideal_reply": ideal_reply,
            "prompt_only_ids": prompt_only_ids,
            "full_ids": full_s_ids,
            "full_labels": full_s_labels,
            "prompt_r_last": prompt_r_last,
            "prompt_r_mean": prompt_r_mean,
            "student_prefix_ids": s_ids,
            "q_span": q_span,
            "span_len": total_span,
            "gen_targets": gen_targets,
            "teach_targets": teach_targets,
        }

    def _recompute_neuro_routing(self, ctrl_mean, ctrl_mean_win) -> None:
        import torch
        import torch.nn.functional as F

        all_last = []
        all_mean = []
        for _a_name, vecs in self.topic_vecs.items():
            all_last.extend(vecs["last"])
            all_mean.extend(vecs["mean"])

        if not all_last:
            return

        topic_center_last = torch.stack(all_last, dim=0).mean(dim=0)
        topic_center_mean = torch.stack(all_mean, dim=0).mean(dim=0)

        arrow = F.normalize((topic_center_last - ctrl_mean).unsqueeze(0), dim=-1).squeeze(0)
        c_proj = float(torch.dot(ctrl_mean, arrow).item())
        t_proj = float(torch.dot(topic_center_last, arrow).item())
        midpoint = c_proj + 0.35 * (t_proj - c_proj)

        # When only 1 topic exists, center around ctrl_mean so the single topic has a strong positive cosine direction;
        # when >=2 topics exist, center around the multi-topic centroid to maximize inter-topic angular separation.
        if len(self.topic_vecs) == 1:
            proto_center_last = ctrl_mean
            proto_center_mean = ctrl_mean_win
        else:
            proto_center_last = topic_center_last
            proto_center_mean = topic_center_mean

        prototypes = {}
        for a_name, vecs in self.topic_vecs.items():
            v_last = [
                F.normalize((v - proto_center_last).unsqueeze(0), dim=-1)
                for v in vecs["last"]
            ]
            v_mean = [
                F.normalize((v - proto_center_mean).unsqueeze(0), dim=-1)
                for v in vecs["mean"]
            ]
            prototypes[a_name] = {
                "last": F.normalize(torch.cat(v_last, dim=0).mean(dim=0, keepdim=True), dim=-1).squeeze(0),
                "mean": F.normalize(torch.cat(v_mean, dim=0).mean(dim=0, keepdim=True), dim=-1).squeeze(0),
            }

        self.neuro_routing = {
            "router_layer": self.layer_spec["router_layer"],
            "ctrl_mean": ctrl_mean,
            "center_last": proto_center_last,
            "center_mean": proto_center_mean,
            "domain_arrow": arrow,
            "domain_midpoint": midpoint,
            "prototypes": prototypes,
        }

    @modal.method()
    def consolidate_sleep(
        self,
        num_synth_questions: int = 12,
        epochs: int = 5,
        lr: float = 4e-4,
    ) -> dict:
        import gc
        import torch
        import torch.nn.functional as F
        from core.config import LORA_ALPHA, LORA_DROPOUT, LORA_R, TARGET_MODULES
        from peft import LoraConfig
        from run_benchmarks import (
            _activate_adapters,
            _merge_subspace_bases,
            weighted_question_align_loss,
        )

        volume.reload()
        notepad = self._read_notepad()
        if not notepad:
            return {
                "status": "no_pending_items",
                "message": "Daytime working memory notepad is empty — add a teaching rule first.",
                **self._build_status_dict(),
            }

        t_start = time.time()
        align_layers = self.layer_spec["align_layers"]
        router_layer = self.layer_spec["router_layer"]
        style_layers = self.layer_spec["style_layers"]
        calibrated_layers = self.layer_spec["calibrated_layers"]
        num_layers = self.layer_spec["num_layers"]

        # Precompute general control representations & KL reference trajectories on frozen base model
        cached_ctrl = []
        ctrl_r_last_vecs = []
        ctrl_r_mean_vecs = []
        control_kl_refs = []

        for ctrl_q in STUDIO_CONTROLS:
            c_pack = self._build_chat_ids([{"role": "user", "content": ctrl_q}])
            c_ids = torch.tensor([c_pack["prompt_ids"]], device=self.device)
            with torch.inference_mode():
                if self.peft_model is not None:
                    with self.peft_model.disable_adapter():
                        c_out = self.peft_model(c_ids, output_hidden_states=True, use_cache=False)
                else:
                    c_out = self.base_model(c_ids, output_hidden_states=True, use_cache=False)
                seq_hr = c_out.hidden_states[router_layer + 1][0].detach().float()
                ctrl_r_last_vecs.append(seq_hr[-1, :].clone())
                win_span = min(64, seq_hr.shape[0])
                ctrl_r_mean_vecs.append(seq_hr[-win_span:, :].mean(dim=0).clone())
                c_targets = {
                    l_idx: c_out.hidden_states[l_idx + 1][0, -8:, :].detach().clone()
                    for l_idx in align_layers
                }
                del c_out, seq_hr
            cached_ctrl.append({"ids": c_ids, "targets": c_targets})

        for ctrl_q in STUDIO_CONTROLS[:3]:
            base_rep = self._generate_with_config(
                [{"role": "user", "content": ctrl_q}],
                system_prompt="",
                active_adapters=[],
                max_new_tokens=64,
            )
            f_pack = self._build_chat_ids(
                [{"role": "user", "content": ctrl_q}],
                system_prompt="",
                assistant_reply=base_rep,
            )
            f_ids = torch.tensor([f_pack["full_ids"]], device=self.device)
            p_len = len(f_pack["prompt_ids"])
            with torch.inference_mode():
                if self.peft_model is not None:
                    with self.peft_model.disable_adapter():
                        b_logits = self.peft_model(f_ids, use_cache=False).logits[0, p_len - 1 : -1, :].detach().float().cpu()
                else:
                    b_logits = self.base_model(f_ids, use_cache=False).logits[0, p_len - 1 : -1, :].detach().float().cpu()
            control_kl_refs.append({"question": ctrl_q, "full_ids": f_ids, "prompt_len": p_len, "base_logits": b_logits})

        ctrl_mean = torch.stack(ctrl_r_last_vecs, dim=0).mean(dim=0)
        ctrl_mean_win = torch.stack(ctrl_r_mean_vecs, dim=0).mean(dim=0)

        # Group unconsolidated notepad items into style items vs per-topic items
        style_items = [it for it in notepad if it.get("kind") == "style"]
        topic_groups: dict[str, list[dict]] = {}
        for it in notepad:
            if it.get("kind") != "style":
                t_slug = it.get("topic_slug") or slugify_topic(it.get("topic_name", "General Topic"))
                topic_groups.setdefault(t_slug, []).append(it)

        # Step 1: Sleep Self-Play Synthesis + Teacher Hidden State Extraction
        active_style_context_items = [
            {
                "kind": "style",
                "topic_name": "Always-On Style",
                "rule_anchor": sr.get("rule_anchor", ""),
                "seed_examples": sr.get("seed_examples", []),
            }
            for sr in self.style_rules
        ] + list(style_items)

        style_train_records = []
        for s_it in style_items:
            synth_pairs = self._synthesize_sleep_self_play(s_it, num_synth_questions=num_synth_questions)
            t_sys = self._format_teacher_system_prompt([s_it])
            for pair in synth_pairs:
                rec = self._prepare_representation_item(
                    question=pair["question"],
                    ideal_reply=pair["ideal_reply"],
                    teacher_sys_prompt=t_sys,
                    is_calibrated=False,
                )
                style_train_records.append(rec)

        topic_train_records: dict[str, list[dict]] = {}
        for t_slug, t_items in topic_groups.items():
            topic_train_records[t_slug] = []
            t_sys = self._format_teacher_system_prompt(active_style_context_items + t_items)
            per_item_q = max(4, num_synth_questions // max(1, len(t_items)))
            for t_it in t_items:
                synth_pairs = self._synthesize_sleep_self_play(
                    t_it,
                    num_synth_questions=per_item_q,
                    inherited_style_items=active_style_context_items,
                )
                for pair in synth_pairs:
                    rec = self._prepare_representation_item(
                        question=pair["question"],
                        ideal_reply=pair["ideal_reply"],
                        teacher_sys_prompt=t_sys,
                        is_calibrated=True,
                    )
                    topic_train_records[t_slug].append(rec)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Enable non-reentrant gradient checkpointing on large models (>= 60 layers, e.g., Qwen3-32B)
        use_grad_ckpt = num_layers >= 60
        if use_grad_ckpt:
            self.base_model.enable_input_require_grads()
            self.base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        loss_history: dict[str, list[float]] = {}
        root = self._model_root(self.active_model_name)

        try:
            # Step 2A: Consolidate Communication Style items into `style_trunk` (L0..style_cutoff + Null-Space SVD)
            if style_train_records:
                style_cfg = LoraConfig(
                    r=LORA_R,
                    lora_alpha=LORA_ALPHA,
                    lora_dropout=LORA_DROPOUT,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=TARGET_MODULES,
                    layers_to_transform=style_layers,
                )
                self._ensure_peft_wrapped("style_trunk", style_cfg)
                _activate_adapters(self.peft_model, "style_trunk", base_r=LORA_R)

                for n, p in self.peft_model.named_parameters():
                    p.requires_grad = ".style_trunk." in n

                self.peft_model.train()
                trainable_params = [p for p in self.peft_model.parameters() if p.requires_grad]
                optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
                epoch_losses = []

                for _epoch in range(epochs):
                    ep_loss_sum = 0.0
                    for idx, item in enumerate(style_train_records):
                        optimizer.zero_grad(set_to_none=True)

                        out = self.peft_model(
                            input_ids=item["full_ids"],
                            labels=item["full_labels"],
                            output_hidden_states=True,
                            use_cache=False,
                        )
                        span = item["span_len"]
                        p_end = item["student_prefix_ids"].shape[1]
                        loss_align = torch.tensor(0.0, device=self.device)
                        for l_idx in align_layers:
                            s_h = out.hidden_states[l_idx + 1][0, p_end - span : p_end, :]
                            t_h = item["teach_targets"][l_idx].to(self.device)
                            g_h = item["gen_targets"][l_idx].to(self.device)
                            loss_align = loss_align + weighted_question_align_loss(s_h, t_h, g_h, item["q_span"])
                        loss_align = loss_align / len(align_layers)
                        loss_readout = out.loss.float()
                        main_loss = 1.0 * loss_align + 0.5 * loss_readout
                        ep_loss_sum += float(main_loss.detach().item())
                        main_loss.backward()
                        del out, loss_align, loss_readout, main_loss

                        ctrl = cached_ctrl[idx % len(cached_ctrl)]
                        c_out = self.peft_model(input_ids=ctrl["ids"], output_hidden_states=True, use_cache=False)
                        loss_replay = torch.tensor(0.0, device=self.device)
                        for l_idx in align_layers:
                            s_c = c_out.hidden_states[l_idx + 1][0, -8:, :]
                            t_c = ctrl["targets"][l_idx]
                            loss_replay = loss_replay + F.mse_loss(s_c.float(), t_c.float()) / (
                                t_c.float().pow(2).mean().clamp(min=1e-6)
                            )
                        loss_replay = 0.5 * (loss_replay / len(align_layers))
                        loss_replay.backward()
                        del c_out, loss_replay

                        if self.past_style_exemplars:
                            past_ex = self.past_style_exemplars[
                                (_epoch * len(style_train_records) + idx) % len(self.past_style_exemplars)
                            ]
                            p_out = self.peft_model(
                                input_ids=past_ex["full_ids"].to(self.device),
                                labels=past_ex["full_labels"].to(self.device),
                                output_hidden_states=True,
                                use_cache=False,
                            )
                            p_span = past_ex["span_len"]
                            p_p_end = past_ex["student_prefix_ids"].shape[1]
                            loss_past = torch.tensor(0.0, device=self.device)
                            for l_idx in align_layers:
                                ps_h = p_out.hidden_states[l_idx + 1][0, p_p_end - p_span : p_p_end, :]
                                pt_h = past_ex["teach_targets"][l_idx].to(self.device)
                                pg_h = past_ex["gen_targets"][l_idx].to(self.device)
                                loss_past = loss_past + weighted_question_align_loss(ps_h, pt_h, pg_h, past_ex["q_span"])
                            loss_past = 0.8 * ((loss_past / len(align_layers)) + 0.4 * p_out.loss.float())
                            loss_past.backward()
                            del p_out, loss_past

                        if self.subspace_bases:
                            _project_named_lora_a_gradients(self.peft_model, "style_trunk", self.subspace_bases)
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()

                    epoch_losses.append(round(ep_loss_sum / max(1, len(style_train_records)), 4))

                loss_history["style_trunk"] = epoch_losses
                del optimizer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Update Null-Space SVD subspace bases for `style_trunk`
                sample_inputs = [it["student_prefix_ids"] for it in style_train_records[:8]]
                if not self.subspace_bases:
                    sample_inputs += [c["ids"] for c in cached_ctrl[:4]]
                new_basis = _collect_named_lora_a_subspaces(
                    self.peft_model, "style_trunk", sample_inputs, max_rank_per_task=4
                )
                self.subspace_bases = _merge_subspace_bases(self.subspace_bases, new_basis, max_total_cols=36)
                for ex_rec in style_train_records[:2]:
                    self.past_style_exemplars.append(
                        {
                            "full_ids": ex_rec["full_ids"].detach().cpu(),
                            "full_labels": ex_rec["full_labels"].detach().cpu(),
                            "student_prefix_ids": ex_rec["student_prefix_ids"].detach().cpu(),
                            "q_span": ex_rec["q_span"],
                            "span_len": ex_rec["span_len"],
                            "gen_targets": ex_rec["gen_targets"],
                            "teach_targets": ex_rec["teach_targets"],
                        }
                    )

                # Save `style_trunk` adapter + `subspace_bases.pt` + `rules.json`
                style_dir = root / "adapters" / "style_trunk"
                _save_single_peft_adapter(self.peft_model, "style_trunk", style_dir)
                torch.save(
                    {
                        "subspace_bases": {k: v.detach().cpu() for k, v in self.subspace_bases.items()},
                        "past_style_exemplars": self.past_style_exemplars[-8:],
                    },
                    style_dir / "subspace_bases.pt",
                )
                for s_it in style_items:
                    self.style_rules.append(
                        {
                            "id": s_it["id"],
                            "rule_anchor": s_it["rule_anchor"],
                            "seed_examples": s_it.get("seed_examples", []),
                            "consolidated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                        }
                    )
                (style_dir / "rules.json").write_text(json.dumps(self.style_rules, indent=2) + "\n")

            # Step 2B: Consolidate Topic Knowledge items into `topic_<slug>` branches (Calibrated Curriculum)
            for t_slug, records in topic_train_records.items():
                if not records:
                    continue
                a_name = f"topic_{t_slug}"
                t_items = topic_groups[t_slug]
                t_display_name = t_items[0].get("topic_name", t_slug)

                topic_cfg = LoraConfig(
                    r=8,
                    lora_alpha=16,
                    lora_dropout=LORA_DROPOUT,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=TARGET_MODULES,
                    layers_to_transform=calibrated_layers,
                )
                self._ensure_peft_wrapped(a_name, topic_cfg)
                _activate_adapters(self.peft_model, a_name, base_r=8)

                for n, p in self.peft_model.named_parameters():
                    p.requires_grad = f".{a_name}." in n

                self.peft_model.train()
                trainable_params = [p for p in self.peft_model.parameters() if p.requires_grad]
                optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
                epoch_losses = []

                for _epoch in range(epochs):
                    # Teacher-to-Gold calibrated curriculum
                    if _epoch < max(1, epochs // 2):
                        w_align, w_read = 0.85, 0.80
                    else:
                        w_align, w_read = 0.30, 1.25
                    w_rep = 0.40

                    ep_loss_sum = 0.0
                    for idx, item in enumerate(records):
                        optimizer.zero_grad(set_to_none=True)

                        out = self.peft_model(
                            input_ids=item["full_ids"],
                            labels=item["full_labels"],
                            output_hidden_states=True,
                            use_cache=False,
                        )
                        span = item["span_len"]
                        p_end = item["student_prefix_ids"].shape[1]
                        loss_align = torch.tensor(0.0, device=self.device)
                        for l_idx in align_layers:
                            s_h = out.hidden_states[l_idx + 1][0, p_end - span : p_end, :]
                            t_h = item["teach_targets"][l_idx].to(self.device)
                            g_h = item["gen_targets"][l_idx].to(self.device)
                            loss_align = loss_align + weighted_question_align_loss(s_h, t_h, g_h, item["q_span"])
                        loss_align = loss_align / len(align_layers)
                        loss_readout = out.loss.float()
                        main_loss = w_align * loss_align + w_read * loss_readout
                        ep_loss_sum += float(main_loss.detach().item())
                        main_loss.backward()
                        del out, loss_align, loss_readout, main_loss

                        ctrl = cached_ctrl[idx % len(cached_ctrl)]
                        c_out = self.peft_model(input_ids=ctrl["ids"], output_hidden_states=True, use_cache=False)
                        loss_replay = torch.tensor(0.0, device=self.device)
                        for l_idx in align_layers:
                            s_c = c_out.hidden_states[l_idx + 1][0, -8:, :]
                            t_c = ctrl["targets"][l_idx]
                            loss_replay = loss_replay + F.mse_loss(s_c.float(), t_c.float()) / (
                                t_c.float().pow(2).mean().clamp(min=1e-6)
                            )
                        loss_replay = w_rep * (loss_replay / len(align_layers))
                        loss_replay.backward()
                        del c_out, loss_replay

                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()

                    epoch_losses.append(round(ep_loss_sum / max(1, len(records)), 4))

                loss_history[a_name] = epoch_losses
                del optimizer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Update router prototype vectors for this topic
                t_entry = self.topic_vecs.setdefault(a_name, {"last": [], "mean": []})
                t_entry["last"].extend([it["prompt_r_last"].detach() for it in records])
                t_entry["mean"].extend([it["prompt_r_mean"].detach() for it in records])

                meta = self.topic_metadata.setdefault(
                    a_name,
                    {"topic_name": t_display_name, "topic_slug": t_slug, "rules": []},
                )
                for t_it in t_items:
                    meta["rules"].append(
                        {
                            "id": t_it["id"],
                            "rule_anchor": t_it["rule_anchor"],
                            "seed_examples": t_it.get("seed_examples", []),
                            "consolidated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                        }
                    )

                t_dir = root / "adapters" / "topics" / t_slug
                _save_single_peft_adapter(self.peft_model, a_name, t_dir)
                (t_dir / "rules.json").write_text(json.dumps(meta, indent=2) + "\n")

            if self.topic_vecs:
                self._recompute_neuro_routing(ctrl_mean, ctrl_mean_win)
                topics_root = root / "adapters" / "topics"
                proto_payload = {
                    "router_layer": self.neuro_routing["router_layer"],
                    "ctrl_mean": self.neuro_routing["ctrl_mean"].detach().cpu(),
                    "center_last": self.neuro_routing["center_last"].detach().cpu(),
                    "center_mean": self.neuro_routing["center_mean"].detach().cpu(),
                    "domain_arrow": self.neuro_routing["domain_arrow"].detach().cpu(),
                    "domain_midpoint": float(self.neuro_routing["domain_midpoint"]),
                    "prototypes": {
                        k: {
                            "last": v["last"].detach().cpu(),
                            "mean": v["mean"].detach().cpu(),
                        }
                        for k, v in self.neuro_routing["prototypes"].items()
                    },
                    "topic_vecs": {
                        k: {
                            "last": [x.detach().cpu() for x in v["last"][-24:]],
                            "mean": [x.detach().cpu() for x in v["mean"][-24:]],
                        }
                        for k, v in self.topic_vecs.items()
                    },
                }
                torch.save(proto_payload, topics_root / "routing_prototypes.pt")
                for t_slug in topic_train_records.keys():
                    torch.save(proto_payload, topics_root / t_slug / "routing_prototypes.pt")

        finally:
            if use_grad_ckpt:
                self.base_model.gradient_checkpointing_disable()
            if self.peft_model is not None:
                self.peft_model.eval()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Step 3: Post-Consolidation General Control KL Audit & Routing Accuracy Check
        kl_style_vals = []
        kl_routed_vals = []
        for ref in control_kl_refs:
            f_ids = ref["full_ids"]
            p_len = ref["prompt_len"]
            b_logits = ref["base_logits"].to(self.device)
            b_log_p = F.log_softmax(b_logits, dim=-1)

            if "style_trunk" in self.loaded_adapters:
                _activate_adapters(self.peft_model, "style_trunk", base_r=LORA_R)
                with torch.inference_mode():
                    s_logits = self.peft_model(f_ids, use_cache=False).logits[0, p_len - 1 : -1, :].float()
                    s_log_p = F.log_softmax(s_logits, dim=-1)
                    kl_s = float(torch.sum(b_log_p.exp() * (b_log_p - s_log_p), dim=-1).mean().item())
                    kl_style_vals.append(kl_s)
                    del s_logits, s_log_p

            r_check = self._route_prompt(ref["question"])
            if not r_check.get("in_domain") or not r_check.get("selected_adapter"):
                kl_routed_vals.append(0.0)
            else:
                _activate_adapters(self.peft_model, r_check["selected_adapter"], base_r=8)
                with torch.inference_mode():
                    t_logits = self.peft_model(f_ids, use_cache=False).logits[0, p_len - 1 : -1, :].float()
                    t_log_p = F.log_softmax(t_logits, dim=-1)
                    kl_t = float(torch.sum(b_log_p.exp() * (b_log_p - t_log_p), dim=-1).mean().item())
                    kl_routed_vals.append(kl_t)
                    del t_logits, t_log_p

        # Evaluate self-routing accuracy on newly consolidated topic training questions
        route_hits = []
        for t_slug, records in topic_train_records.items():
            expected_adapter = f"topic_{t_slug}"
            for rec in records[:4]:
                r_res = self._route_prompt(rec["question"])
                hit = 100.0 if (r_res.get("in_domain") and r_res.get("selected_adapter") == expected_adapter) else 0.0
                route_hits.append(hit)

        elapsed_s = round(time.time() - t_start, 2)
        consolidation_entry = {
            "id": f"sleep_{uuid.uuid4().hex[:8]}",
            "model": self.active_model_name,
            "completed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "elapsed_sec": elapsed_s,
            "num_synth_questions": num_synth_questions,
            "epochs": epochs,
            "consolidated_items": notepad,
            "loss_curves": loss_history,
            "style_trunk_control_kl_div": round(sum(kl_style_vals) / max(1, len(kl_style_vals)), 4)
            if kl_style_vals
            else 0.0,
            "topic_gate_control_kl_div": round(sum(kl_routed_vals) / max(1, len(kl_routed_vals)), 4)
            if kl_routed_vals
            else 0.0,
            "topic_self_routing_acc_pct": round(sum(route_hits) / len(route_hits), 2) if route_hits else None,
        }

        consolidations = self._read_consolidations()
        consolidations.append(consolidation_entry)
        self._write_consolidations(consolidations)
        self._write_notepad([])
        commit_volume()

        status = self._build_status_dict()
        status["consolidation_report"] = consolidation_entry
        return status


@app.local_entrypoint()
def smoke_test(model_name: str = DEFAULT_MODEL):
    srv = TeachableStudioServer()
    print(f"=== Switching studio to {model_name} ===")
    st = srv.switch_model.remote(model_name)
    print("Active model:", st["active_model"], "| Layer spec:", st["layer_spec"])
