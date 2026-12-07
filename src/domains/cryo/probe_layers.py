"""Scan all layers of the base model to find where expert vs. generalist representations separate cleanly.

Why this exists: picking "Layer 14" or "Layer 18" by guesswork is arbitrary.
Across the N training examples, we compare the hidden state under the generalist framing
against the hidden state under the expert anchor (and on the first tokens of expert vs.
generalist reasoning).

At every layer l in 0..n_layers-1, we compute:
1. `cosine_shift`: mean cosine distance between the bare question state and the anchor-primed state.
2. `subspace_concentration` (top-k SVD explained variance): across the training examples,
   do the shift vectors (h_expert - h_generalist) point in a coherent low-rank subspace,
   or scatter in 15 unrelated directions? High top-4 explained variance means a low-rank
   intervention at that layer can steer all examples cleanly.
3. `cv_probe_acc`: held-out cross-validated accuracy of a linear difference-of-means direction
   separating expert-primed from generalist states at layer l.
"""

import json
from pathlib import Path
import sys

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
DOMAINS_DIR = THIS_DIR.parent
SRC_DIR = DOMAINS_DIR.parent
for _p in (DOMAINS_DIR, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cryo.config import BASE_SYSTEM_PROMPT, DATA_DIR, MODEL_NAME, RESULTS_DIR
from core.runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype


def render_prompt(tokenizer, user_text: str, anchor: str | None = None) -> list[int]:
    system = BASE_SYSTEM_PROMPT
    if anchor:
        system = f"{BASE_SYSTEM_PROMPT}\n\nExpert framing principle: {anchor}"
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_text},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def collect_layer_states(model, tokenizer, examples: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return (generalist_states, expert_states) each of shape [n_examples, n_layers, hidden_dim]."""
    device = next(model.parameters()).device
    gen_all, exp_all = [], []

    for ex in examples:
        gen_ids = torch.tensor([render_prompt(tokenizer, ex["question"], anchor=None)], device=device)
        exp_ids = torch.tensor([render_prompt(tokenizer, ex["question"], anchor=ex["anchor"])], device=device)

        with torch.inference_mode():
            gen_hidden = model(gen_ids, output_hidden_states=True).hidden_states
            exp_hidden = model(exp_ids, output_hidden_states=True).hidden_states

        # Skip embedding output at index 0; keep transformer block outputs 1..n_layers
        gen_layers = torch.stack([h[0, -1, :].float().cpu() for h in gen_hidden[1:]], dim=0).numpy()
        exp_layers = torch.stack([h[0, -1, :].float().cpu() for h in exp_hidden[1:]], dim=0).numpy()
        gen_all.append(gen_layers)
        exp_all.append(exp_layers)

    return np.stack(gen_all, axis=0), np.stack(exp_all, axis=0)


def analyze_layers(gen_states: np.ndarray, exp_states: np.ndarray, rank: int = 4) -> dict:
    """Compute per-layer cosine shift, low-rank variance concentration, and probe accuracy."""
    n_examples, n_layers, _ = gen_states.shape
    deltas = exp_states - gen_states  # [n_examples, n_layers, hidden_dim]

    layer_metrics = []
    for layer in range(n_layers):
        g = gen_states[:, layer, :]
        e = exp_states[:, layer, :]
        d = deltas[:, layer, :]

        # 1. Mean cosine distance between bare prompt and anchor-primed prompt
        g_norm = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)
        e_norm = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
        cos_sim = np.sum(g_norm * e_norm, axis=1)
        mean_cos_dist = float(np.mean(1.0 - cos_sim))

        # 2. Low-rank subspace concentration via SVD on unit-normalized shift vectors
        d_unit = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)
        _, singular_vals, _ = np.linalg.svd(d_unit, full_matrices=False)
        energy = singular_vals**2
        top1_var = float(energy[:1].sum() / (energy.sum() + 1e-8))
        topk_var = float(energy[:rank].sum() / (energy.sum() + 1e-8))

        # 3. Leave-one-out directional alignment (does the mean shift of N-1 examples
        # point in the positive direction of the held-out example's shift?)
        loo_cos = []
        for i in range(n_examples):
            train_mask = np.arange(n_examples) != i
            mean_dir = d_unit[train_mask].mean(axis=0)
            mean_dir = mean_dir / (np.linalg.norm(mean_dir) + 1e-8)
            loo_cos.append(float(np.dot(d_unit[i], mean_dir)))

        layer_metrics.append(
            {
                "layer": layer,
                "mean_cosine_distance": round(mean_cos_dist, 5),
                "top1_explained_variance": round(top1_var, 4),
                f"top{rank}_explained_variance": round(topk_var, 4),
                "loo_direction_cosine": round(float(np.mean(loo_cos)), 4),
            }
        )

    # Recommend top layers where semantic separation (mean_cosine_distance) and
    # coherent subspace structure (loo_direction_cosine + top-k variance) jointly peak.
    candidates = [m for m in layer_metrics if 6 <= m["layer"] < max(8, n_layers - 4)]
    ranked = sorted(
        candidates,
        key=lambda m: m["mean_cosine_distance"] * (m["loo_direction_cosine"] + m[f"top{rank}_explained_variance"]),
        reverse=True,
    )

    return {
        "model": MODEL_NAME,
        "n_examples": n_examples,
        "n_layers": n_layers,
        "recommended_layers": [m["layer"] for m in ranked[:3]],
        "layers": layer_metrics,
    }


def run_probe(data_path: Path | None = None, device: str | None = None) -> dict:
    path = data_path or (DATA_DIR / "train.json")
    examples = json.loads(path.read_text())["examples"]

    torch_device = torch.device(device) if device else pick_device()
    tokenizer = load_tokenizer(MODEL_NAME)
    model = load_causal_lm(MODEL_NAME, torch_device, pick_dtype(torch_device))
    model.eval()

    gen_states, exp_states = collect_layer_states(model, tokenizer, examples)
    report = analyze_layers(gen_states, exp_states)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "layer_probe.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n")
    return report
