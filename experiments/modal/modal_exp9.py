"""Modal Parallel GPU Orchestrator for Experiment 9: Demonstrate Genuinely Novel Knowledge Acquisition.

App Name: `validation-exp9-novel`
Models:
  1. `Qwen/Qwen3-4B` (36 layers)
  2. `HuggingFaceTB/SmolLM2-1.7B-Instruct` (24 layers)
Families:
  - `artificial_math` (invented operator `x ◊ y`)
  - `artificial_physics` (counterfactual phase-stability simulator)
  - `symbolic_systems` (invented finite-state symbolic transducer)
Seeds: `[101, 202, 303]` (each seed x family runs a matched Counterfactual Twin Pair: Rule A & Rule B).
Total: 2 models x 3 families x 3 seeds = 18 parallel A100-80GB shards (36 distinct rule lessons).
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "validation-exp9-novel"
GPU = "A100-80GB"

THIS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = THIS_DIR.parent
ANALYTICAL_DIR = REPO_ROOT / "src" / "solvers"
CL_ROOT = REPO_ROOT / "src"

volume = modal.Volume.from_name("analytical-consolidation-outputs", create_if_missing=True)
VOLUME_PATH = "/outputs"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.22.1",
        "peft==0.21.2",
        "accelerate==1.15.0",
        "numpy",
    )
    .add_local_dir(str(CL_ROOT / "core"), remote_path="/root/continual-learning/core", ignore=["**/__pycache__/**"])
    .add_local_dir(
        str(ANALYTICAL_DIR),
        remote_path="/root/analytical-consolidation",
        ignore=["results/**", "**/__pycache__/**"],
    )
    .add_local_dir(
        str(THIS_DIR),
        remote_path="/root/validation_campaign",
        ignore=["results/**", "**/__pycache__/**"],
    )
)

app = modal.App(APP_NAME, image=image)


def _commit_volume() -> None:
    import time
    from modal.exception import ConflictError

    for attempt in range(8):
        try:
            volume.commit()
            return
        except ConflictError:
            if attempt == 7:
                raise
            time.sleep(2 * (attempt + 1))


@app.function(
    gpu=GPU,
    volumes={VOLUME_PATH: volume},
    timeout=60 * 40,
    retries=modal.Retries(max_retries=2, initial_delay=2.0),
)
def remote_run_exp9_pair_shard(
    model_name: str,
    family: str,
    seed: int,
    force_recompute: bool = False,
) -> dict:
    import sys

    for p in (
        "/root/validation_campaign",
        "/root/analytical-consolidation",
        "/root/continual-learning",
        "/root/continual-learning/core",
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    safe_model = model_name.replace("/", "__")
    shard_id = f"exp9_{safe_model}_{family}_s{seed}"

    volume.reload()
    vol_dir = Path(VOLUME_PATH) / "exp9_novel_shards"
    vol_dir.mkdir(parents=True, exist_ok=True)
    cache_file = vol_dir / f"{shard_id}.json"
    if cache_file.exists() and not force_recompute:
        return json.loads(cache_file.read_text())

    from core.runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed
    from exp9_novel_knowledge import run_counterfactual_pair_shard

    set_seed(seed)
    device = pick_device()
    tokenizer = load_tokenizer(model_name)
    model = load_causal_lm(model_name, device, pick_dtype(device))
    model.eval()

    res = run_counterfactual_pair_shard(
        model=model,
        tokenizer=tokenizer,
        model_name=model_name,
        family=family,
        seed=seed,
        budgets=[3, 5, 15],
    )

    cache_file.write_text(json.dumps(res, indent=2) + "\n")
    _commit_volume()
    return res


@app.local_entrypoint()
def main(force: bool = False):
    import sys

    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    from exp9_novel_knowledge import aggregate_exp9_results

    results_dir = THIS_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    models = [
        "Qwen/Qwen3-4B",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    ]
    families = [
        "artificial_math",
        "artificial_physics",
        "symbolic_systems",
    ]
    seeds = [101, 202, 303]

    jobs = [
        (m_name, fam, s, force)
        for m_name in models
        for fam in families
        for s in seeds
    ]

    print(
        f"=== Launching {len(jobs)} Experiment 9 Counterfactual Twin Shards (36 Rule Instances) "
        f"on Modal {GPU} GPUs ==="
    )
    shard_outputs = []
    for item in remote_run_exp9_pair_shard.starmap(jobs):
        shard_outputs.append(item)
        m_short = item["model_name"].split("/")[-1]
        fam = item["family"]
        sd = item["seed"]
        n5_teach = item["paired_counterfactual_summary"]["N_5"]["2_prompted_icl_teacher"]["mean_novel_rule_accuracy_pct"]
        n5_base = item["paired_counterfactual_summary"]["N_5"]["1_base_untouched"]["mean_novel_rule_accuracy_pct"]
        n5_ridge = item["paired_counterfactual_summary"]["N_5"]["8_ridge_analytical_single_layer"]["mean_novel_rule_accuracy_pct"]
        n5_cal = item["paired_counterfactual_summary"]["N_5"]["11_analytical_plus_short_calibration"]["mean_novel_rule_accuracy_pct"]
        print(
            f"  [Done] {m_short} | {fam} (seed={sd}): "
            f"N=5 Base={n5_base:.1f}%, Teacher={n5_teach:.1f}%, "
            f"Ridge={n5_ridge:.1f}%, Analytical+Cal={n5_cal:.1f}%"
        )

    agg = aggregate_exp9_results(shard_outputs)
    out_path = results_dir / "exp9_novel_knowledge.json"
    out_path.write_text(json.dumps(agg, indent=2) + "\n")
    print(f"=== Saved Full Experiment 9 Results to {out_path} ===")
