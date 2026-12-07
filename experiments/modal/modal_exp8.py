"""Modal Parallel GPU Orchestrator for Experiment 8: Establish the Learning Efficiency Frontier.

App Name: `validation-exp8-frontier`
Models:
  1. `Qwen/Qwen3-4B` (36 layers) — 3 tasks (`agnews`, `numglue_cm`, `cryo`) x 3 seeds (`42, 137, 2026`)
  2. `HuggingFaceTB/SmolLM2-1.7B-Instruct` (24 layers, non-Qwen architecture) — `agnews`, `numglue_cm` x 2 seeds (`42, 137`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import modal

APP_NAME = "validation-exp8-frontier"
GPU = "A100-80GB"

THIS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = THIS_DIR.parent
ANALYTICAL_DIR = REPO_ROOT / "src" / "solvers"
CL_ROOT = REPO_ROOT / "src"
RESULTS_DIR = THIS_DIR / "results"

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
        str(CL_ROOT / "benchmarks"),
        remote_path="/root/continual-learning/benchmarks",
        ignore=["adapters/**", "results/**", "**/__pycache__/**"],
    )
    .add_local_dir(
        str(CL_ROOT / "domains" / "cryo"),
        remote_path="/root/continual-learning/domains/cryo",
        ignore=["adapters/**", "results/**", "**/__pycache__/**"],
    )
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
    timeout=60 * 50,
    retries=modal.Retries(max_retries=2, initial_delay=2.0),
)
def remote_run_exp8_shard(
    model_name: str,
    task_key: str,
    seed: int,
    run_ablations: bool = True,
    force_recompute: bool = False,
) -> dict[str, Any]:
    import sys

    for p in (
        "/root/validation_campaign",
        "/root/analytical-consolidation",
        "/root/continual-learning",
        "/root/continual-learning/core",
        "/root/continual-learning/benchmarks",
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    safe_model = model_name.replace("/", "__")
    shard_id = f"exp8_{safe_model}_{task_key}_s{seed}"

    volume.reload()
    vol_dir = Path(VOLUME_PATH) / "exp8_frontier_shards"
    vol_dir.mkdir(parents=True, exist_ok=True)
    cache_file = vol_dir / f"{shard_id}.json"
    if cache_file.exists() and not force_recompute:
        return json.loads(cache_file.read_text())

    from core.runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed
    from exp8_efficiency_frontier import run_exp8_model_task_shard

    set_seed(seed)
    device = pick_device()
    tokenizer = load_tokenizer(model_name)
    model = load_causal_lm(model_name, device, pick_dtype(device))
    model.eval()

    res = run_exp8_model_task_shard(
        model=model,
        tokenizer=tokenizer,
        model_name=model_name,
        task_key=task_key,
        seed=seed,
        run_ablations=run_ablations,
    )
    cache_file.write_text(json.dumps(res, indent=2) + "\n")
    _commit_volume()
    return res


def _mean_std(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return {"mean": round(m, 3), "std": 0.0}
    v = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return {"mean": round(m, 3), "std": round(math.sqrt(v), 3)}


def aggregate_exp8_shards(shard_results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for s in shard_results:
        grouped.setdefault(s["model_name"], {}).setdefault(s["task_key"], []).append(s)

    summary_by_model_task: dict[str, dict[str, Any]] = {}
    for m_name, task_dict in grouped.items():
        summary_by_model_task[m_name] = {}
        for t_key, seeds_list in task_dict.items():
            # Collect all budget keys
            budget_keys = list(seeds_list[0]["sample_budget_sweep"].keys())
            agg_budgets: dict[str, dict[str, Any]] = {}
            for b_key in budget_keys:
                method_keys = list(seeds_list[0]["sample_budget_sweep"][b_key].keys())
                agg_methods: dict[str, Any] = {}
                for m_k in method_keys:
                    scores = [s["sample_budget_sweep"][b_key][m_k]["heldout_score"] for s in seeds_list]
                    recs = [s["sample_budget_sweep"][b_key][m_k]["teacher_gap_recovery_pct"] for s in seeds_list]
                    kls = [s["sample_budget_sweep"][b_key][m_k]["general_control_kl_drift"] for s in seeds_list]
                    times = [s["sample_budget_sweep"][b_key][m_k]["wall_clock_sec"] for s in seeds_list]
                    entry: dict[str, Any] = {
                        "heldout_score": _mean_std(scores),
                        "teacher_gap_recovery_pct": _mean_std(recs),
                        "general_control_kl_drift": _mean_std(kls),
                        "wall_clock_sec": _mean_std(times),
                    }
                    first_m = seeds_list[0]["sample_budget_sweep"][b_key][m_k]
                    for pass_k in [
                        "teacher_forward_passes",
                        "student_forward_passes",
                        "vjp_sensitivity_backward_passes",
                        "optimizer_backward_steps",
                        "effective_param_count",
                        "update_rank",
                    ]:
                        if pass_k in first_m:
                            entry[pass_k] = first_m[pass_k]
                    if "independent_general_qa_acc" in first_m:
                        qas = [
                            s["sample_budget_sweep"][b_key][m_k]["independent_general_qa_acc"]
                            for s in seeds_list
                            if "independent_general_qa_acc" in s["sample_budget_sweep"][b_key][m_k]
                        ]
                        entry["independent_general_qa_acc"] = _mean_std(qas)
                    if "heldout_geom" in first_m:
                        cos_vals = [
                            s["sample_budget_sweep"][b_key][m_k]["heldout_geom"]["shift_cosine"]
                            for s in seeds_list
                            if "heldout_geom" in s["sample_budget_sweep"][b_key][m_k]
                        ]
                        entry["heldout_shift_cosine"] = _mean_std(cos_vals)
                    agg_methods[m_k] = entry
                agg_budgets[b_key] = agg_methods

            # Ablations from seed 42
            s0 = next((s for s in seeds_list if s["seed"] == 42), seeds_list[0])
            summary_by_model_task[m_name][t_key] = {
                "num_seeds": len(seeds_list),
                "seeds": [s["seed"] for s in seeds_list],
                "split_sizes": s0["split_sizes"],
                "test_base_score": s0["test_base_score"],
                "test_teach_score": s0["test_teach_score"],
                "base_independent_general_qa_acc": s0["base_independent_general_qa_acc"],
                "aggregated_budget_sweep": agg_budgets,
                "ablations_seed42": s0.get("ablations", {}),
            }

    return {
        "experiment": "Experiment 8 — Establish the Learning Efficiency Frontier",
        "summary_by_model_and_task": summary_by_model_task,
        "raw_shards": shard_results,
    }


@app.local_entrypoint()
def main(force_recompute: bool = False):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        # Primary model: Qwen/Qwen3-4B across 3 complementary tasks x 3 seeds
        ("Qwen/Qwen3-4B", "agnews", 42, True),
        ("Qwen/Qwen3-4B", "agnews", 137, False),
        ("Qwen/Qwen3-4B", "agnews", 2026, False),
        ("Qwen/Qwen3-4B", "numglue_cm", 42, True),
        ("Qwen/Qwen3-4B", "numglue_cm", 137, False),
        ("Qwen/Qwen3-4B", "numglue_cm", 2026, False),
        ("Qwen/Qwen3-4B", "cryo", 42, True),
        ("Qwen/Qwen3-4B", "cryo", 137, False),
        ("Qwen/Qwen3-4B", "cryo", 2026, False),
        # Second pretrained model family: HuggingFaceTB/SmolLM2-1.7B-Instruct
        ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "agnews", 42, True),
        ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "agnews", 137, False),
        ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "numglue_cm", 42, True),
        ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "numglue_cm", 137, False),
    ]

    print(f"Launching {len(jobs)} parallel Experiment 8 GPU shards on Modal ({GPU})...")
    handles = [
        remote_run_exp8_shard.spawn(m, t, s, run_abl, force_recompute)
        for (m, t, s, run_abl) in jobs
    ]
    shard_results = [h.get() for h in handles]

    final_payload = aggregate_exp8_shards(shard_results)
    out_path = RESULTS_DIR / "exp8_efficiency_frontier.json"
    out_path.write_text(json.dumps(final_payload, indent=2) + "\n")
    print(f"Saved Experiment 8 results to {out_path}")
