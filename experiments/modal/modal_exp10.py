"""Modal Parallel GPU Orchestrator for Experiment 10: The 100-Lesson Continual Learning Challenge.

App Name: `validation-exp10-continual`
Runs 3 seeds (`42, 137, 2026`) on `Qwen/Qwen3-4B` across parallel A100-80GB shards.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import modal

APP_NAME = "validation-exp10-continual"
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
def remote_run_exp10_seed(seed: int, force_recompute: bool = False) -> dict[str, Any]:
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

    volume.reload()
    vol_dir = Path(VOLUME_PATH) / "exp10_continual_shards"
    vol_dir.mkdir(parents=True, exist_ok=True)
    cache_file = vol_dir / f"exp10_s{seed}.json"
    if cache_file.exists() and not force_recompute:
        return json.loads(cache_file.read_text())

    from core.runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed
    from exp10_continual_100 import run_exp10_full_shard

    set_seed(seed)
    device = pick_device()
    model_name = "Qwen/Qwen3-4B"
    tokenizer = load_tokenizer(model_name)
    model = load_causal_lm(model_name, device, pick_dtype(device))
    model.eval()

    res = run_exp10_full_shard(model, tokenizer, seed=seed)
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


def aggregate_exp10_results(shards: list[dict[str, Any]]) -> dict[str, Any]:
    s0 = next((s for s in shards if s["seed"] == 42), shards[0])
    t_keys = list(s0["part_b_100_lesson_stream"].keys())
    agg_stream: dict[str, Any] = {}
    for tk in t_keys:
        sw_keys = list(s0["part_b_100_lesson_stream"][tk]["shared_weight_methods"].keys())
        rm_keys = list(s0["part_b_100_lesson_stream"][tk]["routed_and_memory_methods"].keys())
        sw_agg = {}
        for mk in sw_keys:
            accs = [s["part_b_100_lesson_stream"][tk]["shared_weight_methods"][mk]["retained_accuracy"] for s in shards]
            uls = [
                s["part_b_100_lesson_stream"][tk]["shared_weight_methods"][mk]["cumulative_useful_lessons"]
                for s in shards
            ]
            entry = dict(s0["part_b_100_lesson_stream"][tk]["shared_weight_methods"][mk])
            entry["retained_accuracy_mean_std"] = _mean_std(accs)
            entry["cumulative_useful_lessons_mean_std"] = _mean_std(uls)
            sw_agg[mk] = entry

        rm_agg = {}
        for mk in rm_keys:
            accs = [
                s["part_b_100_lesson_stream"][tk]["routed_and_memory_methods"][mk]["retained_accuracy"]
                for s in shards
            ]
            uls = [
                s["part_b_100_lesson_stream"][tk]["routed_and_memory_methods"][mk]["cumulative_useful_lessons"]
                for s in shards
            ]
            entry = dict(s0["part_b_100_lesson_stream"][tk]["routed_and_memory_methods"][mk])
            entry["retained_accuracy_mean_std"] = _mean_std(accs)
            entry["cumulative_useful_lessons_mean_std"] = _mean_std(uls)
            rm_agg[mk] = entry

        agg_stream[tk] = {
            "lessons_taught": s0["part_b_100_lesson_stream"][tk]["lessons_taught"],
            "base_zero_shot_acc": _mean_std([s["part_b_100_lesson_stream"][tk]["base_zero_shot_acc"] for s in shards]),
            "oracle_single_lesson_teacher_icl_acc": _mean_std(
                [s["part_b_100_lesson_stream"][tk]["oracle_single_lesson_teacher_icl_acc"] for s in shards]
            ),
            "shared_weight_methods": sw_agg,
            "routed_and_memory_methods": rm_agg,
        }

    return {
        "experiment": "Experiment 10 — The 100-Lesson Continual Learning Challenge",
        "seeds": [s["seed"] for s in shards],
        "part_a_sufficient_statistics_seed42": s0["part_a_sufficient_statistics"],
        "part_b_aggregated_100_lesson_stream": agg_stream,
        "part_c_sleep_consolidation_ablations": s0["part_c_sleep_ablations"],
        "raw_shards": shards,
    }


@app.local_entrypoint()
def main(force_recompute: bool = False):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [42, 137, 2026]
    print(f"Launching {len(seeds)} parallel Experiment 10 GPU shards on Modal ({GPU})...")
    handles = [remote_run_exp10_seed.spawn(s, force_recompute) for s in seeds]
    shards = [h.get() for h in handles]
    payload = aggregate_exp10_results(shards)
    out_path = RESULTS_DIR / "exp10_continual_100.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved Experiment 10 results to {out_path}")
