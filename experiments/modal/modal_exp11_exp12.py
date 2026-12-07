"""Modal Parallel A100-80GB Orchestrator for Priority 4 (Experiment 11) and Priority 5 (Experiment 12)."""

from __future__ import annotations

import json
from pathlib import Path
import time

import modal

APP_NAME = "validation-campaign-exp11-exp12"
GPU = "A100-80GB"

THIS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = THIS_DIR.parent
ANALYTICAL_DIR = REPO_ROOT / "src" / "solvers"
CL_ROOT = REPO_ROOT / "src"
RESULTS_DIR = THIS_DIR / "results"

volume = modal.Volume.from_name("cl-sota-benchmark-outputs", create_if_missing=True)
VOLUME_PATH = "/outputs"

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
        "pydantic==2.12.5",
        "jinja2>=3.1.0",
        "scipy>=1.14.0",
        "texasholdem==0.11.0",
        "litellm==1.81.6",
        "python-dotenv==1.2.1",
        "tqdm==4.67.2",
    )
    .add_local_dir(str(CL_ROOT / "core"), remote_path="/root/continual-learning/core", ignore=["**/__pycache__/**"])
    .add_local_dir(
        str(CL_ROOT / "benchmarks"),
        remote_path="/root/continual-learning/benchmarks",
        ignore=["adapters/**", "results/**", "**/__pycache__/**"],
    )
    .add_local_dir(
        str(CL_ROOT / "cl_bench"),
        remote_path="/root/continual-learning/cl_bench",
        ignore=["results/**", "**/__pycache__/**"],
    )
    .add_local_dir(
        str(CL_ROOT / "cl_bench_repo"),
        remote_path="/root/continual-learning/cl_bench_repo",
        ignore=[".git/**", "final_results/**", "experiments/**", "**/__pycache__/**"],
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
    timeout=60 * 60,
    retries=modal.Retries(max_retries=2, initial_delay=1.0),
)
def remote_run_exp11_seed(seed: int, meta_steps: int = 90, force_recompute: bool = False) -> dict:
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
    vol_dir = Path(VOLUME_PATH) / "validation_exp11_exp12"
    vol_dir.mkdir(parents=True, exist_ok=True)
    cache_f = vol_dir / f"exp11_seed_{seed}.json"
    if cache_f.exists() and not force_recompute:
        return json.loads(cache_f.read_text())

    from exp11_llm_meta_plasticity import DEFAULT_LLM_NAME, run_exp11_for_seed

    res = run_exp11_for_seed(model_name=DEFAULT_LLM_NAME, seed=seed, meta_steps=meta_steps, device_str="cuda")
    cache_f.write_text(json.dumps(res, indent=2) + "\n")
    _commit_volume()
    return res


@app.function(
    gpu=GPU,
    volumes={VOLUME_PATH: volume},
    timeout=60 * 60,
    retries=modal.Retries(max_retries=2, initial_delay=1.0),
)
def remote_run_exp12_shard(shard_name: str, force_recompute: bool = False) -> dict:
    import os
    import sys

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for p in (
        "/root/validation_campaign",
        "/root/analytical-consolidation",
        "/root/continual-learning",
        "/root/continual-learning/core",
        "/root/continual-learning/benchmarks",
        "/root/continual-learning/cl_bench",
        "/root/continual-learning/cl_bench_repo",
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    volume.reload()
    vol_dir = Path(VOLUME_PATH) / "validation_exp11_exp12"
    vol_dir.mkdir(parents=True, exist_ok=True)
    cache_f = vol_dir / f"exp12_{shard_name}.json"
    if cache_f.exists() and not force_recompute:
        return json.loads(cache_f.read_text())

    from runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed
    from exp12_external_validity import (
        MODEL_NAME,
        run_clean_database_exploration_no_leak,
        run_part_12b_weight_vs_context_demonstrations,
        run_repaired_continual_method,
    )

    set_seed(42)
    device = pick_device()
    tokenizer = load_tokenizer(MODEL_NAME)
    base_model = load_causal_lm(MODEL_NAME, device, pick_dtype(device))
    base_model.eval()

    if shard_name == "cl5_repaired_baselines":
        # Run O-LoRA (Repaired r=16, scale=1.0) and SLoRA-Pre (Repaired faithful) on CL-5
        res = {
            "o_lora_repaired": run_repaired_continual_method(
                base_model, tokenizer, "cl_5task", "o_lora_repaired", epochs_per_task=5
            ),
            "slora_pre_repaired": run_repaired_continual_method(
                base_model, tokenizer, "cl_5task", "slora_pre_repaired", epochs_per_task=5
            ),
        }
    elif shard_name == "cl5_matched_ours":
        # Run strictly matched Null-Space (NO hindsight leak, NO exemplar replay), Neurogenesis (r=8 NO hindsight), and Analytical Ridge + Short Calibration on CL-5
        res = {
            "seq_rep_align_nullspace_strict_noreplay": run_repaired_continual_method(
                base_model, tokenizer, "cl_5task", "seq_rep_align_nullspace_strict_noreplay", epochs_per_task=5
            ),
            "seq_rep_align_neurogenesis_r8_nohindsight": run_repaired_continual_method(
                base_model, tokenizer, "cl_5task", "seq_rep_align_neurogenesis_r8_nohindsight", epochs_per_task=5
            ),
            "analytical_ridge_plus_short_calibration": run_repaired_continual_method(
                base_model, tokenizer, "cl_5task", "analytical_ridge_plus_short_calibration", epochs_per_task=1
            ),
        }
    elif shard_name == "trace_repaired_and_matched":
        # Run on representative 4-task TRACE stream (c_stance, fomc, scienceqa, numglue_cm)
        trace_sub = ["c_stance", "fomc", "scienceqa", "numglue_cm"]
        res = {
            "o_lora_repaired": run_repaired_continual_method(
                base_model, tokenizer, "trace_8task", "o_lora_repaired", task_subset=trace_sub, epochs_per_task=5
            ),
            "slora_pre_repaired": run_repaired_continual_method(
                base_model, tokenizer, "trace_8task", "slora_pre_repaired", task_subset=trace_sub, epochs_per_task=5
            ),
            "seq_rep_align_nullspace_strict_noreplay": run_repaired_continual_method(
                base_model, tokenizer, "trace_8task", "seq_rep_align_nullspace_strict_noreplay", task_subset=trace_sub, epochs_per_task=5
            ),
            "seq_rep_align_neurogenesis_r8_nohindsight": run_repaired_continual_method(
                base_model, tokenizer, "trace_8task", "seq_rep_align_neurogenesis_r8_nohindsight", task_subset=trace_sub, epochs_per_task=5
            ),
            "analytical_ridge_plus_short_calibration": run_repaired_continual_method(
                base_model, tokenizer, "trace_8task", "analytical_ridge_plus_short_calibration", task_subset=trace_sub, epochs_per_task=1
            ),
        }
    elif shard_name.startswith("cl_bench_clean_db__"):
        import shutil

        m_name = shard_name.split("cl_bench_clean_db__", 1)[1]
        db_vol_dir = Path(VOLUME_PATH) / "cl_bench_2026" / "db_cache"
        db_vol_dir.mkdir(parents=True, exist_ok=True)
        local_db_dir = Path("/root/continual-learning/cl_bench_repo/data/database_exploration")
        local_db_dir.mkdir(parents=True, exist_ok=True)
        for db_name in ("products.db", "products_drifted.db"):
            v_file = db_vol_dir / db_name
            l_file = local_db_dir / db_name
            if v_file.is_file() and not l_file.is_file():
                shutil.copy2(str(v_file), str(l_file))
        res = {m_name: run_clean_database_exploration_no_leak(base_model, tokenizer, method=m_name)}
    elif shard_name == "part_12b_real_world_weight_vs_context":
        res = run_part_12b_weight_vs_context_demonstrations(base_model, tokenizer)
    else:
        raise ValueError(f"Unknown shard_name: {shard_name!r}")

    cache_f.write_text(json.dumps(res, indent=2) + "\n")
    _commit_volume()
    return res


@app.local_entrypoint()
def main(force_recompute: bool = False, recompute_exp11: bool = True):
    t0 = time.perf_counter()
    print("=== Launching Priority 4 (Exp 11) and Priority 5 (Exp 12) in Parallel on Modal A100-80GB GPUs ===")

    from exp11_llm_meta_plasticity import DEFAULT_LLM_NAME, SEEDS, aggregate_exp11_seeds, verify_step0_llm_meta_gradients

    step0_grad = verify_step0_llm_meta_gradients(seed=42)
    print(f"[Step 0] Local float64 Meta-Gradient Verification Passed: {step0_grad['passed']}")

    # Spawn all 3 Exp 11 seeds + all Exp 12 shards in parallel across Modal A100 containers!
    exp11_handles = [
        remote_run_exp11_seed.spawn(s, meta_steps=90, force_recompute=force_recompute or recompute_exp11)
        for s in SEEDS
    ]
    exp12_shard_names = [
        "cl5_repaired_baselines",
        "cl5_matched_ours",
        "trace_repaired_and_matched",
        "cl_bench_clean_db__stateful_icl",
        "cl_bench_clean_db__icl_notepad",
        "cl_bench_clean_db__online_sft_full",
        "cl_bench_clean_db__online_rep_align_neurogenesis",
        "part_12b_real_world_weight_vs_context",
    ]
    exp12_handles = {
        name: remote_run_exp12_shard.spawn(name, force_recompute=force_recompute)
        for name in exp12_shard_names
    }

    # Collect Exp 11 results
    exp11_seed_runs = [h.get() for h in exp11_handles]
    exp11_agg = aggregate_exp11_seeds(exp11_seed_runs)
    exp11_report = {
        "experiment": "exp11_pretrained_llm_meta_plasticity",
        "model_name": DEFAULT_LLM_NAME,
        "seeds": SEEDS,
        "meta_steps_per_seed": 90,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "step0_gradient_verification": step0_grad,
        "aggregated": exp11_agg,
        "per_seed_raw": exp11_seed_runs,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    exp11_out = RESULTS_DIR / "exp11_llm_meta_plasticity.json"
    exp11_out.write_text(json.dumps(exp11_report, indent=2) + "\n")
    print(f"=== Saved Exp 11 Results -> {exp11_out} ===")

    # Collect Exp 12 results and merge with existing benchmark tables for complete before/after comparison
    exp12_shards = {name: h.get() for name, h in exp12_handles.items()}

    cl5_orig_summary = json.loads((CL_ROOT / "benchmarks" / "results" / "cl_5task" / "continual_summary.json").read_text())
    cl5_static = json.loads((CL_ROOT / "benchmarks" / "results" / "cl_5task" / "static_baselines.json").read_text())
    trace_orig_summary = json.loads((CL_ROOT / "benchmarks" / "results" / "trace_8task" / "continual_summary.json").read_text())
    trace_static = json.loads((CL_ROOT / "benchmarks" / "results" / "trace_8task" / "static_baselines.json").read_text())
    db_leaked_summary = json.loads(
        (CL_ROOT / "cl_bench" / "results" / "database_exploration" / "summary.json").read_text()
    )

    cl5_orig_by_method = {row["method"]: row for row in cl5_orig_summary}
    trace_orig_by_method = {row["method"]: row for row in trace_orig_summary}

    # Compute 4-task macro scores on the same 4 TRACE tasks (`c_stance`, `fomc`, `scienceqa`, `numglue_cm`) for original methods
    trace_sub = ["c_stance", "fomc", "scienceqa", "numglue_cm"]
    trace_orig_4task_comparison = {}
    for m_name, row in trace_orig_by_method.items():
        d_sub = [row["diagonal_task_scores"][t] for t in trace_sub]
        f_sub = [row["final_task_scores"][t] for t in trace_sub]
        trace_orig_4task_comparison[m_name] = {
            "full_8task_acquisition_D": row["acquisition_macro_D"],
            "full_8task_final_P": row["final_macro_score_P"],
            "full_8task_forgetting_F": row["average_forgetting_F"],
            "subset_4task_acquisition_D": round(sum(d_sub) / 4.0, 2),
            "subset_4task_final_P": round(sum(f_sub) / 4.0, 2),
            "subset_4task_forgetting_F": round(sum(d_sub[i] - f_sub[i] for i in range(3)) / 3.0, 2),
            "general_control_kl_div": row["final_general_control_kl_div"],
        }

    exp12_report = {
        "experiment": "exp12_independent_evaluation_repaired_baselines_and_real_world_demonstrations",
        "model": "Qwen/Qwen3-4B",
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "part_12a_external_benchmarks_repaired": {
            "cl_5task": {
                "static_bounds": cl5_static,
                "original_reported_methods": cl5_orig_by_method,
                "repaired_and_strictly_matched_methods": {
                    **exp12_shards["cl5_repaired_baselines"],
                    **exp12_shards["cl5_matched_ours"],
                },
            },
            "trace_benchmark": {
                "static_bounds": trace_static,
                "original_reported_methods_8task_and_4task_subset": trace_orig_4task_comparison,
                "repaired_and_strictly_matched_methods_4task_subset": exp12_shards["trace_repaired_and_matched"],
            },
            "cl_bench_database_exploration_leak_audit": {
                "original_with_oracle_sql_and_schema_leak": {
                    row["method"]: row for row in db_leaked_summary
                },
                "repaired_clean_without_oracle_sql_leak": {
                    **exp12_shards["cl_bench_clean_db__stateful_icl"],
                    **exp12_shards["cl_bench_clean_db__icl_notepad"],
                    **exp12_shards["cl_bench_clean_db__online_sft_full"],
                    **exp12_shards["cl_bench_clean_db__online_rep_align_neurogenesis"],
                },
            },
        },
        "part_12b_real_world_weight_vs_context": exp12_shards["part_12b_real_world_weight_vs_context"],
    }

    exp12_out = RESULTS_DIR / "exp12_external_validity.json"
    exp12_out.write_text(json.dumps(exp12_report, indent=2) + "\n")
    print(f"=== Saved Exp 12 Results -> {exp12_out} ===")
