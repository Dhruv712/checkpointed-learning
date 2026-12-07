"""Run Continual Learning Bench (CL-Bench, UC Berkeley 2026) on Modal A10G GPUs."""

import json
from pathlib import Path

import modal

APP_NAME = "continual-learning-bench-2026"
GPU = "A100-80GB"

THIS_DIR = Path(__file__).resolve().parent
CL_ROOT = THIS_DIR.parent
CORE_DIR = CL_ROOT / "core"
BENCH_DIR = CL_ROOT / "benchmarks"
REPO_DIR = CL_ROOT / "cl_bench_repo"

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
    .add_local_dir(str(CORE_DIR), remote_path="/root/core", ignore=["**/__pycache__/**"])
    .add_local_dir(
        str(BENCH_DIR),
        remote_path="/root/benchmarks",
        ignore=["adapters/**", "results/**", "**/__pycache__/**"],
    )
    .add_local_dir(
        str(REPO_DIR),
        remote_path="/root/cl_bench_repo",
        ignore=[".git/**", "final_results/**", "experiments/**", "**/__pycache__/**"],
    )
    .add_local_dir(
        str(THIS_DIR),
        remote_path="/root/cl_bench",
        ignore=["results/**", "**/__pycache__/**"],
    )
)

app = modal.App(APP_NAME, image=image)


def commit_volume() -> None:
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
    timeout=60 * 90,
    retries=modal.Retries(max_retries=2, initial_delay=1.0),
)
def remote_run_cl_bench(task_name: str, method: str, model_name: str = "Qwen/Qwen3-4B") -> dict:
    import os
    import shutil
    import sys
    from pathlib import Path

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    for p in ("/root", "/root/core", "/root/benchmarks", "/root/cl_bench_repo", "/root/cl_bench"):
        if p not in sys.path:
            sys.path.insert(0, p)

    volume.reload()
    m_slug = model_name.split("/")[-1].strip().lower().replace("-", "_").replace(".", "_")
    vol_dir = (
        Path(VOLUME_PATH) / "cl_bench_2026" / task_name
        if model_name == "Qwen/Qwen3-4B"
        else Path(VOLUME_PATH) / "cl_bench_2026" / m_slug / task_name
    )
    vol_dir.mkdir(parents=True, exist_ok=True)
    cached_f = vol_dir / f"{method}.json"
    if cached_f.exists():
        return json.loads(cached_f.read_text())

    # Cache database_exploration SQLite files on shared Modal volume if needed
    if task_name == "database_exploration":
        db_vol_dir = Path(VOLUME_PATH) / "cl_bench_2026" / "db_cache"
        db_vol_dir.mkdir(parents=True, exist_ok=True)
        local_db_dir = Path("/root/cl_bench_repo/data/database_exploration")
        local_db_dir.mkdir(parents=True, exist_ok=True)
        for db_name in ("products.db", "products_drifted.db"):
            v_file = db_vol_dir / db_name
            l_file = local_db_dir / db_name
            if v_file.is_file() and not l_file.is_file():
                shutil.copy2(str(v_file), str(l_file))

        from src.tasks.database_exploration.task import DatabaseExploration

        DatabaseExploration.setup(force=False)
        for db_name in ("products.db", "products_drifted.db"):
            v_file = db_vol_dir / db_name
            l_file = local_db_dir / db_name
            if l_file.is_file() and not v_file.is_file():
                shutil.copy2(str(l_file), str(v_file))
                commit_volume()

    from run_cl_bench import run_cl_bench_task

    res = run_cl_bench_task(
        task_name=task_name,
        method=method,
        device="cuda",
        model_name=model_name,
    )
    cached_f.write_text(json.dumps(res, indent=2) + "\n")
    commit_volume()
    return res


@app.local_entrypoint()
def run_all(model: str = "Qwen/Qwen3-4B", parametric_only: bool = False):
    m_slug = model.split("/")[-1].strip().lower().replace("-", "_").replace(".", "_")
    results_root = THIS_DIR / "results" if model == "Qwen/Qwen3-4B" else THIS_DIR / "results" / m_slug
    results_root.mkdir(parents=True, exist_ok=True)

    tasks = [
        "blind_spectrum_monitoring",
        "database_exploration",
        "exploitable_poker",
    ]
    all_methods = [
        "stateless",
        "stateful_icl",
        "icl_notepad",
        "online_sft_full",
        "online_rep_align_nullspace",
        "online_rep_align_neurogenesis",
        "cls_notepad_nullspace",
        "cls_notepad_neurogenesis",
    ]
    methods = (
        [
            "online_sft_full",
            "online_rep_align_nullspace",
            "online_rep_align_neurogenesis",
        ]
        if parametric_only
        else all_methods
    )

    jobs = [(t, m, model) for t in tasks for m in methods]
    print(f"=== Launching {len(jobs)} Parallel CL-Bench Rollouts for {model} on Modal {GPU} GPUs ===")

    by_task: dict[str, dict[str, dict]] = {t: {} for t in tasks}
    for res in remote_run_cl_bench.starmap(jobs):
        t = res["task"]
        m = res["method"]
        t_dir = results_root / t
        t_dir.mkdir(parents=True, exist_ok=True)
        (t_dir / f"{m}.json").write_text(json.dumps(res, indent=2) + "\n")
        by_task[t][m] = res
        print(
            f"[{t:>25} | {m:>29}] Mean Reward={res['mean_reward']:>7.4f} "
            f"| Gen_KL={res['general_control_kl_div']:.4f} "
            f"| Branches={res.get('neuro_branches_spawned')} "
            f"| Stages={res['stage_rewards']}"
        )

    if parametric_only:
        return

    # Compute official CL-Bench Gain (g_t = r_sf - r_sl) and Normalized Gain ((r_sf - r_sl) / (r_max - r_sl))
    summary_all = {}
    print("\n=== Official CL-Bench Normalized Gain Summary (vs. Stateless Qwen3-4B Baseline) ===")
    for t in tasks:
        sl_res = by_task[t]["stateless"]
        r_sl = sl_res["mean_reward"]
        r_max = sl_res["r_max"]
        rows = []
        for m in methods:
            r_sf = by_task[t][m]["mean_reward"]
            gain = r_sf - r_sl
            norm_gain_pct = ((r_sf - r_sl) / max(1e-6, r_max - r_sl)) * 100.0 if m != "stateless" else 0.0
            row = {
                "task": t,
                "method": m,
                "model": by_task[t][m]["model"],
                "r_max": r_max,
                "stateless_reward_r_sl": r_sl,
                "stateful_reward_r_sf": r_sf,
                "raw_gain_g": round(gain, 4),
                "normalized_gain_pct": round(norm_gain_pct, 2),
                "general_control_kl_div": by_task[t][m]["general_control_kl_div"],
                "neuro_branches_spawned": by_task[t][m].get("neuro_branches_spawned"),
                "stage_rewards": by_task[t][m]["stage_rewards"],
            }
            rows.append(row)
            print(
                f"[{t:>25} | {m:>29}] r_sf={r_sf:>7.4f} (r_sl={r_sl:>7.4f}) "
                f"| Gain={gain:>+7.4f} | Norm.Gain={norm_gain_pct:>+6.2f}% "
                f"| KL={row['general_control_kl_div']:.4f}"
            )
        summary_all[t] = rows
        (results_root / t / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")

    (results_root / "cl_bench_summary.json").write_text(json.dumps(summary_all, indent=2) + "\n")
    print("=== All CL-Bench Rollouts Completed Successfully ===")
