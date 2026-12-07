"""Modal Parallel GPU Orchestrator for Milestone 2 (Exp 3: Analytical Consolidation & Trajectory Patching on Qwen3-4B)."""

import json
from pathlib import Path

import modal

APP_NAME = "analytical-consolidation-milestone2"
GPU = "A100-80GB"

THIS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = THIS_DIR.parent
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
    )
    .add_local_dir(str(CL_ROOT / "core"), remote_path="/root/continual-learning/core", ignore=["**/__pycache__/**"])
    .add_local_dir(str(CL_ROOT / "solvers"), remote_path="/root/analytical-consolidation", ignore=["**/__pycache__/**"])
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
        str(THIS_DIR),
        remote_path="/root/analytical-consolidation",
        ignore=["results/**", "checkpoints/**", "**/__pycache__/**"],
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
    timeout=60 * 45,
    retries=modal.Retries(max_retries=2, initial_delay=1.0),
)
def remote_run_milestone2_shard(shard_key: str, force_recompute: bool = False) -> dict:
    import sys

    for p in (
        "/root/analytical-consolidation",
        "/root/continual-learning",
        "/root/continual-learning/core",
        "/root/continual-learning/benchmarks",
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    volume.reload()
    vol_dir = Path(VOLUME_PATH) / "milestone2_shards"
    vol_dir.mkdir(parents=True, exist_ok=True)
    cache_file = vol_dir / f"m2_{shard_key}.json"
    if cache_file.exists() and not force_recompute:
        return {"shard_key": shard_key, "data": json.loads(cache_file.read_text())}

    from core.runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed

    set_seed(42)
    device = pick_device()
    model_name = "Qwen/Qwen3-4B"
    tokenizer = load_tokenizer(model_name)
    model = load_causal_lm(model_name, device, pick_dtype(device))
    model.eval()

    from exp3_analytical_consolidation import (
        run_cryo_trajectory_patching_diagnostic,
        run_milestone2_testbed,
    )

    if shard_key == "traj_patch_cryo":
        res = run_cryo_trajectory_patching_diagnostic(model, tokenizer)
    else:
        res = run_milestone2_testbed(model, tokenizer, shard_key)

    cache_file.write_text(json.dumps(res, indent=2) + "\n")
    _commit_volume()
    return {"shard_key": shard_key, "data": res}


@app.local_entrypoint()
def main(force: bool = False):
    results_dir = THIS_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    shards = [
        "traj_patch_cryo",
        "cl5_agnews",
        "cryo_s2",
        "cryo_all5",
        "trace_numglue_cm",
    ]
    jobs = [(sk, force) for sk in shards]

    print(f"=== Launching {len(jobs)} Milestone 2 Shards in Parallel on Modal {GPU} GPUs ===")
    collected: dict[str, dict] = {}
    for item in remote_run_milestone2_shard.starmap(jobs):
        sk = item["shard_key"]
        data = item["data"]
        collected[sk] = data
        if sk == "traj_patch_cryo":
            s2_full = data["L24_full_trajectory_all_steps"]["cryo_s2_mean_score"]
            s2_rec = data["L24_full_trajectory_all_steps"]["cryo_s2_recovery_pct"]
            print(f"[Trajectory Patch | Cryo S2] L24 Full Trajectory Score={s2_full:.2f}% (Recovery={s2_rec:.1f}%)")
        else:
            b = data["base_score"]
            t = data["teacher_score_non_hindsight"]
            ab = data["phase_ab_module_and_target_comparison"]["L24_down_proj_residual_delta"]["heldout_score"]
            seq = data["phase_c_multilayer_consolidation"]["multilayer_sequential_recomputed_L16_20_24"]["heldout_score"]
            ws = data["phase_e_matched_gd_and_warmstart"]["analytical_warmstart_plus_gd_hybrid_5ep"]["heldout_score"]
            print(
                f"[Exp 3 | {sk:>16}] Base={b:>5.2f} | Teacher={t:>5.2f} "
                f"| Analytic(L24)={ab:>5.2f} | Analytic(Seq L16-24)={seq:>5.2f} | WarmStart+GD={ws:>5.2f}"
            )

    full_out = {
        "experiment": "exp3_analytical_consolidation_milestone2",
        "model": "Qwen/Qwen3-4B",
        "cryo_trajectory_patching_diagnostic": collected["traj_patch_cryo"],
        "testbeds": {
            k: collected[k]
            for k in ["cl5_agnews", "cryo_s2", "cryo_all5", "trace_numglue_cm"]
        },
    }
    (results_dir / "exp3_analytical_consolidation.json").write_text(json.dumps(full_out, indent=2) + "\n")
    print("=== Milestone 2 Completed & Saved to analytical-consolidation/results/exp3_analytical_consolidation.json ===")
