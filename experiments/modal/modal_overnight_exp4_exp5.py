"""Modal Parallel GPU Orchestrator for Overnight Campaign: Experiment 4 (Milestone 3) & Experiment 5."""

import json
from pathlib import Path

import modal

APP_NAME = "analytical-consolidation-exp4-exp5"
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
def remote_run_overnight_shard(shard_key: str, force_recompute: bool = False) -> dict:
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
    vol_dir = Path(VOLUME_PATH) / "overnight_shards"
    vol_dir.mkdir(parents=True, exist_ok=True)
    cache_file = vol_dir / f"{shard_key}.json"
    if cache_file.exists() and not force_recompute:
        return {"shard_key": shard_key, "data": json.loads(cache_file.read_text())}

    from core.runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed

    set_seed(42)
    device = pick_device()
    model_name = "Qwen/Qwen3-4B"
    tokenizer = load_tokenizer(model_name)
    model = load_causal_lm(model_name, device, pick_dtype(device))
    model.eval()

    if shard_key == "exp4_phase_a_geometry_and_associative_memory":
        from exp4_sequential_continual import run_phase_a_geometry_and_associative_memory

        res = run_phase_a_geometry_and_associative_memory(model, tokenizer)
    elif shard_key == "exp4_phase_bc_anchor_diversity":
        from exp4_sequential_continual import run_phase_bc_anchor_diversity_comparison

        res = run_phase_bc_anchor_diversity_comparison(model, tokenizer)
    elif shard_key == "exp4_phase_d_cl5_stream":
        from exp4_sequential_continual import run_sequential_continual_stream

        res = run_sequential_continual_stream(model, tokenizer, stream_name="cl_5task")
    elif shard_key == "exp4_phase_d_cryo5_stream":
        from exp4_sequential_continual import run_sequential_continual_stream

        res = run_sequential_continual_stream(model, tokenizer, stream_name="cryo_5principle")
    elif shard_key == "exp5_functional_sensitivity":
        from exp5_functional_sensitivity import run_experiment_5

        res = run_experiment_5(model, tokenizer)
    else:
        raise ValueError(f"Unknown shard_key: {shard_key!r}")

    cache_file.write_text(json.dumps(res, indent=2) + "\n")
    _commit_volume()
    return {"shard_key": shard_key, "data": res}


@app.local_entrypoint()
def main(force: bool = False):
    results_dir = THIS_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    shards = [
        "exp4_phase_a_geometry_and_associative_memory",
        "exp4_phase_bc_anchor_diversity",
        "exp4_phase_d_cl5_stream",
        "exp4_phase_d_cryo5_stream",
        "exp5_functional_sensitivity",
    ]
    jobs = [(sk, force) for sk in shards]

    print(f"=== Launching {len(jobs)} Overnight Shards (Exp 4 & Exp 5) in Parallel on Modal {GPU} GPUs ===")
    collected: dict[str, dict] = {}
    for item in remote_run_overnight_shard.starmap(jobs):
        sk = item["shard_key"]
        data = item["data"]
        collected[sk] = data
        print(f"  ✓ Completed shard: {sk}")

    exp4_full = {
        "experiment": "exp4_sequential_analytical_continual_learning",
        "model": "Qwen/Qwen3-4B",
        "phase_a_geometry_and_associative_memory": collected["exp4_phase_a_geometry_and_associative_memory"],
        "phase_bc_anchor_diversity": collected["exp4_phase_bc_anchor_diversity"],
        "phase_d_sequential_cl5": collected["exp4_phase_d_cl5_stream"],
        "phase_d_sequential_cryo5": collected["exp4_phase_d_cryo5_stream"],
    }
    exp5_full = collected["exp5_functional_sensitivity"]

    (results_dir / "exp4_sequential_continual.json").write_text(json.dumps(exp4_full, indent=2) + "\n")
    (results_dir / "exp5_functional_sensitivity.json").write_text(json.dumps(exp5_full, indent=2) + "\n")
    print("=== All Overnight Shards (Exp 4 & Exp 5) Completed & Saved Locally ===")
