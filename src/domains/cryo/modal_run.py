"""Run the Qwen3-4B cryopreservation representation-teaching suite on Modal GPUs.

Usage:
    # 1. Probe all 36 layers of Qwen/Qwen3-4B to see where expert vs. generalist representations separate:
    modal run cryo/modal_run.py::probe

    # 2. Run the full head-to-head experiment (or pass --layers "18" or --layers "14,18,22"):
    modal run cryo/modal_run.py::run_suite --layers "auto"
"""

import json
from pathlib import Path

import modal

APP_NAME = "cryo-representation-teaching"
GPU = "A10G"

volume = modal.Volume.from_name("cryo-experiment-outputs", create_if_missing=True)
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
    )
    .add_local_dir("experiment", remote_path="/root/experiment")
    .add_local_dir(
        "cryo",
        remote_path="/root/cryo",
        ignore=["adapters/**", "results/**", "**/__pycache__/**"],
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


@app.function(gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=60 * 30)
def remote_probe() -> dict:
    import sys

    sys.path.insert(0, "/root")
    from cryo.probe_layers import run_probe

    return run_probe(device="cuda")


@app.function(gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=60 * 45)
def remote_train(method: str, layers: str, dataset_name: str = "train") -> dict:
    import shutil
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root")
    from cryo import train

    summary = train.run(method=method, layers=layers, dataset_name=dataset_name, device="cuda")

    volume_root = Path(VOLUME_PATH)
    adapter_src = Path(summary["adapter_dir"])
    dest = volume_root / "adapters" / adapter_src.name
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(adapter_src, dest)

    results_dir = volume_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(summary["summary_file"], results_dir / Path(summary["summary_file"]).name)
    commit_volume()
    return summary


@app.function(gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=60 * 30)
def remote_eval(condition: str, layers: str, split: str = "test", dataset_name: str = "train") -> dict:
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root")
    from cryo import evaluate
    from cryo.config import parse_layers

    volume.reload()
    target_layers = parse_layers(layers)
    layer_tag = "_".join(str(x) for x in target_layers)
    suffix = "_sleep60" if dataset_name == "train_sleep60" else ""

    adapter_dir = None
    label_override = None
    if condition == "sft_lora":
        label_override = f"sft_lora{suffix}"
        adapter_dir = Path(VOLUME_PATH) / "adapters" / label_override
    elif condition == "rep_align":
        label_override = f"rep_align{suffix}_L{layer_tag}"
        adapter_dir = Path(VOLUME_PATH) / "adapters" / label_override
    elif condition == "loreft":
        label_override = f"loreft{suffix}_L{layer_tag}"
        adapter_dir = Path(VOLUME_PATH) / "adapters" / label_override

    return evaluate.evaluate_condition(
        condition=condition,
        layers=layers,
        adapter_dir=adapter_dir,
        split=split,
        device="cuda",
        label_override=label_override,
    )


@app.local_entrypoint()
def probe():
    report = remote_probe.remote()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "layer_probe.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved layer probe to {out_file}")
    print(f"Recommended target layers: {report['recommended_layers']}")


@app.local_entrypoint()
def run_suite(layers: str = "auto", split: str = "test"):
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if layers == "auto":
        print("=== Probing all layers of Qwen/Qwen3-4B to select optimal target layer ===")
        probe_report = remote_probe.remote()
        (out_dir / "layer_probe.json").write_text(json.dumps(probe_report, indent=2) + "\n")
        top_layer = probe_report["recommended_layers"][0]
        layers = str(top_layer)
        print(f"Selected layer {layers} (top recommended: {probe_report['recommended_layers']})")

    print(f"=== Training sft_lora, rep_align (L{layers}), and loreft (L{layers}) in parallel ===")
    train_jobs = [("sft_lora", layers, "train"), ("rep_align", layers, "train"), ("loreft", layers, "train")]
    for train_res in remote_train.starmap(train_jobs):
        name = train_res["run_name"]
        (out_dir / f"train_{name}.json").write_text(json.dumps(train_res, indent=2) + "\n")
        print(f"Finished training {name}: final epoch={train_res['history'][-1]}")

    print(f"=== Evaluating all 5 conditions on {split} split ===")
    conditions = ["base", "anchor_prompted", "sft_lora", "rep_align", "loreft"]
    eval_jobs = [(cond, layers, split, "train") for cond in conditions]
    for eval_res in remote_eval.starmap(eval_jobs):
        label = eval_res["run_label"]
        (out_dir / f"eval_{label}_{split}.json").write_text(json.dumps(eval_res, indent=2) + "\n")
        cs = eval_res.get("control_summary", {})
        print(
            f"{label:>20} | shift_cos={eval_res['mean_shift_cosine_to_teacher']:.4f} "
            f"| expert_hit={eval_res['mean_expert_marker_hit_rate']} "
            f"| near_ctrl_hit={cs.get('near_domain_marker_rate')} (contam={cs.get('near_domain_contamination_count')}/5) "
            f"| far_ctrl_hit={cs.get('far_domain_marker_rate')}"
        )


@app.local_entrypoint()
def run_sleep60(layers: str = "16,20,24", split: str = "test"):
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Sleep Consolidation (N=60): Training sft_lora, rep_align (L{layers}), and loreft (L{layers}) ===")
    train_jobs = [
        ("sft_lora", layers, "train_sleep60"),
        ("rep_align", layers, "train_sleep60"),
        ("loreft", layers, "train_sleep60"),
    ]
    for train_res in remote_train.starmap(train_jobs):
        name = train_res["run_name"]
        (out_dir / f"train_{name}.json").write_text(json.dumps(train_res, indent=2) + "\n")
        print(f"Finished training {name}: final epoch={train_res['history'][-1]}")

    print(f"=== Evaluating Sleep-60 models on {split} split ===")
    conditions = ["sft_lora", "rep_align", "loreft"]
    eval_jobs = [(cond, layers, split, "train_sleep60") for cond in conditions]
    for eval_res in remote_eval.starmap(eval_jobs):
        label = eval_res["run_label"]
        (out_dir / f"eval_{label}_{split}.json").write_text(json.dumps(eval_res, indent=2) + "\n")
        cs = eval_res.get("control_summary", {})
        print(
            f"{label:>28} | shift_cos={eval_res['mean_shift_cosine_to_teacher']:.4f} "
            f"| expert_hit={eval_res['mean_expert_marker_hit_rate']} "
            f"| near_ctrl={cs.get('near_domain_marker_rate')} (contam={cs.get('near_domain_contamination_count')}/5, cos={cs.get('near_domain_cos_to_base')}) "
            f"| far_ctrl={cs.get('far_domain_marker_rate')} (contam={cs.get('far_domain_contamination_count')}/5, cos={cs.get('far_domain_cos_to_base')})"
        )


@app.function(gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=60 * 30)
def remote_cache_sleep60() -> int:
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root")
    volume.reload()
    vol_cache = Path(VOLUME_PATH) / "cached_sleep60_populated.json"
    if vol_cache.exists():
        data = json.loads(vol_cache.read_text())
        return len(data["examples"])

    import torch
    from cryo.config import DATA_DIR, MODEL_NAME
    from cryo.train import populate_teacher_replies
    from core.runtime import load_causal_lm, load_tokenizer, pick_dtype

    device = torch.device("cuda")
    tokenizer = load_tokenizer(MODEL_NAME)
    model = load_causal_lm(MODEL_NAME, device, pick_dtype(device))
    model.eval()

    raw = json.loads((DATA_DIR / "train_sleep60.json").read_text())
    raw["examples"] = populate_teacher_replies(model, tokenizer, raw["examples"])
    vol_cache.write_text(json.dumps(raw, indent=2) + "\n")
    commit_volume()
    return len(raw["examples"])


@app.function(gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=60 * 45)
def remote_verify(config_name: str, dataset_name: str = "train_sleep60") -> dict:
    import json
    import shutil
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root")
    volume.reload()
    results_dir = Path(VOLUME_PATH) / "results"
    cached_result = results_dir / f"verify_{config_name}.json"
    if cached_result.exists():
        return json.loads(cached_result.read_text())

    from cryo.verify_suite import RESULTS_DIR, run_single_verification

    res = run_single_verification(config_name=config_name, dataset_name=dataset_name, device="cuda")
    results_dir.mkdir(parents=True, exist_ok=True)
    src = RESULTS_DIR / f"verify_{config_name}.json"
    shutil.copy2(src, cached_result)
    commit_volume()
    return res


@app.local_entrypoint()
def verify_all(dataset_name: str = "train_sleep60"):
    from cryo.verify_suite import EXPERIMENT_CONFIGS

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if dataset_name == "train_sleep60":
        print("=== Step 0: Caching Teacher replies for train_sleep60 once on Modal Volume ===")
        n_cached = remote_cache_sleep60.remote()
        print(f"Cached {n_cached} populated sleep60 examples on volume.")

    config_names = list(EXPERIMENT_CONFIGS.keys())
    print(f"=== Launching {len(config_names)} parallel verification experiments on Modal ({dataset_name}) ===")
    jobs = [(name, dataset_name) for name in config_names]

    summary_rows = []
    for res in remote_verify.starmap(jobs):
        name = res["config_name"]
        (out_dir / f"verify_{name}.json").write_text(json.dumps(res, indent=2) + "\n")
        row = {k: v for k, v in res.items() if k not in {"history", "test_records", "control_records"}}
        summary_rows.append(row)
        print(
            f"{name:>28} | L={res['cutoff_layer']:>2} | test_hit={res['test_expert_hit_rate']:.3f} "
            f"| shift_cos={res['test_shift_cosine']:.3f} | near_ctrl={res['near_control_hit_rate']:.3f} "
            f"| near_KL={res['near_control_kl_div']:.4f} | far_KL={res['far_control_kl_div']:.4f}"
        )

    (out_dir / "verify_summary.json").write_text(json.dumps(summary_rows, indent=2) + "\n")
    print(f"Saved full verification summary to {out_dir / 'verify_summary.json'}")


@app.function(gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=60 * 60)
def remote_continual(method: str) -> dict:
    import json
    import shutil
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root")
    volume.reload()
    results_dir = Path(VOLUME_PATH) / "results"
    cached_result = results_dir / f"continual_{method}.json"
    if cached_result.exists():
        return json.loads(cached_result.read_text())

    from cryo.continual_5night import RESULTS_DIR, run_continual_method

    res = run_continual_method(method=method, device="cuda")
    results_dir.mkdir(parents=True, exist_ok=True)
    src = RESULTS_DIR / f"continual_{method}.json"
    shutil.copy2(src, cached_result)
    commit_volume()
    return res


@app.local_entrypoint()
def run_continual():
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Ensuring Teacher replies for train_sleep60 are cached on Modal Volume ===")
    n_cached = remote_cache_sleep60.remote()
    print(f"Volume has {n_cached} cached sleep60 examples.")

    methods = [
        "seq_sft",
        "seq_rep_align_naive",
        "seq_rep_align_nullspace",
        "seq_rep_align_neurogenesis",
    ]
    print(f"=== Launching 4-way 5-Night Sequential Continual Learning on Modal ({methods}) ===")
    summary_rows = []
    for res in remote_continual.map(methods):
        m = res["method"]
        (out_dir / f"continual_{m}.json").write_text(json.dumps(res, indent=2) + "\n")
        row = {k: v for k, v in res.items() if k != "nights"}
        summary_rows.append(row)
        print(
            f"{m:>28} | final_hit={res['final_avg_test_hit_rate']:.3f} "
            f"| diag_plasticity={res['mean_plasticity_diagonal_hit_rate']:.3f} "
            f"| forgetting={res['mean_backward_forgetting']:+.3f} "
            f"| near_KL={res['final_near_control_kl_div']:.4f} "
            f"| far_KL={res['final_far_control_kl_div']:.4f}"
        )

    (out_dir / "continual_summary.json").write_text(json.dumps(summary_rows, indent=2) + "\n")
    print(f"Saved 5-Night Continual Summary to {out_dir / 'continual_summary.json'}")


@app.local_entrypoint()
def eval_only(layers: str = "16,20,24", split: str = "test"):
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Evaluating all 5 conditions on {split} split (layers={layers}) ===")
    conditions = ["base", "anchor_prompted", "sft_lora", "rep_align", "loreft"]
    eval_jobs = [(cond, layers, split) for cond in conditions]
    for eval_res in remote_eval.starmap(eval_jobs):
        label = eval_res["run_label"]
        (out_dir / f"eval_{label}_{split}.json").write_text(json.dumps(eval_res, indent=2) + "\n")
        cs = eval_res.get("control_summary", {})
        print(
            f"{label:>20} | shift_cos={eval_res['mean_shift_cosine_to_teacher']:.4f} "
            f"| expert_hit={eval_res['mean_expert_marker_hit_rate']} "
            f"| near_ctrl={cs.get('near_domain_marker_rate')} (contam={cs.get('near_domain_contamination_count')}/5, cos={cs.get('near_domain_cos_to_base')}) "
            f"| far_ctrl={cs.get('far_domain_marker_rate')} (contam={cs.get('far_domain_contamination_count')}/5, cos={cs.get('far_domain_cos_to_base')})"
        )
