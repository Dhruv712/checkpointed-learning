"""Run the SOTA Continual Learning Benchmarks (TRACE 8-Task & O-LoRA 5-Task) on Modal GPUs."""

import json
from pathlib import Path

import modal

APP_NAME = "continual-learning-sota-benchmarks"
GPU = "A100-80GB"

THIS_DIR = Path(__file__).resolve().parent
CL_ROOT = THIS_DIR.parent
CORE_DIR = CL_ROOT / "core"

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
    )
    .add_local_dir(str(CORE_DIR), remote_path="/root/core", ignore=["**/__pycache__/**"])
    .add_local_dir(
        str(THIS_DIR),
        remote_path="/root/benchmarks",
        ignore=["adapters/**", "results/**", "**/__pycache__/**"],
    )
)

app = modal.App(APP_NAME, image=image)


def _model_slug(model_name: str) -> str:
    return model_name.split("/")[-1].strip().lower().replace("-", "_").replace(".", "_")


def _vol_bench_dir(benchmark_name: str, model_name: str) -> Path:
    base = Path(VOLUME_PATH) / benchmark_name
    if model_name == "Qwen/Qwen3-4B":
        return base
    return base / _model_slug(model_name)


def _local_bench_dir(results_root: Path, benchmark_name: str, model_name: str) -> Path:
    base = results_root / benchmark_name
    if model_name == "Qwen/Qwen3-4B":
        return base
    return base / _model_slug(model_name)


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
    timeout=60 * 60,
    retries=modal.Retries(max_retries=2, initial_delay=1.0),
)
def remote_probe_and_static(benchmark_name: str, model_name: str = "Qwen/Qwen3-4B") -> dict:
    import sys

    for p in ("/root", "/root/core", "/root/benchmarks"):
        if p not in sys.path:
            sys.path.insert(0, p)
    volume.reload()

    vol_dir = _vol_bench_dir(benchmark_name, model_name)
    vol_dir.mkdir(parents=True, exist_ok=True)
    probe_f = vol_dir / "layer_probe.json"
    static_f = vol_dir / "static_baselines.json"

    from run_benchmarks import evaluate_static_baselines, probe_benchmark_layers

    if probe_f.exists():
        probe_res = json.loads(probe_f.read_text())
    else:
        probe_res = probe_benchmark_layers(
            benchmark_name=benchmark_name,
            device="cuda",
            model_name=model_name,
        )
        probe_f.write_text(json.dumps(probe_res, indent=2) + "\n")
        commit_volume()

    if static_f.exists():
        static_res = json.loads(static_f.read_text())
    else:
        static_res = evaluate_static_baselines(
            benchmark_name=benchmark_name,
            device="cuda",
            model_name=model_name,
        )
        static_f.write_text(json.dumps(static_res, indent=2) + "\n")
        commit_volume()

    return {
        "benchmark": benchmark_name,
        "model": model_name,
        "probe": probe_res,
        "static": static_res,
    }


@app.function(
    gpu=GPU,
    volumes={VOLUME_PATH: volume},
    timeout=60 * 120,
    retries=modal.Retries(max_retries=2, initial_delay=1.0),
)
def remote_run_method(
    benchmark_name: str,
    method: str,
    train_per_task: int = 60,
    epochs_per_task: int = 6,
    model_name: str = "Qwen/Qwen3-4B",
) -> dict:
    import sys

    for p in ("/root", "/root/core", "/root/benchmarks"):
        if p not in sys.path:
            sys.path.insert(0, p)
    volume.reload()

    suffix = f"_N{train_per_task}" if train_per_task != 60 else ""
    vol_dir = _vol_bench_dir(benchmark_name, model_name)
    vol_dir.mkdir(parents=True, exist_ok=True)
    cached_f = vol_dir / f"continual_{method}{suffix}.json"
    if cached_f.exists():
        return json.loads(cached_f.read_text())

    from run_benchmarks import run_continual_benchmark

    res = run_continual_benchmark(
        benchmark_name=benchmark_name,
        method=method,
        train_per_task=train_per_task,
        epochs_per_task=epochs_per_task,
        device="cuda",
        model_name=model_name,
    )
    cached_f.write_text(json.dumps(res, indent=2) + "\n")
    commit_volume()
    return res


@app.local_entrypoint()
def probe_model(model: str = "Qwen/Qwen3-8B"):
    """Run all-layer representation & prototype routing probes + static bounds on a target Qwen model."""
    results_root = THIS_DIR / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    benchmarks = ["trace_8task", "cl_5task"]

    print(f"=== Launching All-Layer Probes & Static Baselines for {model} in parallel ===")
    jobs = [(b_name, model) for b_name in benchmarks]
    for item in remote_probe_and_static.starmap(jobs):
        b_name = item["benchmark"]
        b_dir = _local_bench_dir(results_root, b_name, model)
        b_dir.mkdir(parents=True, exist_ok=True)
        (b_dir / "layer_probe.json").write_text(json.dumps(item["probe"], indent=2) + "\n")
        (b_dir / "static_baselines.json").write_text(json.dumps(item["static"], indent=2) + "\n")
        rec_router = item["probe"]["recommended_router_layer"]
        emp_router = item["probe"].get("empirical_peak_router_layer", rec_router)
        l_route = item["probe"]["layers"][rec_router]["loo_task_routing_acc_pct"]
        emp_route = item["probe"].get("empirical_peak_routing_acc_pct", l_route)
        base_p = item["static"]["base_zeroshot"]["final_macro_score"]
        teach_p = item["static"]["teacher_icl_upper_bound"]["final_macro_score"]
        print(
            f"[{b_name} | {model}] Base Zero-Shot P={base_p:.2f} | Teacher ICL P={teach_p:.2f} "
            f"| L{rec_router} RouteAcc={l_route:.1f}% (Empirical Peak L{emp_router}={emp_route:.1f}%)"
        )


@app.local_entrypoint()
def run_all():
    results_root = THIS_DIR / "results"
    results_root.mkdir(parents=True, exist_ok=True)

    benchmarks = ["trace_8task", "cl_5task"]
    methods = [
        "seq_sft_full",
        "o_lora",
        "slora_pre",
        "seq_rep_align_naive",
        "seq_rep_align_nullspace",
        "seq_rep_align_neurogenesis",
        "seq_rep_align_nullspace_calibrated",
        "seq_rep_align_neurogenesis_calibrated",
    ]

    print("=== Phase 1: Launching Layer Probes & Static Baselines (Base Zero-Shot & Teacher ICL) in parallel ===")
    for item in remote_probe_and_static.map(benchmarks):
        b_name = item["benchmark"]
        b_dir = results_root / b_name
        b_dir.mkdir(parents=True, exist_ok=True)
        (b_dir / "layer_probe.json").write_text(json.dumps(item["probe"], indent=2) + "\n")
        (b_dir / "static_baselines.json").write_text(json.dumps(item["static"], indent=2) + "\n")
        base_p = item["static"]["base_zeroshot"]["final_macro_score"]
        teach_p = item["static"]["teacher_icl_upper_bound"]["final_macro_score"]
        l20_route = item["probe"]["layers"][20]["loo_task_routing_acc_pct"]
        print(
            f"[{b_name}] Base Zero-Shot P={base_p:.2f} | Teacher ICL P={teach_p:.2f} "
            f"| Layer-20 LOO Prototype Routing Acc={l20_route:.1f}%"
        )

    print("=== Phase 2: Launching 10 Parallel Continual Learning Streams on Modal GPUs (TRACE-8 & CL-5, N=60) ===")
    jobs_n60 = [
        (b_name, m, 60, 6 if b_name == "trace_8task" else 5)
        for b_name in benchmarks
        for m in methods
    ]

    summaries_by_bench: dict[str, list[dict]] = {b: [] for b in benchmarks}
    for res in remote_run_method.starmap(jobs_n60):
        b_name = res["benchmark"]
        m = res["method"]
        b_dir = results_root / b_name
        b_dir.mkdir(parents=True, exist_ok=True)
        (b_dir / f"continual_{m}.json").write_text(json.dumps(res, indent=2) + "\n")
        row = {k: v for k, v in res.items() if k != "stages"}
        summaries_by_bench[b_name].append(row)
        print(
            f"[{b_name:>11} | {m:>28}] D(Acq)={res['acquisition_macro_D']:>5.2f} "
            f"| P(Final)={res['final_macro_score_P']:>5.2f} "
            f"| Forget={res['average_forgetting_F']:>+5.2f} "
            f"| BWT={res['backward_transfer_BWT']:>+5.2f} "
            f"| Gen_KL={res['final_general_control_kl_div']:.4f} "
            f"| RouteAcc={res.get('final_macro_routing_acc')}"
        )

    for b_name, rows in summaries_by_bench.items():
        b_dir = results_root / b_name
        (b_dir / "continual_summary.json").write_text(json.dumps(rows, indent=2) + "\n")

    print("=== Phase 3: Launching Scale-Up Continual Streams on TRACE-8 (N=200 per task, 1600 total) ===")
    scale_methods = [
        "seq_sft_full",
        "o_lora",
        "slora_pre",
        "seq_rep_align_nullspace",
        "seq_rep_align_neurogenesis",
        "seq_rep_align_nullspace_calibrated",
        "seq_rep_align_neurogenesis_calibrated",
    ]
    jobs_n200 = [("trace_8task", m, 200, 3) for m in scale_methods]
    scale_rows = []
    for res in remote_run_method.starmap(jobs_n200):
        m = res["method"]
        b_dir = results_root / "trace_8task"
        (b_dir / f"continual_{m}_N200.json").write_text(json.dumps(res, indent=2) + "\n")
        row = {k: v for k, v in res.items() if k != "stages"}
        scale_rows.append(row)
        print(
            f"[trace_8task N=200 | {m:>36}] D(Acq)={res['acquisition_macro_D']:>5.2f} "
            f"| P(Final)={res['final_macro_score_P']:>5.2f} "
            f"| Forget={res['average_forgetting_F']:>+5.2f} "
            f"| Gen_KL={res['final_general_control_kl_div']:.4f}"
        )

    (results_root / "trace_8task" / "continual_summary_N200.json").write_text(
        json.dumps(scale_rows, indent=2) + "\n"
    )
    print("=== All Overnight Benchmark Suites Completed Successfully ===")


@app.local_entrypoint()
def run_followup():
    """Run all N=60 and N=200 jobs in a single parallel wave (cached ones return immediately)."""
    results_root = THIS_DIR / "results"
    results_root.mkdir(parents=True, exist_ok=True)

    benchmarks = ["trace_8task", "cl_5task"]
    methods_n60 = [
        "seq_sft_full",
        "o_lora",
        "slora_pre",
        "seq_rep_align_naive",
        "seq_rep_align_nullspace",
        "seq_rep_align_neurogenesis",
        "seq_rep_align_nullspace_calibrated",
        "seq_rep_align_neurogenesis_calibrated",
    ]
    methods_n200 = [
        "seq_sft_full",
        "o_lora",
        "slora_pre",
        "seq_rep_align_nullspace",
        "seq_rep_align_neurogenesis",
        "seq_rep_align_nullspace_calibrated",
        "seq_rep_align_neurogenesis_calibrated",
    ]

    all_jobs = [
        (b_name, m, 60, 6 if b_name == "trace_8task" else 5)
        for b_name in benchmarks
        for m in methods_n60
    ] + [
        ("trace_8task", m, 200, 3)
        for m in methods_n200
    ]

    print(f"=== Launching {len(all_jobs)} Continual Learning Jobs Simultaneously on Modal A10G GPUs ===")
    summaries_n60: dict[str, list[dict]] = {b: [] for b in benchmarks}
    summaries_n200: list[dict] = []

    for res in remote_run_method.starmap(all_jobs):
        b_name = res["benchmark"]
        m = res["method"]
        n_val = res["train_per_task"]
        b_dir = results_root / b_name
        b_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"_N{n_val}" if n_val != 60 else ""
        (b_dir / f"continual_{m}{suffix}.json").write_text(json.dumps(res, indent=2) + "\n")
        row = {k: v for k, v in res.items() if k != "stages"}
        if n_val == 60:
            summaries_n60[b_name].append(row)
        else:
            summaries_n200.append(row)
        print(
            f"[{b_name:>11} N={n_val:<3} | {m:>36}] D(Acq)={res['acquisition_macro_D']:>5.2f} "
            f"| P(Final)={res['final_macro_score_P']:>5.2f} "
            f"| Forget={res['average_forgetting_F']:>+5.2f} "
            f"| BWT={res['backward_transfer_BWT']:>+5.2f} "
            f"| Gen_KL={res['final_general_control_kl_div']:.4f} "
            f"| RouteAcc={res.get('final_macro_routing_acc')}"
        )

    for b_name, rows in summaries_n60.items():
        (results_root / b_name / "continual_summary.json").write_text(json.dumps(rows, indent=2) + "\n")

    (results_root / "trace_8task" / "continual_summary_N200.json").write_text(
        json.dumps(summaries_n200, indent=2) + "\n"
    )
    print("=== Follow-Up SOTA Experiments Completed Successfully ===")


@app.local_entrypoint()
def run_model(model: str = "Qwen/Qwen3-8B"):
    """Run continual streams (and any remaining static bounds) for a target Qwen model in parallel."""
    results_root = THIS_DIR / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    benchmarks = ["trace_8task", "cl_5task"]

    methods = [
        "seq_sft_full",
        "o_lora",
        "slora_pre",
        "seq_rep_align_nullspace",
        "seq_rep_align_neurogenesis",
        "seq_rep_align_neurogenesis_calibrated",
    ]
    jobs = [
        (b_name, m, 60, 6 if b_name == "trace_8task" else 5, model)
        for b_name in benchmarks
        for m in methods
    ]
    print(f"=== Launching {len(jobs)} Continual Streams + Static Bounds for {model} on Modal {GPU} GPUs ===")
    probe_handles = [remote_probe_and_static.spawn(b_name, model) for b_name in benchmarks]

    summaries_by_bench: dict[str, list[dict]] = {b: [] for b in benchmarks}
    for res in remote_run_method.starmap(jobs):
        b_name = res["benchmark"]
        m = res["method"]
        b_dir = _local_bench_dir(results_root, b_name, model)
        b_dir.mkdir(parents=True, exist_ok=True)
        (b_dir / f"continual_{m}.json").write_text(json.dumps(res, indent=2) + "\n")
        row = {k: v for k, v in res.items() if k != "stages"}
        summaries_by_bench[b_name].append(row)
        print(
            f"[{b_name:>11} | {m:>36}] D(Acq)={res['acquisition_macro_D']:>5.2f} "
            f"| P(Final)={res['final_macro_score_P']:>5.2f} "
            f"| Forget={res['average_forgetting_F']:>+5.2f} "
            f"| Gen_KL={res['final_general_control_kl_div']:.4f} "
            f"| RouteAcc={res.get('final_macro_routing_acc')}"
        )

    for b_name, rows in summaries_by_bench.items():
        b_dir = _local_bench_dir(results_root, b_name, model)
        (b_dir / "continual_summary.json").write_text(json.dumps(rows, indent=2) + "\n")

    for h in probe_handles:
        item = h.get()
        b_name = item["benchmark"]
        b_dir = _local_bench_dir(results_root, b_name, model)
        b_dir.mkdir(parents=True, exist_ok=True)
        (b_dir / "layer_probe.json").write_text(json.dumps(item["probe"], indent=2) + "\n")
        (b_dir / "static_baselines.json").write_text(json.dumps(item["static"], indent=2) + "\n")
        base_p = item["static"]["base_zeroshot"]["final_macro_score"]
        teach_p = item["static"]["teacher_icl_upper_bound"]["final_macro_score"]
        print(f"[{b_name} | {model}] Static Bounds: Base Zero-Shot P={base_p:.2f} | Teacher ICL P={teach_p:.2f}")


@app.function(
    gpu=GPU,
    volumes={VOLUME_PATH: volume},
    timeout=60 * 120,
    retries=modal.Retries(max_retries=2, initial_delay=1.0),
)
def remote_run_cls_sleep(
    benchmark_name: str,
    model_name: str = "Qwen/Qwen3-4B",
    train_per_task: int = 60,
    epochs_per_task: int = 6,
    sleep_epochs: int = 5,
    replay_per_task: int = 12,
) -> dict:
    import os
    import sys

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for p in ("/root", "/root/core", "/root/benchmarks"):
        if p not in sys.path:
            sys.path.insert(0, p)
    volume.reload()

    vol_dir = _vol_bench_dir(benchmark_name, model_name)
    vol_dir.mkdir(parents=True, exist_ok=True)
    out_f = vol_dir / "cls_sleep_consolidation_cutoff.json"
    if out_f.exists():
        return json.loads(out_f.read_text())

    from run_benchmarks import run_cls_sleep_consolidation

    res = run_cls_sleep_consolidation(
        benchmark_name=benchmark_name,
        train_per_task=train_per_task,
        epochs_per_task=epochs_per_task,
        sleep_epochs=sleep_epochs,
        replay_per_task=replay_per_task,
        device="cuda",
        model_name=model_name,
    )
    out_f.write_text(json.dumps(res, indent=2) + "\n")
    commit_volume()
    return res


@app.local_entrypoint()
def run_cls_sleep(model: str = "Qwen/Qwen3-4B"):
    """Run Complementary Learning Systems (CLS) Wake -> Sleep Branch Consolidation on TRACE-8 and CL-5."""
    results_root = THIS_DIR / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    models = (
        ["Qwen/Qwen3-8B", "Qwen/Qwen3-14B", "Qwen/Qwen3-32B"]
        if model.lower() == "all"
        else [model]
    )
    benchmarks = ["trace_8task", "cl_5task"]
    jobs = [
        (b_name, m_name, 60, 6 if b_name == "trace_8task" else 5, 5, 12)
        for m_name in models
        for b_name in benchmarks
    ]
    print(f"=== Launching {len(jobs)} CLS Smart-Cutoff + Periodic Sleep Jobs on Modal {GPU} GPUs ===")
    for res in remote_run_cls_sleep.starmap(jobs):
        b_name = res["benchmark"]
        m_name = res["model"]
        b_dir = _local_bench_dir(results_root, b_name, m_name)
        b_dir.mkdir(parents=True, exist_ok=True)
        (b_dir / "cls_sleep_consolidation_cutoff.json").write_text(json.dumps(res, indent=2) + "\n")
        w_p = res["wake_pre_sleep_neurogenesis_calibrated"]["final_macro_score_P"]
        p_1a_2a = res["sleep_1a_pure_midlayer_2a_many_to_one"]["final_macro_score_P"]
        p_1a_2b = res["sleep_1a_pure_midlayer_2b_merged_centroids"]["final_macro_score_P"]
        p_1b_2a = res["sleep_1b_split_cortex_readout_2a_many_to_one"]["final_macro_score_P"]
        p_1b_2b = res["sleep_1b_split_cortex_readout_2b_merged_centroids"]["final_macro_score_P"]
        p_per_1a = res["periodic_2cycle_sleep_1a_2a"]["final_macro_score_P"]
        p_per_1b = res["periodic_2cycle_sleep_1b_2a"]["final_macro_score_P"]
        print(
            f"[{b_name} | {m_name}] Wake ({res['num_tasks_T']} branches) P={w_p:.2f} "
            f"-> Smart-Cutoff Sleep ({res['num_clusters_K']} piles): "
            f"1A+2A={p_1a_2a:.2f} | 1A+2B={p_1a_2b:.2f} | 1B+2A={p_1b_2a:.2f} | 1B+2B={p_1b_2b:.2f} "
            f"| Periodic 2-Cycle (1A={p_per_1a:.2f}, 1B={p_per_1b:.2f})"
        )

