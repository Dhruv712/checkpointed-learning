"""Modal Parallel GPU Orchestrator for Milestone 1 (Exp 1 & Exp 2 on Qwen3-4B)."""

import json
from pathlib import Path

import modal

APP_NAME = "analytical-consolidation-milestone1"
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
    timeout=60 * 30,
    retries=modal.Retries(max_retries=2, initial_delay=1.0),
)
def remote_run_milestone1_shard(exp_kind: str, shard_key: str, force_recompute: bool = False) -> dict:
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
    vol_dir = Path(VOLUME_PATH) / "milestone1_shards"
    vol_dir.mkdir(parents=True, exist_ok=True)
    cache_file = vol_dir / f"{exp_kind}_{shard_key}.json"
    if cache_file.exists() and not force_recompute:
        return {"exp_kind": exp_kind, "shard_key": shard_key, "data": json.loads(cache_file.read_text())}

    from core.runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed

    set_seed(42)
    device = pick_device()
    model_name = "Qwen/Qwen3-4B"
    tokenizer = load_tokenizer(model_name)
    model = load_causal_lm(model_name, device, pick_dtype(device))
    model.eval()

    if exp_kind == "exp1":
        from exp1_causal_sufficiency import run_exp1_single_testbed

        res = run_exp1_single_testbed(model, tokenizer, shard_key)
    elif exp_kind == "exp2":
        from exp2_local_linearity import run_exp2_single_testbed

        res = run_exp2_single_testbed(model, tokenizer, shard_key)
    else:
        raise ValueError(f"Unknown exp_kind: {exp_kind!r}")

    cache_file.write_text(json.dumps(res, indent=2) + "\n")
    _commit_volume()
    return {"exp_kind": exp_kind, "shard_key": shard_key, "data": res}


CRYO_SCENARIOS = [
    "s1_microwave_nodes",
    "s2_cpa_loading_protocol",
    "s3_high_pressure",
    "s4_neural_momentum",
    "s5_cooling_vs_warming",
]

T_GRID = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.00, 1.25]


def _merge_exp1_shards_local(shards: list[dict], dataset_label: str) -> dict:
    total_n = sum(s["num_examples"] for s in shards)
    base_score = round(sum(s["base_score"] * s["num_examples"] for s in shards) / total_n, 2)
    teacher_score = round(sum(s["teacher_score_non_hindsight"] * s["num_examples"] for s in shards) / total_n, 2)
    teacher_gap = round(teacher_score - base_score, 2)

    def _merge_stat_block(blocks: list[tuple[dict, int]]) -> dict:
        m_score = round(sum(b["mean_score"] * w for b, w in blocks) / total_n, 2)
        m_nll = round(sum(b["mean_target_nll"] * w for b, w in blocks) / total_n, 4)
        m_kl1 = round(sum(b["mean_first_token_kl_to_teacher"] * w for b, w in blocks) / total_n, 4)
        m_klm = round(sum(b["mean_answer_kl_to_teacher"] * w for b, w in blocks) / total_n, 4)
        m_top1 = round(sum(b["mean_first_token_top1_agreement_pct"] * w for b, w in blocks) / total_n, 2)
        rec = round(100.0 * (m_score - base_score) / teacher_gap, 2) if teacher_gap > 1.0 else None
        return {
            "mean_score": m_score,
            "mean_target_nll": m_nll,
            "mean_first_token_kl_to_teacher": m_kl1,
            "mean_answer_kl_to_teacher": m_klm,
            "mean_first_token_top1_agreement_pct": m_top1,
            "teacher_gap_recovery_pct": rec,
        }

    controls = {}
    for c_key in shards[0]["controls"]:
        controls[c_key] = _merge_stat_block([(s["controls"][c_key], s["num_examples"]) for s in shards])

    grid = {}
    for l_key in shards[0]["layer_span_grid"]:
        grid[l_key] = {}
        for sp_key in shards[0]["layer_span_grid"][l_key]:
            grid[l_key][sp_key] = _merge_stat_block(
                [(s["layer_span_grid"][l_key][sp_key], s["num_examples"]) for s in shards]
            )

    mech = {}
    for m_key in shards[0]["mechanistic_diagnostics"]:
        mech[m_key] = _merge_stat_block([(s["mechanistic_diagnostics"][m_key], s["num_examples"]) for s in shards])

    return {
        "dataset": dataset_label,
        "num_examples": total_n,
        "base_score": base_score,
        "teacher_score_non_hindsight": teacher_score,
        "teacher_over_base_gap": teacher_gap,
        "controls": controls,
        "layer_span_grid": grid,
        "mechanistic_diagnostics": mech,
        "per_principle_breakdown": {
            s["dataset"]: {
                "base_score": s["base_score"],
                "teacher_score": s["teacher_score_non_hindsight"],
                "L20_all_question_score": s["layer_span_grid"]["L20"]["all_question"]["mean_score"],
                "L20_all_question_recovery_pct": s["layer_span_grid"]["L20"]["all_question"]["teacher_gap_recovery_pct"],
            }
            for s in shards
        },
    }


@app.local_entrypoint()
def main(force: bool = False):
    results_dir = THIS_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        *[("exp1", f"cryo_sc_{sc}", True) for sc in CRYO_SCENARIOS],
        ("exp1", "cl5_agnews", force),
        ("exp1", "trace_numglue_cm", force),
        ("exp1", "trace_c_stance_negative_control", force),
        ("exp2", "cryo_all_5principles", True),
        ("exp2", "cl5_agnews", force),
    ]

    print(f"=== Launching {len(jobs)} Milestone 1 Shards in Parallel on Modal {GPU} GPUs ===")
    exp1_shards: dict[str, dict] = {}
    exp2_shards: dict[str, dict] = {}

    for item in remote_run_milestone1_shard.starmap(jobs):
        kind = item["exp_kind"]
        key = item["shard_key"]
        data = item["data"]
        if kind == "exp1":
            exp1_shards[key] = data
            l20_q = data["layer_span_grid"]["L20"]["all_question"]
            print(
                f"[Exp 1 | {key:>31}] Base={data['base_score']:>5.2f} | Teacher={data['teacher_score_non_hindsight']:>5.2f} "
                f"| L20(all_q)={l20_q['mean_score']:>5.2f} (Recovery={l20_q.get('teacher_gap_recovery_pct')}%)"
            )
        else:
            exp2_shards[key] = data
            t1_l20 = data["layer_scan_all_question"]["L20"]["trajectory"]["1.0"]
            print(
                f"[Exp 2 | {key:>31}] L20(t=1.0) LogitCos={t1_l20['logit_delta_cosine']:.4f} "
                f"| RelL2Err={t1_l20['relative_l2_error']:.4f} | KL={t1_l20['kl_actual_vs_linear']:.4f}"
            )

    cryo_shard_list = [exp1_shards[f"cryo_sc_{sc}"] for sc in CRYO_SCENARIOS]
    cryo_all_merged = _merge_exp1_shards_local(
        cryo_shard_list, "Cryo All 5 Physical Principles (10 Held-Out Questions)"
    )

    exp1_full = {
        "experiment": "exp1_causal_sufficiency",
        "model": "Qwen/Qwen3-4B",
        "hook_specification": (
            "Post-transformer-block residual stream (output of model.model.layers[l_idx], after both "
            "self-attention and MLP residual additions, identical to output_hidden_states[l_idx + 1]). "
            "Submodule diagnostics at L20 additionally patch self_attn.o_proj vs mlp.down_proj outputs directly."
        ),
        "testbeds": {
            "cryo_s2_cpa_protocol": exp1_shards["cryo_sc_s2_cpa_loading_protocol"],
            "cryo_all_5principles": cryo_all_merged,
            "cl5_agnews": exp1_shards["cl5_agnews"],
            "trace_numglue_cm": exp1_shards["trace_numglue_cm"],
            "trace_c_stance_negative_control": exp1_shards["trace_c_stance_negative_control"],
        },
    }

    # Enrich Exp 2 joint tables with Exp 1 recovery numbers
    for tb_key in ["cryo_all_5principles", "cl5_agnews"]:
        e1_grid = exp1_full["testbeds"][tb_key]["layer_span_grid"]
        for row in exp2_shards[tb_key]["joint_causal_recovery_vs_linearity"]:
            l_idx = row["layer"]
            cell = e1_grid.get(f"L{l_idx}", {}).get("all_question", {})
            row["exp1_all_question_score"] = cell.get("mean_score")
            row["exp1_teacher_gap_recovery_pct"] = cell.get("teacher_gap_recovery_pct")

    exp2_full = {
        "experiment": "exp2_local_linearity",
        "model": "Qwen/Qwen3-4B",
        "dtype": "float32",
        "t_grid": T_GRID,
        "testbeds": exp2_shards,
    }

    (results_dir / "exp1_causal_sufficiency.json").write_text(json.dumps(exp1_full, indent=2) + "\n")
    (results_dir / "exp2_local_linearity.json").write_text(json.dumps(exp2_full, indent=2) + "\n")
    print("=== Milestone 1 Completed & Saved to analytical-consolidation/results/ ===")
