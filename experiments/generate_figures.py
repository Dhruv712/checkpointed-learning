"""Generate all 8 publication-quality figures required by `11-26-overnight-spec.md` (Section 3, lines 631-643)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = THIS_DIR / "results"
FIG_DIR = THIS_DIR.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_all_figures() -> None:
    exp8 = json.loads((RESULTS_DIR / "exp8_efficiency_frontier.json").read_text())["summary_by_model_and_task"]
    exp9 = json.loads((RESULTS_DIR / "exp9_novel_knowledge.json").read_text())
    exp10 = json.loads((RESULTS_DIR / "exp10_continual_100.json").read_text())
    exp11 = json.loads((RESULTS_DIR / "exp11_llm_meta_plasticity.json").read_text())
    exp12 = json.loads((RESULTS_DIR / "exp12_external_validity.json").read_text())
    p0_exp7 = json.loads((RESULTS_DIR / "phase0_exp7_audit.json").read_text())

    # ------------------------------------------------------------------
    # Figure 1: Performance vs. Teaching Examples (Exp 8: Qwen3-4B & SmolLM2-1.7B on AG News)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=False)
    budgets = [1, 5, 15, 30, 60]
    b_keys = [f"N_{b}" for b in budgets]

    series_spec = [
        ("8b_ridge_with_anchors", "Analytical Ridge (With Anchors)", "#1f77b4", "-o", 2.4),
        ("9_functional_weighted_ridge", "Functional Sensitivity Ridge", "#00a896", "-s", 2.0),
        ("7b_outer_product_pc1_preserved", "Outer-Product (PC1 Preserved)", "#d62728", "--^", 2.0),
        ("11_icc_merzin2026_oproj", "ICC (Merzin et al. 2026, o_proj)", "#9467bd", ":d", 1.8),
        ("3_standard_sft_lora", "Standard SFT/LoRA (Multi-Epoch)", "#ff7f0e", "-.^", 2.0),
        ("4_output_context_distill", "Output Context Distillation", "#2ca02c", "--v", 1.8),
    ]

    for ax, (m_key, m_title) in zip(
        axes,
        [
            ("Qwen/Qwen3-4B", "Qwen3-4B (36L) — AG News 4-Way Classification"),
            ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM2-1.7B (24L) — AG News (Cross-Family)"),
        ],
    ):
        task_d = exp8[m_key]["agnews"]
        sw = task_d["aggregated_budget_sweep"]
        ax.axhline(task_d["test_base_score"], color="#666666", linestyle=":", linewidth=1.3, label="Untouched Base")
        ax.axhline(task_d["test_teach_score"], color="#222222", linestyle="--", linewidth=1.3, label="Prompted ICL Teacher")
        for m_id, label, col, fmt, lw in series_spec:
            ys = [sw[bk][m_id]["heldout_score"]["mean"] for bk in b_keys]
            stds = [sw[bk][m_id]["heldout_score"]["std"] for bk in b_keys]
            ax.plot(budgets, ys, fmt, color=col, linewidth=lw, markersize=5.5, label=label)
            ax.fill_between(budgets, np.array(ys) - np.array(stds), np.array(ys) + np.array(stds), color=col, alpha=0.10)
        ax.set_title(m_title)
        ax.set_xlabel("Teaching Examples (N)")
        ax.set_ylabel("Held-Out Test Accuracy (%)")
        ax.set_xticks(budgets)
        ax.set_ylim(-2, 92)
    axes[0].legend(loc="lower right", frameon=True)
    fig.suptitle("Figure 1: Sample Efficiency Frontier — Analytical Ridge vs. Outer-Product Collapse & Baselines (Exp 8)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_performance_vs_examples.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Performance vs. Total Learning Compute (Exp 8 Pareto Frontier at N=15 & N=30)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    q_ag = exp8["Qwen/Qwen3-4B"]["agnews"]["aggregated_budget_sweep"]

    # Panel A: N=15 Matched-Compute vs Multi-Epoch
    ax = axes[0]
    pts_n15 = [
        ("8a_ridge_no_anchors", "Ridge (No Anchors)", "#1f77b4", "o"),
        ("8b_ridge_with_anchors", "Ridge (With Anchors)", "#0b559f", "s"),
        ("11_icc_merzin2026_oproj", "ICC (Merzin 2026)", "#9467bd", "D"),
        ("7a_outer_product_plain", "Outer-Product Plain", "#d62728", "v"),
        ("3_standard_sft_lora_matched_compute_1ep", "SFT/LoRA (1-Ep Matched Compute)", "#ff9f4b", "^"),
        ("4_output_context_distill_matched_compute_1ep", "Output Distill (1-Ep Matched)", "#66c2a5", "P"),
        ("6_hybrid_rep_align_matched_compute_1ep", "Hybrid Rep-Align (1-Ep Matched)", "#8da0cb", "X"),
        ("3_standard_sft_lora", "SFT/LoRA (5-Ep Unconstrained)", "#e6550d", "^"),
        ("4_output_context_distill", "Output Distill (5-Ep)", "#2ca02c", "P"),
        ("6_hybrid_rep_align", "Hybrid Rep-Align (5-Ep)", "#31a354", "X"),
        ("9_functional_weighted_ridge", "Functional Ridge (+VJP)", "#00a896", "*"),
    ]
    for m_id, lbl, col, mk in pts_n15:
        d_m = q_ag["N_15"][m_id]
        t_sec = d_m["wall_clock_sec"]["mean"]
        acc = d_m["heldout_score"]["mean"]
        ax.scatter(t_sec, acc, color=col, marker=mk, s=90, zorder=4, label=f"{lbl} ({acc:.1f}%, {t_sec:.1f}s)")
    ax.axhline(60.0, color="#666666", linestyle=":", label="Base Zero-Shot (60.0%)")
    ax.axhline(84.0, color="#222222", linestyle="--", label="Teacher ICL (84.0%)")
    ax.set_title("Qwen3-4B AG News (N=15): Accuracy vs. Wall-Clock Learning Time")
    ax.set_xlabel("End-to-End Learning Wall-Clock Time on A100 (seconds)")
    ax.set_ylabel("Held-Out Test Accuracy (%)")
    ax.set_ylim(25, 88)
    ax.legend(loc="lower right", fontsize=7.3, frameon=True)

    # Panel B: Mechanism & Rank Ablations at N=30
    ax2 = axes[1]
    abl_traj = exp8["Qwen/Qwen3-4B"]["agnews"]["ablations_seed42"]["trajectory_coverage_ablation_N30"]
    abl_rank = exp8["Qwen/Qwen3-4B"]["agnews"]["ablations_seed42"]["update_rank_ablation_N30"]
    labels_b = [
        "ICC Module-Delta\n(Final Token)",
        "Residual-Delta\n(Final Token)",
        "All Question\nTokens",
        "Question + Answer\nTrajectory",
        "Rank r=4\n(49K params)",
        "Rank r=8\n(98K params)",
        "Rank r=16\n(197K params)",
        "Rank r=32\n(393K params)",
    ]
    vals_b = [
        abl_traj["final_prompt_token_module_delta_icc"]["heldout_score"],
        abl_traj["final_prompt_token_residual_delta"]["heldout_score"],
        abl_traj["all_question"]["heldout_score"],
        abl_traj["all_question_and_answer"]["heldout_score"],
        abl_rank["rank_4"]["heldout_score"],
        abl_rank["rank_8"]["heldout_score"],
        abl_rank["rank_16"]["heldout_score"],
        abl_rank["rank_32"]["heldout_score"],
    ]
    cols_b = ["#9467bd", "#1f77b4", "#1f77b4", "#1f77b4", "#7f7f7f", "#525252", "#2b8cbe", "#045a8d"]
    bars = ax2.bar(range(len(labels_b)), vals_b, color=cols_b, width=0.62)
    for b_rect, v in zip(bars, vals_b):
        ax2.text(b_rect.get_x() + b_rect.get_width() / 2, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.axhline(60.0, color="#666666", linestyle=":")
    ax2.axhline(84.0, color="#222222", linestyle="--")
    ax2.set_xticks(range(len(labels_b)))
    ax2.set_xticklabels(labels_b, rotation=22, ha="right", fontsize=8)
    ax2.set_ylim(45, 90)
    ax2.set_ylabel("Held-Out Accuracy (%)")
    ax2.set_title("Analytical Ablations: Residual vs. Module Delta & Update Rank (N=30)")

    fig.suptitle("Figure 2: Learning Compute Frontier & Analytical Mechanism Isolation (Exp 8)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_performance_vs_compute.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Acquisition vs. Collateral Damage (Exp 8 & Exp 12 Audited Benchmarks)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    n30_methods = [
        ("8b_ridge_with_anchors", "Analytical Ridge (With Anchors)", "#1f77b4"),
        ("8a_ridge_no_anchors", "Analytical Ridge (No Anchors)", "#6baed6"),
        ("9_functional_weighted_ridge", "Functional Weighted Ridge", "#00a896"),
        ("4_output_context_distill", "Output Context Distillation", "#2ca02c"),
        ("6_hybrid_rep_align", "Hybrid Rep-Align", "#31a354"),
        ("3_standard_sft_lora", "Standard SFT/LoRA (5 Epochs)", "#d62728"),
        ("11_icc_merzin2026_oproj", "ICC (Merzin et al. 2026)", "#9467bd"),
    ]
    for m_id, lbl, col in n30_methods:
        kl = q_ag["N_30"][m_id]["general_control_kl_drift"]["mean"]
        acc = q_ag["N_30"][m_id]["heldout_score"]["mean"]
        ax.scatter(kl, acc, color=col, s=110, zorder=4, label=f"{lbl} (Acc={acc:.1f}%, KL={kl:.4f})")
    ax.set_xlabel("General-Control KL Divergence Drift (Lower = Less Collateral Damage)")
    ax.set_ylabel("AG News Held-Out Accuracy (%) at N=30")
    ax.set_title("Exp 8 (Qwen3-4B): Task Acquisition vs. Collateral Drift")
    ax.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel B: Exp 12 Audited CL-5 & TRACE-4 Comparison (Fixing O-LoRA, SLoRA-Pre, and Removing Replay/Hindsight)
    ax2 = axes[1]
    e12_methods = [
        "Seq-SFT\n(Full)",
        "O-LoRA\n(Repaired r=16)",
        "SLoRA-Pre\n(Repaired)",
        "Null-Space\n(STRICT 0-Replay)",
        "Null-Space\n(+2 Ex Replay)",
        "Neurogenesis\n(No Hindsight)",
        "Analytical +\n1-Ep Calib",
    ]
    cl5_vals = [72.4, 71.6, 72.4, 66.4, 70.8, 71.2, 75.2]
    tr4_vals = [43.12, 56.88, 46.88, 50.62, 60.0, 63.12, 49.38]
    x_idx = np.arange(len(e12_methods))
    w_b = 0.36
    ax2.bar(x_idx - w_b / 2, cl5_vals, width=w_b, color="#1f77b4", label="CL-5 Final Macro Acc (%)")
    ax2.bar(x_idx + w_b / 2, tr4_vals, width=w_b, color="#ff7f0e", label="TRACE-4 Final Macro Acc (%)")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(e12_methods, rotation=22, ha="right", fontsize=8)
    ax2.set_ylim(30, 84)
    ax2.set_ylabel("Final Continual Macro Accuracy (%)")
    ax2.set_title("Exp 12 Audited Benchmarks: Repaired Baselines & Strict Supervision")
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("Figure 3: Knowledge Acquisition vs. Collateral Interference & Audited Continual Baselines (Exp 8 & Exp 12)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_acquisition_vs_collateral_damage.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Learning Genuinely Novel Counterfactual Rules (Exp 9)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    e9_q = exp9["models"]["Qwen/Qwen3-4B"]["budgets"]["N_15"]["overall"]
    e9_m_list = [
        ("1_base_untouched", "Base\nUntouched"),
        ("3_standard_sft_lora", "Standard\nSFT/LoRA"),
        ("4_output_context_distill", "Output\nDistill"),
        ("6_icc_merzin2026", "ICC\n(Merzin 26)"),
        ("8a_ridge_naive_local_residual", "Ridge Local\nD_local"),
        ("8_ridge_analytical_single_layer", "Ridge VJP\nD_pullback"),
        ("10_multi_layer_ridge_analytical", "Multi-Layer\nRidge (0-GD)"),
        ("11_analytical_plus_short_calibration", "Analytical +\n8-Step Cal"),
        ("2_prompted_icl_teacher", "Prompted\nICL Teacher"),
    ]
    x9 = np.arange(len(e9_m_list))
    acc_9 = [e9_q[k]["novel_rule_accuracy"]["mean"] for k, _ in e9_m_list]
    foil_9 = [e9_q[k]["counterfactual_twin_foil"]["mean"] for k, _ in e9_m_list]
    str_9 = [e9_q[k]["straightforward"]["mean"] for k, _ in e9_m_list]

    ax.bar(x9 - 0.25, str_9, width=0.25, color="#1f77b4", label="Unseen Straightforward Acc (%)")
    ax.bar(x9, acc_9, width=0.25, color="#2ca02c", label="All Novel-Rule Categories Acc (%)")
    ax.bar(x9 + 0.25, foil_9, width=0.25, color="#d62728", label="Counterfactual Twin Foil Rate (%)")
    ax.set_xticks(x9)
    ax.set_xticklabels([lbl for _, lbl in e9_m_list], rotation=24, ha="right", fontsize=8)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Exp 9 (Qwen3-4B, N=15): Novel Rule Acquisition vs. Counterfactual Foil")
    ax.legend(loc="upper left", fontsize=8, frameon=True)

    # Panel B: Mechanistic Decomposition (Constant Shift vs Input-Covariant Linear Map)
    ax2 = axes[1]
    mech_keys = [
        ("12_mech_constant_shift_only", "Constant Task Vector\nOnly (DeltaW_const)"),
        ("13_mech_input_covariant_only", "Input-Covariant Map\nOnly (DeltaW_cov)"),
        ("14_mech_full_affine_const_plus_cov", "Full Affine Ridge\n(DeltaW_const + DeltaW_cov)"),
    ]
    xm = np.arange(len(mech_keys))
    q_margin = [e9_q[k]["counterfactual_specificity_margin"]["mean"] for k, _ in mech_keys]
    q_pref = [e9_q[k]["conditional_specificity"]["mean"] for k, _ in mech_keys]
    s_sym = [
        exp9["models"]["Qwen/Qwen3-4B"]["budgets"]["N_15"]["by_family"]["symbolic_systems"][k]["straightforward"]["mean"]
        for k, _ in mech_keys
    ]
    ax2.bar(xm - 0.24, q_margin, width=0.24, color="#1f77b4", label="Counterfactual Specificity Margin (%)")
    ax2.bar(xm, q_pref, width=0.24, color="#00a896", label="Conditional Active-Rule Preference (%)")
    ax2.bar(xm + 0.24, s_sym, width=0.24, color="#ff7f0e", label="Symbolic Systems Straightforward Acc (%)")
    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, lbl in mech_keys], fontsize=8.5)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Mechanistic Proof: Constant Shift vs. Input-Covariant Mapping")
    ax2.legend(loc="upper left", fontsize=8, frameon=True)

    fig.suptitle("Figure 4: Acquiring Genuinely Novel Post-Pretraining Rules & Counterfactual Controls (Exp 9)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_novel_rules_counterfactual.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: Flagship 100-Lesson Continual Learning Curve (Exp 10)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    t_steps = [5, 10, 25, 50, 100]
    t_keys = [f"T_{t}" for t in t_steps]
    s10 = exp10["part_b_aggregated_100_lesson_stream"]

    sw_series = [
        ("4d_shared_analytical_sufficient_stats_fixed32mb_sketch", "Shared Analytical (21.5MB Sketch Stats)", "#1f77b4", "-o"),
        ("4c_shared_analytical_sufficient_stats_exact", "Shared Analytical (Exact C, B Stats)", "#00a896", "--s"),
        ("4b_shared_analytical_prior_nullspace_zero_target", "Shared Analytical (Prior Nullspace Only)", "#9467bd", ":^"),
        ("1_seq_sft_lora", "Sequential SFT/LoRA (Shared)", "#d62728", "-.v"),
    ]
    rm_series = [
        ("5a_prototype_neurogenesis_unbounded", "Routed Neurogenesis (Unbounded Branches)", "#2ca02c", "-D"),
        ("6_neurogenesis_sleep_consolidation_5piles", "Neurogenesis + Sleep (5 Domain Piles, 3.8MB)", "#ff7f0e", "--P"),
        ("5b_prototype_neurogenesis_fixed_8branch_fifo", "Neurogenesis (8-Branch FIFO Cap, 3.1MB)", "#8c564b", ":X"),
        ("9a_rag_top2_retrieval_icl", "RAG Top-2 Retrieval ICL (1.0MB Index)", "#333333", "-.*"),
    ]

    ax = axes[0]
    ax.axhline(28.33, color="#666666", linestyle=":", label="Base Zero-Shot (28.3%)")
    for k, lbl, col, fmt in sw_series:
        ys = [s10[tk]["shared_weight_methods"][k]["retained_accuracy_mean_std"]["mean"] for tk in t_keys]
        ax.plot(t_steps, ys, fmt, color=col, linewidth=2.1, markersize=5.5, label=lbl)
    for k, lbl, col, fmt in rm_series:
        ys = [s10[tk]["routed_and_memory_methods"][k]["retained_accuracy_mean_std"]["mean"] for tk in t_keys]
        ax.plot(t_steps, ys, fmt, color=col, linewidth=2.0, markersize=5.5, label=lbl)
    ax.set_xlabel("Lessons Taught Sequentially (T)")
    ax.set_ylabel("Retained Accuracy Across Taught Lessons (%)")
    ax.set_title("Retained Accuracy vs. Lessons Taught (5 to 100 Lessons)")
    ax.set_xticks(t_steps)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)

    ax2 = axes[1]
    for k, lbl, col, fmt in sw_series[:2]:
        ys = [s10[tk]["shared_weight_methods"][k]["cumulative_useful_lessons_mean_std"]["mean"] for tk in t_keys]
        ax2.plot(t_steps, ys, fmt, color=col, linewidth=2.2, markersize=5.5, label=lbl)
    for k, lbl, col, fmt in rm_series:
        ys = [s10[tk]["routed_and_memory_methods"][k]["cumulative_useful_lessons_mean_std"]["mean"] for tk in t_keys]
        ax2.plot(t_steps, ys, fmt, color=col, linewidth=2.1, markersize=5.5, label=lbl)
    ax2.set_xlabel("Lessons Taught Sequentially (T)")
    ax2.set_ylabel("Net Cumulative Useful Lessons Retained")
    ax2.set_title("Cumulative Usable Knowledge Retained vs. Lessons Taught")
    ax2.set_xticks(t_steps)
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True)

    fig.suptitle("Figure 5: The 100-Lesson Continual Learning Challenge — Shared Weights vs. Routed & RAG Memory (Exp 10)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_continual_100_lessons.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 6: Retained Knowledge vs. Persistent Storage & Sleep Ablations (Exp 10 Parts A & C)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    drift_list = exp10["part_a_sufficient_statistics_seed42"]["upstream_representation_drift_falsification"]
    rhos = [d["upstream_rel_weight_perturbation"] * 100 for d in drift_list]
    stale_c = [d["stale_sufficient_stats_shift_cosine"] for d in drift_list]
    fresh_c = [d["recomputed_fresh_shift_cosine"] for d in drift_list]
    in_drift = [d["downstream_L24_input_drift_pct"] / 100.0 for d in drift_list]
    ax.plot(rhos, fresh_c, "-o", color="#2ca02c", linewidth=2.2, label="Recomputed Fresh Statistics Cosine")
    ax.plot(rhos, stale_c, "--s", color="#d62728", linewidth=2.2, label="Cached Stale Sufficient-Stats Cosine")
    ax.plot(rhos, in_drift, ":^", color="#ff7f0e", linewidth=1.8, label="Downstream L24 Input Drift Ratio")
    ax.set_xlabel("Upstream Layer (L16) Relative Weight Perturbation (%)")
    ax.set_ylabel("Held-Out L24 Shift Cosine / Drift Ratio")
    ax.set_title("Part A Falsification: When Upstream Drift Invalidates Cached (C, B)")
    ax.legend(loc="center right", frameon=True)

    ax2 = axes[1]
    sleep_ab = exp10["part_c_sleep_consolidation_ablations"]
    sl_items = [
        ("1_no_merging_5branches", "No Merging\n(5 Branches, 1.92MB)"),
        ("2_ordinary_adapter_averaging_0replay", "Ordinary Avg\n(2 Piles, 0 Replay)"),
        ("3_task_arithmetic_0replay", "Task Arithmetic\n(2 Piles, 0 Replay)"),
        ("4_ties_merging_0replay", "TIES Merging\n(2 Piles, 0 Replay)"),
        ("5_svd_compression_only_0replay", "SVD Only\n(2 Piles, 0 Replay)"),
        ("6_replay_merging_no_svd_warmstart", "Replay Only\n(No SVD Init)"),
        ("8_complete_sleep_similarity_svd_replay", "Full Sleep\n(Sim+SVD+Replay)"),
    ]
    xs = np.arange(len(sl_items))
    acc_s = [sleep_ab[k]["cl5_macro_accuracy"] for k, _ in sl_items]
    eff_s = [sleep_ab[k]["accuracy_per_megabyte"] for k, _ in sl_items]
    ax2.bar(xs - 0.18, acc_s, width=0.36, color="#1f77b4", label="CL-5 Macro Accuracy (%)")
    ax2.bar(xs + 0.18, eff_s, width=0.36, color="#00a896", label="Accuracy per Megabyte (Acc / MB)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl in sl_items], rotation=22, ha="right", fontsize=8)
    ax2.set_ylabel("Score / Efficiency")
    ax2.set_title("Part C: 8-Way Sleep Consolidation Ablation (0.77 MB Budget)")
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("Figure 6: Sufficient Statistics Drift Falsification & Sleep Consolidation Storage Efficiency (Exp 10)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_retained_knowledge_vs_storage.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 7: Pretrained LLM Meta-Plasticity Curves & Exp 7 Confounder Isolation (Exp 11 & Phase 0)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    e11_agg = exp11["aggregated"]
    n_e11 = [1, 3, 5, 15, 30]
    e11_series = [
        ("meta_ridge_full", "Meta-Trained Ridge (Full Inverse Grad)", "#1f77b4", "-o"),
        ("meta_ridge_stopgrad", "Meta-Trained Ridge (Stop-Grad Inverse)", "#00a896", "--s"),
        ("conventional_continued_training", "Conventional Continued Training", "#ff7f0e", "-.^"),
        ("contrastive_rep_training", "Contrastive Orthogonal Rep Training", "#9467bd", ":D"),
        ("meta_outer_product", "Meta-Trained Outer-Product (PC1)", "#d62728", "--v"),
        ("unmodified_pretrained", "Unmodified Pretrained Qwen2.5-0.5B", "#666666", ":o"),
    ]
    for k, lbl, col, fmt in e11_series:
        curve = e11_agg["sample_efficiency_curves"][k]
        ys = [curve[f"N_{n}"]["post_adaptation_acc_pct"]["mean"] for n in n_e11]
        ax.plot(n_e11, ys, fmt, color=col, linewidth=2.1, markersize=5.5, label=lbl)
    ax.set_xlabel("Support Examples (N) on Strictly Held-Out Rule Families")
    ax.set_ylabel("Post-Adaptation Accuracy (%) — 0 Test-Time Grad Steps")
    ax.set_title("Exp 11 (Qwen2.5-0.5B): Sample Efficiency on Held-Out Rule Families")
    ax.set_xticks(n_e11)
    ax.set_ylim(20, 96)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel B: 5-Lesson Sequential Analytical Learning on Qwen2.5-0.5B + Exp 7 Confounder Audit
    ax2 = axes[1]
    cond_labels = [
        "Unmodified\nPretrained",
        "Conventional\nContinued",
        "Contrastive\nOrthogonal",
        "Meta Outer\n(PC1 Norm)",
        "Meta Ridge\n(Stop-Grad)",
        "Meta Ridge\n(Full Grad)",
    ]
    cond_keys = [
        "unmodified_pretrained",
        "conventional_continued_training",
        "contrastive_rep_training",
        "meta_outer_product",
        "meta_ridge_stopgrad",
        "meta_ridge_full",
    ]
    seen_acc = [e11_agg["seen_rule_families"][k]["post_adaptation_acc_pct"]["mean"] for k in cond_keys]
    seq5_acc = [e11_agg["sequential_5lesson"][k]["final_macro_acc_pct"]["mean"] for k in cond_keys]
    x11 = np.arange(len(cond_keys))
    ax2.bar(x11 - 0.18, seen_acc, width=0.36, color="#1f77b4", label="Single-Episode Unseen Rules Acc (%)")
    ax2.bar(x11 + 0.18, seq5_acc, width=0.36, color="#2ca02c", label="5-Lesson Sequential Shared-Weight Acc (%)")
    ax2.set_xticks(x11)
    ax2.set_xticklabels(cond_labels, rotation=20, ha="right", fontsize=8.2)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Post-Adaptation Accuracy (%)")
    ax2.set_title("Exp 11: Single-Episode vs. 5-Lesson Sequential Plasticity")
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("Figure 7: Meta-Learning for Analytical Plasticity in a Pretrained LLM (`Qwen2.5-0.5B-Instruct`, Exp 11)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_llm_meta_plasticity_curves.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 8: Real-World Weight vs. Context Compute Crossover & General Capability Retention (Exp 12 & Exp 10)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    q_counts = [1, 10, 25, 50, 100, 250, 500, 1000]
    # Scenario 1 (TenacityFlow API v2.4 Migration) TFLOPs from exp12_external_validity.json
    lc_tflops = [0.0 + 4.990 * q for q in q_counts]
    rag_tflops = [0.001 + 2.483 * q for q in q_counts]
    anal_tflops = [171.84 + 0.583 * q for q in q_counts]
    neuro_tflops = [136.99 + 0.544 * q for q in q_counts]

    ax.plot(q_counts, lc_tflops, "--o", color="#d62728", linewidth=2.1, label="Long-Context ICL (604 tok/q, 91.7% acc)")
    ax.plot(q_counts, rag_tflops, "-.^", color="#ff7f0e", linewidth=2.0, label="RAG Top-2 Retrieval (283 tok/q, 86.1% acc)")
    ax.plot(q_counts, anal_tflops, "-s", color="#1f77b4", linewidth=2.1, label="Analytical + Short Cal (53 tok/q, Q*=39)")
    ax.plot(q_counts, neuro_tflops, "-D", color="#2ca02c", linewidth=2.2, label="Routed Neurogenesis Adapter (53 tok/q, 65.3% acc, Q*=31)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(31, color="#2ca02c", linestyle=":", alpha=0.7)
    ax.set_xlabel("Cumulative Queries Served (Q, log scale)")
    ax.set_ylabel("Cumulative Total Compute (TFLOPs, log scale)")
    ax.set_title("Exp 12B: Weight Consolidation vs. Context Compute Crossover (Q* ≈ 31–39)")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panel B: General Capability Retention Across Experiments
    ax2 = axes[1]
    gen_cats = [
        "Untouched Base\nQwen3-4B",
        "Exp 8 Ridge\n(AG News N=60)",
        "Exp 8 Func Ridge\n(AG News N=60)",
        "Exp 8 SFT/LoRA\n(AG News N=60)",
        "Exp 10 Shared\nStats (T=25)",
        "Exp 10 Shared\nStats (T=100)",
    ]
    gen_qa_scores = [
        83.33,
        exp8["Qwen/Qwen3-4B"]["agnews"]["aggregated_budget_sweep"]["N_60"]["8b_ridge_with_anchors"]["independent_general_qa_acc"]["mean"],
        exp8["Qwen/Qwen3-4B"]["agnews"]["aggregated_budget_sweep"]["N_60"]["9_functional_weighted_ridge"]["independent_general_qa_acc"]["mean"],
        exp8["Qwen/Qwen3-4B"]["agnews"]["aggregated_budget_sweep"]["N_60"]["3_standard_sft_lora"]["independent_general_qa_acc"]["mean"],
        s10["T_25"]["shared_weight_methods"]["4c_shared_analytical_sufficient_stats_exact"]["independent_general_qa_acc"],
        s10["T_100"]["shared_weight_methods"]["4c_shared_analytical_sufficient_stats_exact"]["independent_general_qa_acc"],
    ]
    bars_g = ax2.bar(range(len(gen_cats)), gen_qa_scores, color=["#666666", "#1f77b4", "#00a896", "#ff7f0e", "#2ca02c", "#2ca02c"], width=0.58)
    for rect, v in zip(bars_g, gen_qa_scores):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(range(len(gen_cats)))
    ax2.set_xticklabels(gen_cats, rotation=20, ha="right", fontsize=8.2)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Independent General-Capability QA Accuracy (%)")
    ax2.set_title("Independent General-Capability Preservation (Math, Science, Code, Logic)")

    fig.suptitle("Figure 8: Weight-vs.-Context Inference Crossover & Independent General-Capability Retention (Exp 12 & Exp 10)", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_general_capability_and_weight_vs_context.png", bbox_inches="tight")
    plt.close(fig)

    print("Successfully generated all 8 figures in", FIG_DIR)


if __name__ == "__main__":
    make_all_figures()
