"""Generate Publication-Quality Comparative Figures for Experiment 13A:
  - Figure 9 (`fig9_exp13a_decodability.png`): Experiment A — Concept Decodability vs. Layer, Sample Efficiency, and Nuisance Common-Mode Suppression.
  - Figure 10 (`fig10_exp13a_causal_and_multirule.png`): Experiment B — Single-Rule vs. 5-Rule Shared-Weight Causal Interpretability & Operation-Switch Interventions (`3 + 4` with Donor `2 * 5` -> `3 * 4 = 12`).
  - Figure 11 (`fig11_exp13a_complexity_and_efficiency.png`): Experiment C — Explanation Complexity (`k in {1, 2, 4, 8, 16}`), Discovery Sample Size, DAS Optimization Budget, and Subspace vs. Neuron-Level Basis Rotation Diagnostics.
  - Figure 12 (`fig12_exp13a_llm_validation.png`): Secondary Validation on Pretrained vs. Meta-Trained `Qwen2.5-0.5B-Instruct` (`Exp 11` Checkpoints) — Concept Decodability & Counterfactual Subspace Patching on Seen & Held-Out XOR Rules.
"""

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

MODEL_SPECS = [
    ("conv_icl", "Conventional Transformer", "#555555", "-o", 2.0),
    ("meta_outer_plain", "Meta-Outer (Plain)", "#d62728", "--v", 1.9),
    ("meta_outer_pc1_normed", "Meta-Outer (PC1-Normed)", "#ff7f0e", "-.^", 2.1),
    ("meta_ridge_stopgrad", "Meta-Ridge (Stop-Grad Inv)", "#9467bd", ":d", 1.9),
    ("meta_ridge_full", "Meta-Ridge (Full Solver Grad)", "#1f77b4", "-s", 2.5),
]


def generate_exp13a_figures() -> None:
    exp7_data = json.loads((RESULTS_DIR / "exp13a_exp7_interpretability.json").read_text())
    sh_a = exp7_data["aggregated"]["strict_holdout"]["experiment_a_decodability"]
    sh_c = exp7_data["aggregated"]["strict_holdout"]["experiment_c_complexity_and_efficiency"]
    sh_nat = exp7_data["native_and_multirule_causal_suite_aggregated"]["strict_holdout"]

    # ------------------------------------------------------------------
    # Figure 9: Experiment A — Concept Decodability & Nuisance Suppression
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # Panel A: Probe Sample Efficiency for Operand z at x_down (N in {8, 16, 32, 64, 128, 256, 512})
    ax = axes[0]
    n_budgets = [8, 16, 32, 64, 128, 256, 512]
    for m_k, lbl, col, fmt, lw in MODEL_SPECS:
        sc = sh_a[m_k]["probe_sample_efficiency_curve"]
        ys = [sc[f"N_{n}"]["x_down_operand_z_seen_r2_pct"]["mean"] for n in n_budgets]
        stds = [sc[f"N_{n}"]["x_down_operand_z_seen_r2_pct"]["std"] for n in n_budgets]
        ax.plot(n_budgets, ys, fmt, color=col, linewidth=lw, markersize=5, label=lbl)
        ax.fill_between(n_budgets, np.array(ys) - np.array(stds), np.array(ys) + np.array(stds), color=col, alpha=0.08)
    ax.set_xscale("log", base=2)
    ax.set_xticks(n_budgets)
    ax.set_xticklabels([str(n) for n in n_budgets])
    ax.set_title("A. Linear Probe Sample Efficiency (Operand z at x_down)")
    ax.set_xlabel("Labeled Discovery Examples (N_disc)")
    ax.set_ylabel("Held-Out Linear Probe R² (%)")
    ax.set_ylim(35, 102)
    ax.legend(loc="lower right", frameon=True, fontsize=8)

    # Panel B: Layer-Wise Operand z vs Teacher Rule Output (R z) Decodability (N=512)
    ax = axes[1]
    sites = ["h_emb", "h_l0_post", "h_l1_attn", "x_down", "h_post"]
    site_labels = ["Emb", "L0 Post", "L1 Attn", "L1 x_down", "L1 Post"]
    x_pos = np.arange(len(sites))
    for m_k, lbl, col, fmt, lw in MODEL_SPECS:
        lw_d = sh_a[m_k]["layer_wise_decodability"]
        ys_t = [lw_d[s]["teacher_rule_output_seen"]["r2_pct"]["mean"] for s in sites]
        ax.plot(x_pos, ys_t, fmt, color=col, linewidth=lw, markersize=5.5, label=lbl)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(site_labels)
    ax.set_title("B. Layer-Wise Rule Output (R·z) Decodability")
    ax.set_xlabel("Transformer Activation Site")
    ax.set_ylabel("Linear Probe R² (%)")
    ax.set_ylim(-5, 68)

    # Panel C: Signal vs Nuisance Decodability & Cross-Domain Subspace Overlap at x_down
    ax = axes[2]
    m_keys = [m[0] for m in MODEL_SPECS]
    m_short = ["Conv\nICL", "Meta-Outer\n(Plain)", "Meta-Outer\n(PC1-Norm)", "Meta-Ridge\n(StopGrad)", "Meta-Ridge\n(Full)"]
    x_b = np.arange(len(m_keys))
    w_b = 0.26

    z_unseen = [sh_a[k]["layer_wise_decodability"]["x_down"]["student_operand_z_unseen_domain"]["r2_pct"]["mean"] for k in m_keys]
    cm_nuis = [sh_a[k]["layer_wise_decodability"]["x_down"]["student_common_mode_nuisance_r2_pct"]["mean"] for k in m_keys]
    dom_ov = [sh_nat[k]["cross_domain_4d_subspace_overlap_seen_pct"]["mean"] for k in m_keys]

    ax.bar(x_b - w_b, dom_ov, width=w_b, color="#1f77b4", label="Cross-Domain z-Subspace Overlap (%)")
    ax.bar(x_b, cm_nuis, width=w_b, color="#d62728", alpha=0.85, label="Nuisance Common-Mode R² (%)")
    ax.bar(x_b + w_b, z_unseen, width=w_b, color="#2ca02c", label="Zero-Shot Unseen-Domain z Probe R² (%)")
    ax.set_xticks(x_b)
    ax.set_xticklabels(m_short, fontsize=8.5)
    ax.set_title("C. Subspace Partitioning & Nuisance Erasure (x_down)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.suptitle("Figure 9 (Experiment 13A — Part A): Concept Decodability, Layer Emergence, & Subspace Partitioning", y=1.03, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_exp13a_decodability.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 10: Experiment B — Single-Rule vs 5-Rule Shared-Weight Causal Interpretability
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # Panel A: Single-Rule vs 5-Rule Consolidated Operand Intervention R² (Ground-Truth Shift R_d * delta_z)
    ax = axes[0]
    r1_true = [sh_nat[k]["domain_specific_k2_seen_primary_solver"]["shift_r2_vs_ground_truth_pct"]["mean"] for k in m_keys]
    r1_ci = [sh_nat[k]["domain_specific_k2_seen_primary_solver"]["shift_r2_vs_ground_truth_pct"]["ci95"] for k in m_keys]
    r5_true = [sh_nat[k]["five_rule_shared_weight_causal_suite"]["consolidated_5rule_z2_shift_r2_ridge_pct"]["mean"] for k in m_keys]
    r5_ci = [sh_nat[k]["five_rule_shared_weight_causal_suite"]["consolidated_5rule_z2_shift_r2_ridge_pct"]["ci95"] for k in m_keys]
    r5_leak = [sh_nat[k]["five_rule_shared_weight_causal_suite"]["cross_domain_subspace_interference_leakage_pct"]["mean"] for k in m_keys]

    ax.bar(x_b - w_b, r1_true, yerr=r1_ci, capsize=3, width=w_b, color="#4c78a8", label="1-Rule Consolidated Shift R² (k=2)")
    ax.bar(x_b, r5_true, yerr=r5_ci, capsize=3, width=w_b, color="#f58518", label="5-Rule Shared-Weight Shift R² (k=2)")
    ax.bar(x_b + w_b, r5_leak, width=w_b, color="#e45756", label="Cross-Domain Subspace Leakage (%)")
    ax.set_xticks(x_b)
    ax.set_xticklabels(m_short, fontsize=8.5)
    ax.set_title("A. Post-Adaptation Operand Patching (1-Rule vs. 5-Rule)")
    ax.set_ylabel("Causal Shift R² / Leakage (%)")
    ax.set_ylim(0, 75)
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)

    # Panel B: Operation-Switch Intervention (`3 + 4` with Donor `2 * 5` -> `3 * 4 = 12`, i.e., `R_{d_d} z_s`)
    ax = axes[1]
    op_3way = [sh_nat[k]["five_rule_shared_weight_causal_suite"]["operation_switch_from_diff_operand_donor_3way_acc_pct"]["mean"] for k in m_keys]
    op_3way_ci = [sh_nat[k]["five_rule_shared_weight_causal_suite"]["operation_switch_from_diff_operand_donor_3way_acc_pct"]["ci95"] for k in m_keys]
    op_true_r2 = [sh_nat[k]["five_rule_shared_weight_causal_suite"]["operation_switch_true_rule_r2_pct"]["mean"] for k in m_keys]
    op_true_ci = [sh_nat[k]["five_rule_shared_weight_causal_suite"]["operation_switch_true_rule_r2_pct"]["ci95"] for k in m_keys]
    op_mod_r2 = [sh_nat[k]["five_rule_shared_weight_causal_suite"]["operation_switch_model_exact_cf_r2_pct"]["mean"] for k in m_keys]

    ax.bar(x_b - w_b, op_3way, yerr=op_3way_ci, capsize=3, width=w_b, color="#2ca02c", label="3-Way Counterfactual Accuracy (%)")
    ax.bar(x_b, op_true_r2, yerr=op_true_ci, capsize=3, width=w_b, color="#1f77b4", label="Ground-Truth Rule R² (R_donor · z_src)")
    ax.bar(x_b + w_b, op_mod_r2, width=w_b, color="#9467bd", alpha=0.8, label="Model Internal Faithfulness R²")
    ax.set_xticks(x_b)
    ax.set_xticklabels(m_short, fontsize=8.5)
    ax.set_title("B. Operation-Switch Intervention (R_donor · z_source)")
    ax.set_ylabel("Counterfactual Accuracy / R² (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)

    # Panel C: Unseen Domains & Novel Sparse Rules Causal Generalization
    ax = axes[2]
    u_true = [sh_nat[k]["domain_specific_k2_unseen_dom_sparse"]["shift_r2_vs_ground_truth_pct"]["mean"] for k in m_keys]
    u_true_ci = [sh_nat[k]["domain_specific_k2_unseen_dom_sparse"]["shift_r2_vs_ground_truth_pct"]["ci95"] for k in m_keys]
    u_mod = [sh_nat[k]["domain_specific_k2_unseen_dom_sparse"]["shift_r2_vs_model_exact_cf_pct"]["mean"] for k in m_keys]
    u_mod_ci = [sh_nat[k]["domain_specific_k2_unseen_dom_sparse"]["shift_r2_vs_model_exact_cf_pct"]["ci95"] for k in m_keys]
    u_zs = [sh_nat[k]["global_subspace_dim_sweep_z2"]["k_8"]["global_subspace_zeroshot_unseen_dom_sparse"]["shift_r2_vs_model_exact_cf_pct"]["mean"] for k in m_keys]

    ax.bar(x_b - w_b, u_true, yerr=u_true_ci, capsize=3, width=w_b, color="#00a896", label="Unseen Sparse Rule True Shift R² (k=2)")
    ax.bar(x_b, u_mod, yerr=u_mod_ci, capsize=3, width=w_b, color="#1f77b4", label="Unseen Sparse Rule Model CF R² (k=2)")
    ax.bar(x_b + w_b, u_zs, width=w_b, color="#ff7f0e", label="Zero-Shot Seen->Unseen Subspace R² (k=8)")
    ax.set_xticks(x_b)
    ax.set_xticklabels(m_short, fontsize=8.5)
    ax.set_title("C. Generalization to Unseen Domains & Sparse Rules")
    ax.set_ylabel("Counterfactual Shift R² (%)")
    ax.set_ylim(0, 98)
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)

    fig.suptitle("Figure 10 (Experiment 13A — Part B): Causal Subspace Interventions Across Single-Rule, 5-Rule, & Unseen Regimes", y=1.03, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_exp13a_causal_and_multirule.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 11: Experiment C — Explanation Complexity & Discovery Efficiency
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    k_dims = [1, 2, 4, 8, 16]

    # Panel A: Global Subspace Dimensionality Sweep (k in {1, 2, 4, 8, 16}) vs Domain-Specific (k=2)
    ax = axes[0]
    for m_k, lbl, col, fmt, lw in MODEL_SPECS:
        g_sw = sh_nat[m_k]["global_subspace_dim_sweep_z2"]
        ys = [g_sw[f"k_{kv}"]["global_subspace_seen"]["shift_r2_vs_ground_truth_pct"]["mean"] for kv in k_dims]
        stds = [g_sw[f"k_{kv}"]["global_subspace_seen"]["shift_r2_vs_ground_truth_pct"]["std"] for kv in k_dims]
        ax.plot(k_dims, ys, fmt, color=col, linewidth=lw, markersize=5.5, label=lbl)
        ax.fill_between(k_dims, np.array(ys) - np.array(stds), np.array(ys) + np.array(stds), color=col, alpha=0.08)
    # Also plot random subspace control for meta_ridge_full
    rnd_ys = [sh_nat["meta_ridge_full"]["global_subspace_dim_sweep_z2"][f"k_{kv}"]["random_subspace_control"]["shift_r2_vs_ground_truth_pct"]["mean"] for kv in k_dims]
    ax.plot(k_dims, rnd_ys, ":x", color="#888888", linewidth=1.5, label="Random Subspace Control")
    ax.set_xscale("log", base=2)
    ax.set_xticks(k_dims)
    ax.set_xticklabels([str(k) for k in k_dims])
    ax.set_title("A. Global Subspace Dimensionality Sweep (k ∈ {1..16})")
    ax.set_xlabel("Global Concept Subspace Dimension (k)")
    ax.set_ylabel("Counterfactual Shift R² vs. Ground Truth (%)")
    ax.set_ylim(-5, 68)
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)

    # Panel B: Discovery Sample Size Sweep (N_disc per domain in {4, 8, 16, 32, 64}) at k=2 (Domain-Specific)
    ax = axes[1]
    n_per_dom = [4, 8, 16, 32, 64]
    for m_k, lbl, col, fmt, lw in MODEL_SPECS:
        sc_d = sh_nat[m_k]["discovery_sample_efficiency_curve"]
        ys = [sc_d[f"N_per_dom_{n}"]["domain_specific_k2"]["shift_r2_vs_ground_truth_pct"]["mean"] for n in n_per_dom]
        ax.plot(n_per_dom, ys, fmt, color=col, linewidth=lw, markersize=5.5, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(n_per_dom)
    ax.set_xticklabels([str(n) for n in n_per_dom])
    ax.set_title("B. Causal Subspace Discovery vs. Labeled Examples (k=2)")
    ax.set_xlabel("Discovery Examples per Domain (N_disc)")
    ax.set_ylabel("Counterfactual Shift R² vs. Ground Truth (%)")
    ax.set_ylim(20, 68)
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)

    # Panel C: Subspace-Level vs. Neuron-Level Interpretability & Random Orthogonal Rotation Diagnostic
    ax = axes[2]
    sub_r2 = [sh_nat[k]["global_subspace_dim_sweep_z2"]["k_4"]["global_subspace_seen"]["shift_r2_vs_model_exact_cf_pct"]["mean"] for k in m_keys]
    neu_r2 = [sh_nat[k]["global_subspace_dim_sweep_z2"]["k_4"]["neuron_aligned_seen"]["shift_r2_vs_model_exact_cf_pct"]["mean"] for k in m_keys]
    eff_neurons = [
        sh_nat[k]["global_subspace_dim_sweep_z2"]["k_4"]["basis_geometry"]["effective_neurons_fraction_of_dim_pct"]["mean"]
        for k in m_keys
    ]

    ax.bar(x_b - w_b, sub_r2, width=w_b, color="#1f77b4", label="Rotated Subspace Causal R² (k=4)")
    ax.bar(x_b, neu_r2, width=w_b, color="#ff7f0e", label="Top-k Axis-Aligned Neurons R² (k=4)")
    ax.bar(x_b + w_b, eff_neurons, width=w_b, color="#7f7f7f", label="Active Neurons Participation (% of 48)")
    ax.set_xticks(x_b)
    ax.set_xticklabels(m_short, fontsize=8.5)
    ax.set_title("C. Subspace vs. Neuron-Level Alignment (k=4)")
    ax.set_ylabel("Model Faithfulness R² / Neuron Participation (%)")
    ax.set_ylim(0, 95)
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.suptitle("Figure 11 (Experiment 13A — Part C): Explanation Complexity, Discovery Efficiency, & Subspace vs. Neuron Alignment", y=1.03, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_exp13a_complexity_and_efficiency.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 12: Secondary Validation on Qwen2.5-0.5B-Instruct (if available)
    # ------------------------------------------------------------------
    llm_path = RESULTS_DIR / "exp13a_exp11_llm_interpretability.json"
    if llm_path.exists():
        llm_data = json.loads(llm_path.read_text())["aggregated"]["conditions"]
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

        llm_specs = [
            ("unmodified_pretrained", "Unmodified Pretrained", "#666666", ":o", 1.8),
            ("conventional_continued_training", "Conventional Continued", "#8c564b", "--s", 1.8),
            ("contrastive_rep_training", "Contrastive + Isotropy", "#9467bd", "-.d", 1.8),
            ("meta_outer_product", "Meta-Outer (PC1-Normed)", "#ff7f0e", "--^", 2.1),
            ("meta_ridge_stopgrad", "Meta-Ridge (Stop-Grad)", "#00a896", "-v", 2.0),
            ("meta_ridge_full", "Meta-Ridge (Full Solver)", "#1f77b4", "-s", 2.5),
        ]

        # Panel A: Seen Rule Family (policy_dispatch) — Counterfactual Accuracy vs Subspace Dimension k in {1, 2, 4, 8, 16}
        ax = axes[0]
        for c_k, lbl, col, fmt, lw in llm_specs:
            sw = llm_data[c_k]["causal_interventions"]["policy_dispatch"]["subspace_dim_sweep"]
            ys = [sw[f"k_{kv}"]["counterfactual_acc_pct"]["mean"] for kv in k_dims]
            ax.plot(k_dims, ys, fmt, color=col, linewidth=lw, markersize=5.5, label=lbl)
        ax.set_xscale("log", base=2)
        ax.set_xticks(k_dims)
        ax.set_xticklabels([str(k) for k in k_dims])
        ax.set_title("A. Seen Rules (policy_dispatch): CF Acc vs. Dim k")
        ax.set_xlabel("Subspace Dimensionality k (in R^4864 at L20 down_proj)")
        ax.set_ylabel("4-Way Counterfactual Target Accuracy (%)")
        ax.set_ylim(-3, 95)
        ax.legend(loc="upper right", frameon=True, fontsize=7.5)

        # Panel B: Held-Out XOR Rule Family — Counterfactual Accuracy vs Subspace Dimension k in {1, 2, 4, 8, 16}
        ax = axes[1]
        for c_k, lbl, col, fmt, lw in llm_specs:
            sw = llm_data[c_k]["causal_interventions"]["heldout_xor_interaction"]["subspace_dim_sweep"]
            ys = [sw[f"k_{kv}"]["counterfactual_acc_pct"]["mean"] for kv in k_dims]
            ax.plot(k_dims, ys, fmt, color=col, linewidth=lw, markersize=5.5, label=lbl)
        ax.set_xscale("log", base=2)
        ax.set_xticks(k_dims)
        ax.set_xticklabels([str(k) for k in k_dims])
        ax.set_title("B. Held-Out XOR Rules: CF Acc vs. Dim k")
        ax.set_xlabel("Subspace Dimensionality k (in R^4864 at L20 down_proj)")
        ax.set_ylabel("4-Way Counterfactual Target Accuracy (%)")
        ax.set_ylim(-3, 95)

        # Panel C: Task Performance vs. 1D Counterfactual Acc (k=1) vs. 4D Counterfactual Acc (k=4) on policy_dispatch
        ax = axes[2]
        c_keys = [c[0] for c in llm_specs]
        c_short = ["Pretrain", "Conv\nLoRA", "Contrast\n+Iso", "Meta\nOuter", "Meta-Ridge\n(StopGrad)", "Meta-Ridge\n(Full)"]
        x_c = np.arange(len(c_keys))
        w_c = 0.25

        base_task = [llm_data[k]["causal_interventions"]["policy_dispatch"]["base_post_adaptation_source_acc_pct"]["mean"] for k in c_keys]
        cf_k1 = [llm_data[k]["causal_interventions"]["policy_dispatch"]["subspace_dim_sweep"]["k_1"]["counterfactual_acc_pct"]["mean"] for k in c_keys]
        cf_k4 = [llm_data[k]["causal_interventions"]["policy_dispatch"]["subspace_dim_sweep"]["k_4"]["counterfactual_acc_pct"]["mean"] for k in c_keys]

        ax.bar(x_c - w_c, base_task, width=w_c, color="#4c78a8", label="Post-Adaptation Task Acc (%)")
        ax.bar(x_c, cf_k1, width=w_c, color="#ff7f0e", label="1D Factorized Patch Acc (k=1, %)")
        ax.bar(x_c + w_c, cf_k4, width=w_c, color="#2ca02c", label="4D Subspace Patch Acc (k=4, %)")
        ax.set_xticks(x_c)
        ax.set_xticklabels(c_short, fontsize=8)
        ax.set_title("C. Plasticity vs. Factorized vs. Conjunctive Geometry")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 112)
        ax.legend(loc="upper left", frameon=True, fontsize=7.5)

        fig.suptitle("Figure 12 (Experiment 13A — Secondary LLM Validation): Qwen2.5-0.5B-Instruct Pretrained vs. Meta-Trained Interpretability", y=1.03, fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig12_exp13a_llm_validation.png", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    generate_exp13a_figures()
    print(f"Generated Experiment 13A figures in {FIG_DIR}")
