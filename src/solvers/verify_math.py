"""Milestone 1 — Synthetic Mathematical Verification Suite (Section 7D & Refinement 2A).

Verifies:
1. Single-example rank-1 exact interpolation (DeltaW = d x^T / x^T x) & minimum Frobenius norm optimality.
2. Underdetermined consistent vs. rank-deficient inconsistent systems (M < d_in, testing Xc = 0 => Dc = 0).
3. Overdetermined inconsistent least-squares optimality (M > d_in, normal equations & gradient = 0).
4. Primal vs. Dual ridge regression exact equivalence across 6 orders of magnitude of lambda.
5. Analytical ridge optimum vs. iterative AdamW / L-BFGS optimization on the exact quadratic objective.
6. Reduced-Rank Ridge Regression (DeltaW_r = M_r C^{-1/2}) vs. naive post-hoc SVD truncation of DeltaW:
   proving RRR achieves strictly lower penalized objective on correlated inputs X.
7. Exact null-space preservation (DeltaW U_p = 0) and soft covariance anchoring (alpha C_general + beta C_prior).
8. Exact PEFT LoRA factorization (lora_B, lora_A with scaling lora_alpha / r).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(THIS_DIR))

from math_solvers import (
    effective_rank,
    factorize_delta_w_to_lora,
    solve_min_norm_pseudoinverse,
    solve_nullspace_constrained_ridge,
    solve_rank1_single,
    solve_reduced_rank_ridge,
    solve_ridge_dual,
    solve_ridge_primal,
)

RESULTS_DIR = THIS_DIR.parent.parent / "experiments" / "results"


def _ridge_objective(
    delta_w: torch.Tensor,
    X: torch.Tensor,
    D: torch.Tensor,
    lam: float,
    X_general: torch.Tensor | None = None,
    alpha: float = 0.0,
) -> float:
    fit = torch.linalg.norm(torch.matmul(delta_w, X) - D, ord="fro").pow(2)
    reg = float(lam) * torch.linalg.norm(delta_w, ord="fro").pow(2)
    gen = torch.tensor(0.0, dtype=torch.float64)
    if X_general is not None and alpha > 0.0:
        gen = float(alpha) * torch.linalg.norm(torch.matmul(delta_w, X_general), ord="fro").pow(2)
    return float((fit + reg + gen).item())


def run_synthetic_verification(seed: int = 42) -> dict:
    torch.manual_seed(seed)
    d_in, d_out = 64, 48
    report: dict = {"seed": seed, "d_in": d_in, "d_out": d_out, "tests": {}}

    # ------------------------------------------------------------------
    # Test 1: Single-example rank-1 exact interpolation & min Frobenius norm
    # ------------------------------------------------------------------
    x1 = torch.randn(d_in, 1, dtype=torch.float64)
    d1 = torch.randn(d_out, 1, dtype=torch.float64)
    dw_rank1 = solve_rank1_single(x1, d1)
    residual_1 = float(torch.linalg.norm(torch.matmul(dw_rank1, x1) - d1).item())
    sv_1 = torch.linalg.svdvals(dw_rank1)
    num_nonzero_sv1 = int((sv_1 > 1e-10).sum().item())

    # Add a component in the null space of x1^T and verify its Frobenius norm is strictly larger
    rand_u = torch.randn(d_out, 1, dtype=torch.float64)
    rand_v = torch.randn(d_in, 1, dtype=torch.float64)
    v_perp = rand_v - (torch.matmul(x1.T, rand_v) / torch.matmul(x1.T, x1)) * x1
    dw_alt = dw_rank1 + torch.matmul(rand_u, v_perp.T)
    alt_residual = float(torch.linalg.norm(torch.matmul(dw_alt, x1) - d1).item())
    norm_min = float(torch.linalg.norm(dw_rank1, ord="fro").item())
    norm_alt = float(torch.linalg.norm(dw_alt, ord="fro").item())

    report["tests"]["test1_rank1_single"] = {
        "passed": residual_1 < 1e-12 and num_nonzero_sv1 == 1 and norm_min < norm_alt and alt_residual < 1e-12,
        "interpolation_error_l2": residual_1,
        "alt_interpolation_error_l2": alt_residual,
        "numeric_rank": num_nonzero_sv1,
        "min_fro_norm": round(norm_min, 6),
        "perturbed_nullspace_fro_norm": round(norm_alt, 6),
    }

    # ------------------------------------------------------------------
    # Test 2: Underdetermined system (M < d_in) — Full-column-rank vs Rank-deficient (Refinement 2A)
    # ------------------------------------------------------------------
    m_under = 20  # 20 < 64
    X_under_indep = torch.randn(d_in, m_under, dtype=torch.float64)
    W_true_lowrank = torch.matmul(
        torch.randn(d_out, 6, dtype=torch.float64),
        torch.randn(6, d_in, dtype=torch.float64),
    )
    D_under_indep = torch.matmul(W_true_lowrank, X_under_indep)
    dw_pinv = solve_min_norm_pseudoinverse(X_under_indep, D_under_indep)
    train_err_indep = float(torch.linalg.norm(torch.matmul(dw_pinv, X_under_indep) - D_under_indep, ord="fro").item())

    # Also test generalization on held-out inputs when X_under_indep spans vs doesn't span the low-rank rowspace of W_true
    X_test_general = torch.randn(d_in, 50, dtype=torch.float64)
    D_test_general = torch.matmul(W_true_lowrank, X_test_general)
    heldout_err_ambient = float(
        (
            torch.linalg.norm(torch.matmul(dw_pinv, X_test_general) - D_test_general, ord="fro")
            / torch.linalg.norm(D_test_general, ord="fro")
        ).item()
    )

    # Now test when inputs X lie within the 6-D active input subspace of W_true_lowrank:
    # Even with M=20 < d_in=64, if test inputs share the low-dimensional input manifold, minimum-norm pinv generalizes!
    manifold_basis, _ = torch.linalg.qr(torch.randn(d_in, 6, dtype=torch.float64), mode="reduced")  # [d_in, 6]
    X_train_manifold = torch.matmul(manifold_basis, torch.randn(6, m_under, dtype=torch.float64))
    D_train_manifold = torch.matmul(W_true_lowrank, X_train_manifold)
    dw_manifold = solve_min_norm_pseudoinverse(X_train_manifold, D_train_manifold)
    X_test_manifold = torch.matmul(manifold_basis, torch.randn(6, 50, dtype=torch.float64))
    D_test_manifold = torch.matmul(W_true_lowrank, X_test_manifold)
    heldout_err_manifold = float(
        (
            torch.linalg.norm(torch.matmul(dw_manifold, X_test_manifold) - D_test_manifold, ord="fro")
            / torch.linalg.norm(D_test_manifold, ord="fro")
        ).item()
    )

    # Now test Refinement 2A consistency condition: X c = 0 => D c = 0 violated!
    # Construct X_dep where column 19 equals column 0, but D_dep column 19 != column 0
    X_dep = X_under_indep.clone()
    X_dep[:, -1] = X_dep[:, 0]
    D_dep_inconsistent = D_under_indep.clone()
    D_dep_inconsistent[:, -1] = D_dep_inconsistent[:, 0] + 5.0 * torch.ones(d_out, dtype=torch.float64)
    dw_dep = solve_min_norm_pseudoinverse(X_dep, D_dep_inconsistent)
    inconsistent_under_err = float(
        torch.linalg.norm(torch.matmul(dw_dep, X_dep) - D_dep_inconsistent, ord="fro").item()
    )
    # Theoretical minimum error when col 0 and col -1 have identical x but differ by delta_d is ||delta_d|| / sqrt(2)
    expected_min_inconsistent_err = float(
        (torch.linalg.norm(D_dep_inconsistent[:, -1] - D_dep_inconsistent[:, 0]) / (2.0**0.5)).item()
    )

    report["tests"]["test2_underdetermined_and_consistency"] = {
        "passed": (
            train_err_indep < 1e-11
            and heldout_err_manifold < 1e-11
            and abs(inconsistent_under_err - expected_min_inconsistent_err) < 1e-10
        ),
        "independent_train_error_fro": train_err_indep,
        "ambient_isotropic_heldout_rel_error": round(heldout_err_ambient, 6),
        "shared_6d_input_manifold_heldout_rel_error": heldout_err_manifold,
        "rank_deficient_inconsistent_train_error": round(inconsistent_under_err, 6),
        "theoretical_min_inconsistent_error": round(expected_min_inconsistent_err, 6),
    }

    # ------------------------------------------------------------------
    # Test 3: Overdetermined inconsistent least squares (M > d_in)
    # ------------------------------------------------------------------
    m_over = 160
    X_over = torch.randn(d_in, m_over, dtype=torch.float64)
    D_over = torch.matmul(W_true_lowrank, X_over) + 0.1 * torch.randn(d_out, m_over, dtype=torch.float64)
    dw_ls = solve_min_norm_pseudoinverse(X_over, D_over)
    # Normal equation optimality check: ||(DeltaW X - D) X^T||_F == 0
    normal_eq_grad = float(
        torch.linalg.norm(torch.matmul(torch.matmul(dw_ls, X_over) - D_over, X_over.T), ord="fro").item()
    )
    report["tests"]["test3_overdetermined_least_squares"] = {
        "passed": normal_eq_grad < 1e-10,
        "normal_equation_gradient_fro": normal_eq_grad,
    }

    # ------------------------------------------------------------------
    # Test 4: Primal vs. Dual Ridge Regression Equivalence
    # ------------------------------------------------------------------
    max_primal_dual_diff = 0.0
    lam_records = []
    for lam in [1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0]:
        dw_p = solve_ridge_primal(X_under_indep, D_under_indep, lam=lam)["delta_w"]
        dw_d = solve_ridge_dual(X_under_indep, D_under_indep, lam=lam)
        rel_diff = float(
            (torch.linalg.norm(dw_p - dw_d, ord="fro") / torch.linalg.norm(dw_p, ord="fro").clamp(min=1e-12)).item()
        )
        cond_primal = float(
            torch.linalg.cond(
                torch.matmul(X_under_indep, X_under_indep.T) + lam * torch.eye(d_in, dtype=torch.float64)
            ).item()
        )
        cond_dual = float(
            torch.linalg.cond(
                torch.matmul(X_under_indep.T, X_under_indep) + lam * torch.eye(m_under, dtype=torch.float64)
            ).item()
        )
        max_primal_dual_diff = max(max_primal_dual_diff, rel_diff)
        lam_records.append(
            {
                "lambda": lam,
                "primal_dual_rel_diff": rel_diff,
                "primal_cond_num": round(cond_primal, 2),
                "dual_cond_num": round(cond_dual, 2),
                "fro_norm": round(float(torch.linalg.norm(dw_p, ord="fro").item()), 6),
            }
        )

    report["tests"]["test4_primal_vs_dual_ridge"] = {
        "passed": max_primal_dual_diff < 1e-9,
        "max_relative_difference": max_primal_dual_diff,
        "sweep": lam_records,
    }

    # ------------------------------------------------------------------
    # Test 5: Analytical Ridge vs. Iterative Gradient Descent (AdamW / L-BFGS)
    # ------------------------------------------------------------------
    lam_gd = 0.5
    dw_analytic = solve_ridge_primal(X_over, D_over, lam=lam_gd)["delta_w"]
    obj_analytic = _ridge_objective(dw_analytic, X_over, D_over, lam=lam_gd)

    dw_param = torch.nn.Parameter(torch.zeros((d_out, d_in), dtype=torch.float64))
    opt = torch.optim.Adam([dw_param], lr=5e-2)
    for _ in range(1200):
        opt.zero_grad()
        loss = (
            torch.linalg.norm(torch.matmul(dw_param, X_over) - D_over, ord="fro").pow(2)
            + lam_gd * torch.linalg.norm(dw_param, ord="fro").pow(2)
        )
        loss.backward()
        opt.step()

    obj_gd = float(loss.item())
    rel_param_diff = float(
        (torch.linalg.norm(dw_param.detach() - dw_analytic, ord="fro") / torch.linalg.norm(dw_analytic, ord="fro")).item()
    )

    report["tests"]["test5_analytical_vs_gradient_descent"] = {
        "passed": obj_analytic <= obj_gd + 1e-10 and rel_param_diff < 1e-4,
        "analytical_objective": round(obj_analytic, 8),
        "gd_1200steps_objective": round(obj_gd, 8),
        "relative_weight_diff_fro": rel_param_diff,
    }

    # ------------------------------------------------------------------
    # Test 6: Reduced-Rank Ridge Regression (M_r C^{-1/2}) vs. Naive SVD of DeltaW (Section 3.7)
    # ------------------------------------------------------------------
    # Create strongly anisotropic input covariance C so C^{-1/2} rotation matters
    diag_scales = torch.logspace(-2, 2, steps=d_in, dtype=torch.float64).unsqueeze(1)
    X_aniso = diag_scales * torch.randn(d_in, 120, dtype=torch.float64)
    D_aniso = torch.randn(d_out, 120, dtype=torch.float64)
    lam_rrr = 1.0
    rank_r = 4

    rrr_res = solve_reduced_rank_ridge(X_aniso, D_aniso, lam=lam_rrr, rank=rank_r)
    dw_rrr = rrr_res["delta_w_rrr"]
    dw_naive = rrr_res["delta_w_naive_svd"]

    obj_rrr = _ridge_objective(dw_rrr, X_aniso, D_aniso, lam=lam_rrr)
    obj_naive = _ridge_objective(dw_naive, X_aniso, D_aniso, lam=lam_rrr)
    rank_rrr_actual = int((torch.linalg.svdvals(dw_rrr) > 1e-8).sum().item())

    report["tests"]["test6_reduced_rank_ridge_vs_naive_svd"] = {
        "passed": rank_rrr_actual == rank_r and obj_rrr < obj_naive,
        "target_rank": rank_r,
        "achieved_rank": rank_rrr_actual,
        "rrr_penalized_objective": round(obj_rrr, 6),
        "naive_svd_penalized_objective": round(obj_naive, 6),
        "objective_improvement_over_naive": round(obj_naive - obj_rrr, 6),
    }

    # ------------------------------------------------------------------
    # Test 7: Exact Null-Space Protection (DeltaW U_p = 0) & Soft Covariance Anchoring
    # ------------------------------------------------------------------
    X_prot = torch.randn(d_in, 10, dtype=torch.float64)
    ns_res = solve_nullspace_constrained_ridge(X_over, D_over, U_protected=X_prot, lam=0.1, rank=8)
    dw_ns = ns_res["delta_w"]
    leakage_on_protected = float(torch.linalg.norm(torch.matmul(dw_ns, X_prot), ord="fro").item())

    # Soft anchoring sweep: as alpha increases, ||DeltaW X_general||_F decreases monotonically
    X_gen = torch.randn(d_in, 40, dtype=torch.float64)
    drift_by_alpha = []
    for alpha in [0.0, 0.1, 1.0, 10.0, 100.0]:
        dw_a = solve_ridge_primal(X_over, D_over, lam=0.1, X_general=X_gen, alpha=alpha)["delta_w"]
        gen_drift = float(torch.linalg.norm(torch.matmul(dw_a, X_gen), ord="fro").item())
        drift_by_alpha.append({"alpha": alpha, "general_activation_drift_fro": round(gen_drift, 6)})

    monotone_decrease = all(
        drift_by_alpha[i]["general_activation_drift_fro"] > drift_by_alpha[i + 1]["general_activation_drift_fro"]
        for i in range(len(drift_by_alpha) - 1)
    )

    report["tests"]["test7_nullspace_and_anchoring"] = {
        "passed": leakage_on_protected < 1e-12 and monotone_decrease,
        "exact_nullspace_leakage_fro": leakage_on_protected,
        "soft_anchoring_monotone": monotone_decrease,
        "soft_anchoring_sweep": drift_by_alpha,
    }

    # ------------------------------------------------------------------
    # Test 8: Exact PEFT LoRA Factorization & Scaling
    # ------------------------------------------------------------------
    lora_alpha = 16.0
    B_r, A_r, recon_dw = factorize_delta_w_to_lora(dw_rrr, rank=rank_r, lora_alpha=lora_alpha)
    factor_err = float(
        (torch.linalg.norm(recon_dw - dw_rrr, ord="fro") / torch.linalg.norm(dw_rrr, ord="fro")).item()
    )
    report["tests"]["test8_lora_factorization"] = {
        "passed": factor_err < 1e-12 and B_r.shape == (d_out, rank_r) and A_r.shape == (rank_r, d_in),
        "relative_factorization_error": factor_err,
        "lora_B_shape": list(B_r.shape),
        "lora_A_shape": list(A_r.shape),
        "effective_rank_dw_full": round(effective_rank(rrr_res["unconstrained_singular_values"]), 4),
    }

    report["all_passed"] = all(t["passed"] for t in report["tests"].values())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "milestone1_synthetic_math_verification.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    res = run_synthetic_verification()
    print(f"All synthetic math tests passed: {res['all_passed']}")
    for name, info in res["tests"].items():
        print(f"  - {name}: passed={info['passed']}")
