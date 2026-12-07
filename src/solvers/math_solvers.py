"""Closed-Form Analytical Weight Update Solvers & LoRA Factorization Utilities.

Mathematical conventions (matching Section 3 of the Research Investigation):
- Activation vectors are column vectors x in R^{d_in}, target shifts are column vectors d in R^{d_out}.
- Stacked activation matrices are X in R^{d_in x M}, target shift matrices are D in R^{d_out x M},
  where M is the total number of aligned token activation pairs across N training examples.
- Linear modules compute a = W x, where W in R^{d_out x d_in} (matching PyTorch nn.Linear.weight shape!).
- Explicit helper functions convert between PyTorch row-stacked tensors [M, d] and column-stacked [d, M].
"""

from __future__ import annotations

import torch


def to_col_matrix(row_tensor: torch.Tensor) -> torch.Tensor:
    """Convert row-stacked [M, d] activations into column-stacked [d, M] matrix in float64."""
    if row_tensor.ndim != 2:
        raise ValueError(f"Expected 2D tensor [M, d], got shape {tuple(row_tensor.shape)}")
    return row_tensor.detach().to(torch.float64).T.contiguous()


def solve_rank1_single(x: torch.Tensor, d: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Minimum-Frobenius-norm exact rank-1 solution for a single example: DeltaW = d x^T / (x^T x).

    Args:
        x: [d_in] or [d_in, 1] column vector
        d: [d_out] or [d_out, 1] column vector
    Returns:
        delta_w: [d_out, d_in]
    """
    x_col = x.to(torch.float64).reshape(-1, 1)
    d_col = d.to(torch.float64).reshape(-1, 1)
    denom = float(torch.matmul(x_col.T, x_col).item())
    if denom < eps:
        return torch.zeros((d_col.shape[0], x_col.shape[0]), dtype=torch.float64, device=x.device)
    return torch.matmul(d_col, x_col.T) / denom


def solve_min_norm_pseudoinverse(X: torch.Tensor, D: torch.Tensor, rcond: float = 1e-10) -> torch.Tensor:
    """Minimum-Frobenius-norm least-squares solution via SVD pseudoinverse: DeltaW = D X^+.

    Args:
        X: [d_in, M] input activation matrix
        D: [d_out, M] desired output shift matrix
    Returns:
        delta_w: [d_out, d_in]
    """
    X64 = X.to(torch.float64)
    D64 = D.to(torch.float64)
    X_pinv = torch.linalg.pinv(X64, rcond=rcond)  # [M, d_in]
    return torch.matmul(D64, X_pinv)


def solve_ridge_primal(
    X: torch.Tensor,
    D: torch.Tensor,
    lam: float,
    X_general: torch.Tensor | None = None,
    alpha: float = 0.0,
    X_prior: torch.Tensor | None = None,
    beta: float = 0.0,
    D_prior: torch.Tensor | None = None,
    normalize_by_tokens: bool = False,
) -> dict[str, torch.Tensor | float]:
    """Primal analytical ridge solution:
        DeltaW = (D_n X_n^T + beta D_p X_p^T) (X_n X_n^T + alpha X_g X_g^T + beta X_p X_p^T + lam * I)^{-1}

    Args:
        X: [d_in, M_n] new-task input activations
        D: [d_out, M_n] new-task target output shifts
        lam: Ridge penalty (> 0)
        X_general: Optional [d_in, M_g] general-knowledge anchor activations (target shift = 0)
        alpha: Weight on general-knowledge preservation
        X_prior: Optional [d_in, M_p] prior-task activations
        beta: Weight on prior-task preservation
        D_prior: Optional [d_out, M_p] nonzero target shifts if fitting relative to original base model;
                 if None, target shift on X_prior is 0 (fitting increment relative to pre-update model).
        normalize_by_tokens: If True, scales each covariance term so sample-count differences do not skew alpha/beta.
    """
    orig_dev = X.device
    work_dev = torch.device("cuda") if (torch.cuda.is_available() and X.shape[0] >= 512) else orig_dev
    X64 = X.to(device=work_dev, dtype=torch.float64)
    D64 = D.to(device=work_dev, dtype=torch.float64)
    d_in, m_n = X64.shape

    scale_n = (1.0 / max(1, m_n)) if normalize_by_tokens else 1.0

    # Fast thin-SVD exact solve when total columns M_tot < d_in (e.g. d_in=9728 on down_proj)
    x_blocks = [(scale_n**0.5) * X64]
    d_blocks = [(scale_n**0.5) * D64]
    if X_general is not None and alpha > 0.0 and X_general.numel() > 0:
        Xg64 = X_general.to(device=work_dev, dtype=torch.float64)
        sg = (1.0 / max(1, Xg64.shape[1])) if normalize_by_tokens else 1.0
        x_blocks.append(((alpha * sg) ** 0.5) * Xg64)
        d_blocks.append(torch.zeros((D64.shape[0], Xg64.shape[1]), dtype=torch.float64, device=work_dev))
    if X_prior is not None and beta > 0.0 and X_prior.numel() > 0:
        Xp64 = X_prior.to(device=work_dev, dtype=torch.float64)
        sp = (1.0 / max(1, Xp64.shape[1])) if normalize_by_tokens else 1.0
        x_blocks.append(((beta * sp) ** 0.5) * Xp64)
        if D_prior is not None:
            d_blocks.append(((beta * sp) ** 0.5) * D_prior.to(device=work_dev, dtype=torch.float64))
        else:
            d_blocks.append(torch.zeros((D64.shape[0], Xp64.shape[1]), dtype=torch.float64, device=work_dev))

    X_tilde = torch.cat(x_blocks, dim=1)
    D_tilde = torch.cat(d_blocks, dim=1)

    if X_tilde.shape[1] < d_in:
        U_x, S_x, Vh_x = torch.linalg.svd(X_tilde, full_matrices=False)
        factors = S_x / (S_x.pow(2) + float(lam))
        dv = torch.matmul(D_tilde, Vh_x.T) * factors.unsqueeze(0)
        delta_w = torch.matmul(dv, U_x.T).to(device=orig_dev).contiguous()
        tr_c = float(S_x.pow(2).sum().item())
        return {
            "delta_w": delta_w,
            "covariance_trace": tr_c,
            "mean_eigenvalue": tr_c / max(1, d_in),
        }

    C = torch.matmul(X_tilde, X_tilde.T)
    rhs = torch.matmul(D_tilde, X_tilde.T)
    eye = torch.eye(d_in, dtype=torch.float64, device=work_dev)
    C_reg = C + float(lam) * eye

    delta_w_T = torch.linalg.solve(C_reg, rhs.T)
    delta_w = delta_w_T.T.to(device=orig_dev).contiguous()

    return {
        "delta_w": delta_w,
        "covariance_trace": float(torch.trace(C).item()),
        "mean_eigenvalue": float(torch.trace(C).item() / max(1, d_in)),
    }


def solve_ridge_dual(X: torch.Tensor, D: torch.Tensor, lam: float) -> torch.Tensor:
    """Dual analytical ridge solution: DeltaW = D (X^T X + lam * I_M)^{-1} X^T.

    Mathematically identical to primal ridge for any lam > 0, and O(M^3) instead of O(d_in^3) when M < d_in.
    """
    X64 = X.to(torch.float64)
    D64 = D.to(torch.float64)
    m = X64.shape[1]
    gram = torch.matmul(X64.T, X64) + float(lam) * torch.eye(m, dtype=torch.float64, device=X64.device)
    # Solve gram * Z = X^T  => Z = (X^T X + lam I)^{-1} X^T  [M, d_in]
    Z = torch.linalg.solve(gram, X64.T)
    return torch.matmul(D64, Z)


def solve_reduced_rank_ridge(
    X: torch.Tensor,
    D: torch.Tensor,
    lam: float,
    rank: int,
    X_general: torch.Tensor | None = None,
    alpha: float = 0.0,
    X_prior: torch.Tensor | None = None,
    beta: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Exact Reduced-Rank Ridge Regression (Section 3.7):
        min_{rank(DeltaW) <= r} ||DeltaW X_tilde - D_tilde||_F^2 + lam ||DeltaW||_F^2

    Construction:
        C = X_n X_n^T + alpha X_g X_g^T + beta X_p X_p^T + lam I
        M = D_n X_n^T C^{-1/2}
        M_r = truncated_SVD_r(M) = U_r S_r V_r^T
        DeltaW_r = M_r C^{-1/2}

    Also computes the naive post-hoc SVD truncation of the unconstrained DeltaW for comparison.
    """
    orig_dev = X.device
    work_dev = torch.device("cuda") if (torch.cuda.is_available() and X.shape[0] >= 512) else orig_dev
    X64 = X.to(device=work_dev, dtype=torch.float64)
    D64 = D.to(device=work_dev, dtype=torch.float64)
    d_in = X64.shape[0]

    x_blocks = [X64]
    d_blocks = [D64]
    if X_general is not None and alpha > 0.0 and X_general.numel() > 0:
        Xg64 = X_general.to(device=work_dev, dtype=torch.float64)
        x_blocks.append((float(alpha) ** 0.5) * Xg64)
        d_blocks.append(torch.zeros((D64.shape[0], Xg64.shape[1]), dtype=torch.float64, device=work_dev))
    if X_prior is not None and beta > 0.0 and X_prior.numel() > 0:
        Xp64 = X_prior.to(device=work_dev, dtype=torch.float64)
        x_blocks.append((float(beta) ** 0.5) * Xp64)
        d_blocks.append(torch.zeros((D64.shape[0], Xp64.shape[1]), dtype=torch.float64, device=work_dev))

    X_tilde = torch.cat(x_blocks, dim=1)
    D_tilde = torch.cat(d_blocks, dim=1)

    if X_tilde.shape[1] < d_in:
        # Exact thin-SVD Reduced-Rank Ridge Regression in O(d_in * M^2)
        U_x, S_x, Vh_x = torch.linalg.svd(X_tilde, full_matrices=False)  # U_x: [d_in, k], S_x: [k], Vh_x: [k, M]
        inv_sqrt = (S_x.pow(2) + float(lam)).rsqrt()  # 1 / sqrt(sigma_i^2 + lam)
        dv = torch.matmul(D_tilde, Vh_x.T)
        K = dv * (S_x * inv_sqrt).unsqueeze(0)
        U_k, S_k, Vh_k = torch.linalg.svd(K, full_matrices=False)
        r = min(rank, S_k.shape[0])
        K_r = torch.matmul(U_k[:, :r] * S_k[:r].unsqueeze(0), Vh_k[:r, :])
        delta_w_rrr = torch.matmul(K_r * inv_sqrt.unsqueeze(0), U_x.T).to(device=orig_dev).contiguous()

        L_mat = K * inv_sqrt.unsqueeze(0)
        delta_w_full = torch.matmul(L_mat, U_x.T).to(device=orig_dev).contiguous()
        U_u, S_u, Vh_u = torch.linalg.svd(L_mat, full_matrices=False)
        L_naive_r = torch.matmul(U_u[:, :r] * S_u[:r].unsqueeze(0), Vh_u[:r, :])
        delta_w_naive_svd = torch.matmul(L_naive_r, U_x.T).to(device=orig_dev).contiguous()

        return {
            "delta_w_rrr": delta_w_rrr,
            "delta_w_naive_svd": delta_w_naive_svd,
            "delta_w_full": delta_w_full,
            "rrr_singular_values": S_k.to(device=orig_dev),
            "unconstrained_singular_values": S_u.to(device=orig_dev),
            "covariance_eigenvalues": (S_x.pow(2) + float(lam)).to(device=orig_dev),
        }

    C = torch.matmul(X64, X64.T)
    if X_general is not None and alpha > 0.0 and X_general.numel() > 0:
        Xg64 = X_general.to(torch.float64)
        C = C + float(alpha) * torch.matmul(Xg64, Xg64.T)
    if X_prior is not None and beta > 0.0 and X_prior.numel() > 0:
        Xp64 = X_prior.to(torch.float64)
        C = C + float(beta) * torch.matmul(Xp64, Xp64.T)

    C_reg = C + float(lam) * torch.eye(d_in, dtype=torch.float64, device=X64.device)

    # Symmetric eigendecomposition of SPD matrix C_reg: C_reg = Q diag(evals) Q^T
    evals, Q = torch.linalg.eigh(C_reg)
    evals_clamped = evals.clamp(min=1e-12)
    inv_sqrt_evals = evals_clamped.rsqrt()
    C_inv_sqrt = torch.matmul(Q * inv_sqrt_evals.unsqueeze(0), Q.T)  # [d_in, d_in]

    rhs = torch.matmul(D64, X64.T)  # [d_out, d_in]
    M_mat = torch.matmul(rhs, C_inv_sqrt)  # [d_out, d_in]

    U_m, S_m, Vh_m = torch.linalg.svd(M_mat, full_matrices=False)
    r = min(rank, S_m.shape[0])
    M_r = torch.matmul(U_m[:, :r] * S_m[:r].unsqueeze(0), Vh_m[:r, :])
    delta_w_rrr = torch.matmul(M_r, C_inv_sqrt)

    # Full unconstrained solution: M_mat * C_inv_sqrt = rhs * C_reg^{-1}
    delta_w_full = torch.matmul(M_mat, C_inv_sqrt)

    # Naive post-hoc SVD of unconstrained solution
    U_u, S_u, Vh_u = torch.linalg.svd(delta_w_full, full_matrices=False)
    delta_w_naive_svd = torch.matmul(U_u[:, :r] * S_u[:r].unsqueeze(0), Vh_u[:r, :])

    return {
        "delta_w_rrr": delta_w_rrr,
        "delta_w_naive_svd": delta_w_naive_svd,
        "delta_w_full": delta_w_full,
        "rrr_singular_values": S_m,
        "unconstrained_singular_values": S_u,
        "covariance_eigenvalues": evals.flip(0),
    }


def solve_nullspace_constrained_ridge(
    X: torch.Tensor,
    D: torch.Tensor,
    U_protected: torch.Tensor,
    lam: float,
    rank: int | None = None,
) -> dict[str, torch.Tensor | float]:
    """Solve analytical ridge regression in the orthogonal complement of protected input subspace U_p:
        P = I - U_p U_p^T
        DeltaW U_p = 0 (exact zero interference on columns of U_p).
    """
    orig_dev = X.device
    work_dev = torch.device("cuda") if (torch.cuda.is_available() and X.shape[0] >= 512) else orig_dev
    X64 = X.to(device=work_dev, dtype=torch.float64)
    D64 = D.to(device=work_dev, dtype=torch.float64)
    U64 = U_protected.to(device=work_dev, dtype=torch.float64)

    # Orthonormalize U_protected via QR to guarantee exact projector without allocating d_in x d_in P
    Q_p, _ = torch.linalg.qr(U64, mode="reduced")  # [d_in, k]
    X_perp = X64 - torch.matmul(Q_p, torch.matmul(Q_p.T, X64))

    if rank is None:
        res = solve_ridge_primal(X_perp, D64, lam=lam)
        dw = res["delta_w"].to(device=work_dev)
        delta_w = (dw - torch.matmul( torch.matmul(dw, Q_p), Q_p.T )).to(device=orig_dev).contiguous()
    else:
        res_r = solve_reduced_rank_ridge(X_perp, D64, lam=lam, rank=rank)
        dw = res_r["delta_w_rrr"].to(device=work_dev)
        delta_w = (dw - torch.matmul( torch.matmul(dw, Q_p), Q_p.T )).to(device=orig_dev).contiguous()

    nullspace_leakage = float(torch.linalg.norm(torch.matmul(delta_w.to(work_dev), Q_p), ord="fro").item())
    return {
        "delta_w": delta_w,
        "orthonormal_basis": Q_p.to(device=orig_dev),
        "nullspace_leakage_fro": nullspace_leakage,
    }


def factorize_delta_w_to_lora(
    delta_w: torch.Tensor,
    rank: int,
    lora_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Factorize an analytical update DeltaW in R^{d_out x d_in} into LoRA matrices (B, A)
    such that (lora_alpha / rank) * (B @ A) = SVD_r(DeltaW).
    """
    orig_dev = delta_w.device
    if torch.cuda.is_available() and delta_w.numel() > 100_000:
        dw_work = delta_w.to(device="cuda", dtype=torch.float32)
        U, S, Vh = torch.linalg.svd(dw_work, full_matrices=False)
        U = U.to(device=orig_dev, dtype=torch.float64)
        S = S.to(device=orig_dev, dtype=torch.float64)
        Vh = Vh.to(device=orig_dev, dtype=torch.float64)
    else:
        dw64 = delta_w.to(torch.float64)
        U, S, Vh = torch.linalg.svd(dw64, full_matrices=False)
    r = min(rank, S.shape[0])
    scale = float(lora_alpha) / float(rank)

    s_scaled = (S[:r] / max(1e-12, scale)).clamp(min=0.0).sqrt()
    B_r = U[:, :r] * s_scaled.unsqueeze(0)  # [d_out, r]
    A_r = s_scaled.unsqueeze(1) * Vh[:r, :]  # [r, d_in]

    if r < rank:
        B_pad = torch.zeros((delta_w.shape[0], rank), dtype=torch.float64, device=orig_dev)
        A_pad = torch.zeros((rank, delta_w.shape[1]), dtype=torch.float64, device=orig_dev)
        B_pad[:, :r] = B_r
        A_pad[:r, :] = A_r
        B_r, A_r = B_pad, A_pad

    recon = scale * torch.matmul(B_r, A_r)
    return B_r, A_r, recon


def effective_rank(singular_values: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Roy & Vetterli (2007) entropy-based effective rank from singular values."""
    s = singular_values.to(torch.float64).clamp(min=0.0)
    total = s.sum()
    if float(total.item()) <= eps:
        return 0.0
    p = s / total
    p_pos = p[p > eps]
    entropy = -torch.sum(p_pos * torch.log(p_pos))
    return float(torch.exp(entropy).item())
