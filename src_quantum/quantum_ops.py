"""
quantum_ops.py — Core quantum-geometric operations for the Quantum Cone framework.

All operations work on the rank-r square-root factorization:
    ρ_i = L_i L_i^T / tr(L_i L_i^T),   L_i ∈ R^{d × r}

This guarantees ρ_i ≽ 0 and tr(ρ_i) = 1 by construction.

Key design decisions for numerical stability:
  • Fidelity is computed via SVD of the r×r matrix M = L̃_u^T L̃_v,
    never the full d×d density matrix.  Cost: O(B · d · r²) + O(B · r³).
  • All sqrt / division operations use additive ε clamping.
  • Purity is computed via the r×r Gram matrix G = L^T L,
    then tr(G²) / Z², avoiding d×d materialization.
"""

import torch
import torch.nn.functional as F

EPS = 1e-8


# ─────────────────────────────────────────────────────────────────────────────
# Trace normalization factor
# ─────────────────────────────────────────────────────────────────────────────

def trace_norm_factor(L: torch.Tensor) -> torch.Tensor:
    """
    Compute Z_i = tr(L_i L_i^T) = ||L_i||_F^2  for each batch element.

    Args:
        L: [B, d, r] — square-root factors.
    Returns:
        Z: [B] — trace normalization factors (always > 0).
    """
    # ||L_i||_F^2 = sum of all squared elements per batch
    Z = (L * L).sum(dim=(-2, -1))                          # [B]
    return Z.clamp_min(EPS)


# ─────────────────────────────────────────────────────────────────────────────
# Normalized square-root factors
# ─────────────────────────────────────────────────────────────────────────────

def normalize_L(L: torch.Tensor) -> torch.Tensor:
    """
    Compute L̃_i = L_i / sqrt(Z_i) so that ρ_i = L̃_i L̃_i^T has tr(ρ_i) = 1.

    Args:
        L: [B, d, r]
    Returns:
        L_tilde: [B, d, r]
    """
    Z = trace_norm_factor(L)                                # [B]
    sqrt_Z = Z.sqrt().clamp_min(EPS)                        # [B]
    return L / sqrt_Z.unsqueeze(-1).unsqueeze(-1)           # [B, d, r]


# ─────────────────────────────────────────────────────────────────────────────
# Quantum Fidelity  F(ρ_u, ρ_v)
# ─────────────────────────────────────────────────────────────────────────────

def quantum_fidelity(L_u: torch.Tensor, L_v: torch.Tensor) -> torch.Tensor:
    """
    Compute the quantum fidelity F(ρ_u, ρ_v) using the product formula:

        F(ρ_u, ρ_v) = || sqrt(ρ_u) sqrt(ρ_v) ||_nuc²
                     = ( Σ_i σ_i(L̃_u^T L̃_v) )²

    where σ_i are the singular values of the r×r matrix M = L̃_u^T L̃_v.

    This avoids computing d×d matrix square roots entirely.

    Args:
        L_u: [B, d, r] — parent square-root factors (unnormalized OK).
        L_v: [B, d, r] — child  square-root factors (unnormalized OK).
    Returns:
        F: [B] — fidelity values in [0, 1].

    Mathematical reference (Eq. from §1.2 of implementation plan):
        F = (Σ_i σ_i(M))²  where  M = L̃_u^T L̃_v,  L̃ = L / √Z
    """
    # ── 1. Normalize: L̃ = L / √Z  ──────────────────────────────────────
    L_u_tilde = normalize_L(L_u)                            # [B, d, r]
    L_v_tilde = normalize_L(L_v)                            # [B, d, r]

    # ── 2. Compute r×r cross-Gram matrix  M = L̃_u^T L̃_v  ─────────────
    # [B, r, d] @ [B, d, r] → [B, r, r]
    M = torch.bmm(L_u_tilde.transpose(-2, -1), L_v_tilde)  # [B, r, r]

    # ── 3. SVD of M to get singular values ──────────────────────────────
    # σ_i(M) — only need singular values, not full U/V
    # torch.linalg.svdvals is numerically stable and autograd-compatible
    sigma = torch.linalg.svdvals(M)                         # [B, r]

    # Clamp to avoid negative singular values from numerical noise
    sigma = sigma.clamp_min(0.0)

    # ── 4. Fidelity = (Σ σ_i)²  ────────────────────────────────────────
    nuclear_norm = sigma.sum(dim=-1)                        # [B]
    fidelity = nuclear_norm.pow(2)                          # [B]

    # Clamp to [0, 1] (can exceed 1 slightly due to float precision)
    return fidelity.clamp(0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Bures Distance  D_B(ρ_u, ρ_v)
# ─────────────────────────────────────────────────────────────────────────────

def bures_distance(L_u: torch.Tensor, L_v: torch.Tensor) -> torch.Tensor:
    """
    Compute the Bures distance between two density matrices:

        D_B(ρ_u, ρ_v) = sqrt( 2 · (1 - sqrt(F(ρ_u, ρ_v))) )

    This is a proper metric on the space of density matrices and
    plays the role of the Poincaré distance d_H in the hyperbolic system.

    Args:
        L_u: [B, d, r]
        L_v: [B, d, r]
    Returns:
        D_B: [B] — Bures distance values ≥ 0.
    """
    F = quantum_fidelity(L_u, L_v)                          # [B]

    # sqrt(F), clamped to avoid NaN gradient at F=0
    sqrt_F = F.clamp_min(EPS * EPS).sqrt()                  # [B]

    # D_B = sqrt(2 · (1 - sqrt(F))), clamped for sqrt stability
    inner = (2.0 * (1.0 - sqrt_F)).clamp_min(0.0)          # [B]
    return inner.sqrt()                                     # [B]


# ─────────────────────────────────────────────────────────────────────────────
# Purity  tr(ρ²)
# ─────────────────────────────────────────────────────────────────────────────

def purity(L: torch.Tensor) -> torch.Tensor:
    """
    Compute the purity of a density matrix:

        purity(ρ) = tr(ρ²) = tr((L L^T)²) / Z²
                  = ||L^T L||_F² / Z²
                  = tr((L^T L)²) / Z²

    where Z = tr(L L^T) = ||L||_F².

    Computed entirely via the r×r Gram matrix G = L^T L, so cost is
    O(B · d · r²) for the matmul + O(B · r²) for the Frobenius norm.

    Args:
        L: [B, d, r]
    Returns:
        pur: [B] — purity values in [1/d, 1].
            1/d = maximally mixed (widest cone, root-like),
            1   = pure state (tightest cone, leaf-like).
    """
    Z = trace_norm_factor(L)                                # [B]

    # G = L^T L  → [B, r, r]
    G = torch.bmm(L.transpose(-2, -1), L) # [B, r, r]     
    assert L.ndim == 3             

    # tr(G²) = ||G||_F² (since G is symmetric PSD, tr(G²) = sum of squared elements)
    G_sq_trace = (G * G).sum(dim=(-2, -1))                  # [B]

    # purity = tr(G²) / Z²
    pur = G_sq_trace / (Z * Z).clamp_min(EPS)               # [B]

    # Clamp min only — purity can exceed 1 slightly due to float noise at
    # the boundary, but a hard upper clamp(1) kills the gradient when a
    # state becomes fully pure, preventing the model from learning back.
    return pur.clamp_min(0.0)
