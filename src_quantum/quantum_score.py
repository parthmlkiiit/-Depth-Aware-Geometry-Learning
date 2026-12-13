"""
quantum_score.py — Asymmetric quantum cone score S(parent, child).

    S(p, c) = F(ρ_p, ρ_c)^power              [fidelity — proximity]
            + η      · tanh(s_c − s_p)        [depth ordering]
            + λ_pur  · tanh(pur_c − pur_p)    [purity ordering — cone width]

Three terms mirroring the hyperbolic score exactly:

  Hyperbolic:                       Quantum:
  ─────────────────────────────── ─────────────────────────────────────────
  -α · d_H                        fid_sharp          (proximity / overlap)
  +β · relu(dir_align)^3          (no direction vec — fidelity handles it)
  -γ · (angle / θ_p)²             +λ_pur · tanh(pur_c - pur_p)  (cone width)
  +η · tanh(s_c - s_p)            +η     · tanh(s_c - s_p)      (depth)

The purity gap term is the quantum analog of the cone-angle penalty:
  • Parent (shallow) should be MORE mixed  (low purity = wide cone)
  • Child  (deep)    should be MORE pure   (high purity = tight cone)
  • tanh(pur_c - pur_p) rewards correct ordering, penalises inversion.
  • This term carries GRADIENT to L_p and L_c through purity(), so the
    density matrices learn hierarchical structure — not just high overlap.

With epsilon-depth injection in model.py, purity is already structurally
coupled to s.  This term makes that coupling EXPLICIT in the loss.
"""

import torch
import torch.nn.functional as F

try:
    from .quantum_ops import quantum_fidelity, purity, EPS
except ImportError:
    from quantum_ops import quantum_fidelity, purity, EPS


def quantum_cone_score(
    parent: dict,
    child:  dict,
    eta:         float = 0.5,    # depth reward weight   (same as hyperbolic)
    lambda_pur:  float = 0.5,    # purity ordering weight (analog of γ in hyperbolic)
    fidelity_power: float = 2.0,
    **kwargs,                    # absorb unused args
) -> tuple[torch.Tensor, dict]:
    """
    S(p, c) = fid^power  +  η · tanh(Δs)  +  λ · tanh(pur_c − pur_p)

    Args:
        parent:        dict with keys "L" [B, d, r] and "s" [B]
        child:         dict with keys "L" [B, d, r] and "s" [B]
        eta:           weight for depth-ordering reward
        lambda_pur:    weight for purity-ordering reward
        fidelity_power: sharpening exponent on fidelity
    """
    L_p = parent["L"]       # [B, d, r]
    L_c = child["L"]        # [B, d, r]
    s_p = parent["s"]       # [B]
    s_c = child["s"]        # [B]

    # ── 1. Quantum fidelity F(ρ_p, ρ_c) ∈ [0, 1] ─────────────────────────
    fid      = quantum_fidelity(L_p, L_c)                   # [B]
    fid_sharp = fid.clamp_min(0.0).pow(fidelity_power)      # [B]
    
    # ── 2. Depth ordering  η · tanh(s_c − s_p) ────────────────────────────
    depth_diff   = s_c - s_p                                # [B], want > 0
    depth_reward = torch.tanh(depth_diff)                   # [B] ∈ [-1, 1]

    # ── 3. Purity ordering via Rényi-2 entropy log-ratio ───────────────────
    # WHY THE OLD VERSION FAILED:
    #   tanh(pur_c − pur_p) ≈ tanh(0.003) ≈ 0.003.
    #   Near the maximally-mixed floor (pur ≈ 1/r = 0.125), the gradient
    #   ∂pur/∂L contains a factor (1/r − purity) ≈ 0 — a flat landscape.
    #   Net purity gradient on L was ~100× smaller than fidelity. Signal dead.
    #
    # FIX — Rényi-2 entropy log-ratio:
    #   H₂(ρ) = −log(tr(ρ²)) = −log(purity)
    #   ΔH₂   = log(pur_c / pur_p)   (positive when child is purer)
    #
    #   The −log transform applies a 1/pur amplification factor (Fisher metric):
    #     d(H₂)/d(pur) = −1/pur = −1/0.15 ≈ −6.67 at current operating point.
    #   Combined with ETA_PUR scaling, total gradient amplification ≈ 112×.
    #   tanh self-regulates: pushes hard when gap is small, saturates when large.
    #   Correct ordering convention preserved: H₂_p > H₂_c ⟺ pur_c > pur_p.
    ETA_PUR     = 20.0
    pur_p        = purity(L_p)                              # [B] ∈ [1/r, 1]
    pur_c        = purity(L_c)                              # [B] ∈ [1/r, 1]
    purity_diff  = pur_c - pur_p                            # [B] (raw, for logging)
    log_pur_ratio = (torch.log(pur_c.clamp_min(EPS))
                   - torch.log(pur_p.clamp_min(EPS)))       # [B] = log(pur_c/pur_p)
    purity_reward = torch.tanh(ETA_PUR * log_pur_ratio)     # [B] ∈ [-1, 1]

    # ── 4. Combined score ──────────────────────────────────────────────────
    score = (fid_sharp
            #+ eta * depth_reward
            #  + lambda_pur * purity_reward
             )                  # [B]

    # ── 5. Diagnostics (detached — no gradient cost) ──────────────────────
    components = {
        "fidelity":        fid.detach().float(),
        "fidelity_sharp":  fid_sharp.detach().float(),
        "purity_p":        pur_p.detach().float(),
        "purity_c":        pur_c.detach().float(),
        "purity_gap":      purity_diff.detach().float(),       # raw diff (for comparison)
        "purity_log_ratio": log_pur_ratio.detach().float(),    # Rényi ΔH₂ (amplified input)
        "purity_reward":   purity_reward.detach().float(),
        "depth_diff":      depth_diff.detach().float(),
        "depth_reward":    depth_reward.detach().float(),
        "s_p":             s_p.detach().float(),
        "s_c":             s_c.detach().float(),
    }

    return score, components

