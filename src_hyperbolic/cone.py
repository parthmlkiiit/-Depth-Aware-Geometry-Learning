"""
cone.py — Asymmetric curved cone score S(p, c) with cubic-angular sharpening.

v4 Mathematical redesign:
  Old: S = -α·d_H + β·relu(dir) - γ·relu(s_p-s_c) - η·relu(angle-θ)
       → Linear, saturating, poor discrimination at top-K

  New: S = -α·d_H + β·relu(dir)³ - γ·(angle/θ_p)² + δ·tanh(s_c-s_p)
       → Cubic sharpening of dir_align: 0.9³=0.729 vs 0.7³=0.343 (2.1× gap vs 1.3×)
       → Normalized angle penalty: continuous, differentiable, no relu threshold
       → tanh depth: bounded REWARD for correct ordering (not just penalty)
"""
import torch
import torch.nn.functional as F

from .hyp_ops import poincare_dist, log_map_x, EPS

DIR_POWER = 3  # cubic sharpening exponent


def curved_score(
    p: dict,
    child: dict,
    c: torch.Tensor,
    alpha: float = 1.0,
    beta:  float = 2.0,
    gamma: float = 1.0,
    eta:   float = 0.5,
    **kwargs,                   # absorb unused scorer args
) -> tuple[torch.Tensor, dict]:
    """
    Compute S(parent, child) with cubic-angular scoring.

    S(p,c) = -α·d_H                     [proximity]
           + β·relu(dir_align)^3         [cubic directional sharpening]
           - γ·(angle/θ_p)^2            [normalized cone deviation]
           + η·tanh(s_c - s_p)          [bounded depth reward]
    """

    # ── 1. Hyperbolic distance ────────────────────────────────────────────
    dist_H = poincare_dist(p["x"], child["x"], c)

    # ── 2. Direction from parent to child in tangent space ────────────────
    delta_pc      = log_map_x(p["x"], child["x"], c)
    delta_norm    = delta_pc.norm(dim=-1, keepdim=True).clamp_min(EPS)
    delta_pc_unit = delta_pc / delta_norm

    # ── 3. Curved trajectory axis ─────────────────────────────────────────
    kappa_p = p["kappa"].unsqueeze(-1)
    axis    = p["v"] + 2.0 * kappa_p * p["u"]
    axis    = F.normalize(axis, dim=-1)

    # ── 4. Directional alignment ──────────────────────────────────────────
    dir_align = (axis * delta_pc_unit).sum(dim=-1)      # [-1, 1]

    # ── 5. Angular measures ───────────────────────────────────────────────
    cos_clamped = dir_align.clamp(-1.0 + EPS, 1.0 - EPS)
    angle       = torch.acos(cos_clamped)               # [0, π]
    theta_safe  = p["theta"].clamp_min(EPS)
    norm_angle  = angle / theta_safe                     # relative: 0=on axis, 1=boundary
    cone_viol   = F.relu(angle - p["theta"])             # for logging only

    # ── 6. Depth ──────────────────────────────────────────────────────────
    depth_diff    = child["s"] - p["s"]
    order_penalty = F.relu(-depth_diff)                  # for logging only

    # ── 7. Score (cubic-angular) ──────────────────────────────────────────
    dir_cubic    = F.relu(dir_align).pow(DIR_POWER)      # [0, 1] sharpened
    angle_pen    = norm_angle.pow(2)                      # quadratic falloff
    depth_reward = torch.tanh(depth_diff)                 # bounded [-1, 1]

    score = (
        - alpha * dist_H
        + beta  * dir_cubic
        - gamma * angle_pen
        #+ eta   * depth_reward
    )

    # ── 8. Geometry for logging ───────────────────────────────────────────
    kappa_gap = child["kappa"] - p["kappa"]
    components = {
        "dist_H":         dist_H.detach().float(),
        "dir_align":      dir_align.detach().float(),
        "dir_cubic":      dir_cubic.detach().float(),
        "depth_diff":     depth_diff.detach().float(),
        "order_penalty":  order_penalty.detach().float(),
        "angle_deg":      angle.detach().float().mul(180 / torch.pi),
        "norm_angle":     norm_angle.detach().float(),
        "cone_viol":      cone_viol.detach().float(),
        "theta_p_deg":    p["theta"].detach().float().mul(180 / torch.pi),
        "kappa_p":        p["kappa"].detach().float(),
        "kappa_c":        child["kappa"].detach().float(),
        "kappa_gap":      kappa_gap.detach().float(),
        "s_p":            p["s"].detach().float(),
        "s_c":            child["s"].detach().float(),
        "x_norm_p":       p["x"].norm(dim=-1).detach().float(),
        "x_norm_c":       child["x"].norm(dim=-1).detach().float(),
    }

    return score, components
