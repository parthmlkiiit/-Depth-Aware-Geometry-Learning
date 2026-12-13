"""
hyp_ops.py — Möbius-closed hyperbolic operations on the Poincaré ball.

Convention: curvature parameter c > 0 (manifold curvature = -c).
Ball: { x ∈ R^d : c * ||x||² < 1 }

ALL operations are guaranteed to return points inside the ball.
"""
import torch
import torch.nn.functional as F

EPS = 1e-8
MAX_NORM = 1.0 - 1e-5  # safety margin from boundary


def clamp_ball(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Hard clamp: project any escaped point back inside the ball."""
    max_norm = MAX_NORM / (c.sqrt() + EPS)
    norm = x.norm(dim=-1, keepdim=True).clamp_min(EPS)
    cond = norm > max_norm
    return torch.where(cond, x * max_norm / norm, x)


def exp_map_0(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """
    Exp map at origin: T_0 H -> B^d_c
      exp_0^c(v) = tanh(√c ‖v‖) / (√c ‖v‖) · v
    """
    sqrt_c = c.sqrt()
    norm = v.norm(dim=-1, keepdim=True).clamp_min(EPS)
    out = (torch.tanh(sqrt_c * norm) / (sqrt_c * norm)) * v
    return clamp_ball(out, c)  # guarantee ||x|| < 1/sqrt(c)


def log_map_0(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """
    Log map at origin: B^d_c -> T_0 H
      log_0^c(x) = arctanh(√c ‖x‖) / (√c ‖x‖) · x
    """
    sqrt_c = c.sqrt()
    norm = x.norm(dim=-1, keepdim=True).clamp_min(EPS)
    cx = (sqrt_c * norm).clamp(EPS, 1.0 - EPS)
    return (torch.arctanh(cx) / (sqrt_c * norm)) * x


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """
    Möbius addition: x ⊕_c y — CLOSED in B^d_c always.
      (1 + 2c<x,y> + c‖y‖²)x + (1 − c‖x‖²)y
      ─────────────────────────────────────────
       1 + 2c<x,y> + c²‖x‖²‖y‖²
    """
    x2  = (x * x).sum(-1, keepdim=True)
    y2  = (y * y).sum(-1, keepdim=True)
    xy  = (x * y).sum(-1, keepdim=True)
    num   = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = (1 + 2 * c * xy + c * c * x2 * y2).clamp_min(EPS)
    return clamp_ball(num / denom, c)


def exp_map_x(x: torch.Tensor, v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """
    Exp map at arbitrary point x:
      exp_x^c(v) = x ⊕_c exp_0^c( λ_x/2 · v )
    where λ_x = 2/(1 - c‖x‖²) is the conformal factor.
    """
    x2 = (x * x).sum(-1, keepdim=True)
    lam = 2.0 / (1 - c * x2).clamp_min(EPS)
    return mobius_add(x, exp_map_0((lam / 2.0) * v, c), c)


def log_map_x(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """
    Log map at arbitrary point x:
      log_x^c(y) = (2 / (√c · λ_x)) · arctanh(√c ‖(-x)⊕y‖) · ((-x)⊕y)/‖((-x)⊕y)‖
    Returns a tangent vector at x.
    """
    x2 = (x * x).sum(-1, keepdim=True)
    lam = 2.0 / (1 - c * x2).clamp_min(EPS)
    add = mobius_add(-x, y, c)
    add_norm = add.norm(dim=-1, keepdim=True).clamp_min(EPS)
    sqrt_c = c.sqrt()
    cx = (sqrt_c * add_norm).clamp(EPS, 1.0 - EPS)
    return ((2.0 / (sqrt_c * lam)) * torch.arctanh(cx) / add_norm) * add


def poincare_dist(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """
    Poincaré distance: d_c(x,y) = (2/√c) · arctanh(√c ‖(-x)⊕y‖)
    Shape: [...] -> [...]  (last dim consumed).
    """
    sqrt_c = c.sqrt()
    add = mobius_add(-x, y, c)
    add_norm = add.norm(dim=-1).clamp_min(EPS)
    return (2.0 / sqrt_c) * torch.arctanh((sqrt_c * add_norm).clamp(EPS, 1.0 - EPS))


def mobius_matvec(M: torch.Tensor, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """
    Möbius matrix-vector product: M ⊗_c x = exp_0^c( M · log_0^c(x) )
    This is the hyperbolic-closed linear transform.
    """
    v  = log_map_0(x, c)   # tangent space at 0
    Mv = v @ M.t()          # linear in tangent space
    return exp_map_0(Mv, c)  # back to manifold
