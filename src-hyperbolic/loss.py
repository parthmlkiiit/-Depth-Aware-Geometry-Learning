"""
loss.py — Multi-positive InfoNCE + auxiliary geometry losses.

v4: Uses the cubic-angular score function from cone.py v4.
    Aux losses remain the same (they directly train each geometric component).
    Score function sharpening handles discrimination; aux losses handle convergence.
"""
import torch
import torch.nn.functional as F

from .cone import curved_score

EPS = 1e-8


def _aux_weight(epoch: int, warmup: int, ramp: int = 5) -> float:
    """Curriculum ramp: 0 before warmup, linearly to 1 over ramp epochs."""
    if epoch <= warmup:
        return 0.0
    return min(1.0, (epoch - warmup) / ramp)


def hyperbolic_cone_loss(
    model_c:        torch.Tensor,
    pos_parents:    list[dict],       # list of K parent embed-dicts [B each]
    child_embed:    dict,             # child embed-dict [B]
    neg_embeds:     list[dict],       # list of negative embed-dicts [B each]
    alpha: float, beta: float, gamma: float, eta: float,
    temperature:    float = 0.07,
    lambda_dir:      float = 0.5,
    lambda_cone:     float = 0.5,
    lambda_kappa:    float = 0.3,
    lambda_depth:    float = 0.5,
    lambda_boundary: float = 0.3,
    kappa_margin:    float = 0.1,
    depth_margin:    float = 0.5,
    aux_weight:      float = 1.0,
    **kwargs,
) -> tuple[torch.Tensor, dict]:
    """Returns (loss scalar, log_stats dict)."""

    from .hyp_ops import log_map_x, EPS as HYP_EPS

    K = len(pos_parents)

    # ── Score positives and negatives ──────────────────────────────────────
    pos_scores = []
    pos_geos   = []
    for p_emb in pos_parents:
        s, geo = curved_score(p_emb, child_embed, model_c, alpha, beta, gamma, eta)
        pos_scores.append(s / temperature)
        pos_geos.append(geo)

    neg_scores = []
    neg_geos   = []
    for n_emb in neg_embeds:
        s, geo = curved_score(n_emb, child_embed, model_c, alpha, beta, gamma, eta)
        neg_scores.append(s / temperature)
        neg_geos.append(geo)

    # ── Multi-positive InfoNCE ─────────────────────────────────────────────
    all_scores = torch.stack(pos_scores + neg_scores, dim=1)
    B = all_scores.shape[0]
    info_loss = torch.tensor(0.0, device=all_scores.device)
    for k in range(K):
        idx    = [k] + [i for i in range(K + len(neg_scores)) if i != k]
        logits = all_scores[:, idx]
        info_loss = info_loss + F.cross_entropy(
            logits,
            torch.zeros(B, dtype=torch.long, device=logits.device)
        )
    info_loss = info_loss / K

    # ── Auxiliary geometry losses ──────────────────────────────────────────
    max_safe = 0.90 / (model_c.sqrt() + HYP_EPS)

    L_dir_sum      = torch.tensor(0.0, device=all_scores.device)
    L_cone_sum     = torch.tensor(0.0, device=all_scores.device)
    L_kappa_sum    = torch.tensor(0.0, device=all_scores.device)
    L_depth_sum    = torch.tensor(0.0, device=all_scores.device)
    L_boundary_sum = torch.tensor(0.0, device=all_scores.device)

    for p_emb in pos_parents:
        delta_pc   = log_map_x(p_emb["x"], child_embed["x"], model_c)
        delta_unit = F.normalize(delta_pc, dim=-1)
        kappa_p_g  = p_emb["kappa"].unsqueeze(-1)
        axis       = F.normalize(p_emb["v"] + 2.0 * kappa_p_g * p_emb["u"], dim=-1)
        dir_align_g = (axis * delta_unit).sum(-1)
        L_dir_sum = L_dir_sum + (-dir_align_g.mean())

        cos_c    = dir_align_g.clamp(-1 + HYP_EPS, 1 - HYP_EPS)
        angle_g  = torch.acos(cos_c)
        L_cone_sum = L_cone_sum + F.relu(angle_g - p_emb["theta"]).mean()

        L_kappa_sum = L_kappa_sum + F.relu(
            p_emb["kappa"] - child_embed["kappa"] + kappa_margin
        ).mean()

        L_depth_sum = L_depth_sum + F.relu(
            p_emb["s"] - child_embed["s"] + depth_margin
        ).mean()

        x_norm_p_g = p_emb["x"].norm(dim=-1)
        L_boundary_sum = L_boundary_sum + F.relu(x_norm_p_g - max_safe).mean()

    L_dir      = L_dir_sum / K
    L_cone     = L_cone_sum / K
    L_kappa    = L_kappa_sum / K
    L_depth    = L_depth_sum / K
    L_boundary = L_boundary_sum / K

    x_norm_c_g = child_embed["x"].norm(dim=-1)
    L_boundary = L_boundary + F.relu(x_norm_c_g - max_safe).mean()

    # ── Total loss ────────────────────────────────────────────────────────
    loss = (
        info_loss
        
    )

    # ── Logging stats ─────────────────────────────────────────────────────
    def _m(t): return t.mean().item()
    def _neg_mean(key):
        return sum(g[key].mean().item() for g in neg_geos) / max(len(neg_geos), 1)

    dir_pos = torch.cat([g["dir_align"] for g in pos_geos])
    s_p_pos = torch.cat([g["s_p"] for g in pos_geos])
    s_c_pos = torch.cat([g["s_c"] for g in pos_geos])

    log_stats = {
        "pos/dist_H":        _m(torch.cat([g["dist_H"] for g in pos_geos])),
        "pos/dir_align":     _m(dir_pos),
        "pos/dir_cubic":     _m(torch.cat([g["dir_cubic"] for g in pos_geos])),
        "pos/depth_diff":    _m(s_c_pos - s_p_pos),
        "pos/order_penalty": _m(torch.cat([g["order_penalty"] for g in pos_geos])),
        "pos/angle_deg":     _m(torch.cat([g["angle_deg"] for g in pos_geos])),
        "pos/norm_angle":    _m(torch.cat([g["norm_angle"] for g in pos_geos])),
        "pos/cone_viol":     _m(torch.cat([g["cone_viol"] for g in pos_geos])),
        "pos/theta_p_deg":   _m(torch.cat([g["theta_p_deg"] for g in pos_geos])),
        "pos/kappa_p":       _m(torch.cat([g["kappa_p"] for g in pos_geos])),
        "pos/kappa_c":       _m(torch.cat([g["kappa_c"] for g in pos_geos])),
        "pos/kappa_gap":     _m(torch.cat([g["kappa_gap"] for g in pos_geos])),
        "pos/s_p":           _m(s_p_pos),
        "pos/s_c":           _m(s_c_pos),
        "pos/x_norm_p":      _m(torch.cat([g["x_norm_p"] for g in pos_geos])),
        "pos/x_norm_c":      _m(torch.cat([g["x_norm_c"] for g in pos_geos])),
        "neg/dist_H":        _neg_mean("dist_H"),
        "neg/dir_align":     _neg_mean("dir_align"),
        "neg/dir_cubic":     _neg_mean("dir_cubic"),
        "neg/cone_viol":     _neg_mean("cone_viol"),
        "neg/depth_diff":    sum(
            (g["s_c"] - g["s_p"]).mean().item() for g in neg_geos
        ) / max(len(neg_geos), 1),
        "ratio/dist_pos_neg": (
            sum(g["dist_H"].mean().item() for g in pos_geos) / max(K, 1)
        ) / max(_neg_mean("dist_H"), EPS),
        "ratio/dir_pos_neg": _m(dir_pos) / max(abs(_neg_mean("dir_align")), EPS),
        "aux/L_dir":       L_dir.item(),
        "aux/L_cone":      L_cone.item(),
        "aux/L_kappa":     L_kappa.item(),
        "aux/L_depth":     L_depth.item(),
        "aux/L_boundary":  L_boundary.item(),
        "aux/weight":      aux_weight,
        "loss/info":       info_loss.item(),
        "loss/total":      loss.item(),
    }

    return loss, log_stats
