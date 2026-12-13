"""
loss.py — Pure multi-positive InfoNCE loss. No auxiliary terms.

The ONLY loss is cross-entropy over [positive_score, neg_1, ..., neg_N].
All geometric signal comes through the scoring function, not through
separate regularizers. This is what worked best in hyperbolic (warmup=9999).
"""

import torch
import torch.nn.functional as F

try:
    from .quantum_score import quantum_cone_score
    from .quantum_ops   import EPS
except ImportError:
    from quantum_score import quantum_cone_score
    from quantum_ops   import EPS


def quantum_cone_loss(
    pos_parents:    list[dict],       # list of K parent embed-dicts [B each]
    child_embed:    dict,             # child embed-dict [B]
    neg_embeds:     list[dict],       # list of negative embed-dicts [B each]
    eta:            float = 0.5,
    lambda_pur:     float = 0.5,      # purity ordering weight (analog of γ in hyp)
    fidelity_power: float = 2.0,
    temperature:    float = 0.07,
    **kwargs,
) -> tuple[torch.Tensor, dict]:
    """
    Pure InfoNCE. No aux losses. No curriculum. No warmup.

    Args:
        pos_parents: list of K dicts, each {"L": [B,d,r], "s": [B]}
        child_embed: dict {"L": [B,d,r], "s": [B]}
        neg_embeds:  list of N dicts, each {"L": [B,d,r], "s": [B]}
        eta:         depth weight in score function
        lambda_pur:  purity-ordering weight (quantum cone-angle analog)
        fidelity_power: sharpening exponent
        temperature: InfoNCE temperature τ
    """
    K = len(pos_parents)
    device = child_embed["L"].device

    # ── Score positives ───────────────────────────────────────────────────
    pos_scores = []
    pos_geos   = []
    for p_emb in pos_parents:
        s, geo = quantum_cone_score(
            p_emb, child_embed,
            eta=eta, lambda_pur=lambda_pur, fidelity_power=fidelity_power,
        )
        pos_scores.append(s / temperature)
        pos_geos.append(geo)

    # ── Score negatives ───────────────────────────────────────────────────
    neg_scores = []
    neg_geos   = []
    for n_emb in neg_embeds:
        s, geo = quantum_cone_score(
            n_emb, child_embed,
            eta=eta, lambda_pur=lambda_pur, fidelity_power=fidelity_power,
        )
        neg_scores.append(s / temperature)
        neg_geos.append(geo)

    # ── Multi-positive InfoNCE ────────────────────────────────────────────
    all_scores = torch.stack(pos_scores + neg_scores, dim=1)   # [B, K+N]
    B = all_scores.shape[0]

    loss = torch.tensor(0.0, device=device)
    for k in range(K):
        idx    = [k] + [i for i in range(K + len(neg_scores)) if i != k]
        logits = all_scores[:, idx]
        loss = loss + F.cross_entropy(
            logits,
            torch.zeros(B, dtype=torch.long, device=device),
        )
    loss = loss / K

    # ── Logging stats ─────────────────────────────────────────────────────
    def _m(t):
        return t.mean().item() if isinstance(t, torch.Tensor) else t

    def _neg_mean(key):
        if not neg_geos:
            return 0.0
        return sum(g[key].mean().item() for g in neg_geos) / len(neg_geos)

    fid_pos = torch.cat([g["fidelity"] for g in pos_geos])
    s_p_pos = torch.cat([g["s_p"] for g in pos_geos])
    s_c_pos = torch.cat([g["s_c"] for g in pos_geos])

    log_stats = {
        "pos/fidelity":       _m(fid_pos),
        "pos/fidelity_sharp": _m(torch.cat([g["fidelity_sharp"] for g in pos_geos])),
        "pos/purity_p":       _m(torch.cat([g["purity_p"] for g in pos_geos])),
        "pos/purity_c":       _m(torch.cat([g["purity_c"] for g in pos_geos])),
        "pos/purity_gap":     _m(torch.cat([g["purity_gap"] for g in pos_geos])),
        "pos/depth_diff":     _m(s_c_pos - s_p_pos),
        "pos/s_p":            _m(s_p_pos),
        "pos/s_c":            _m(s_c_pos),
        "neg/fidelity":       _neg_mean("fidelity"),
        "neg/purity_gap":     _neg_mean("purity_gap"),
        "neg/depth_diff":     sum(
            (g["s_c"] - g["s_p"]).mean().item() for g in neg_geos
        ) / max(len(neg_geos), 1),
        "ratio/fid_pos_neg":  _m(fid_pos) / max(_neg_mean("fidelity"), EPS),
        "loss/total":         loss.item(),
    }

    return loss, log_stats
