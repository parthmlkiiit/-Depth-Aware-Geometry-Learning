"""
evaluator.py — MR, MRR, Recall@k, Hit@k, Precision@k for hyperbolic cone taxonomy expansion.

v5: Correct multi-gold evaluation — ALL gold parents are considered per query.
    Previously (v4) only the best-rank gold was kept, which inflated all metrics.
    Now uses the list-of-lists all_ranks structure as specified by supervisor:

        all_ranks = [[rank_g1, rank_g2, ...],   # query 1 (multiple golds)
                     [rank_g1],                  # query 2 (single gold)
                     ...]

    Metric definitions:
      macro_MR   = mean over queries of (mean gold rank per query)
      micro_MR   = mean over ALL individual gold ranks
      MRR        = mean(1/r) over all individual gold ranks  [micro]
      Recall@k   = fraction of all gold instances ranked <= k
      Hit@k      = fraction of queries with AT LEAST ONE gold in top-k
      Precision@k = (gold instances in top-k) / (n_queries * k)
      MRR_s10    = scaled MRR as in PinSAGE (ceil(r/10) denominator)
"""
import itertools
import numpy as np
import torch
from typing import Dict, List
from .cone import curved_score
from .hyp_ops import EPS


# ─────────────────────────────────────────────────────────────────────────────
# Metric functions
# all_ranks: List[List[int]]  — one inner list per query, each entry is a rank
# ─────────────────────────────────────────────────────────────────────────────

def macro_mr(all_ranks: List[List[int]]) -> float:
    """Mean of per-query mean ranks (macro average)."""
    return float(np.array([np.array(r).mean() for r in all_ranks]).mean())


def micro_mr(all_ranks: List[List[int]]) -> float:
    """Mean rank over all individual gold instances (micro average)."""
    return float(np.array(list(itertools.chain(*all_ranks))).mean())


def recall_at_k(all_ranks: List[List[int]], k: int) -> float:
    """Fraction of ALL gold instances that are ranked <= k."""
    rank_positions = np.array(list(itertools.chain(*all_ranks)))
    hits = int(np.sum(rank_positions <= k))
    return hits / len(rank_positions)


def hit_at_k(all_ranks: List[List[int]], k: int) -> float:
    """Fraction of queries where AT LEAST ONE gold is ranked <= k."""
    hits = sum(1 for ranks in all_ranks if any(r <= k for r in ranks))
    return hits / len(all_ranks)


def precision_at_k(all_ranks: List[List[int]], k: int) -> float:
    """(Gold instances in top-k) / (n_queries * k)."""
    rank_positions = np.array(list(itertools.chain(*all_ranks)))
    hits = int(np.sum(rank_positions <= k))
    return hits / (len(all_ranks) * k)


def mrr_metric(all_ranks: List[List[int]]) -> float:
    """Mean Reciprocal Rank over all individual gold instances (micro MRR)."""
    rank_positions = np.array(list(itertools.chain(*all_ranks)), dtype=float)
    return float((1.0 / rank_positions).mean())


def mrr_scaled_10(all_ranks: List[List[int]]) -> float:
    """Scaled MRR — ceil(r/10) denominator, as in PinSAGE (eq. 2)."""
    rank_positions = np.array(list(itertools.chain(*all_ranks)), dtype=float)
    scaled = np.ceil(rank_positions / 10.0)
    return float((1.0 / scaled).mean())


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation function
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model, node_embeds, node_list, queries, gold_parents,
    node_h, query_h, cfg, device,
    anchor_nodes: set = None,
) -> dict:
    model.eval()
    c = model.c

    # Strip anchor nodes from the candidate pool — they must never be
    # ranked as a parent answer (__root__ has no semantic meaning as an answer).
    if anchor_nodes:
        keep_idx  = [i for i, n in enumerate(node_list) if n not in anchor_nodes]
        node_list = [node_list[i] for i in keep_idx]
        if node_h is not None:
            node_h = node_h[keep_idx] if hasattr(node_h, '__getitem__') else node_h

    N, BSZ = len(node_list), 256

    # ── Encode seed nodes ─────────────────────────────────────────────────
    if node_h is None:
        all_texts = [
            f"{n}: {getattr(cfg, '_taxo_defs', {}).get(n, '')}"
            if getattr(cfg, '_taxo_defs', {}).get(n) else n
            for n in node_list
        ]
        h_batches = []
        for i in range(0, N, BSZ):
            enc = model.tokenizer(
                all_texts[i:i+BSZ], padding=True, truncation=True,
                max_length=96, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                out = model.bert(**enc)
            h_batches.append(out.last_hidden_state[:, 0, :].cpu())
        node_h_local = torch.cat(h_batches, dim=0)
    else:
        node_h_local = node_h

    all_node_embeds = []
    for i in range(0, N, BSZ):
        h_batch = node_h_local[i:i+BSZ].to(device)
        emb = model(h_batch)
        all_node_embeds.append({k: v.cpu() for k, v in emb.items()})

    seed_emb = {}
    for key in all_node_embeds[0]:
        seed_emb[key] = torch.cat([b[key] for b in all_node_embeds], dim=0)

    # ── Eval per query ────────────────────────────────────────────────────
    # all_ranks[i] = list of ranks for every gold parent of query i
    all_ranks: List[List[int]] = []
    geo_dist_pos, geo_dist_all, geo_angle_pos = [], [], []
    per_query_preds: list = []

    n_top_store = getattr(cfg, "n_pred_top_k_store", 10)

    for q_name in queries:
        golds = gold_parents.get(q_name, [])
        if not golds:
            continue
        gold_set = set(golds)

        h_q = query_h[q_name].unsqueeze(0).to(device)
        q_emb = model(h_q)
        q_emb_cpu = {k: v.cpu() for k, v in q_emb.items()}

        B = N
        q_exp = {
            "x":     q_emb_cpu["x"].expand(B, -1),
            "v":     q_emb_cpu["v"].expand(B, -1),
            "u":     q_emb_cpu["u"].expand(B, -1),
            "theta": q_emb_cpu["theta"].expand(B),
            "kappa": q_emb_cpu["kappa"].expand(B),
            "s":     q_emb_cpu["s"].expand(B),
        }

        scores, geo = curved_score(
            p=seed_emb, child=q_exp, c=c.cpu(),
            alpha=cfg.alpha, beta=cfg.beta,
            gamma=cfg.gamma, eta=cfg.eta,
        )

        order = scores.argsort(descending=True).tolist()
        score_vals = scores.tolist()
        # Build rank lookup: node_name → rank (1-indexed)
        rank_of = {node_list[node_idx]: rank + 1 for rank, node_idx in enumerate(order)}

        # Collect rank for EVERY gold parent, not just the best
        ranks_per_gold = []
        for gold in golds:
            if gold in rank_of:
                ranks_per_gold.append(rank_of[gold])

        if ranks_per_gold:
            all_ranks.append(ranks_per_gold)

        best_gold_rank = min(ranks_per_gold) if ranks_per_gold else None
        top_k_store = [
            (node_list[order[i]], round(score_vals[order[i]], 4))
            for i in range(min(n_top_store, len(order)))
        ]
        category = (
            "good" if best_gold_rank is not None and best_gold_rank <= 3
            else "ok"  if best_gold_rank is not None and best_gold_rank <= 10
            else "bad"
        )
        per_query_preds.append({
            "query":          q_name,
            "gold":           list(golds),
            "best_gold_rank": best_gold_rank,
            "top_k":          top_k_store,
            "category":       category,
        })

        # Geo diagnostics (unchanged)
        for i, node in enumerate(node_list):
            geo_dist_all.append(geo["dist_H"][i].item())
            if node in gold_set:
                geo_dist_pos.append(geo["dist_H"][i].item())
                geo_angle_pos.append(geo["angle_deg"][i].item())


    if not all_ranks:
        zero_metrics = {
            "MR": 0, "MRR": 0.0, "n_queries": 0,
            "macro_MR": 0, "MRR_s10": 0.0,
            "eval_geo/mean_dist_pos": 0.0, "eval_geo/mean_dist_all": 0.0,
            "eval_geo/mean_angle_pos_deg": 0.0, "eval_geo/dist_ratio_pos_all": 0.0,
        }
        for k in cfg.eval_k:
            zero_metrics[f"R@{k}"]   = 0.0
            zero_metrics[f"Hit@{k}"] = 0.0
            zero_metrics[f"P@{k}"]   = 0.0
        return zero_metrics

    # ── Compute all metrics ───────────────────────────────────────────────
    n_q     = len(all_ranks)
    MR      = micro_mr(all_ranks)        # micro mean rank (standard for taxonomy)
    MacroMR = macro_mr(all_ranks)        # macro mean rank (per-query then average)
    MRR     = mrr_metric(all_ranks)      # micro MRR
    MRR_s10 = mrr_scaled_10(all_ranks)

    # Recall@k  — fraction of all gold instances in top-k
    rec = {k: recall_at_k(all_ranks, k) for k in cfg.eval_k}

    # Hit@k  — fraction of queries with any gold in top-k
    hit = {k: hit_at_k(all_ranks, k) for k in cfg.eval_k}

    # Precision@k
    prec = {k: precision_at_k(all_ranks, k) for k in cfg.eval_k}

    return {
        # Primary (backward-compatible keys used by trainer.py / main_infer.py)
        "MR":       round(MR,      2),
        "MRR":      round(MRR,     4),
        **{f"R@{k}": round(rec[k], 4) for k in cfg.eval_k},
        "n_queries": n_q,

        # Extended metrics
        "macro_MR":   round(MacroMR, 2),
        "MRR_s10":    round(MRR_s10, 4),
        **{f"Hit@{k}":   round(hit[k],  4) for k in cfg.eval_k},
        **{f"P@{k}":     round(prec[k], 4) for k in cfg.eval_k},

        # Geo diagnostics
        "eval_geo/mean_dist_pos": round(sum(geo_dist_pos) / max(len(geo_dist_pos), 1), 4),
        "eval_geo/mean_dist_all": round(sum(geo_dist_all) / max(len(geo_dist_all), 1), 4),
        "eval_geo/mean_angle_pos_deg": round(sum(geo_angle_pos) / max(len(geo_angle_pos), 1), 2),
        "eval_geo/dist_ratio_pos_all": round(
            (sum(geo_dist_pos) / max(len(geo_dist_pos), 1)) /
            max(sum(geo_dist_all) / max(len(geo_dist_all), 1), EPS), 4
        ),

        "_predictions": per_query_preds,
    }
