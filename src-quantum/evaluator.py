"""
evaluator.py — MR, MRR, Recall@k, Hit@k, Precision@k for quantum cone taxonomy expansion.

Self-contained evaluator with metric functions and quantum scoring.
"""

import itertools
import numpy as np
import torch
from typing import Dict, List

try:
    from .quantum_score import quantum_cone_score
    from .quantum_ops import EPS
except ImportError:
    from quantum_score import quantum_cone_score
    from quantum_ops import EPS


# ─────────────────────────────────────────────────────────────────────────────
# Metric functions
# ─────────────────────────────────────────────────────────────────────────────

def macro_mr(all_ranks: List[List[int]]) -> float:
    return float(np.array([np.array(r).mean() for r in all_ranks]).mean())

def micro_mr(all_ranks: List[List[int]]) -> float:
    return float(np.array(list(itertools.chain(*all_ranks))).mean())

def recall_at_k(all_ranks: List[List[int]], k: int) -> float:
    rank_positions = np.array(list(itertools.chain(*all_ranks)))
    return int(np.sum(rank_positions <= k)) / len(rank_positions)

def hit_at_k(all_ranks: List[List[int]], k: int) -> float:
    return sum(1 for ranks in all_ranks if any(r <= k for r in ranks)) / len(all_ranks)

def precision_at_k(all_ranks: List[List[int]], k: int) -> float:
    rank_positions = np.array(list(itertools.chain(*all_ranks)))
    return int(np.sum(rank_positions <= k)) / (len(all_ranks) * k)

def mrr_metric(all_ranks: List[List[int]]) -> float:
    rank_positions = np.array(list(itertools.chain(*all_ranks)), dtype=float)
    return float((1.0 / rank_positions).mean())

def mrr_scaled_10(all_ranks: List[List[int]]) -> float:
    rank_positions = np.array(list(itertools.chain(*all_ranks)), dtype=float)
    return float((1.0 / np.ceil(rank_positions / 10.0)).mean())


# ─────────────────────────────────────────────────────────────────────────────
# Wu-Palmer similarity helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_depth_map(taxo) -> dict:
    """
    BFS from all root nodes to compute the minimum depth of each node.
    Roots (in-degree 0 in the training taxonomy) get depth 1.
    Handles DAG structure: first BFS visit = shortest path = minimum depth.
    """
    from collections import deque
    roots = [n for n in taxo.node_list if not taxo.parents.get(n)]
    depth_map: dict = {}
    queue: deque = deque()
    for r in roots:
        depth_map[r] = 1
        queue.append(r)
    while queue:
        node = queue.popleft()
        for child in taxo.children.get(node, set()):
            if child not in depth_map:          # first visit = minimum depth
                depth_map[child] = depth_map[node] + 1
                queue.append(child)
    return depth_map


def _wup_similarity(n1: str, n2: str, taxo, depth_map: dict) -> float:
    """
    Wu-Palmer similarity between two taxonomy nodes:
        WuP(n1, n2) = 2 * depth(LCA) / (depth(n1) + depth(n2))
    Returns 1.0 for identical nodes, 0.0 if either node is unknown.
    LCA = deepest node in ancestors(n1) ∩ ancestors(n2), inclusive of each node.
    """
    if n1 == n2:
        return 1.0
    d1 = depth_map.get(n1)
    d2 = depth_map.get(n2)
    if d1 is None or d2 is None:
        return 0.0
    # ancestors() is transitive; add self so a direct parent/child relationship works
    anc1 = taxo.ancestors(n1) | {n1}
    anc2 = taxo.ancestors(n2) | {n2}
    common = anc1 & anc2
    if not common:
        return 0.0
    lca_depth = max(depth_map.get(n, 0) for n in common)
    return 2.0 * lca_depth / (d1 + d2)


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation function
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model, node_embeds, node_list, queries, gold_parents,
    node_h, query_h, cfg, device,
) -> dict:
    model.eval()
    N, BSZ = len(node_list), 256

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

    all_ranks: List[List[int]] = []
    geo_fid_pos, geo_fid_all = [], []
    wup_scores: List[float] = []
    per_query_preds: list = []

    # WuP helpers — built once per evaluate() call if taxo is available
    taxo       = getattr(cfg, "_taxo", None)
    depth_map  = _build_depth_map(taxo) if taxo is not None else {}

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
            "L": q_emb_cpu["L"].expand(B, -1, -1),
            "s": q_emb_cpu["s"].expand(B),
        }

        scores, geo = quantum_cone_score(
            parent=seed_emb, child=q_exp,
            eta=cfg.eta,
            lambda_pur=getattr(cfg, "lambda_pur", 0.5),
            fidelity_power=cfg.fidelity_power,
        )

        order = scores.argsort(descending=True).tolist()
        score_vals = scores.tolist()
        rank_of = {node_list[node_idx]: rank + 1
                   for rank, node_idx in enumerate(order)}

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

        # WuP@1 — max over all gold parents vs. the rank-1 predicted node
        if taxo is not None and order:
            top1_node = node_list[order[0]]
            wup_scores.append(max(
                _wup_similarity(gold, top1_node, taxo, depth_map)
                for gold in golds
            ))

        for i, node in enumerate(node_list):
            geo_fid_all.append(geo["fidelity"][i].item())
            if node in gold_set:
                geo_fid_pos.append(geo["fidelity"][i].item())

    if not all_ranks:
        zero_metrics = {
            "MR": 0, "MRR": 0.0, "n_queries": 0,
            "macro_MR": 0, "MRR_s10": 0.0,
            "eval_geo/mean_fid_pos": 0.0,
            "eval_geo/mean_fid_all": 0.0,
        }
        for k in cfg.eval_k:
            zero_metrics[f"R@{k}"]   = 0.0
            zero_metrics[f"Hit@{k}"] = 0.0
            zero_metrics[f"P@{k}"]   = 0.0
        return zero_metrics

    n_q     = len(all_ranks)
    MR      = micro_mr(all_ranks)
    MacroMR = macro_mr(all_ranks)
    MRR     = mrr_metric(all_ranks)
    MRR_s10 = mrr_scaled_10(all_ranks)

    rec  = {k: recall_at_k(all_ranks, k) for k in cfg.eval_k}
    hit  = {k: hit_at_k(all_ranks, k) for k in cfg.eval_k}
    prec = {k: precision_at_k(all_ranks, k) for k in cfg.eval_k}

    mean_wup = round(sum(wup_scores) / max(len(wup_scores), 1), 4) if wup_scores else None

    return {
        "MR":       round(MR,      2),
        "MRR":      round(MRR,     4),
        **{f"R@{k}": round(rec[k], 4) for k in cfg.eval_k},
        "n_queries": n_q,
        "macro_MR":   round(MacroMR, 2),
        "MRR_s10":    round(MRR_s10, 4),
        **{f"Hit@{k}":   round(hit[k],  4) for k in cfg.eval_k},
        **{f"P@{k}":     round(prec[k], 4) for k in cfg.eval_k},
        "eval_geo/mean_fid_pos":   round(sum(geo_fid_pos) / max(len(geo_fid_pos), 1), 4),
        "eval_geo/mean_fid_all":   round(sum(geo_fid_all) / max(len(geo_fid_all), 1), 4),
        **({"WuP@1": mean_wup} if mean_wup is not None else {}),
        "_predictions": per_query_preds,
    }
