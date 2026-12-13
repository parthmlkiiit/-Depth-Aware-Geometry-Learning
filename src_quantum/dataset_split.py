"""
dataset_split.py — 80:10:10 strict leaf-node split generator.

Split logic:
  • val / test are STRICTLY leaf nodes (G.out_degree == 0)
  • val_target = 10% of ALL nodes, test_target = 10% of ALL nodes
    → global 80:10:10 ratio preserved
  • Interior nodes never leave train, so:
      – every leaf's parent is guaranteed in train (constraint 1 ✓)
      – leaves have no children to orphan   (constraint 2 ✓)
  • Synthetic '__root__' added ONLY when there are multiple disconnected roots

Adaptations for this codebase:
  • Name-based .taxo files (parent\tchild) instead of ID-based
  • Outputs _val.terms/_val.gt + _test.terms/_test.gt
  • WordNet: 'wordnet' supernode edges excluded from train.taxo
  • MeSH: ID->name resolution before applying identical logic

Key decisions:
  • random.seed(10)
  • _get_holdout_subgraph: bridges held-out gaps (no transitive reduction)
  • '__root__' excluded when writing train.taxo
"""

import os
import random
import argparse
import networkx as nx
from networkx.algorithms import descendants
from itertools import product, chain
from collections import deque
from typing import Dict, List, Set, Tuple

# ─── Constants (mirror TaxoBell) ─────────────────────────────────────────────
MAX_VAL_SIZE      = 1000
MAX_TEST_SIZE     = 1000
SPLIT_SEED        = 70 #10 #42         # TaxoBell: random.seed(10)
SYNTH_ROOT        = "__root__"  # synthetic root node id
WORDNET_SUPERNODE = "wordnet"   # excluded from train edges for WordNet
MESH_SUPERNODE    = "root"      # compact key 'root' -> name 'root' in mesh.terms;
                                # same hyperbolic-origin issue as WordNet supernode

# Nodes excluded from train.taxo edges (and therefore must also be excluded
# from GT gold lists so that _scrub() in load_dataset does not drop queries).
_ALWAYS_EXCLUDED  = {SYNTH_ROOT}   # dataset-agnostic supernodes always skipped
_DATASET_EXCLUDED = {
    "wordnet": {WORDNET_SUPERNODE},
    "mesh":    {MESH_SUPERNODE},
}

ALL_DATASETS = {"science", "environment", "wordnet", "food", "mesh","computer_science", "psychology"}


# ─── I/O helpers ─────────────────────────────────────────────────────────────

def _load_name_taxo(path: str, dataset: str) -> List[Tuple[str, str]]:
    """Parse raw name-based taxonomy → list of (parent, child)."""
    edges = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                parent = parts[0].strip().lower()
                child  = parts[1].strip().lower()
            elif len(parts) >= 3:
                # WordNet 3-col: id \t child \t parent
                parent = parts[-1].strip().lower()
                child  = parts[-2].strip().lower()
            else:
                continue
            if parent and child and parent != child:
                edges.append((parent, child))
    return edges


def _load_id2name(path: str) -> Dict[str, str]:
    id2name = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                id2name[parts[0].strip()] = parts[1].strip().lower()
    return id2name


def _load_id_taxo(path: str, id2name: Dict[str, str]) -> List[Tuple[str, str]]:
    edges = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                pid, cid = parts[0].strip(), parts[1].strip()
                p = id2name.get(pid)
                c = id2name.get(cid)
                if p and c and p != c:
                    edges.append((p, c))
    return edges


# ─── TaxoBell graph logic ─────────────────────────────────────────────────────

def _build_taxonomy(edges: List[Tuple[str, str]]) -> nx.DiGraph:
    """
    Build NetworkX DiGraph from edges.  Add a synthetic '__root__' ONLY
    when there are multiple disconnected roots (in-degree-0 nodes).
    """
    G = nx.DiGraph()
    for p, c in edges:
        G.add_edge(p, c)

    # Only add pseudo-root when the graph has multiple disconnected roots
    roots = [n for n in G.nodes() if G.in_degree(n) == 0]
    if len(roots) > 1:
        G.add_node(SYNTH_ROOT)
        for r in roots:
            G.add_edge(SYNTH_ROOT, r)
        print(f"[Root]   {len(roots)} disconnected roots → added '{SYNTH_ROOT}'")
    else:
        print(f"[Root]   Single root '{roots[0]}' → no synthetic root needed")

    # Remove self-loops
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    return G


def _get_holdout_subgraph(G: nx.DiGraph, train_nodes: List) -> nx.DiGraph:
    """
    TaxoBell _get_holdout_subgraph (lines 239–278).

    Creates a subgraph of G restricted to train_nodes.
    For each held-out node, bridges its parents → children to maintain
    connectivity, then removes transitively redundant edges.
    """
    train_set = set(train_nodes)
    nodes_to_remove = [n for n in G.nodes() if n not in train_set]

    subgraph = G.subgraph(train_nodes).copy()

    for node in nodes_to_remove:
        parents: Set  = set()
        children: Set = set()

        ps = deque(G.predecessors(node))
        cs = deque(G.successors(node))

        while ps:
            p = ps.popleft()
            if p in subgraph:
                parents.add(p)
            else:
                ps.extend(G.predecessors(p))

        while cs:
            c = cs.popleft()
            if c in subgraph:
                children.add(c)
            else:
                cs.extend(G.successors(c))

        for p, c in product(parents, children):
            subgraph.add_edge(p, c)

    # Transitive reduction — remove edges that are already implied by a longer path
    # (TaxoBell lines 268–278)
    # [REMOVED] Transitive reduction — artificially sparsifies the graph and destroys geometry!
    # node2desc = {n: set(descendants(subgraph, n)) for n in subgraph.nodes()}
    # for node in list(subgraph.nodes()):
    #     if subgraph.out_degree(node) > 1:
    #         succs = set(subgraph.successors(node))
    #         succ_descs = set(chain.from_iterable(node2desc[s] for s in succs))
    #         redundant  = succs & succ_descs
    #         for s in redundant:
    #             if subgraph.has_edge(node, s):
    #                 subgraph.remove_edge(node, s)

    return subgraph


# ─── Per-dataset runner ───────────────────────────────────────────────────────

def run_dataset(dataset: str, data_root: str, dry_run: bool = False) -> None:
    base_dir = os.path.join(data_root, dataset)

    # Load raw edges
    if dataset == "mesh":
        taxo_path  = os.path.join(base_dir, "mesh.taxo")
        terms_path = os.path.join(base_dir, "mesh.terms")
        id2name = _load_id2name(terms_path)
        edges   = _load_id_taxo(taxo_path, id2name)
        print(f"\n{'='*60}")
        print(f"  Dataset : mesh  (ID-based)")
        print(f"  Loaded  : {len(id2name)} terms, {len(edges)} edges")
    else:
        raw_path = os.path.join(base_dir, f"{dataset}_raw_en.taxo")
        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"Not found: {raw_path}")
        edges = _load_name_taxo(raw_path, dataset)
        print(f"\n{'='*60}")
        print(f"  Dataset : {dataset}  (name-based)")
        print(f"  Loaded  : {len(edges)} raw edges")
    print(f"{'='*60}")

    # ── Build taxonomy + synthetic root (TaxoBell) ────────────────────────────
    G = _build_taxonomy(edges)
    has_synth = SYNTH_ROOT in G
    print(f"[Graph]  {G.number_of_nodes()} nodes, {G.number_of_edges()} edges"
          f"{'  (incl. ' + SYNTH_ROOT + ')' if has_synth else ''}")

    # ── Strict leaf-only partition: 80:10:10 ────────────────────────────────
    # Only leaf nodes (out_degree == 0 in full graph G) are eligible for
    # val / test.  Because interior nodes never leave train:
    #   • every leaf's parent is guaranteed to remain in train  (constraint 1 ✓)
    #   • leaves have no children to orphan                     (constraint 2 ✓)
    # val_target / test_target are 10% of ALL nodes so the 80:10:10 ratio
    # holds globally (not just within the leaf pool).
    all_candidates  = [n for n in G.nodes() if n != SYNTH_ROOT]
    leaf_candidates = [n for n in all_candidates if G.out_degree(n) == 0]
    print(f"[Nodes]  {len(all_candidates)} total  |  {len(leaf_candidates)} leaves (holdout pool)")

    random.seed(SPLIT_SEED)
    random.shuffle(leaf_candidates)

    val_target  = min(int(len(all_candidates) * 0.1), MAX_VAL_SIZE)
    test_target = min(int(len(all_candidates) * 0.1), MAX_TEST_SIZE)
    needed = val_target + test_target

    if len(leaf_candidates) < needed:
        print(f"[WARN]   Only {len(leaf_candidates)} leaves available; "
              f"needed {needed} for strict 10%+10% — using all leaves.")

    val_list  = leaf_candidates[:val_target]
    test_list = leaf_candidates[val_target:val_target + test_target]

    holdout  = set(val_list) | set(test_list)
    val_set  = set(val_list)
    test_set = set(test_list)

    assert val_set.isdisjoint(test_set), "BUG: val/test overlap"
    print(f"[Split]  val={len(val_set)}  test={len(test_set)}  "
          f"train_rest={G.number_of_nodes()-len(holdout)}")

    # ── Train nodes = everything NOT in holdout ──────────────────────────────
    train_nodes = [n for n in G.nodes() if n not in holdout]

    # ── Build train subgraph (bridges gaps from removed internal nodes) ──────
    train_sg = _get_holdout_subgraph(G, train_nodes)
    train_nodes_set = set(train_sg.nodes())
    print(f"[Train]  subgraph: {train_sg.number_of_nodes()} nodes, {train_sg.number_of_edges()} edges")

    # ── Gold parents for each query ──────────────────────────────────────────
    # Guaranteed: every holdout node has ≥1 direct parent in train (by construction)
    #
    # IMPORTANT: excluded_nodes must mirror EXACTLY the nodes whose edges are
    # skipped when writing train.taxo.  If a supernode is excluded from train.taxo
    # edges it won't appear in the Taxonomy's node set, so any query whose ONLY
    # gold parent is that supernode will be silently dropped by _scrub() in
    # load_dataset — giving misleadingly low query counts.
    excluded_nodes = _ALWAYS_EXCLUDED | _DATASET_EXCLUDED.get(dataset, set())

    def _collect(query_set: set):
        clean, gold = [], {}
        for q in sorted(query_set):
            if q in train_nodes_set:
                continue  # safety check
            parents = [
                p for p in G.predecessors(q)
                if p in train_nodes_set and p not in excluded_nodes
            ]
            if not parents:
                continue
            clean.append(q)
            gold[q] = parents
        scrubbed = len(query_set) - len(clean)
        if scrubbed:
            print(f"[Scrub]  {scrubbed} queries dropped (no valid gold parent in train)")
        return clean, gold

    val_queries,  val_gold  = _collect(val_set)
    test_queries, test_gold = _collect(test_set)
    print(f"[Clean]  val={len(val_queries)}  test={len(test_queries)}")

    if dry_run:
        print("[DRY RUN] No files written.")
        return

    os.makedirs(base_dir, exist_ok=True)

    # ── Write train.taxo ──────────────────────────────────────────────────────
    # TaxoBell: u.tx_id != 'root'  →  we skip SYNTH_ROOT edges
    # WordNet extra: also skip 'wordnet' supernode edges (matches original
    # TaxoBell wordnet_train.taxo which had 0 'wordnet'-parent edges)
    train_taxo_path = os.path.join(base_dir, f"{dataset}_train.taxo")
    n_edges = 0
    with open(train_taxo_path, "w", encoding="utf-8") as f:
        for u, v in train_sg.edges():
            # Skipping roots prevents R@1 collapse (where the root gets ranked #1 for everything)
            if u == SYNTH_ROOT:
                continue
            if dataset == "wordnet" and u == WORDNET_SUPERNODE:
                continue
            if dataset == "mesh" and u == MESH_SUPERNODE:
                continue
            f.write(f"{u}\t{v}\n")
            n_edges += 1
    print(f"[Write]  {n_edges:>6} train edges  → {train_taxo_path}")

    # ── Write val + test files separately ────────────────────────────────────
    # Bug fixes vs previous version:
    #   #1: Write ALL gold parents tab-separated (not just [0])
    #       → correct multi-parent MRR/Recall@k evaluation
    #   #2: Keep val/test boundary from the leaf partition
    #       → no random 50/50 re-split in data_utils destroys ordering
    for split_name, queries, gold_map in [
        ("val",  val_queries,  val_gold),
        ("test", test_queries, test_gold),
    ]:
        terms_path = os.path.join(base_dir, f"{dataset}_{split_name}.terms")
        gt_path    = os.path.join(base_dir, f"{dataset}_{split_name}.gt")
        with open(terms_path, "w", encoding="utf-8") as f:
            for q in queries:
                f.write(f"{q}\n")
        with open(gt_path, "w", encoding="utf-8") as f:
            for q in queries:
                # ALL gold parents, tab-separated — evaluator handles multi-gold
                f.write("\t".join(gold_map[q]) + "\n")
        print(f"[Write]  {len(queries):>6} {split_name} queries → {terms_path}")

    print(f"[Done]   {dataset}: train_edges={n_edges}  val={len(val_queries)}  test={len(test_queries)}\n")


# ─── Idempotent entry point ───────────────────────────────────────────────────

def split_files_exist(dataset: str, data_root: str) -> bool:
    base = os.path.join(data_root, dataset)
    return all(os.path.exists(os.path.join(base, f"{dataset}_{s}"))
               for s in ["train.taxo", "val.terms", "val.gt", "test.terms", "test.gt"])


def ensure_split(dataset: str, data_root: str, force: bool = False) -> None:
    if not force and split_files_exist(dataset, data_root):
        print(f"[Skip] '{dataset}' split files exist (use --force to regenerate).")
        return
    run_dataset(dataset, data_root)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(
        description="TaxoBell-faithful 80:10:10 leaf-partition split generator."
    )
    p.add_argument("--dataset",   required=True,
                   choices=sorted(ALL_DATASETS) + ["all"])
    p.add_argument("--data_root", default="data")
    p.add_argument("--dry_run",   action="store_true")
    p.add_argument("--force",     action="store_true",
                   help="Overwrite existing split files.")
    return p.parse_args()


def main():
    args = _parse_args()

    data_root = args.data_root
    if not os.path.isabs(data_root):
        data_root = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), data_root
        )

    targets = sorted(ALL_DATASETS) if args.dataset == "all" else [args.dataset]

    for ds in targets:
        if not args.force and not args.dry_run and split_files_exist(ds, data_root):
            print(f"\n[Skip] '{ds}' split files exist. Use --force to regenerate.")
            continue
        run_dataset(ds, data_root, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
