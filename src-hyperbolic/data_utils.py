"""
data_utils.py — Unified data loader for all benchmark datasets.

Dataset layout handled here:
  • science   / environment  → tab-separated (parent \t child) train.taxo,
                               eval.terms (query names), eval.gt (gold parent names),
                               dic.json {name: [definition, ...]}
  • wordnet   → same format as science/environment
  • psychology → same format as wordnet; 72 real roots unified under a synthetic
                 '__root__' by dataset_split.py (analogous to WordNet's 'wordnet' node).
                 train.taxo already has __root__ edges stripped by the splitter.
  • food      → numeric IDs in train.taxo; .terms maps id→name;
                semeval_food_test.taxo provides the TRUE held-out eval split.
                IMPORTANT: test_taxo.json is NOT used — it contains 1,184 entries
                (val+test combined) vs the 236 true held-out queries in the .taxo file.
  • mesh      → same numeric-ID convention as food; keys in .terms are
                compacted (no spaces) while values are readable names;
                defs.json {readable_name: def}
"""

import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Low-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_json_defs(path: str) -> Dict[str, str]:
    """Return {term_name: first_definition_string}."""
    with open(path, encoding="utf-8", errors="replace") as f:
        raw = json.load(f)
    out = {}
    for k, v in raw.items():
        if isinstance(v, list):
            out[k.lower().strip()] = v[0].strip() if v else ""
        else:
            out[k.lower().strip()] = str(v).strip()
    return out


def _parse_name_taxo(path: str) -> List[Tuple[str, str]]:
    """Parse a tab-separated (parent \\t child) taxonomy file."""
    edges = []
    count = 0
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                parent, child = parts[0].strip().lower(), parts[1].strip().lower()
                if parent and child:
                    edges.append((parent, child))
                    count=count+1
    print(f"Loaded {count} edges from {path}")
    return edges


def _parse_id_taxo(path: str, id2name: Dict[str, str]) -> List[Tuple[str, str]]:
    """Parse a tab-separated (parent_id \\t child_id) taxonomy file."""
    edges = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                pid, cid = parts[0].strip(), parts[1].strip()
                p_name = id2name.get(pid)
                c_name = id2name.get(cid)
                if p_name and c_name:
                    edges.append((p_name.lower(), c_name.lower()))
    return edges


def _load_id2name(terms_path: str, compact_key: bool = False) -> Dict[str, str]:
    """
    Load a terms file into {id_str: readable_name}.
    compact_key=True: the first column is a compact key (MeSH style), second is readable.
    compact_key=False: first column is integer id, second is readable name.
    """
    id2name = {}
    with open(terms_path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                id2name[parts[0].strip()] = parts[1].strip().lower()
    return id2name


# ─────────────────────────────────────────────────────────────────────────────
# Taxonomy graph
# ─────────────────────────────────────────────────────────────────────────────

class Taxonomy:
    """
    Directed acyclic graph storing hypernymy (parent->child) edges.
    Provides efficient neighbour lookups needed for negative sampling.

    anchor_nodes: synthetic nodes (e.g. '__root__') that keep the graph
    connected but must NOT appear in training pairs, negative sampling,
    or evaluation candidate lists.
    """

    def __init__(self, edges: List[Tuple[str, str]], defs: Dict[str, str],
                 anchor_nodes: set = None):
        self.children: Dict[str, Set[str]] = defaultdict(set)
        self.parents:  Dict[str, Set[str]] = defaultdict(set)
        self.defs = defs
        self.nodes: Set[str] = set()
        self.anchor_nodes: set = anchor_nodes or set()

        for parent, child in edges:
            self.children[parent].add(child)
            self.parents[child].add(parent)
            self.nodes.add(parent)
            self.nodes.add(child)

        self.node_list: List[str] = sorted(self.nodes)
        self._node_set = set(self.node_list)

    # ── Ancestor helpers ──────────────────────────────────────────────────

    def ancestors(self, node: str) -> Set[str]:
        """All ancestors (transitively) of *node*."""
        visited: Set[str] = set()
        queue = list(self.parents.get(node, set()))
        while queue:
            cur = queue.pop()
            if cur not in visited:
                visited.add(cur)
                queue.extend(self.parents.get(cur, set()))
        return visited

    def siblings(self, node: str) -> Set[str]:
        """Nodes sharing at least one parent with *node*."""
        sibs: Set[str] = set()
        for p in self.parents.get(node, set()):
            sibs |= self.children[p]
        sibs.discard(node)
        return sibs

    def uncles(self, node: str) -> Set[str]:
        """Siblings of the parents of *node*."""
        result: Set[str] = set()
        for p in self.parents.get(node, set()):
            result |= self.siblings(p)
        return result

    def grandparents(self, node: str) -> Set[str]:
        """Parents of the parents of *node*."""
        result: Set[str] = set()
        for p in self.parents.get(node, set()):
            result |= self.parents.get(p, set())
        return result

    def get_definition(self, node: str) -> str:
        return self.defs.get(node, "")

    def __len__(self):
        return len(self.nodes)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset-specific loaders
# ─────────────────────────────────────────────────────────────────────────────

def _load_eval_split(
    base: str, prefix: str, split: str
) -> Tuple[List[str], Dict[str, List[str]]]:
    """
    Load one split (val or test) from {prefix}_{split}.terms and .gt.
    .gt lines are tab-separated for multi-gold support.
    Returns (query_nodes, {query: [gold_parents]})
    """
    terms_path = os.path.join(base, f"{prefix}_{split}.terms")
    gt_path    = os.path.join(base, f"{prefix}_{split}.gt")

    query_nodes: List[str] = []
    with open(terms_path, encoding="utf-8") as f:
        for line in f:
            q = line.strip().lower()
            if q:
                query_nodes.append(q)

    gold: Dict[str, List[str]] = {}
    with open(gt_path, encoding="utf-8") as f:
        for q, line in zip(query_nodes, f):
            # tab-separated multi-gold
            parents = [p.strip().lower() for p in line.strip().split("\t") if p.strip()]
            if parents:
                gold[q] = parents

    return query_nodes, gold


def _load_science_or_env(
    data_root: str, name: str
) -> Tuple[Taxonomy, List[str], Dict[str, List[str]], List[str], Dict[str, List[str]]]:
    """
    Load science / environment / food / wordnet (name-based).
    Returns (taxo, val_queries, val_gold, test_queries, test_gold)
    """
    base = os.path.join(data_root, name)
    defs = _load_json_defs(os.path.join(base, "dic.json"))
    train_edges = _parse_name_taxo(os.path.join(base, f"{name}_train.taxo"))
    taxo = Taxonomy(train_edges, defs)

    val_queries,  val_gold  = _load_eval_split(base, name, "val")
    test_queries, test_gold = _load_eval_split(base, name, "test")

    return taxo, val_queries, val_gold, test_queries, test_gold


def _load_wordnet(
    data_root: str
) -> Tuple[Taxonomy, List[str], Dict[str, List[str]], List[str], Dict[str, List[str]]]:
    base = os.path.join(data_root, "wordnet")
    defs = _load_json_defs(os.path.join(base, "dic.json"))
    train_edges = _parse_name_taxo(os.path.join(base, "wordnet_train.taxo"))
    taxo = Taxonomy(train_edges, defs)

    val_queries,  val_gold  = _load_eval_split(base, "wordnet", "val")
    test_queries, test_gold = _load_eval_split(base, "wordnet", "test")

    return taxo, val_queries, val_gold, test_queries, test_gold


def _load_psychology(
    data_root: str
) -> Tuple[Taxonomy, List[str], Dict[str, List[str]], List[str], Dict[str, List[str]]]:
    """
    Psychology dataset — identical layout to WordNet.
    72 real roots are unified under 'psychology' in train.taxo (kept in, not stripped),
    mirroring how WordNet uses 'wordnet' as its semantic anchor node.
    'psychology' is registered as an anchor node: excluded from training pairs,
    negative sampling, and evaluation candidates, but its edges keep real roots
    anchored even when their only child is held out in val/test.
    """
    base = os.path.join(data_root, "psychology")
    defs = _load_json_defs(os.path.join(base, "dic.json"))
    train_edges = _parse_name_taxo(os.path.join(base, "psychology_train.taxo"))
    taxo = Taxonomy(train_edges, defs, anchor_nodes={"psychology"})

    val_queries,  val_gold  = _load_eval_split(base, "psychology", "val")
    test_queries, test_gold = _load_eval_split(base, "psychology", "test")

    return taxo, val_queries, val_gold, test_queries, test_gold


def _build_gold_from_taxo(
    taxo_path: str,
    id2name: Dict[str, str],
    train_node_names: set,
) -> Tuple[List[str], Dict[str, List[str]]]:
    """
    Build (query_nodes, gold) from a held-out .taxo file.
    Each line is (parent_id TAB child_id). The child is the query;
    its parent is the gold answer, but only if the parent is in the
    seed training taxonomy (otherwise the query is unanswerable).
    Utility for future dataset variants; not used by the main food loader.
    """
    from collections import defaultdict
    gold_map: Dict[str, List[str]] = defaultdict(list)
    with open(taxo_path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            pid, cid = parts[0].strip(), parts[1].strip()
            p_name = id2name.get(pid, "").lower()
            c_name = id2name.get(cid, "").lower()
            if p_name and c_name and p_name in train_node_names:
                gold_map[c_name].append(p_name)
    query_nodes = list(gold_map.keys())
    gold = {q: list(set(ps)) for q, ps in gold_map.items()}
    return query_nodes, gold


def _load_food(data_root: str) -> Tuple[Taxonomy, List[str], Dict[str, List[str]]]:
    base = os.path.join(data_root, "semeval_food")
    defs = _load_json_defs(os.path.join(base, "defs.json"))

    # Build id→name map
    id2name = _load_id2name(os.path.join(base, "semeval_food.terms"))
    train_edges = _parse_id_taxo(os.path.join(base, "semeval_food_train.taxo"), id2name)
    taxo = Taxonomy(train_edges, defs)

    # Queries and gold from test_taxo.json.
    # The original file (test_taxo.json.leaked_backup, 1,485 entries) contained
    # the entire food taxonomy (audit Finding #2). The current test_taxo.json
    # (1,184 entries) has the training-graph nodes already removed. All remaining
    # queries are genuinely zero-shot. load_dataset() further applies universal
    # scrubbing and a fixed-seed 50/50 val/test split.
    test_taxo_path = os.path.join(base, "test_taxo.json")
    with open(test_taxo_path) as f:
        raw_test = json.load(f)

    query_nodes = [k.lower() for k in raw_test]
    gold = {k.lower(): [v.lower() for v in vs] for k, vs in raw_test.items()}

    return taxo, query_nodes, gold


def _load_mesh(
    data_root: str
) -> Tuple[Taxonomy, List[str], Dict[str, List[str]], List[str], Dict[str, List[str]]]:
    base = os.path.join(data_root, "mesh")
    defs = _load_json_defs(os.path.join(base, "defs.json"))
    train_edges = _parse_name_taxo(os.path.join(base, "mesh_train.taxo"))
    taxo = Taxonomy(train_edges, defs)

    val_queries,  val_gold  = _load_eval_split(base, "mesh", "val")
    test_queries, test_gold = _load_eval_split(base, "mesh", "test")

    return taxo, val_queries, val_gold, test_queries, test_gold


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(
    dataset: str,
    data_root: str = "data",
) -> Tuple[Taxonomy, List[str], List[str], Dict[str, List[str]]]:
    """
    Returns
    -------
    taxo         : Taxonomy object (seed, used for training)
    val_queries  : validation query names  (from _val.terms  — leaf partition)
    test_queries : test query names        (from _test.terms — leaf partition)
    gold_parents : {query_name: [gold_parent_name, ...]}  (multi-gold aware)
    """
    dataset = dataset.lower()
    if dataset == "science":
        taxo, val_q, val_g, test_q, test_g = _load_science_or_env(data_root, "science")
    elif dataset == "environment":
        taxo, val_q, val_g, test_q, test_g = _load_science_or_env(data_root, "environment")
    elif dataset == "wordnet":
        taxo, val_q, val_g, test_q, test_g = _load_wordnet(data_root)
    elif dataset == "psychology":
        taxo, val_q, val_g, test_q, test_g = _load_psychology(data_root)
    elif dataset in ("food", "semeval_food"):
        taxo, val_q, val_g, test_q, test_g = _load_science_or_env(data_root, "food")
    elif dataset == "mesh":
        taxo, val_q, val_g, test_q, test_g = _load_mesh(data_root)
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}  "
                         f"(valid: science, environment, wordnet, psychology, food, mesh)")

    # UNIVERSAL SCRUB: remove data leakage and queries with no reachable gold
    train_nodes = set(taxo.node_list)

    def _scrub(
        queries: List[str], gold: Dict[str, List[str]]
    ) -> Tuple[List[str], Dict[str, List[str]]]:
        clean_q: List[str] = []
        clean_g: Dict[str, List[str]] = {}
        for q in queries:
            if q in train_nodes:          # data leakage
                continue
            valid = [g for g in gold.get(q, []) if g in train_nodes]
            if not valid:                 # no answerable gold
                continue
            clean_q.append(q)
            clean_g[q] = valid
        return clean_q, clean_g

    val_queries,  val_gold  = _scrub(val_q,  val_g)
    test_queries, test_gold = _scrub(test_q, test_g)

    # Merge gold dicts (val + test share the same lookup during training eval)
    clean_gold = {**val_gold, **test_gold}

    leaked = (len(val_q) - len(val_queries)) + (len(test_q) - len(test_queries))
    if leaked:
        print(f"[Data] Scrubbed {leaked} invalid queries (leaked or missing gold).")
    print(f"[Data] Val: {len(val_queries)} queries | Test: {len(test_queries)} queries")

    return taxo, val_queries, test_queries, clean_gold
