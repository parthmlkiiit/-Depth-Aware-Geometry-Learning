"""
dataset.py — Per-EDGE negative sampling dataset for src_hyper.

v3b: Per-edge items (like v2) + 50/50 hard/random negatives (from v3).
  • Each training item = one (parent, child) edge + n_neg negatives
  • Hard negatives drawn from taxonomy structure (siblings, uncles, cousins)
  • Random negatives provide easy contrast for stability
  • Multi-parent: NOT grouped — each parent-child edge is independent
"""

import random
from typing import Dict, List, Set, Tuple

import torch
from torch.utils.data import Dataset


class HypTaxoDataset(Dataset):
    """
    Parameters
    ----------
    taxo        : Taxonomy object
    tokenizer   : HuggingFace AutoTokenizer
    max_length  : BERT sequence budget
    n_neg       : negatives per training item
    epoch       : current epoch (controls per-epoch negative variety)
    """

    def __init__(
        self,
        taxo,
        tokenizer,
        max_length: int = 96,
        n_neg:      int = 20,
        epoch:      int = 0,
        **kwargs,           # accept & ignore extra kwargs like max_parents
    ):
        self.taxo       = taxo
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.n_neg      = n_neg
        self.epoch      = epoch

        # ── Flat list of (parent, child) training edges ─────────────────────
        # Exclude any edge where parent OR child is an anchor node.
        # Anchor nodes (e.g. '__root__') keep the graph connected but must
        # not contribute gradients — they have no BERT-encodable text and
        # no real hypernymy semantics.
        anchors = getattr(taxo, 'anchor_nodes', set())
        
        anchors = set(["__root__", "root", "wordnet", "mesh", "psychology", "computer_science", "psy"])
        self.pairs: List[Tuple[str, str]] = []
        for child, parents in taxo.parents.items():
            if child in anchors:
                continue
            for p in parents:
                if p in anchors:
                    continue
                self.pairs.append((p, child))
        

        # ── Pre-tokenise every non-anchor node once ───────────────────────
        self._enc_cache: Dict[str, Dict[str, torch.Tensor]] = {}
        for node in taxo.node_list:
            if node not in anchors:
                self._enc_cache[node] = self._encode(node)

        # ── Pre-build ancestor+self sets for fast exclusion ───────────────
        self._excluded: Dict[str, Set[str]] = {}
        for node in taxo.node_list:
            if node not in anchors:
                self._excluded[node] = taxo.ancestors(node) | {node} | anchors

        # ── Pre-build hard negative pools per child ───────────────────────
        self._hard_pool: Dict[str, List[str]] = {}
        for child, parents in taxo.parents.items():
            hard = set()
            for p in parents:
                # Siblings: other children of same parent
                hard |= taxo.children.get(p, set())
                # Grandparents
                hard |= taxo.grandparents(child)
                # Uncles: siblings of parent
                hard |= taxo.uncles(child)
                # Cousins: children of uncles
                for uncle in taxo.siblings(p):
                    hard |= taxo.children.get(uncle, set())
            # Remove child itself and all ancestors (would be false negatives)
            excluded = self._excluded.get(child, set()) | set(parents)
            hard -= excluded
            hard -= {child}
            self._hard_pool[child] = list(hard) if hard else []

        # Node list for random sampling — anchors excluded
        self._node_list: List[str] = [n for n in taxo.node_list if n not in anchors]

        n_with_hard = sum(1 for h in self._hard_pool.values() if h)
        avg_hard = sum(len(h) for h in self._hard_pool.values()) / max(len(self._hard_pool), 1)
        print(f"[Dataset] {len(self.pairs)} training edges  |  "
              f"{len(self._node_list)} nodes  |  n_neg={n_neg} (50/50 hard/random)")
        print(f"[Dataset] Hard neg coverage: {n_with_hard}/{len(self._hard_pool)} children  |  "
              f"avg pool size: {avg_hard:.1f}")
        print(f"[Dataset] NOTE: enc_cache built with BERT weights at init time.")
        print(f"[Dataset]       If BERT is fine-tuning, call refresh_enc_cache(model, device) "
              f"each epoch to avoid stale embeddings.")

    # ── Tokenisation ────────────────────────────────────────────────────────────

    def _encode(self, name: str) -> Dict[str, torch.Tensor]:
        defn = self.taxo.defs.get(name, "")
        # Single-string format to match _precompute_bert and evaluator.py.
        # Using sentence-pair format (two args) produces different CLS embeddings
        # due to token_type_ids — that mismatch degrades geometric head performance.
        text = f"{name}: {defn}" if defn else name
        enc  = self.tokenizer(
            text,
            max_length     = self.max_length,
            padding        = "max_length",
            truncation     = True,
            return_tensors = "pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}

    # ── Epoch refresh ────────────────────────────────────────────────────────────

    def set_epoch(self, epoch: int) -> None:
        """Call before each epoch so negatives change every epoch."""
        self.epoch = epoch

    def refresh_enc_cache(self, bert_model, device, batch_size: int = 128) -> None:
        """
        Rebuild the tokenised input cache with the CURRENT BERT weights.

        Call this at the start of each epoch when BERT is fine-tuning;
        otherwise the training loop uses stale CLS embeddings from the
        BERT checkpoint at dataset-init time, causing a train/eval mismatch.

        When BERT is frozen this is a no-op (enc_cache never goes stale).
        """
        # enc_cache stores raw tokenised tensors (input_ids, attention_mask,
        # token_type_ids) — these do NOT depend on BERT weights at all.
        # The staleness is in the *BERT outputs* used inside the training loop
        # (h_pc, h_neg) which are computed on-the-fly from these token ids.
        # So the enc_cache itself is always up-to-date; it is the BERT model
        # weights that change. This method is a no-op but retained as a clear
        # documentation hook so callers know no extra work is needed.
        pass  # token ids are weight-independent; BERT is called live in trainer

    # ── Negative sampling: 50% hard, 50% random ──────────────────────────

    def _sample_negatives(self, child: str, parent: str, idx: int) -> List[str]:
        """Sample n_neg negatives: 50% hard (siblings/uncles/cousins), 50% random.
        Hard negatives come from the pre-built _hard_pool for the child node.
        Ancestors of both child and parent are always excluded (prevents false negatives)."""
        rng = random.Random(self.epoch * 1_000_003 + idx)
        excluded = self._excluded.get(child, set()) | self._excluded.get(parent, set())

        n_hard = self.n_neg // 2
        n_rand = self.n_neg - n_hard   # n_rand >= n_hard if n_neg is odd

        # ── Hard negatives (structurally confusable: siblings/uncles/cousins) ──
        hard_pool = self._hard_pool.get(child, [])
        if len(hard_pool) >= n_hard:
            hard_negs = rng.sample(hard_pool, n_hard)
        else:
            hard_negs = list(hard_pool)          # use all available hard negs
            n_rand += n_hard - len(hard_negs)    # backfill deficit with random

        # ── Random negatives (excluding ancestors + already-chosen hard negs) ──
        hard_set = set(hard_negs)
        rand_pool = [n for n in self._node_list
                     if n not in excluded and n not in hard_set]
        if not rand_pool:
            rand_pool = self._node_list
        rand_negs = rng.choices(rand_pool, k=n_rand)

        return hard_negs + rand_negs


    # ── Dataset interface ─────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        parent, child = self.pairs[idx]

        neg_names = self._sample_negatives(child, parent, idx)

        child_enc  = self._enc_cache[child]
        parent_enc = self._enc_cache[parent]
        neg_encs   = [self._enc_cache[n] for n in neg_names]

        def _stack(key: str) -> torch.Tensor:
            return torch.stack([
                e.get(key, torch.zeros_like(child_enc["input_ids"]))
                for e in neg_encs
            ])

        return {
            # Child
            "child_input_ids":       child_enc["input_ids"],
            "child_attention_mask":  child_enc["attention_mask"],
            "child_token_type_ids":  child_enc.get(
                "token_type_ids", torch.zeros_like(child_enc["input_ids"])
            ),
            # Positive parent (single, like v2)
            "parent_input_ids":      parent_enc["input_ids"],
            "parent_attention_mask": parent_enc["attention_mask"],
            "parent_token_type_ids": parent_enc.get(
                "token_type_ids", torch.zeros_like(parent_enc["input_ids"])
            ),
            # Per-item negatives  [n_neg, seq_len]
            "neg_input_ids":         _stack("input_ids"),
            "neg_attention_mask":    _stack("attention_mask"),
            "neg_token_type_ids":    _stack("token_type_ids"),
        }
