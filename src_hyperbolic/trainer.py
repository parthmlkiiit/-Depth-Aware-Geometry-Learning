"""
trainer.py — Training loop for the Hyperbolic Curved Cone prototype.

v3b: Reverted to per-edge single-parent training (like v2) + hard negatives.
  • Single parent per item (no multi-parent gather complexity)
  • 50/50 hard/random negatives from dataset
  • No learned scorer — pure geometric scoring
  • 3-group optimizer (BERT, proj+heads, curvature)
"""
import os
import sys
import json
import time
import random
import math
from collections import defaultdict
from typing import Dict, List

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .data_utils      import load_dataset, Taxonomy
from .dataset_split   import ensure_split

from .model     import HyperbolicConeEncoder
from .loss      import hyperbolic_cone_loss, _aux_weight
from .evaluator import evaluate
from .config    import Config
from .dataset   import HypTaxoDataset


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _progress_bar(current: int, total: int, width: int = 40) -> str:
    pct    = current / max(total, 1)
    filled = int(width * pct)
    bar    = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {pct*100:5.1f}%  ({current}/{total})"


def _log_jsonl(path: str, record: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _fmt_secs(s: float) -> str:
    s = int(s)
    return f"{s//60}m {s%60:02d}s" if s >= 60 else f"{s}s"


@torch.no_grad()
def _precompute_bert(
    model: HyperbolicConeEncoder,
    names: List[str],
    defs:  Dict[str, str],
    device,
    batch_size: int = 128,
) -> torch.Tensor:
    """Return [N, 768] CLS embeddings for all nodes (on CPU). Only used when BERT is frozen."""
    model.eval()
    all_h = []
    for i in range(0, len(names), batch_size):
        batch_names = names[i:i+batch_size]
        texts = [
            f"{n}: {defs.get(n, '')}" if defs.get(n) else n
            for n in batch_names
        ]
        enc = model.tokenizer(
            texts, padding=True, truncation=True,
            max_length=96, return_tensors="pt"
        ).to(device)
        out = model.bert(**enc)
        all_h.append(out.last_hidden_state[:, 0, :].cpu())
        del enc, out
    return torch.cat(all_h, dim=0)


def _node_text(name: str, defs: Dict[str, str]) -> str:
    d = defs.get(name, "")
    return f"{name}: {d}" if d else name


# ─────────────────────────────────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────────────────────────────────

def train(cfg: Config):
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    rng    = random.Random(42)

    # ── Resolve paths ─────────────────────────────────────────────────────
    _here   = os.path.dirname(os.path.abspath(__file__))
    _parent = os.path.dirname(_here)

    if not os.path.isabs(cfg.data_root):
        cfg.data_root = os.path.join(_here, cfg.data_root)
    if not os.path.isabs(cfg.log_dir):
        cfg.log_dir = os.path.join(_here, cfg.log_dir)
    if not os.path.isabs(cfg.bert_model) and os.sep in cfg.bert_model.replace("/", os.sep):
        cfg.bert_model = os.path.join(_parent, cfg.bert_model)

    log_path = os.path.join(cfg.log_dir, f"{cfg.dataset}_run.jsonl")

    print(f"\n{'='*60}")
    print(f"  Hyperbolic Curved Cone  [v4 — cubic-angular score]")
    print(f"  Dataset : {cfg.dataset}   |   Device: {device}")
    print(f"  hyp_dim : {cfg.hyp_dim}   |   epochs: {cfg.epochs}")
    print(f"  n_neg   : {cfg.n_negatives}   |   batch: {cfg.batch_size}")
    print(f"  BERT unfreeze layers: {cfg.bert_unfreeze_layers}")
    print(f"  Score: -α·d_H + β·relu(dir)³ - γ·(angle/θ)² + η·tanh(depth)")
    print(f"  α={cfg.alpha}  β={cfg.beta}  γ={cfg.gamma}  η={cfg.eta}")
    print(f"{'='*60}\n")

    # ── Ensure split files exist (80:10:10 leaf split) ─────────────────────
    ensure_split(cfg.dataset, cfg.data_root)

    # ── Load dataset ──────────────────────────────────────────────────────
    taxo, val_queries, test_queries, gold = load_dataset(cfg.dataset, cfg.data_root)
    node_list     = taxo.node_list
    anchor_nodes  = getattr(taxo, 'anchor_nodes', set())
    # Eval candidate list excludes anchors — they must never be ranked as answers
    eval_node_list = [n for n in node_list if n not in anchor_nodes]
    N_nodes   = len(node_list)
    node2idx  = {n: i for i, n in enumerate(node_list)}
    print(f"[Data] Seed nodes: {N_nodes}  (eval candidates: {len(eval_node_list)})  "
          f"| Val: {len(val_queries)}  | Test: {len(test_queries)}\n")

    # ── Food-specific config overrides ────────────────────────────────────
    # Food has only 322 training edges / 302 nodes — a tiny taxonomy.
    # Fine-tuning BERT causes catastrophic overfitting; the depth head learns
    # nothing useful (shallow taxonomy, depth signal collapses to noise).
    # [OVERRIDES REMOVED FOR HIGH-PRESSURE ABLATION STUDY]

    # ── Build model ───────────────────────────────────────────────────────
    model = HyperbolicConeEncoder(cfg).to(device)

    # ── Resume from checkpoint (--load) ──────────────────────────────────
    load_path = getattr(cfg, "load", None)
    if load_path:
        if not os.path.isfile(load_path):
            raise FileNotFoundError(f"[--load] Checkpoint not found: {load_path}")
        ckpt = torch.load(load_path, map_location=device)
        model.load_state_dict(ckpt)
        print(f"[--load] Resumed from checkpoint: {load_path}\n")

    # ── BERT diagnostic ───────────────────────────────────────────────────
    bert_trainable = sum(p.numel() for p in model.bert.parameters() if p.requires_grad)
    bert_total     = sum(p.numel() for p in model.bert.parameters())
    bert_is_frozen = (getattr(cfg, "bert_unfreeze_layers", 0) == 0)
    print(f"[BERT STATUS] bert_unfreeze_layers = {getattr(cfg, 'bert_unfreeze_layers', '*** MISSING ***')}")
    print(f"[BERT STATUS] bert_is_frozen        = {bert_is_frozen}")
    print(f"[BERT STATUS] trainable BERT params  = {bert_trainable:,} / {bert_total:,}")
    if bert_is_frozen and bert_trainable > 0:
        raise RuntimeError("Config inconsistency: bert_is_frozen=True but BERT params are trainable!")
    if not bert_is_frozen and bert_trainable == 0:
        raise RuntimeError(
            "BERT is NOT training! bert_unfreeze_layers > 0 but no trainable BERT params found. "
            "Delete __pycache__ on cluster and re-run."
        )
    print(f"[BERT STATUS] on-the-fly encoding = {not bert_is_frozen}  (fast cached = {bert_is_frozen})\n")

    # ── Pre-encode seeds ──────────────────────────────────────────────────
    if bert_is_frozen:
        print("[Init] BERT fully frozen — pre-computing seed embeddings...")
        t0     = time.time()
        node_h = _precompute_bert(model, node_list, taxo.defs, device)
        # Pre-filter node_h rows to match eval_node_list (drops anchor rows)
        if anchor_nodes:
            keep = [i for i, n in enumerate(node_list) if n not in anchor_nodes]
            eval_node_h = node_h[keep]
        else:
            eval_node_h = node_h
        print(f"[Init] Done in {time.time()-t0:.1f}s\n")
    else:
        print("[Init] BERT partially unfrozen — on-the-fly encoding per batch.\n")
        node_h      = None
        eval_node_h = None

    # ── Pre-encode query nodes ────────────────────────────────────────────
    all_queries = list(set(val_queries + test_queries))
    print(f"[Init] Pre-encoding {len(all_queries)} query nodes...")
    query_h = {}
    q_names = all_queries
    q_texts = [_node_text(q, taxo.defs) for q in q_names]
    for i in range(0, len(q_names), 128):
        enc = model.tokenizer(
            q_texts[i:i+128], padding=True, truncation=True,
            max_length=96, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            out = model.bert(**enc)
        h = out.last_hidden_state[:, 0, :].cpu()
        for name, vec in zip(q_names[i:i+128], h):
            query_h[name] = vec
    print(f"[Init] Query encoding done.\n")

    # ── Build dataset + DataLoader ────────────────────────────────────────
    dataset = HypTaxoDataset(
        taxo       = taxo,
        tokenizer  = model.tokenizer,
        max_length = 96,
        n_neg      = cfg.n_negatives,
        epoch      = 0,
    )
    loader = DataLoader(
        dataset,
        batch_size  = cfg.batch_size,
        shuffle     = True,
        num_workers = 1,
        pin_memory  = (device.type == "cuda"),
    )
    print(f"[Train] {len(dataset)} edges  |  batch={cfg.batch_size}  |  "
          f"n_neg={cfg.n_negatives}/item (50/50 hard/random)  |  "
          f"{len(loader)} batches/epoch\n")

    # ── Optimizer: 3 param groups ─────────────────────────────────────────
    bert_params      = [p for p in model.bert.parameters() if p.requires_grad]
    curvature_params = [model._c_raw]
    other_params     = [
        p for p in model.parameters()
        if p.requires_grad
        and p is not model._c_raw
        and not any(p is bp for bp in bert_params)
    ]
    print(f"[Train] Trainable — BERT: {sum(p.numel() for p in bert_params):,}  "
          f"Proj+heads: {sum(p.numel() for p in other_params):,}  "
          f"Curvature: {sum(p.numel() for p in curvature_params):,}")

    param_groups = [
        {"params": other_params,     "lr": cfg.lr},
        {"params": curvature_params, "lr": cfg.lr_curvature},
    ]
    if bert_params:
        param_groups.insert(0, {"params": bert_params, "lr": cfg.bert_lr})

    optimizer = AdamW(param_groups, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    all_trainable = [p for p in model.parameters() if p.requires_grad]
    accum_steps   = getattr(cfg, "accum_steps", 1)
    best_mrr = 0.0
    best_r1  = 0.0   # separate checkpoint for best Val R@1
    epochs_without_improvement = 0
    step     = 0
    opt_step = 0
    optimizer.zero_grad()

    # ─────────────────────────────────────────────────────────────────────
    # Training loop
    # ─────────────────────────────────────────────────────────────────────
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        dataset.set_epoch(epoch)
        optimizer.zero_grad()
        epoch_t0  = time.time()
        n_batches = len(loader)

        aux_w = _aux_weight(epoch, cfg.warmup_epochs)

        print(f"\n[{_ts()}] Epoch {epoch}/{cfg.epochs} starting  "
              f"({n_batches} batches × batch={cfg.batch_size})  "
              f"aux_w={aux_w:.2f}", flush=True)

        epoch_loss  = 0.0
        epoch_steps = 0
        geo_accum   = defaultdict(float)
        geo_count   = 0

        for batch_idx, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            B     = batch["child_input_ids"].size(0)
            N_NEG = batch["neg_input_ids"].size(1)
            L     = batch["neg_input_ids"].size(2)

            # ── BERT encoding: child [B] + parent [B] + neg [B×N_NEG] ────
            pc_ids   = torch.cat([batch["parent_input_ids"],
                                   batch["child_input_ids"]], dim=0)
            pc_mask  = torch.cat([batch["parent_attention_mask"],
                                   batch["child_attention_mask"]], dim=0)
            pc_types = torch.cat([batch["parent_token_type_ids"],
                                   batch["child_token_type_ids"]], dim=0)

            neg_ids_flat   = batch["neg_input_ids"].view(B * N_NEG, L)
            neg_mask_flat  = batch["neg_attention_mask"].view(B * N_NEG, L)
            neg_types_flat = batch["neg_token_type_ids"].view(B * N_NEG, L)

            if bert_is_frozen:
                with torch.no_grad():
                    h_pc  = model.bert(input_ids=pc_ids,        attention_mask=pc_mask,
                                       token_type_ids=pc_types).last_hidden_state[:, 0, :]
                    h_neg = model.bert(input_ids=neg_ids_flat,  attention_mask=neg_mask_flat,
                                       token_type_ids=neg_types_flat).last_hidden_state[:, 0, :]
            else:
                h_pc  = model.bert(input_ids=pc_ids,        attention_mask=pc_mask,
                                   token_type_ids=pc_types).last_hidden_state[:, 0, :]
                h_neg = model.bert(input_ids=neg_ids_flat,  attention_mask=neg_mask_flat,
                                   token_type_ids=neg_types_flat).last_hidden_state[:, 0, :]

            p_h = h_pc[:B]
            c_h = h_pc[B:]

            # ── Hyperbolic head forward ───────────────────────────────────
            p_emb = model(p_h)
            c_emb = model(c_h)
            neg_emb_flat = model(h_neg)

            neg_embs = []
            for k in range(N_NEG):
                neg_embs.append({
                    key: (val.view(B, N_NEG, -1)[:, k, :] if val.dim() > 1
                          else val.view(B, N_NEG)[:, k])
                    for key, val in neg_emb_flat.items()
                })

            # ── Loss (single parent per item) ─────────────────────────────
            curvature = model.c
            loss, log_stats = hyperbolic_cone_loss(
                model_c         = curvature,
                pos_parents     = [p_emb],
                child_embed     = c_emb,
                neg_embeds      = neg_embs,
                alpha=cfg.alpha, beta=cfg.beta,
                gamma=cfg.gamma, eta=cfg.eta,
                temperature     = cfg.temperature,
                lambda_dir      = cfg.lambda_dir,
                lambda_cone     = cfg.lambda_cone,
                lambda_kappa    = cfg.lambda_kappa,
                lambda_depth    = cfg.lambda_depth,
                lambda_boundary = cfg.lambda_boundary,
                kappa_margin    = cfg.kappa_margin,
                depth_margin    = cfg.depth_margin,
                aux_weight      = aux_w,
            )

            # ── Backward + gradient accumulation ──────────────────────────
            (loss / accum_steps).backward()
            step += 1

            is_last_batch = (batch_idx == n_batches - 1)
            if step % accum_steps == 0 or is_last_batch:
                torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                opt_step += 1

            epoch_loss  += loss.item()
            epoch_steps += 1

            for k, v in log_stats.items():
                geo_accum[k] += v
            geo_count += 1

            # ── Print progress ────────────────────────────────────────────
            if (batch_idx + 1) % cfg.log_every == 0 or batch_idx == n_batches - 1:
                bar        = _progress_bar(batch_idx + 1, n_batches)
                avg_loss   = epoch_loss / epoch_steps
                c_val      = curvature.item()
                elapsed    = time.time() - epoch_t0
                secs_per_b = elapsed / max(epoch_steps, 1)
                remaining  = secs_per_b * (n_batches - batch_idx - 1)
                print(
                    f"  [{_ts()}] Ep {epoch:3d}/{cfg.epochs}  {bar}"
                    f"  +{_fmt_secs(elapsed)} ~{_fmt_secs(remaining)} left"
                    f"  loss={avg_loss:.4f}  c={c_val:.4f}  aux={log_stats['aux/weight']:.2f}"
                    f"  dir={log_stats['pos/dir_align']:.3f}"
                    f"  μgap={log_stats['pos/kappa_gap']:.3f}"
                    f"  Δs={log_stats['pos/depth_diff']:.3f}"
                    f"  |Ld={log_stats['aux/L_dir']:.3f}"
                    f"  Lc={log_stats['aux/L_cone']:.3f}"
                    f"  Lk={log_stats['aux/L_kappa']:.3f}"
                    f"  Ls={log_stats['aux/L_depth']:.3f}|",
                    flush=True
                )

                _log_jsonl(log_path, {
                    "type":  "train_step",
                    "epoch": epoch,
                    "step":  step,
                    "batch": batch_idx + 1,
                    "loss":  round(avg_loss, 6),
                    "curvature_c": round(c_val, 6),
                    **{k: round(v, 6) for k, v in log_stats.items()},
                })

        # ── End of epoch summary ───────────────────────────────────────────
        avg_geo        = {k: v / max(geo_count, 1) for k, v in geo_accum.items()}
        epoch_avg_loss = epoch_loss / max(epoch_steps, 1)
        epoch_elapsed  = time.time() - epoch_t0
        scheduler.step()
        print(f"  [{_ts()}] Epoch {epoch} done in {_fmt_secs(epoch_elapsed)}  "
              f"batches={epoch_steps}  n_neg={cfg.n_negatives}/item  "
              f"opt_steps={opt_step}", flush=True)

        print(f"\n  ── Epoch {epoch} Summary ──────────────────────────────────────")
        print(f"     Loss : {epoch_avg_loss:.4f}  |  c = {model.c.item():.4f}  |  aux_w = {aux_w:.2f}  |  time = {_fmt_secs(epoch_elapsed)}")
        print(f"     Geometry (pos pairs):   [neg in brackets]")
        print(f"       d_H       = {avg_geo.get('pos/dist_H',0):.4f}  [neg={avg_geo.get('neg/dist_H',0):.4f}]  ratio={avg_geo.get('ratio/dist_pos_neg',0):.3f}")
        print(f"       dir_align = {avg_geo.get('pos/dir_align',0):.4f}  [neg={avg_geo.get('neg/dir_align',0):.4f}]  (want pos >> neg)")
        print(f"       depth_diff= {avg_geo.get('pos/depth_diff',0):.4f}  (want > {cfg.depth_margin})")
        print(f"       cone_viol = {avg_geo.get('pos/cone_viol',0):.4f}  (want → 0)")
        print(f"       κ_parent  = {avg_geo.get('pos/kappa_p',0):.4f}")
        print(f"       κ_child   = {avg_geo.get('pos/kappa_c',0):.4f}  gap={avg_geo.get('pos/kappa_gap',0):.4f}  (want gap > {cfg.kappa_margin})")
        print(f"       x_norm_p  = {avg_geo.get('pos/x_norm_p',0):.4f}  x_norm_c={avg_geo.get('pos/x_norm_c',0):.4f}")
        print(f"     Aux: Ld={avg_geo.get('aux/L_dir',0):.4f}  Lc={avg_geo.get('aux/L_cone',0):.4f}  Lk={avg_geo.get('aux/L_kappa',0):.4f}  Ls={avg_geo.get('aux/L_depth',0):.4f}  Lb={avg_geo.get('aux/L_boundary',0):.4f}")

        _log_jsonl(log_path, {
            "type":  "epoch_summary",
            "epoch": epoch,
            "loss":  round(epoch_avg_loss, 6),
            "epoch_time_s": round(epoch_elapsed, 1),
            "curvature_c": round(model.c.item(), 6),
            **{k: round(v, 6) for k, v in avg_geo.items()},
        })

        # ── Evaluation ────────────────────────────────────────────────────
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            model.eval()                          # disable dropout for clean metrics
            if not bert_is_frozen:
                # Re-encode ALL query nodes with the current (fine-tuned) BERT weights.
                # This is critical: query_h was built at init with epoch-0 BERT weights.
                # Without refresh, eval uses stale embeddings that don't match the
                # current encoder, producing misleadingly poor metrics.
                for i in range(0, len(q_names), 128):
                    enc = model.tokenizer(
                        q_texts[i:i+128], padding=True, truncation=True,
                        max_length=96, return_tensors="pt"
                    ).to(device)
                    with torch.no_grad():
                        out = model.bert(**enc)
                    h = out.last_hidden_state[:, 0, :].cpu()
                    for name, vec in zip(q_names[i:i+128], h):
                        query_h[name] = vec

            cfg._taxo_defs = taxo.defs

            print(f"\n  [{_ts()}] Evaluation @ Epoch {epoch} ─────────────────────────────")
            for split_name, queries in [("Val", val_queries)]:
                eval_t0 = time.time()
                metrics = evaluate(
                    model        = model,
                    node_embeds  = {},
                    node_list    = eval_node_list,
                    queries      = queries,
                    gold_parents = gold,
                    node_h       = eval_node_h,
                    query_h      = query_h,
                    cfg          = cfg,
                    device       = device,
                    anchor_nodes = anchor_nodes,
                )
                eval_elapsed = time.time() - eval_t0
                metrics.pop("_predictions", None)  # only used by main_infer
                print(f"     [{_ts()}] [{split_name}]  ({metrics['n_queries']} queries)  eval_time={_fmt_secs(eval_elapsed)}")
                print(f"       micro_MR={metrics['MR']:.1f}  macro_MR={metrics.get('macro_MR', 0):.1f}  "
                      f"MRR={metrics['MRR']:.4f}  MRR_s10={metrics.get('MRR_s10', 0):.4f}")
                print(f"       R@1={metrics['R@1']:.4f}  R@5={metrics['R@5']:.4f}  R@10={metrics['R@10']:.4f}")
                print(f"       Hit@1={metrics.get('Hit@1', 0):.4f}  Hit@5={metrics.get('Hit@5', 0):.4f}  Hit@10={metrics.get('Hit@10', 0):.4f}")
                print(f"       P@1={metrics.get('P@1', 0):.4f}  P@5={metrics.get('P@5', 0):.4f}  P@10={metrics.get('P@10', 0):.4f}")

                _log_jsonl(log_path, {
                    "type":  f"eval_{split_name.lower()}",
                    "epoch": epoch,
                    "eval_time_s": round(eval_elapsed, 1),
                    **metrics,
                })

                if split_name == "Val":
                    if metrics["MRR"] > best_mrr:
                        best_mrr  = metrics["MRR"]
                        epochs_without_improvement = 0
                        ckpt_path = os.path.join(cfg.log_dir, f"{cfg.dataset}_best.pt")
                        torch.save(model.state_dict(), ckpt_path)
                        print(f"     [ckpt] New best Val MRR={best_mrr:.4f} -> {ckpt_path}")
                    else:
                        epochs_without_improvement += cfg.eval_every

                if split_name == "Val" and metrics["R@1"] > best_r1:
                    best_r1      = metrics["R@1"]
                    ckpt_r1_path = os.path.join(cfg.log_dir, f"{cfg.dataset}_best_r1.pt")
                    torch.save(model.state_dict(), ckpt_r1_path)
                    print(f"     [ckpt] New best Val R@1={best_r1:.4f}  -> {ckpt_r1_path}")
            print()
            
            if epochs_without_improvement >= getattr(cfg, "patience", 15):
                print(f"\n[{_ts()}] Early stopping triggered after {epochs_without_improvement} epochs without improvement.")
                break
                
            model.train()                         # re-enable dropout for next training epoch

    print(f"\n{'='*60}")
    print(f"  Training complete.")
    print(f"  Best Val MRR = {best_mrr:.4f}  -> {cfg.dataset}_best.pt")
    print(f"  Best Val R@1 = {best_r1:.4f}  -> {cfg.dataset}_best_r1.pt")
    print(f"  Logs: {log_path}")
    print(f"{'='*60}\n")
