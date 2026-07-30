"""
trainer.py — Training loop for the Quantum Cone framework.

Pure InfoNCE — no auxiliary losses, no warmup curriculum.
Mirror of the hyperbolic trainer with geometry swapped.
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

try:
    from .data_utils      import load_dataset, Taxonomy
    from .dataset_split   import ensure_split
    from .dataset         import HypTaxoDataset
    from .model           import QuantumConeEncoder
    from .loss            import quantum_cone_loss
    from .evaluator       import evaluate
    from .config          import QuantumConfig
except ImportError:
    from data_utils      import load_dataset, Taxonomy
    from dataset_split   import ensure_split
    from dataset         import HypTaxoDataset
    from model           import QuantumConeEncoder
    from loss            import quantum_cone_loss
    from evaluator       import evaluate
    from config          import QuantumConfig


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
    model: QuantumConeEncoder,
    names: List[str],
    defs:  Dict[str, str],
    device,
    batch_size: int = 128,
) -> torch.Tensor:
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

def train(cfg: QuantumConfig):
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    rng    = random.Random(42)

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
    print(f"  Quantum Cone  [density matrix factorization]")
    print(f"  Dataset : {cfg.dataset}   |   Device: {device}")
    print(f"  state_dim={cfg.state_dim}  rank={cfg.state_rank}  |  epochs: {cfg.epochs}")
    print(f"  n_neg   : {cfg.n_negatives}   |   batch: {cfg.batch_size}")
    print(f"  BERT unfreeze layers: {cfg.bert_unfreeze_layers}")
    print(f"  Score: F(ρ_p,ρ_c)^p + η·tanh(s_c−s_p) + λ·tanh(pur_c−pur_p)")
    print(f"  p={cfg.fidelity_power}  η={cfg.eta}  λ={cfg.lambda_pur}  τ={cfg.temperature}")
    print(f"  Loss: Pure InfoNCE (no aux losses)")
    print(f"{'='*60}\n")

    ensure_split(cfg.dataset, cfg.data_root)

    taxo, val_queries, test_queries, gold = load_dataset(cfg.dataset, cfg.data_root)
    node_list = taxo.node_list
    N_nodes   = len(node_list)
    node2idx  = {n: i for i, n in enumerate(node_list)}
    print(f"[Data] Seed nodes: {N_nodes}  |  Val: {len(val_queries)}  |  Test: {len(test_queries)}\n")

    model = QuantumConeEncoder(cfg).to(device)

    # ── Resume from checkpoint (--load) ──────────────────────────────────
    load_path = getattr(cfg, "load", None)
    if load_path:
        if not os.path.isfile(load_path):
            raise FileNotFoundError(f"[--load] Checkpoint not found: {load_path}")
        ckpt = torch.load(load_path, map_location=device)
        model.load_state_dict(ckpt)
        print(f"[--load] Resumed from checkpoint: {load_path}\n")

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

    if bert_is_frozen:
        print("[Init] BERT fully frozen — pre-computing seed embeddings...")
        t0     = time.time()
        node_h = _precompute_bert(model, node_list, taxo.defs, device)
        print(f"[Init] Done in {time.time()-t0:.1f}s\n")
    else:
        print("[Init] BERT partially unfrozen — on-the-fly encoding per batch.\n")
        node_h = None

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

    bert_params  = [p for p in model.bert.parameters() if p.requires_grad]
    other_params = [
        p for p in model.parameters()
        if p.requires_grad
        and not any(p is bp for bp in bert_params)
    ]
    print(f"[Train] Trainable — BERT: {sum(p.numel() for p in bert_params):,}  "
          f"Proj+heads: {sum(p.numel() for p in other_params):,}")

    param_groups = [
        {"params": other_params, "lr": cfg.lr},
    ]
    if bert_params:
        param_groups.insert(0, {"params": bert_params, "lr": cfg.bert_lr})

    optimizer = AdamW(param_groups, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    all_trainable = [p for p in model.parameters() if p.requires_grad]
    accum_steps   = getattr(cfg, "accum_steps", 1)
    best_mrr = 0.0
    best_r1  = 0.0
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

        print(f"\n[{_ts()}] Epoch {epoch}/{cfg.epochs} starting  "
              f"({n_batches} batches × batch={cfg.batch_size})", flush=True)

        epoch_loss  = 0.0
        epoch_steps = 0
        geo_accum   = defaultdict(float)
        geo_count   = 0

        for batch_idx, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            B     = batch["child_input_ids"].size(0)
            N_NEG = batch["neg_input_ids"].size(1)
            L     = batch["neg_input_ids"].size(2)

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

            p_emb = model(p_h)
            c_emb = model(c_h)
            neg_emb_flat = model(h_neg)

            neg_embs = []
            for k in range(N_NEG):
                neg_embs.append({
                    key: (val.view(B, N_NEG, *val.shape[1:])[:, k]
                          if val.dim() > 1
                          else val.view(B, N_NEG)[:, k])
                    for key, val in neg_emb_flat.items()
                })

            loss, log_stats = quantum_cone_loss(
                pos_parents     = [p_emb],
                child_embed     = c_emb,
                neg_embeds      = neg_embs,
                eta             = cfg.eta,
                lambda_pur      = cfg.lambda_pur,
                fidelity_power  = cfg.fidelity_power,
                temperature     = cfg.temperature,
            )

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  [WARNING] NaN/Inf loss at batch {batch_idx}! Skipping.", flush=True)
                optimizer.zero_grad()
                continue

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

            if (batch_idx + 1) % cfg.log_every == 0 or batch_idx == n_batches - 1:
                bar        = _progress_bar(batch_idx + 1, n_batches)
                avg_loss   = epoch_loss / epoch_steps
                elapsed    = time.time() - epoch_t0
                secs_per_b = elapsed / max(epoch_steps, 1)
                remaining  = secs_per_b * (n_batches - batch_idx - 1)
                print(
                    f"  [{_ts()}] Ep {epoch:3d}/{cfg.epochs}  {bar}"
                    f"  +{_fmt_secs(elapsed)} ~{_fmt_secs(remaining)} left"
                    f"  loss={avg_loss:.4f}"
                    f"  fid={log_stats.get('pos/fidelity', 0):.3f}"
                    f"  pur_gap={log_stats.get('pos/purity_gap', 0):.3f}"
                    f"  Δs={log_stats.get('pos/depth_diff', 0):.3f}"
                    f"  ratio={log_stats.get('ratio/fid_pos_neg', 0):.2f}",
                    flush=True,
                )

                _log_jsonl(log_path, {
                    "type":  "train_step",
                    "epoch": epoch,
                    "step":  step,
                    "batch": batch_idx + 1,
                    "loss":  round(avg_loss, 6),
                    **{k: round(v, 6) for k, v in log_stats.items()},
                })

        avg_geo        = {k: v / max(geo_count, 1) for k, v in geo_accum.items()}
        epoch_avg_loss = epoch_loss / max(epoch_steps, 1)
        epoch_elapsed  = time.time() - epoch_t0
        scheduler.step()
        print(f"  [{_ts()}] Epoch {epoch} done in {_fmt_secs(epoch_elapsed)}  "
              f"batches={epoch_steps}  n_neg={cfg.n_negatives}/item  "
              f"opt_steps={opt_step}", flush=True)

        print(f"\n  ── Epoch {epoch} Summary ──────────────────────────────────────")
        print(f"     Loss : {epoch_avg_loss:.4f}  |  time = {_fmt_secs(epoch_elapsed)}")
        print(f"     fidelity  = {avg_geo.get('pos/fidelity',0):.4f}  [neg={avg_geo.get('neg/fidelity',0):.4f}]  ratio={avg_geo.get('ratio/fid_pos_neg',0):.3f}")
        print(f"     purity_p  = {avg_geo.get('pos/purity_p',0):.4f}  purity_c={avg_geo.get('pos/purity_c',0):.4f}  gap={avg_geo.get('pos/purity_gap',0):.4f}")
        print(f"     depth_diff= {avg_geo.get('pos/depth_diff',0):.4f}")

        _log_jsonl(log_path, {
            "type":  "epoch_summary",
            "epoch": epoch,
            "loss":  round(epoch_avg_loss, 6),
            "epoch_time_s": round(epoch_elapsed, 1),
            **{k: round(v, 6) for k, v in avg_geo.items()},
        })

        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            model.eval()
            if not bert_is_frozen:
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
            cfg._taxo      = taxo

            print(f"\n  [{_ts()}] Evaluation @ Epoch {epoch} ─────────────────────────────")
            for split_name, queries in [("Val", val_queries)]:
                eval_t0 = time.time()
               
                metrics = evaluate(
                    model       = model,
                    node_embeds = {},
                    node_list   = node_list,
                    queries     = queries,
                    gold_parents= gold,
                    node_h      = node_h,
                    query_h     = query_h,
                    cfg         = cfg,
                    device      = device,
                )
                eval_elapsed = time.time() - eval_t0
                metrics.pop("_predictions", None)  # only used by main_infer
                print(f"     [{_ts()}] [{split_name}]  ({metrics['n_queries']} queries)  eval_time={_fmt_secs(eval_elapsed)}")
                print(f"       micro_MR={metrics['MR']:.1f}  macro_MR={metrics.get('macro_MR', 0):.1f}  "
                      f"MRR={metrics['MRR']:.4f}  MRR_s10={metrics.get('MRR_s10', 0):.4f}")
                print(f"       R@1={metrics['R@1']:.4f}  R@5={metrics['R@5']:.4f}  R@10={metrics['R@10']:.4f}")
                print(f"       Hit@1={metrics.get('Hit@1', 0):.4f}  Hit@5={metrics.get('Hit@5', 0):.4f}  Hit@10={metrics.get('Hit@10', 0):.4f}")
                print(f"       P@1={metrics.get('P@1', 0):.4f}  P@5={metrics.get('P@5', 0):.4f}  P@10={metrics.get('P@10', 0):.4f}")
                if "WuP@1" in metrics:
                    print(f"       WuP@1={metrics['WuP@1']:.4f}")

                _log_jsonl(log_path, {
                    "type":  f"eval_{split_name.lower()}",
                    "epoch": epoch,
                    "eval_time_s": round(eval_elapsed, 1),
                    **metrics,
                })

                if split_name == "Val":
                    improved = False

                    if metrics["MRR"] > best_mrr:
                        best_mrr  = metrics["MRR"]
                        improved  = True
                        ckpt_path = os.path.join(cfg.log_dir, f"{cfg.dataset}_best.pt")
                        torch.save(model.state_dict(), ckpt_path)
                        print(f"     [ckpt] New best Val MRR={best_mrr:.4f} -> {ckpt_path}")

                    # R@1 tracked independently — not elif, both can save same epoch
                    if metrics["R@1"] > best_r1:
                        best_r1      = metrics["R@1"]
                        improved     = True
                        ckpt_r1_path = os.path.join(cfg.log_dir, f"{cfg.dataset}_best_r1.pt")
                        torch.save(model.state_dict(), ckpt_r1_path)
                        print(f"     [ckpt] New best Val R@1={best_r1:.4f} -> {ckpt_r1_path}")

                    if not improved:
                        epochs_without_improvement += cfg.eval_every
                    else:
                        epochs_without_improvement = 0
            print()

            if epochs_without_improvement >= getattr(cfg, "patience", 15):
                print(f"\n[{_ts()}] Early stopping triggered after {epochs_without_improvement} epochs without improvement.")
                break

            model.train()

    print(f"\n{'='*60}")
    print(f"  Quantum Cone training complete.")
    print(f"  Best Val MRR = {best_mrr:.4f}  -> {cfg.dataset}_best.pt")
    print(f"  Best Val R@1 = {best_r1:.4f}  -> {cfg.dataset}_best_r1.pt")
    print(f"  Logs: {log_path}")
    print(f"{'='*60}\n")
