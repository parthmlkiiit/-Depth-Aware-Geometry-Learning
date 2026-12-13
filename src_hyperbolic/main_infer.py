"""
main_infer.py — Inference-only evaluation using a saved best checkpoint.

Loads {dataset}_best.pt from logs/src_hyper/ and runs Val + Test evaluation
without any training. Reuses all existing model/evaluator/data code.

Run from INSIDE src_hyperbolic/:
    python main_infer.py --dataset mesh --device cuda --hyp_dim 128 --bert_unfreeze_layers 6

Run from PARENT directory:
    python -m src_hyper.main_infer --dataset mesh --device cuda --hyp_dim 128 --bert_unfreeze_layers 6
"""

import argparse
import os
import time
import json

import torch

try:
    # Module mode: python -m src_hyperbolic.main_infer (run from parent dir)
    from .config     import Config
    from .model      import HyperbolicConeEncoder
    from .evaluator  import evaluate
    from .data_utils import load_dataset
except ImportError:
    # Script mode: python main_infer.py (run from inside src_hyper/)
    # Insert parent dir so Python sees the full src_hyper package
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src_hyperbolic.config     import Config
    from src_hyperbolic.model      import HyperbolicConeEncoder
    from src_hyperbolic.evaluator  import evaluate
    from src_hyperbolic.data_utils import load_dataset


# ─────────────────────────────────────────────────────────────────────────────
# Helpers (copied from trainer.py to keep this script self-contained)
# ─────────────────────────────────────────────────────────────────────────────

def _node_text(name: str, defs: dict) -> str:
    d = defs.get(name, "")
    return f"{name}: {d}" if d else name


def _fmt_secs(s: float) -> str:
    s = int(s)
    return f"{s//60}m {s%60:02d}s" if s >= 60 else f"{s}s"


def _log_jsonl(path: str, record: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _print_and_log_predictions(
    predictions: list,
    split_name:  str,
    pred_log_path: str,
    n_show: int = 5,
):
    """
    Print good/ok/bad prediction examples to console and
    append the full structured record to a dedicated predictions JSONL file.
    """
    good = [p for p in predictions if p["category"] == "good"]
    ok   = [p for p in predictions if p["category"] == "ok"]
    bad  = [p for p in predictions if p["category"] == "bad"]

    bad_sorted  = sorted(bad,  key=lambda x: -(x["best_gold_rank"] or 9999))
    good_sorted = sorted(good, key=lambda x:  (x["best_gold_rank"] or 9999))

    print(f"\n  ── [{split_name}] Prediction Examples "
          f"(good={len(good)} ok={len(ok)} bad={len(bad)}) "
          f"─────────────────────────────────────────────────")

    if good_sorted:
        print(f"  [✓ GOOD — gold in top-3] showing {min(n_show, len(good_sorted))}")
        for p in good_sorted[:n_show]:
            top3 = "  ".join(
                f"{node}({score:.3f})"
                for node, score in p["top_k"][:3]
            )
            print(f"    query={p['query']!r:30s}  gold={p['gold']}  "
                  f"RANK={p['best_gold_rank']}  top3=[ {top3} ]")

    if bad_sorted:
        print(f"  [✗ BAD  — gold rank > 10] showing {min(n_show, len(bad_sorted))}")
        for p in bad_sorted[:n_show]:
            top3 = "  ".join(
                f"{node}({score:.3f})"
                for node, score in p["top_k"][:3]
            )
            print(f"    query={p['query']!r:30s}  gold={p['gold']}  "
                  f"RANK={p['best_gold_rank']}  top3=[ {top3} ]")

    print()

    # ── Build flat per-query record ──────────────────────────────────────
    queries_out = {}
    for p in predictions:
        gold_str  = ", ".join(p["gold"])
        preds_str = ", ".join(node for node, _score in p["top_k"][:10])
        queries_out[p["query"]] = f"{gold_str} : {preds_str}"

    record = {
        "split":   split_name.lower(),
        "n_good":  len(good),
        "n_ok":    len(ok),
        "n_bad":   len(bad),
        "queries": queries_out,
    }
    _log_jsonl(pred_log_path, record)


# ─────────────────────────────────────────────────────────────────────────────
# Arg parsing — must match same args as main.py for consistency
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> Config:
    cfg = Config()
    p = argparse.ArgumentParser(description="Hyperbolic Cone Taxonomy — Inference Only")

    p.add_argument("--dataset",              default=cfg.dataset,
                   help="Dataset name: science | environment | wordnet | psychology | food | mesh")
    p.add_argument("--data_root",            default=cfg.data_root)
    p.add_argument("--bert_model",           default=cfg.bert_model)
    p.add_argument("--bert_unfreeze_layers", type=int,   default=cfg.bert_unfreeze_layers)
    p.add_argument("--hyp_dim",              type=int,   default=cfg.hyp_dim)
    p.add_argument("--init_curvature",       type=float, default=cfg.init_curvature)
    p.add_argument("--alpha",                type=float, default=cfg.alpha)
    p.add_argument("--beta",                 type=float, default=cfg.beta)
    p.add_argument("--gamma",                type=float, default=cfg.gamma)
    p.add_argument("--eta",                  type=float, default=cfg.eta)
    p.add_argument("--log_dir",              default=cfg.log_dir)
    p.add_argument("--device",               default=cfg.device)
    # Optional: override checkpoint path directly
    p.add_argument("--ckpt",                 default=None,
                   help="Explicit path to .pt checkpoint (default: {log_dir}/{dataset}_best.pt)")

    args = p.parse_args()
    for k, v in vars(args).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    # Store ckpt path separately (not a Config field)
    cfg._ckpt_override = args.ckpt
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Main inference
# ─────────────────────────────────────────────────────────────────────────────

def infer(cfg: Config):
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # ── Resolve paths ─────────────────────────────────────────────────────
    _here   = os.path.dirname(os.path.abspath(__file__))
    _parent = os.path.dirname(_here)

    if not os.path.isabs(cfg.data_root):
        cfg.data_root = os.path.join(_here, cfg.data_root)
    if not os.path.isabs(cfg.log_dir):
        cfg.log_dir = os.path.join(_here, cfg.log_dir)
    if not os.path.isabs(cfg.bert_model) and os.sep in cfg.bert_model.replace("/", os.sep):
        cfg.bert_model = os.path.join(_parent, cfg.bert_model)

    # ── Checkpoint path ───────────────────────────────────────────────────
    ckpt_override = getattr(cfg, "_ckpt_override", None)
    if ckpt_override:
        ckpt_path = ckpt_override
    else:
        ckpt_path = os.path.join(cfg.log_dir, f"{cfg.dataset}_best.pt")

    print(f"\n{'='*60}")
    print(f"  Hyperbolic Cone — INFERENCE ONLY")
    print(f"  Dataset  : {cfg.dataset}   |   Device: {device}")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  hyp_dim  : {cfg.hyp_dim}")
    print(f"  Score: -a*d_H + b*relu(dir)^3 - g*(angle/theta)^2 + e*tanh(depth)")
    print(f"  a={cfg.alpha}  b={cfg.beta}  g={cfg.gamma}  e={cfg.eta}")
    print(f"{'='*60}\n")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Run training first with: python main.py --dataset {cfg.dataset} ..."
        )

    # ── Load dataset ─────────────────────────────────────────────────────
    taxo, val_queries, test_queries, gold = load_dataset(cfg.dataset, cfg.data_root)
    node_list    = taxo.node_list
    anchor_nodes = getattr(taxo, 'anchor_nodes', set())
    eval_node_list = [n for n in node_list if n not in anchor_nodes]
    N_nodes   = len(node_list)
    print(f"[Data] Seed nodes: {N_nodes}  (eval candidates: {len(eval_node_list)})  "
          f"| Val: {len(val_queries)}  | Test: {len(test_queries)}\n")

    # ── Build model (same arch as training) ───────────────────────────────
    model = HyperbolicConeEncoder(cfg).to(device)

    # ── Load checkpoint ───────────────────────────────────────────────────
    print(f"[Checkpoint] Loading weights from {ckpt_path} ...")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"[Checkpoint] Loaded. Curvature c = {model.c.item():.6f}\n")

    # ── Verify BERT freeze state matches training config ──────────────────
    bert_is_frozen = (getattr(cfg, "bert_unfreeze_layers", 0) == 0)
    bert_trainable = sum(p.numel() for p in model.bert.parameters() if p.requires_grad)
    print(f"[BERT] bert_unfreeze_layers = {cfg.bert_unfreeze_layers}  |  "
          f"trainable params = {bert_trainable:,}  |  frozen = {bert_is_frozen}")

    # ── Pre-encode seed nodes (only if BERT was frozen during training) ───
    if bert_is_frozen:
        print("[Init] BERT frozen — pre-computing seed embeddings ...")
        t0 = time.time()
        all_h = []
        for i in range(0, N_nodes, 128):
            batch_names = node_list[i:i+128]
            texts = [_node_text(n, taxo.defs) for n in batch_names]
            enc = model.tokenizer(
                texts, padding=True, truncation=True,
                max_length=96, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                out = model.bert(**enc)
            all_h.append(out.last_hidden_state[:, 0, :].cpu())
        node_h = torch.cat(all_h, dim=0)
        print(f"[Init] Done in {time.time()-t0:.1f}s\n")
    else:
        print("[Init] BERT unfrozen — on-the-fly encoding during eval.\n")
        node_h = None

    # ── Encode all query nodes ────────────────────────────────────────────
    all_queries = list(set(val_queries + test_queries))
    q_names  = all_queries
    q_texts  = [_node_text(q, taxo.defs) for q in q_names]
    query_h  = {}

    print(f"[Init] Encoding {len(all_queries)} query nodes ...")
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

    cfg._taxo_defs = taxo.defs

    # ── Run evaluation on Val and Test ────────────────────────────────────
    SEP = "-" * 60
    results = {}

    print(f"\n{'='*60}")
    print(f"  EVALUATION RESULTS — {cfg.dataset.upper()} — best checkpoint")
    print(f"{'='*60}")

    infer_log_path      = os.path.join(cfg.log_dir, f"{cfg.dataset}_infer.jsonl")
    infer_pred_log_path = os.path.join(cfg.log_dir, f"{cfg.dataset}_infer_predictions.jsonl")

    for split_name, queries in [("Val", val_queries), ("Test", test_queries)]:
        t0 = time.time()
        metrics = evaluate(
            model        = model,
            node_embeds  = {},
            node_list    = eval_node_list,
            queries      = queries,
            gold_parents = gold,
            node_h       = node_h,
            query_h      = query_h,
            cfg          = cfg,
            device       = device,
            anchor_nodes = anchor_nodes,
        )
        elapsed = time.time() - t0

        # ── Strip private predictions key before metric logging ──────────
        preds = metrics.pop("_predictions", [])

        print(f"\n  [{split_name}]  ({metrics['n_queries']} queries)  eval_time={_fmt_secs(elapsed)}")
        print(f"    micro_MR  = {metrics['MR']:.2f}")
        print(f"    macro_MR  = {metrics.get('macro_MR', 0):.2f}")
        print(f"    MRR       = {metrics['MRR']:.4f}  ({metrics['MRR']*100:.2f}%)")
        print(f"    MRR_s10   = {metrics.get('MRR_s10', 0):.4f}  ({metrics.get('MRR_s10', 0)*100:.2f}%)")
        print(f"    R@1       = {metrics['R@1']:.4f}  ({metrics['R@1']*100:.2f}%)")
        print(f"    R@5       = {metrics['R@5']:.4f}  ({metrics['R@5']*100:.2f}%)")
        print(f"    R@10      = {metrics['R@10']:.4f}  ({metrics['R@10']*100:.2f}%)")
        print(f"    Hit@1     = {metrics.get('Hit@1', 0):.4f}  Hit@5={metrics.get('Hit@5', 0):.4f}  Hit@10={metrics.get('Hit@10', 0):.4f}")
        print(f"    P@1       = {metrics.get('P@1', 0):.4f}  P@5={metrics.get('P@5', 0):.4f}  P@10={metrics.get('P@10', 0):.4f}")
        if "eval_geo/mean_dist_pos" in metrics:
            print(f"    mean d_H (pos) = {metrics['eval_geo/mean_dist_pos']:.4f}")
            print(f"    mean angle_pos = {metrics['eval_geo/mean_angle_pos_deg']:.2f} deg")

        # ── Print good/bad examples + save full preds to separate file ───
        if preds:
            _print_and_log_predictions(
                predictions   = preds,
                split_name    = split_name,
                pred_log_path = infer_pred_log_path,
                n_show        = getattr(cfg, "n_pred_examples", 5),
            )

        results[split_name] = metrics
        _log_jsonl(infer_log_path, {
            "type":       f"infer_{split_name.lower()}",
            "dataset":    cfg.dataset,
            "ckpt":       ckpt_path,
            "split":      split_name,
            "eval_time_s": round(elapsed, 1),
            **metrics,
        })

    # ── Summary comparison row ─────────────────────────────────────────────
    print(f"\n{SEP}")
    print(f"  SUMMARY (Test set — for paper comparison)")
    print(f"{SEP}")
    t = results.get("Test", {})
    print(f"  micro_MR={t.get('MR','?'):.1f}  macro_MR={t.get('macro_MR',0):.1f}")
    print(f"  MRR={t.get('MRR',0)*100:.2f}%  MRR_s10={t.get('MRR_s10',0)*100:.2f}%")
    print(f"  R@1={t.get('R@1',0)*100:.2f}%  R@5={t.get('R@5',0)*100:.2f}%  R@10={t.get('R@10',0)*100:.2f}%")
    print(f"  Hit@1={t.get('Hit@1',0)*100:.2f}%  Hit@5={t.get('Hit@5',0)*100:.2f}%  Hit@10={t.get('Hit@10',0)*100:.2f}%")
    print(f"  P@1={t.get('P@1',0)*100:.2f}%  P@5={t.get('P@5',0)*100:.2f}%  P@10={t.get('P@10',0)*100:.2f}%")
    print(f"  (n={t.get('n_queries','?')} queries)")
    print(f"\n  Inference log saved to: {infer_log_path}")
    print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = parse_args()

    print(f"\nConfig:")
    for k, v in vars(cfg).items():
        if not k.startswith("_"):
            print(f"  {k:25s} = {v}")
    print()

    infer(cfg)
