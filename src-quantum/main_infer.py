"""
main_infer.py — Inference-only evaluation using a saved best checkpoint.

Run from INSIDE quantum_cone/:
    python main_infer.py --dataset mesh --device cuda --state_dim 32 --state_rank 8
"""

import argparse
import os
import time
import json

import torch

try:
    from .config     import QuantumConfig
    from .model      import QuantumConeEncoder
    from .evaluator  import evaluate
    from .data_utils import load_dataset
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from quantum_cone.config     import QuantumConfig
    from quantum_cone.model      import QuantumConeEncoder
    from quantum_cone.evaluator  import evaluate
    from quantum_cone.data_utils import load_dataset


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


def parse_args() -> QuantumConfig:
    cfg = QuantumConfig()
    p = argparse.ArgumentParser(description="Quantum Cone Taxonomy — Inference Only")

    p.add_argument("--dataset",              default=cfg.dataset)
    p.add_argument("--data_root",            default=cfg.data_root)
    p.add_argument("--bert_model",           default=cfg.bert_model)
    p.add_argument("--bert_unfreeze_layers", type=int,   default=cfg.bert_unfreeze_layers)
    p.add_argument("--state_dim",            type=int,   default=cfg.state_dim)
    p.add_argument("--state_rank",           type=int,   default=cfg.state_rank)
    p.add_argument("--fidelity_power",       type=float, default=cfg.fidelity_power)
    p.add_argument("--eta",                  type=float, default=cfg.eta)
    p.add_argument("--lambda_pur",           type=float, default=cfg.lambda_pur)
    p.add_argument("--eta_pur",              type=float, default=cfg.eta_pur,
                   help="Rényi-2 purity scaling (0.0 for old checkpoint compat)")
    p.add_argument("--log_dir",              default=cfg.log_dir)
    p.add_argument("--device",               default=cfg.device)
    p.add_argument("--ckpt",                 default=None,
                   help="Path to .pt checkpoint (default: {log_dir}/{dataset}_best.pt)")

    args = p.parse_args()
    for k, v in vars(args).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg._ckpt_override = args.ckpt
    return cfg


def infer(cfg: QuantumConfig):
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    _here   = os.path.dirname(os.path.abspath(__file__))
    _parent = os.path.dirname(_here)

    if not os.path.isabs(cfg.data_root):
        cfg.data_root = os.path.join(_here, cfg.data_root)
    if not os.path.isabs(cfg.log_dir):
        cfg.log_dir = os.path.join(_here, cfg.log_dir)
    if not os.path.isabs(cfg.bert_model) and os.sep in cfg.bert_model.replace("/", os.sep):
        cfg.bert_model = os.path.join(_parent, cfg.bert_model)

    ckpt_override = getattr(cfg, "_ckpt_override", None)
    ckpt_path = ckpt_override if ckpt_override else os.path.join(cfg.log_dir, f"{cfg.dataset}_best.pt")

    print(f"\n{'='*60}")
    print(f"  Quantum Cone — INFERENCE ONLY")
    print(f"  Dataset  : {cfg.dataset}   |   Device: {device}")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  state_dim={cfg.state_dim}  rank={cfg.state_rank}")
    print(f"  Score: F^p + η·tanh(Δs)  |  p={cfg.fidelity_power}  η={cfg.eta}")
    print(f"{'='*60}\n")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    taxo, val_queries, test_queries, gold = load_dataset(cfg.dataset, cfg.data_root)
    node_list = taxo.node_list
    N_nodes   = len(node_list)
    print(f"[Data] Seed nodes: {N_nodes}  |  Val: {len(val_queries)}  |  Test: {len(test_queries)}\n")

    model = QuantumConeEncoder(cfg).to(device)
    print(f"[Checkpoint] Loading weights from {ckpt_path} ...")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"[Checkpoint] Loaded.\n")

    bert_is_frozen = (getattr(cfg, "bert_unfreeze_layers", 0) == 0)

    if bert_is_frozen:
        print("[Init] BERT frozen — pre-computing seed embeddings ...")
        t0 = time.time()
        all_h = []
        for i in range(0, N_nodes, 128):
            texts = [_node_text(n, taxo.defs) for n in node_list[i:i+128]]
            enc = model.tokenizer(texts, padding=True, truncation=True,
                                   max_length=96, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.bert(**enc)
            all_h.append(out.last_hidden_state[:, 0, :].cpu())
        node_h = torch.cat(all_h, dim=0)
        print(f"[Init] Done in {time.time()-t0:.1f}s\n")
    else:
        node_h = None

    all_queries = list(set(val_queries + test_queries))
    query_h = {}
    q_texts = [_node_text(q, taxo.defs) for q in all_queries]
    for i in range(0, len(all_queries), 128):
        enc = model.tokenizer(q_texts[i:i+128], padding=True, truncation=True,
                               max_length=96, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.bert(**enc)
        h = out.last_hidden_state[:, 0, :].cpu()
        for name, vec in zip(all_queries[i:i+128], h):
            query_h[name] = vec

    cfg._taxo_defs = taxo.defs
    cfg._taxo      = taxo
    infer_log_path      = os.path.join(cfg.log_dir, f"{cfg.dataset}_infer.jsonl")
    infer_pred_log_path = os.path.join(cfg.log_dir, f"{cfg.dataset}_infer_predictions.jsonl")

    print(f"\n{'='*60}")
    print(f"  EVALUATION RESULTS — {cfg.dataset.upper()}")
    print(f"{'='*60}")

    for split_name, queries in [("Val", val_queries), ("Test", test_queries)]:
        t0 = time.time()
        metrics = evaluate(
            model=model, node_embeds={}, node_list=node_list,
            queries=queries, gold_parents=gold,
            node_h=node_h, query_h=query_h, cfg=cfg, device=device,
        )
        elapsed = time.time() - t0

        # ── Strip private predictions key before metric logging ──────────
        preds = metrics.pop("_predictions", [])

        print(f"\n  [{split_name}]  ({metrics['n_queries']} queries)  eval_time={_fmt_secs(elapsed)}")
        print(f"    MR={metrics['MR']:.1f}  macro_MR={metrics.get('macro_MR',0):.1f}  MRR={metrics['MRR']:.4f}")
        print(f"    R@1={metrics['R@1']:.4f}  R@5={metrics['R@5']:.4f}  R@10={metrics['R@10']:.4f}")
        print(f"    Hit@1={metrics.get('Hit@1',0):.4f}  Hit@5={metrics.get('Hit@5',0):.4f}  Hit@10={metrics.get('Hit@10',0):.4f}")
        print(f"    P@1={metrics.get('P@1',0):.4f}  P@5={metrics.get('P@5',0):.4f}  P@10={metrics.get('P@10',0):.4f}")
        if "WuP@1" in metrics:
            print(f"    WuP@1={metrics['WuP@1']:.4f}")

        # ── Print good/bad examples + save full preds to separate file ───
        if preds:
            _print_and_log_predictions(
                predictions   = preds,
                split_name    = split_name,
                pred_log_path = infer_pred_log_path,
                n_show        = getattr(cfg, "n_pred_examples", 5),
            )

        _log_jsonl(infer_log_path, {
            "type": f"infer_{split_name.lower()}", "dataset": cfg.dataset,
            "ckpt": ckpt_path, "split": split_name, **metrics,
        })

    print(f"\n  Inference log: {infer_log_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    cfg = parse_args()
    print(f"\nConfig:")
    for k, v in vars(cfg).items():
        if not k.startswith("_"):
            print(f"  {k:25s} = {v}")
    print()
    infer(cfg)
