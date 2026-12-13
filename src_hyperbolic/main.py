"""
main.py — Entry point for Hyperbolic Curved Cone prototype.

Run from INSIDE src_hyper/:
  python main.py --dataset science --epochs 50 --hyp_dim 128 --device cuda

Run from PARENT directory (/):
  python -m src_hyperbolic.main --dataset science --epochs 50 --hyp_dim 128 --device cuda
"""
import argparse
import os

try:
    # Module mode: python -m src_hyperbolic.main (run from parent dir)
    from .config  import Config
    from .trainer import train
except ImportError:
    # Script mode: python main.py (run from inside src_hyperbolic/)
    # Insert parent dir so Python sees the full src_hyper package
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src_hyperbolic.config  import Config
    from src_hyperbolic.trainer import train


def parse_args() -> Config:
    cfg = Config()
    p = argparse.ArgumentParser(description="Hyperbolic Curved Cone Taxonomy Expansion")

    p.add_argument("--dataset",        default=cfg.dataset,
                   help="Dataset name: science | environment | wordnet | psychology | food | mesh")
    p.add_argument("--data_root",      default=cfg.data_root)
    p.add_argument("--bert_model",     default=cfg.bert_model)
    p.add_argument("--freeze_bert",         action="store_true", default=cfg.freeze_bert)
    p.add_argument("--bert_unfreeze_layers", type=int,   default=cfg.bert_unfreeze_layers)
    p.add_argument("--bert_lr",              type=float, default=cfg.bert_lr)
    p.add_argument("--accum_steps",          type=int,   default=getattr(cfg, "accum_steps", 1))
    p.add_argument("--hyp_dim",        type=int,   default=cfg.hyp_dim)
    p.add_argument("--init_curvature", type=float, default=cfg.init_curvature)
    p.add_argument("--epochs",         type=int,   default=cfg.epochs)
    p.add_argument("--batch_size",     type=int,   default=cfg.batch_size)
    p.add_argument("--lr",             type=float, default=cfg.lr)
    p.add_argument("--n_negatives",    type=int,   default=cfg.n_negatives)
    p.add_argument("--alpha",          type=float, default=cfg.alpha)
    p.add_argument("--beta",           type=float, default=cfg.beta)
    p.add_argument("--gamma",          type=float, default=cfg.gamma)
    p.add_argument("--eta",            type=float, default=cfg.eta)
    p.add_argument("--max_parents",    type=int,   default=cfg.max_parents)
    p.add_argument("--eval_every",     type=int,   default=cfg.eval_every)
    p.add_argument("--patience",       type=int,   default=cfg.patience)
    p.add_argument("--log_dir",        default=cfg.log_dir)
    p.add_argument("--log_every",      type=int,   default=cfg.log_every)
    p.add_argument("--device",         default=cfg.device)
    p.add_argument("--load",           default=None,
                   help="Path to a .pt checkpoint to resume training from")

    # ── Ablation: aux-loss lambdas (zero-out to disable individual terms) ──
    p.add_argument("--lambda_dir",      type=float, default=cfg.lambda_dir)
    p.add_argument("--lambda_cone",     type=float, default=cfg.lambda_cone)
    p.add_argument("--lambda_kappa",    type=float, default=cfg.lambda_kappa)
    p.add_argument("--lambda_depth",    type=float, default=cfg.lambda_depth)
    p.add_argument("--lambda_boundary", type=float, default=cfg.lambda_boundary)
    p.add_argument("--kappa_margin",    type=float, default=cfg.kappa_margin)
    p.add_argument("--depth_margin",    type=float, default=cfg.depth_margin)
    p.add_argument("--temperature",     type=float, default=cfg.temperature)
    # aux_weight ablation: set warmup_epochs=9999 to keep aux_weight=0 entire run
    p.add_argument("--warmup_epochs",   type=int,   default=cfg.warmup_epochs)

    args = p.parse_args()

    # Patch config
    for k, v in vars(args).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    os.makedirs(cfg.log_dir, exist_ok=True)

    print(f"\nConfig:")
    for k, v in vars(cfg).items():
        print(f"  {k:20s} = {v}")
    print()

    train(cfg)
