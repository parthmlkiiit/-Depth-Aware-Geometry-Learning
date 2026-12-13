"""
main.py — Entry point for Quantum Cone taxonomy expansion.

Run from INSIDE src_quantum/:
  python main.py --dataset science --epochs 50 --device cuda

Run from PARENT directory:
  python -m src_quantum.main --dataset science --epochs 50 --device cuda
"""
import argparse
import os

try:
    from .config  import QuantumConfig
    from .trainer import train
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src_quantum.config  import QuantumConfig
    from src_quantum.trainer import train


def parse_args() -> QuantumConfig:
    cfg = QuantumConfig()
    p = argparse.ArgumentParser(description="Quantum Cone Taxonomy Expansion")

    p.add_argument("--dataset",        default=cfg.dataset)
    p.add_argument("--data_root",      default=cfg.data_root)
    p.add_argument("--bert_model",            default=cfg.bert_model)
    p.add_argument("--freeze_bert",           action="store_true", default=cfg.freeze_bert)
    p.add_argument("--bert_unfreeze_layers",  type=int,   default=cfg.bert_unfreeze_layers)
    p.add_argument("--bert_lr",               type=float, default=cfg.bert_lr)
    p.add_argument("--state_dim",       type=int,   default=cfg.state_dim)
    p.add_argument("--state_rank",      type=int,   default=cfg.state_rank)
    p.add_argument("--fidelity_power",  type=float, default=cfg.fidelity_power)
    p.add_argument("--eta",             type=float, default=cfg.eta)
    p.add_argument("--lambda_pur",      type=float, default=getattr(cfg, "lambda_pur", 0.5))
    p.add_argument("--epochs",          type=int,   default=cfg.epochs)
    p.add_argument("--batch_size",      type=int,   default=cfg.batch_size)
    p.add_argument("--accum_steps",     type=int,   default=cfg.accum_steps)
    p.add_argument("--lr",              type=float, default=cfg.lr)
    p.add_argument("--n_negatives",     type=int,   default=cfg.n_negatives)
    p.add_argument("--temperature",     type=float, default=cfg.temperature)
    p.add_argument("--max_parents",     type=int,   default=cfg.max_parents)
    p.add_argument("--eval_every",      type=int,   default=cfg.eval_every)
    p.add_argument("--patience",        type=int,   default=cfg.patience)
    p.add_argument("--log_dir",         default=cfg.log_dir)
    p.add_argument("--log_every",       type=int,   default=cfg.log_every)
    p.add_argument("--device",          default=cfg.device)
    p.add_argument("--load",            default=None,
                   help="Path to a .pt checkpoint to resume training from")

    args = p.parse_args()
    for k, v in vars(args).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    os.makedirs(cfg.log_dir, exist_ok=True)

    print(f"\nQuantum Cone Config:")
    for k, v in vars(cfg).items():
        print(f"  {k:25s} = {v}")
    print()

    train(cfg)
