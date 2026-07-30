"""
config.py — Hyperparameters for the Hyperbolic Curved Cone prototype.

v4: Cubic-angular scoring with retuned weights.
"""
from dataclasses import dataclass, field


@dataclass
class Config:
    # ── Data ──────────────────────────────────────────────────────────────
    dataset:    str = "science"
    data_root:  str = "data"

    # ── Model ─────────────────────────────────────────────────────────────
    bert_model:           str   = "models/bert-base-uncased"
    freeze_bert:          bool  = False
    bert_unfreeze_layers: int   = 12
    bert_lr:              float = 5e-6
    euclid_dim:           int   = 768
    hyp_dim:            int   = 64
    init_curvature:     float = 1.0

    # ── Score weights (v4 cubic-angular) ──────────────────────────────────
    # S = -α·d_H + β·relu(dir)³ - γ·(angle/θ)² + η·tanh(s_c-s_p)
    alpha: float = 1.0       # distance weight
    beta:  float = 2.0       # cubic dir weight (increased: 0.9³=0.73 needs larger β)
    gamma: float = 1.0       # normalized angle penalty
    eta:   float = 0.5       # depth reward (tanh bounded)

    # ── Auxiliary geometry losses ──────────────────────────────────────────
    lambda_dir:      float = 0.5
    lambda_cone:     float = 0.5
    lambda_kappa:    float = 0.3
    lambda_depth:    float = 0.5
    lambda_boundary: float = 0.3
    kappa_margin:    float = 0.1
    depth_margin:    float = 0.5
    warmup_epochs:   int   = 5

    # ── Training ──────────────────────────────────────────────────────────
    epochs:       int   = 100
    batch_size:   int   = 16
    accum_steps:  int   = 4
    lr:           float = 3e-4
    lr_curvature: float = 3e-3
    n_negatives:  int   = 20
    temperature:  float = 0.07
    max_parents:  int   = 4

    # ── Evaluation ────────────────────────────────────────────────────────
    eval_every:   int = 5
    patience:     int = 15
    eval_k:       list = field(default_factory=lambda: [1, 5, 10])

    # ── Logging ───────────────────────────────────────────────────────────
    log_dir:       str = "logs/src_hyper_working"
    log_every:     int = 50
    device:        str = "cuda"
