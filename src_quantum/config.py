"""
config.py — Hyperparameters for the Quantum Cone taxonomy expansion framework.

Stripped-down config: NO auxiliary losses, NO purity/depth penalties.
Pure InfoNCE + quantum fidelity scoring. That's it.
"""
from dataclasses import dataclass, field


@dataclass
class QuantumConfig:
    # ── Data ──────────────────────────────────────────────────────────────
    dataset:    str = "science"
    data_root:  str = "data"

    # ── Model — BERT backbone ─────────────────────────────────────────────
    bert_model:           str   = "models/bert-base-uncased"
    freeze_bert:          bool  = False
    bert_unfreeze_layers: int   = 12
    bert_lr:              float = 5e-6
    euclid_dim:           int   = 768       # BERT CLS dimension

    # ── Model — Quantum state ────────────────────────────────────────────
    state_dim:      int   = 32      # density matrix dimension d
    state_rank:     int   = 8       # factorization rank r  (L ∈ R^{d×r})
    fidelity_power: float = 2.0     # sharpening exponent p on F(ρ_u, ρ_v)

    # ── Score weights (3 knobs — mirrors hyperbolic) ─────────────────────────────────────
    # S(p,c) = F(ρ_p, ρ_c)^p + η·tanh(s_c−s_p) + λ·tanh(η_pur·log(pur_c/pur_p))
    eta:        float = 0.5       # depth reward weight
    lambda_pur: float = 0.5       # purity ordering weight (cone-angle analog)
    eta_pur:    float = 5.0       # Rényi-2 scaling for purity log-ratio
                                  # 20 was too aggressive: saturates tanh at gap>0.010
                                  # 5 keeps purity as a discriminator up to gap~0.040

    # ── Training ─────────────────────────────────────────────────────────
    epochs:       int   = 100
    batch_size:   int   = 16
    accum_steps:  int   = 4
    lr:           float = 3e-4
    n_negatives:  int   = 20
    temperature:  float = 0.07
    max_parents:  int   = 4

    # ── Evaluation ───────────────────────────────────────────────────────
    eval_every:   int = 5
    patience:     int = 15
    eval_k:       list = field(default_factory=lambda: [1, 5, 10])

    # ── Logging ──────────────────────────────────────────────────────────
    log_dir:       str = "logs/quantum_cone/psy"
    log_every:     int = 50
    device:        str = "cuda"
