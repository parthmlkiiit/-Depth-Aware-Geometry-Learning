"""
model.py — Quantum Cone Entity Encoder.

Pipeline:
  text → BERT [CLS] → h_i ∈ R^euclid_dim
  h_i  → proj MLP   → flat_i ∈ R^(d·r)       (Euclidean → quantum tangent)
  flat → reshape     → L_i ∈ R^{d×r}          (raw square-root factor)
  L_i  → normalize_L → L̃_i ∈ R^{d×r}        (ON the density-matrix manifold)
  L̃_i → flatten    → ẑ_i ∈ R^(d·r)          (quantum-space representation)
  ẑ_i  → depth head → s_i ∈ R                (depth decoded IN quantum space)

Hyperbolic analog:
  h → proj → h_proj → exp_map_0 → x (ON manifold)
  x → log_map_0(x)  → x_tan → head_scalars → (θ, κ, s)

Quantum analog:
  h → proj → L → normalize_L → L̃ → depth_head → s

Entity representation E_i = {"L": L_i, "s": s_i}

The density matrix is implicitly:
  ρ_i = L̃_i L̃_i^T   (tr = 1 after normalize_L inside quantum_ops)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

try:
    from .quantum_ops import normalize_L
except ImportError:
    from quantum_ops import normalize_L


class QuantumConeEncoder(nn.Module):
    """
    Full entity encoder producing {"L": [B, d, r], "s": [B]}
    from BERT [CLS] embeddings.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        D = cfg.euclid_dim          # 768  (BERT hidden dim)
        d = cfg.state_dim           # density matrix dimension
        r = cfg.state_rank          # factorization rank
        self.d = d
        self.r = r

        # ── BERT: freeze all first, then selectively unfreeze last N layers ──
        
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.bert_model)
        self.bert      = AutoModel.from_pretrained(cfg.bert_model)

        # Always freeze everything first
        for p in self.bert.parameters():
            p.requires_grad_(False)

        # Unfreeze last bert_unfreeze_layers encoder blocks + embeddings + pooler
        n_unfreeze = getattr(cfg, "bert_unfreeze_layers", 0)
        if n_unfreeze > 0:
            total_layers = len(self.bert.encoder.layer)
            for i in range(total_layers - n_unfreeze, total_layers):
                for p in self.bert.encoder.layer[i].parameters():
                    p.requires_grad_(True)
            for p in self.bert.embeddings.parameters():
                p.requires_grad_(True)
            if hasattr(self.bert, "pooler") and self.bert.pooler is not None:
                for p in self.bert.pooler.parameters():
                    p.requires_grad_(True)
            print(f"[QModel] BERT: unfroze last {n_unfreeze}/{total_layers} "
                  f"encoder layers + embeddings + pooler")
        else:
            print("[QModel] BERT: fully frozen (using pre-computed embeddings)")

        # ── Euclidean → Quantum state projection ─────────────────────────
        # Analogous to hyperbolic: Linear(D, H*2) → GELU → Linear(H*2, H) → exp_map
        bottleneck = max(d * r, 256)
        self.proj = nn.Sequential(
            nn.Linear(D, bottleneck),
            nn.GELU(),
            nn.LayerNorm(bottleneck),
            nn.Linear(bottleneck, d * r),
        )

        # ── Depth head: input is quantum-space L̃ (NOT Euclidean h) ──────
        # Hyperbolic analog: head_scalars(log_map_0(x))  — decoded from manifold point
        # Quantum analog:    depth_head(flatten(L̃))     — decoded from normalized ρ factor
        # Input dim = d*r (the flattened trace-normalised density factor L̃)
        self.depth_head = nn.Sequential(
            # nn.Linear(D, 128),
            nn.Linear(d * r, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize projection weights for stable quantum states."""
        for module in [self.proj, self.depth_head]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.1)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    @torch.no_grad()
    def encode_text_batch(self, texts: list[str], device) -> torch.Tensor:
        """Tokenize + BERT forward → [B, euclid_dim] CLS embeddings."""
        enc = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=96, return_tensors="pt"
        ).to(device)
        out = self.bert(**enc)
        return out.last_hidden_state[:, 0, :]

    def forward(self, h: torch.Tensor) -> dict:
        """
        h: [B, euclid_dim]  — pre-computed BERT CLS embeddings.
        Returns dict with quantum state components.

        Pipeline:
          h → proj → flat → L  (raw factor)
          L → +eye → L          (stability nudge)
          L → normalize_L → L̃  (onto density-matrix manifold)
          L̃ → flatten → ẑ → depth_head → s  (depth decoded IN quantum space)
        """
        B = h.shape[0]

        # ── Step 1: Euclidean → raw quantum factor ────────────────────────────
        flat = self.proj(h)                                 # [B, d*r]
        L    = flat.view(B, self.d, self.r)                 # [B, d, r]

        # ── Step 2: Stability nudge ───────────────────────────────────────────
        eye_dr = torch.eye(self.d, self.r, device=h.device, dtype=h.dtype)
        L = L + 0.01 * eye_dr.unsqueeze(0)                 # [B, d, r]

        # ── Step 3: Normalize → land on density-matrix manifold ──────────────
        # L̃ = L / ‖L‖_F  so that tr(L̃ L̃ᵀ) = 1
        L_norm = normalize_L(L)                             # [B, d, r]

        # ── Step 4: Depth decoded IN quantum space ────────────────────────────
        # Gradient path: loss → s → depth_head → z_hat → L̃ → L → proj → h
        z_hat = L_norm.view(B, -1)                          # [B, d*r]
        s     = self.depth_head(z_hat).squeeze(-1)          # [B]
        s     = s.clamp(-2.0, 2.0)                          # bound depth: max diff=4→tanh=0.999
                                                            # prevents s from exploding to ±10+
                                                            # keeps depth_reward discriminative

        return {
            "L": L,     # unnormalised square-root factor [B, d, r]
                        # (quantum_ops normalises internally for fidelity/purity)
            "s": s,     # hierarchy depth scalar decoded from quantum state [B]
        }

