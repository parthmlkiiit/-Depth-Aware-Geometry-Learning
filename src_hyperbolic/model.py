"""
model.py — Hyperbolic Curved Cone Entity Encoder + Learned Scorer.

Pipeline:
  text → BERT [CLS] → h_i ∈ R^euclid_dim
  h_i  → proj (linear) → h̃_i ∈ R^hyp_dim
  h̃_i  → exp_map_0(·, c) → x_i ∈ B^d_c    (hyperbolic anchor)
  x_i  → HypLinear heads → (v_i, u_i, θ_i, κ_i, s_i)

E_i = (x_i, v_i, θ_i, κ_i, u_i, s_i)

v3 additions:
  • LearnedScorer: 2-layer MLP that takes 8 geometric features and outputs
    a scalar score. Replaces the fixed linear score combination at inference
    time. During training, both fixed and learned scores contribute.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .hyp_ops import (
    exp_map_0, log_map_0, mobius_matvec, clamp_ball, EPS
)


class HypLinear(nn.Module):
    """
    Möbius-closed linear layer.
    y = exp_0( W · log_0(x) )   — operates entirely in tangent space, stays on manifold.
    """
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W = nn.Parameter(torch.empty(out_dim, in_dim))
        nn.init.xavier_uniform_(self.W)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return mobius_matvec(self.W, x, c)


class LearnedScorer(nn.Module):
    """
    2-layer MLP that maps 8 geometric features → scalar score.
    
    Input features (computed per parent-child pair):
      0: dist_H         — hyperbolic distance
      1: dir_align       — cos(axis_p, Δ_pc) 
      2: cone_viol       — relu(angle - θ_p)
      3: depth_diff      — s_c - s_p
      4: kappa_gap        — κ_c - κ_p
      5: order_penalty    — relu(s_p - s_c)
      6: x_norm_p         — ||x_p||
      7: x_norm_c         — ||x_c||
    """
    def __init__(self, n_features: int = 8, hidden: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: [B, n_features] → [B] scores"""
        return self.mlp(features).squeeze(-1)


class HyperbolicConeEncoder(nn.Module):
    """
    Full entity encoder producing the 5-tuple (x, v, θ, κ, u, s) in hyperbolic space.
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        D, H = cfg.euclid_dim, cfg.hyp_dim

        # Learnable global curvature c > 0 (parameterized as softplus)
        self._c_raw = nn.Parameter(torch.tensor(float(cfg.init_curvature)).log())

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
            # ALWAYS unfreeze embeddings — token/position/type embeddings must
            # train together with the encoder to avoid representation mismatch
            for p in self.bert.embeddings.parameters():
                p.requires_grad_(True)
            # Unfreeze pooler if it exists
            if hasattr(self.bert, "pooler") and self.bert.pooler is not None:
                for p in self.bert.pooler.parameters():
                    p.requires_grad_(True)
            print(f"[Model] BERT: unfroze last {n_unfreeze}/{total_layers} encoder layers + embeddings + pooler")
        else:
            print("[Model] BERT: fully frozen (using pre-computed embeddings)")


        # ── Euclidean → Hyperbolic projection ─────────────────────────────
        self.proj = nn.Sequential(
            nn.Linear(D, H * 2),
            nn.GELU(),
            nn.Linear(H * 2, H),
        )

        # ── Hyperbolic MLP heads (Möbius-closed) ──────────────────────────
        self.head_dir  = HypLinear(H, H)   # v_i : semantic flow direction
        self.head_bend = HypLinear(H, H)   # u_i : bending direction (for κ)

        # Scalar heads: θ (cone), κ (curvature), s (depth)
        # These scalars are decoded from tangent space — geometrically valid
        self.head_scalars = nn.Linear(H, 3)

        # ── Learned Scorer (v3) ───────────────────────────────────────────
        self.scorer = LearnedScorer(n_features=8, hidden=32)

    @property
    def c(self) -> torch.Tensor:
        """Learnable positive curvature c > 0."""
        return F.softplus(self._c_raw) + 1e-6

    # ── Text encoding ──────────────────────────────────────────────────────
    @torch.no_grad()
    def encode_text_batch(self, texts: list[str], device) -> torch.Tensor:
        """Tokenize + BERT forward → [B, euclid_dim] CLS embeddings."""
        enc = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=96, return_tensors="pt"
        ).to(device)
        out = self.bert(**enc)
        return out.last_hidden_state[:, 0, :]   # [CLS]

    # ── Forward ───────────────────────────────────────────────────────────
    def forward(self, h: torch.Tensor) -> dict:
        """
        h: [B, euclid_dim]  — pre-computed BERT CLS embeddings.
        Returns dict with all geometric components.
        """
        c = self.c

        # 1. Project to hyp_dim and map to Poincaré ball
        h_proj = self.proj(h)                       # [B, H]
        x = exp_map_0(h_proj, c)                    # [B, H]  anchor ∈ B^d_c

        # 2. Semantic direction v (unit tangent via HypLinear)
        v_hyp = self.head_dir(x, c)                 # [B, H]  ∈ B^d_c
        v_tan = log_map_0(v_hyp, c)                 # [B, H]  back to tangent
        v = F.normalize(v_tan, dim=-1)              # unit direction

        # 3. Bending direction u ⊥ v (Gram-Schmidt in tangent space)
        u_hyp = self.head_bend(x, c)
        u_tan = log_map_0(u_hyp, c)
        u_orth = u_tan - (u_tan * v).sum(-1, keepdim=True) * v
        u = F.normalize(u_orth, dim=-1, eps=EPS)

        # 4. Scalar parameters decoded from tangent space of x
        x_tan   = log_map_0(x, c)                  # [B, H]
        scalars = self.head_scalars(x_tan)          # [B, 3]
        theta = torch.sigmoid(scalars[:, 0]) * (torch.pi / 2)  # ∈ (0, π/2)
        kappa = F.softplus(scalars[:, 1])                       # ≥ 0
        s     = scalars[:, 2]                                    # ∈ R (depth)

        return {
            "x":     x,      # hyperbolic anchor
            "v":     v,      # semantic direction (unit tangent)
            "u":     u,      # bending direction (tangent)
            "theta": theta,  # cone half-angle
            "kappa": kappa,  # trajectory curvature
            "s":     s,      # hierarchy depth
        }
