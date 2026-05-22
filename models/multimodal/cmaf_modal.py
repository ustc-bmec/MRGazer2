"""
Cross-Modal Attention Fusion (CMAF) model for gaze decoding.

Architecture:
  1. Shared ResNet backbone (CAM + PAM) extracts image features.
  2. xyz bounding-box coordinates (24-dim) and phase-encoding
     direction (AP/PA) are independently encoded and additively
     fused into a physical-metadata query vector.
  3. Cross-modal attention lets the query attend over image features,
     producing a spatially recalibrated fused representation.
  4. Three stacked Transformer layers model temporal dynamics.
  5. Three output heads: FixSacc classification, X-regression, Y-regression.
"""

import torch
import torch.nn as nn
from einops import rearrange
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.resnet_attention import SupConResNet


# ── Attention primitives ──────────────────────────────────────────────────────

class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim, heads=8, dim_head=64,
                 dropout=0.1):
        super().__init__()
        inner_dim   = dim_head * heads
        self.heads  = heads
        self.scale  = dim_head ** -0.5
        self.to_q   = nn.Linear(query_dim,   inner_dim,     bias=False)
        self.to_kv  = nn.Linear(context_dim, inner_dim * 2, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, context_dim), nn.Dropout(dropout))

    def forward(self, x, context, mask=None):
        h = self.heads
        q = rearrange(self.to_q(x),      'b n (h d) -> b h n d', h=h)
        k, v = [rearrange(t, 'b n (h d) -> b h n d', h=h)
                for t in self.to_kv(context).chunk(2, dim=-1)]
        dots = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        if mask is not None:
            dots.masked_fill_(~mask.unsqueeze(1).unsqueeze(2),
                              -torch.finfo(dots.dtype).max)
        out = torch.einsum('b h i j, b h j d -> b h i d',
                           dots.softmax(dim=-1), v)
        return self.to_out(rearrange(out, 'b h n d -> b n (h d)'))


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn   = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


# ── Main model ────────────────────────────────────────────────────────────────

class CMAFModel(nn.Module):
    """
    Cross-Modal Attention Fusion model.

    Parameters
    ----------
    pretrain_ckpt : str or None
        Path to supervised-contrastive backbone checkpoint.
        If None, backbone is randomly initialised.
    max_frames : int
        Maximum sequence length (default 900).
    """

    def __init__(self, pretrain_ckpt=None, max_frames=900):
        super().__init__()
        embed_dim       = 1800
        self.max_frames = max_frames

        # ── Backbone ──────────────────────────────────────────────────
        self.backbone = SupConResNet(name='resnet_attention')
        if pretrain_ckpt and os.path.exists(pretrain_ckpt):
            try:
                ckpt = torch.load(pretrain_ckpt, map_location='cpu')
                sd   = {k.replace('module.', ''): v
                        for k, v in ckpt['model'].items()}
                self.backbone.load_state_dict(sd)
                print(f"Backbone loaded from {pretrain_ckpt}")
            except Exception as e:
                print(f"[WARN] Backbone load failed ({e}); random init.")

        # ── xyz coordinate encoder ────────────────────────────────────
        self.xyz_proj     = nn.Sequential(
            nn.Linear(24, 256),  nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU())
        self.xyz_to_embed = nn.Linear(256, embed_dim)

        # ── Phase-encoding direction encoder ─────────────────────────
        self.dir_emb      = nn.Embedding(2, 64)
        self.dir_proj     = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU())
        self.dir_to_embed = nn.Linear(64, embed_dim)

        # Learnable default query (used when xyz is unavailable)
        self.default_query = nn.Parameter(
            torch.randn(1, 1, embed_dim))

        # ── Cross-modal fusion ────────────────────────────────────────
        self.cross_modal_fusion = CrossAttention(
            query_dim=embed_dim, context_dim=embed_dim, heads=8)

        # ── Temporal Transformer ──────────────────────────────────────
        self.pos_embedding = nn.Parameter(
            torch.randn(1, max_frames, embed_dim))
        self.temporal_encoder = nn.ModuleList([
            nn.ModuleList([
                PreNorm(embed_dim,
                        CrossAttention(embed_dim, embed_dim, heads=8)),
                PreNorm(embed_dim,
                        FeedForward(embed_dim, hidden_dim=1024))
            ]) for _ in range(3)
        ])

        # ── Output heads ──────────────────────────────────────────────
        self.head_fixsacc = nn.Linear(embed_dim, 2)
        self.head_x       = nn.Linear(embed_dim, 1)
        self.head_y       = nn.Linear(embed_dim, 1)

    def forward(self, x, xyz, direction, has_xyz, seq_len):
        """
        Parameters
        ----------
        x         : (B, F, 3, H, W)   fMRI eye-patch slices
        xyz       : (B, F, 24)         bounding-box XYZ coordinates
        direction : (B,)               0=PA, 1=AP
        has_xyz   : (B,)  bool         whether xyz is valid
        seq_len   : list[int]          actual frame counts per sample
        """
        x, xyz = x.float(), xyz.float()
        B, F, C, H, W = x.shape

        # 1. Image features
        img_feat = self.backbone(
            x.reshape(B * F, C, H, W)).reshape(B, F, -1)

        # 2. xyz encoding → (B, F, E)
        xyz_feat = self.xyz_to_embed(self.xyz_proj(xyz))

        # 3. Direction encoding → (B, F, E)
        dir_emb  = self.dir_emb(direction).unsqueeze(1).expand(-1, F, -1)
        dir_feat = self.dir_to_embed(self.dir_proj(dir_emb))

        # 4. Additive fusion → task query
        task_query = xyz_feat + dir_feat

        # 5. Gate: use default_query when xyz is unavailable (rest data)
        q_mask      = has_xyz.view(B, 1, 1).float()
        final_query = (q_mask * task_query
                       + (1 - q_mask)
                       * self.default_query.expand(B, F, -1))

        # 6. Padding mask
        mask = (torch.arange(F, device=x.device).unsqueeze(0)
                < torch.tensor(seq_len, device=x.device).unsqueeze(1))

        # 7. Cross-modal attention: query=metadata, key/value=image
        fused = self.cross_modal_fusion(final_query, img_feat, mask=mask)

        # 8. Temporal Transformer
        f_len = min(F, self.max_frames)
        fused = fused[:, :f_len] + self.pos_embedding[:, :f_len]
        for attn, ff in self.temporal_encoder:
            fused = attn(fused, context=fused,
                         mask=mask[:, :f_len]) + fused
            fused = ff(fused) + fused

        return (self.head_fixsacc(fused),
                self.head_x(fused),
                self.head_y(fused))