"""
Blink detection stream: Longformer + Bidirectional LSTM.

Classifies each fMRI frame into one of three eyelid states:
  0 — No Blink
  1 — Standard Blink  (< 1 s)
  2 — Long Blink      (≥ 1 s, microsleep proxy)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import (pad_sequence, pack_padded_sequence,
                                 pad_packed_sequence)
from transformers import LongformerModel, LongformerConfig
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.resnet_attention import SupConResNet


# ── Longformer with token-level input ────────────────────────────────────────

class VTNLongformerModel(LongformerModel):
    """Longformer configured for frame-level feature sequences."""

    def __init__(self, embed_dim=1800, max_position_embeddings=2048,
                 num_attention_heads=12, num_hidden_layers=3,
                 attention_window=None):
        cfg = LongformerConfig()
        cfg.hidden_size                  = embed_dim
        cfg.num_hidden_layers            = num_hidden_layers
        cfg.num_attention_heads          = num_attention_heads
        cfg.intermediate_size            = 3072
        cfg.max_position_embeddings      = max_position_embeddings
        cfg.attention_window             = (attention_window or
                                            [128] * num_hidden_layers)
        cfg.attention_dilation           = [1] * num_hidden_layers
        cfg.attention_mode               = 'sliding_chunks'
        cfg.pad_token_id                 = -1
        cfg.attention_probs_dropout_prob = 0.1
        cfg.hidden_dropout_prob          = 0.1
        super().__init__(cfg, add_pooling_layer=False)
        # Disable word-embedding lookup (we supply feature vectors directly)
        self.embeddings.word_embeddings = None


def _pad_to_window(feats, attn_mask, window_size, pad_id):
    w   = 2 * window_size
    pad = (w - feats.size(1) % w) % w
    feats     = F.pad(feats,     (0, 0, 0, pad), value=pad_id)
    attn_mask = F.pad(attn_mask, (0, pad),        value=False)
    return feats, attn_mask


# ── Blink stream model ────────────────────────────────────────────────────────

class BlinkStream(nn.Module):
    """
    Parameters
    ----------
    pretrain_ckpt   : str or None  path to backbone checkpoint
    lstm_hidden     : int          BiLSTM hidden size (default 256)
    lstm_layers     : int          number of LSTM layers  (default 1)
    """

    def __init__(self, pretrain_ckpt=None, lstm_hidden=256, lstm_layers=1):
        super().__init__()
        embed_dim = 1800

        # Shared backbone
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

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        self.temporal_encoder = VTNLongformerModel(
            embed_dim=embed_dim,
            max_position_embeddings=2048,
            num_attention_heads=12,
            num_hidden_layers=3,
            attention_window=[128, 128, 128])

        self.lstm = nn.LSTM(embed_dim, lstm_hidden, lstm_layers,
                            bidirectional=True, batch_first=True)
        self.dropout   = nn.Dropout(0.5)
        self.head_blink = nn.Linear(lstm_hidden * 2, 3)

    def forward(self, x, seq_len):
        """
        Parameters
        ----------
        x       : (B, F, 3, H, W)
        seq_len : list[int]
        """
        B, F, C, H, W = x.shape
        feats = self.backbone(x.reshape(B * F, C, H, W)).reshape(B, F, -1)

        # Prepend CLS token and build attention mask
        cls  = self.cls_token.expand(B, -1, -1)
        feats = torch.cat([cls, feats], dim=1)
        mask  = torch.ones(B, feats.size(1), dtype=torch.long,
                           device=x.device)
        mask[:, 0] = 2   # global attention on CLS

        feats, mask = _pad_to_window(
            feats, mask,
            self.temporal_encoder.config.attention_window[0],
            self.temporal_encoder.config.pad_token_id)

        hidden = self.temporal_encoder(
            inputs_embeds=feats,
            attention_mask=mask)['last_hidden_state']

        # Remove CLS token, unpad
        unpadded = [hidden[i, 1:seq_len[i] + 1] for i in range(B)]
        padded   = pad_sequence(unpadded, batch_first=True)

        packed   = pack_padded_sequence(padded, seq_len,
                                        enforce_sorted=False,
                                        batch_first=True)
        lstm_out, _ = self.lstm(packed)
        out, _      = pad_packed_sequence(lstm_out, batch_first=True,
                                          total_length=padded.size(1))
        return self.head_blink(self.dropout(out))