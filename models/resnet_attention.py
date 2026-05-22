"""
Shared backbone: ResNet-10 with Channel Attention Module (CAM)
and Position Attention Module (PAM).

Used as the feature extractor for both the dual-stream framework
(Chapter 3) and the cross-modal attention fusion model (Chapter 4).

Reference architecture:
  He et al. "Deep Residual Learning for Image Recognition." CVPR 2016.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Attention modules ─────────────────────────────────────────────────────────

class ChannelAttentionModule(nn.Module):
    """Self-attention across the channel dimension."""

    def __init__(self, embed_dim, n_channels, n_heads=4):
        super().__init__()
        self.bn   = nn.BatchNorm2d(n_channels)
        self.proj = nn.Conv2d(n_channels, n_channels, kernel_size=1)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=n_heads)

    def forward(self, x):
        n, c, h, w = x.shape
        x = self.bn(x)
        q = k = v = self.proj(x).view(n, c, -1).permute(1, 0, 2)
        out, _ = self.attn(q, k, v)
        return out.view(n, c, h, w)


class PositionAttentionModule(nn.Module):
    """Self-attention across the spatial dimension."""

    def __init__(self, n_channels, n_heads=4):
        super().__init__()
        self.bn   = nn.BatchNorm2d(n_channels)
        self.proj = nn.Conv2d(n_channels, n_channels, kernel_size=1)
        self.attn = nn.MultiheadAttention(n_channels, num_heads=n_heads)

    def forward(self, x):
        n, c, h, w = x.shape
        x = self.bn(x)
        q = k = v = self.proj(x).view(n, c, -1).permute(2, 0, 1)
        out, _ = self.attn(q, k, v)
        return out.permute(1, 2, 0).view(n, c, h, w)


# ── Residual block ────────────────────────────────────────────────────────────

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3,
                               stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes))
            if stride != 1 or in_planes != planes else nn.Sequential()
        )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(self.shortcut(x) + out)


# ── Backbone ──────────────────────────────────────────────────────────────────

class ResNetAttention(nn.Module):
    """
    ResNet-10 with CAM after layer2 and PAM after layer4.
    Output: (B, 1, 1800) — a single token per image.
    """

    def __init__(self, block=BasicBlock, num_blocks=(1, 1, 1, 1)):
        super().__init__()
        self.in_planes = 16

        self.conv1  = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1    = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16,  num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32,  num_blocks[1], stride=2)
        self.cam    = ChannelAttentionModule(embed_dim=1600, n_channels=32)
        self.layer3 = self._make_layer(block, 64,  num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 128, num_blocks[3], stride=2)
        self.pam    = PositionAttentionModule(n_channels=128)
        self.pool   = nn.AdaptiveAvgPool2d((5, 5))

        # Project from 3200 → 1800 via a learned attention readout
        self.head = nn.Sequential(
            nn.Linear(3200, 3200),
            nn.ReLU(inplace=True),
            nn.Linear(3200, 1800)
        )

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers  = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = x + self.cam(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = x + self.pam(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1).unsqueeze(1)   # (B, 1, 3200)
        x = F.normalize(self.head(x), dim=2)
        return x.permute(0, 2, 1)                  # (B, 1800, 1)


# ── Supervised-contrastive wrapper ────────────────────────────────────────────

class SupConResNet(nn.Module):
    """
    Backbone + MLP projection head used for supervised contrastive
    pre-training and downstream feature extraction.
    """

    def __init__(self, name='resnet_attention', feat_dim=1800):
        super().__init__()
        self.encoder = ResNetAttention()
        dim_in = 3200
        self.head = nn.Sequential(
            nn.Linear(dim_in, dim_in),
            nn.ReLU(inplace=True),
            nn.Linear(dim_in, feat_dim)
        )

    def forward(self, x):
        # encoder returns (B, 1800, 1); squeeze to (B, 1800)
        feat = self.encoder(x).squeeze(-1)          # (B, 1800)
        feat = F.normalize(self.head(
            feat.unsqueeze(1).expand(-1, 1, -1)     # keep 3-D for head
              .squeeze(1)), dim=1)
        return feat                                  # (B, 1800)