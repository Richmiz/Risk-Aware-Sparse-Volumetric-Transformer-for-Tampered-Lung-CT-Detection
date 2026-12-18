"""HexMIL model layers from https://github.com/opontorno/hexmil at
87715f37b30b5be8dbc9ab881b652dc16ed00678. MIT license below.
Combined the three model files, omitted unused training/loading utilities.
MIT License

Copyright (c) 2026 The HexMIL Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

"""

from __future__ import annotations

import math
from typing import Optional, Tuple


import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttention(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, 1, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.conv(feat))


class CNNPatchClassifier(nn.Module):
    def __init__(
        self,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        freeze_ratio: float = 0.5,
        in_chans: int = 1,
    ):
        super().__init__()

        import timm

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            features_only=True,
        )
        # The last feature map has the richest semantics
        feat_info = self.backbone.feature_info
        self.feat_dim = feat_info[-1]["num_chs"]

        if freeze_ratio > 0:
            all_params = list(self.backbone.parameters())
            n_freeze = int(len(all_params) * freeze_ratio)
            for p in all_params[:n_freeze]:
                p.requires_grad = False

        self.spatial_attn = SpatialAttention(self.feat_dim)

        self.head = nn.Sequential(
            nn.Linear(self.feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        # Backbone features — take last stage
        feats = self.backbone(x)[-1]  # (B, C, h, w)

        attn = self.spatial_attn(feats)  # (B, 1, h, w)

        # Weighted global average pooling
        weighted = feats * attn  # (B, C, h, w)
        v = weighted.mean(dim=[2, 3])  # (B, C)

        logits = self.head(v)  # (B, 1)

        if return_attn:
            attn_up = F.interpolate(attn, size=x.shape[2:], mode="bilinear", align_corners=False)
            return logits, attn_up
        return logits


def build_cnn_classifier(
    backbone: str = "resnet50", pretrained: bool = True, freeze_ratio: float = 0.5
) -> CNNPatchClassifier:
    return CNNPatchClassifier(
        backbone_name=backbone,
        pretrained=pretrained,
        freeze_ratio=freeze_ratio,
        in_chans=1,
    )


class GatedAttention(nn.Module):
    def __init__(self, feat_dim: int, attn_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.V = nn.Linear(feat_dim, attn_dim)
        self.U = nn.Linear(feat_dim, attn_dim)
        self.w = nn.Linear(attn_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.dropout(h)
        A = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))  # (B, N, 1)
        A = torch.softmax(A.squeeze(-1), dim=1)  # (B, N)
        z = (A.unsqueeze(-1) * h).sum(dim=1)  # (B, M)
        return z, A


class SliceMIL(nn.Module):
    def __init__(
        self,
        encoder: CNNPatchClassifier,
        proj_dim: int = 512,
        attn_dim: int = 128,
        dropout: float = 0.25,
    ):
        super().__init__()

        self.encoder = encoder

        raw_feat_dim: int = encoder.feat_dim  # e.g. 2048 for ResNet-50

        if proj_dim is not None and proj_dim != raw_feat_dim:
            self.projector = nn.Sequential(
                nn.Linear(raw_feat_dim, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self._feat_dim = proj_dim
        else:
            self.projector = nn.Identity()
            self._feat_dim = raw_feat_dim

        self.aggregator = GatedAttention(self._feat_dim, attn_dim, dropout)

        self.head = nn.Sequential(
            nn.Linear(self._feat_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    @property
    def feat_dim(self) -> int:
        return self._feat_dim

    def encode_patches(self, patches: torch.Tensor) -> torch.Tensor:
        B, N, C, P_h, P_w = patches.shape
        flat = patches.view(B * N, C, P_h, P_w)

        if hasattr(self.encoder, "encode_patch"):
            # ViT path: CLS token as patch feature
            v = self.encoder.encode_patch(flat)  # (B*N, embed_dim)
        else:
            # CNN path: backbone + spatial attention + GAP
            feat_map = self.encoder.backbone(flat)[-1]  # (B*N, C_feat, h, w)
            attn_map = self.encoder.spatial_attn(feat_map)  # (B*N, 1, h, w)
            v = (feat_map * attn_map).mean(dim=[2, 3])  # (B*N, C_feat)

        return v.view(B, N, -1)  # (B, N, raw_feat_dim)

    def forward(
        self,
        patches: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        features = self.encode_patches(patches)  # (B, N, raw_feat_dim)

        B, N, _ = features.shape
        h = self.projector(features.view(B * N, -1)).view(B, N, self._feat_dim)

        z, attn_weights = self.aggregator(h)  # z:(B,M), attn:(B,N)

        logits = self.head(z)  # (B, 1)

        if return_attn:
            return logits, attn_weights
        return logits


def build_slicemil(
    backbone: str = "resnet50",
    pretrained: bool = True,
    proj_dim: int = 512,
    attn_dim: int = 128,
    dropout: float = 0.25,
    patch_size: int = 64,
) -> SliceMIL:
    encoder = build_cnn_classifier(
        backbone=backbone,
        pretrained=pretrained,
        freeze_ratio=0.0,
    )
    return SliceMIL(
        encoder=encoder,
        proj_dim=proj_dim,
        attn_dim=attn_dim,
        dropout=dropout,
    )


class SinPosEncoding(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        # pre-compute divisor terms: 10000^(2i/d_model)
        div = torch.exp(
            -math.log(10000.0) * torch.arange(0, d_model, 2, dtype=torch.float32) / d_model
        )
        self.register_buffer("div", div)  # (d_model//2,)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = z.float().unsqueeze(-1)  # (…, 1)
        div = self.div  # (d_model//2,)
        angles = z * div  # (…, d_model//2)
        pe = torch.zeros(*z.shape[:-1], self.d_model, device=z.device, dtype=z.dtype)
        pe[..., 0::2] = torch.sin(angles)
        pe[..., 1::2] = torch.cos(angles)
        return pe


class HexMIL(nn.Module):
    def __init__(
        self,
        slice_encoder: SliceMIL,
        feat_dim: int,
        K: int,
        attn_dim: int = 256,
        dropout: float = 0.25,
    ):
        super().__init__()

        self.K = K
        self.feat_dim = feat_dim

        self.slice_encoder = slice_encoder
        for p in self.slice_encoder.parameters():
            p.requires_grad_(False)
        self.slice_encoder.eval()

        self.pos_enc = SinPosEncoding(feat_dim)

        self.z_aggregator = GatedAttention(feat_dim, attn_dim, dropout)

        self.head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.slice_encoder.eval()
        return self

    @torch.no_grad()
    def _encode_slice(self, patches: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = self.slice_encoder
        patches_b = patches.unsqueeze(0)  # (1, N, 1, P, P)

        # 1. Per-patch backbone features (backbone + spatial_attn + weighted GAP)
        features = enc.encode_patches(patches_b)  # (1, N, raw_feat_dim)
        B, N, _ = features.shape

        h = enc.projector(features.view(B * N, -1)).view(B, N, enc._feat_dim)  # (1, N, feat_dim)

        # 3. Gated ABMIL aggregation → feature + per-patch attention
        z, alpha_b = enc.aggregator(h)  # (1, feat_dim), (1, N)

        return z.squeeze(0), alpha_b.squeeze(0)  # (feat_dim,), (N,)

    def forward(
        self,
        patches_seq: torch.Tensor,
        z_indices: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        K = self.K
        device = patches_seq.device

        if valid_mask is None:
            valid_mask = z_indices >= 0  # (K,)

        h_list = []
        alpha_list = []
        for k in range(K):
            if valid_mask[k]:
                with torch.no_grad():
                    h_k, alpha_k = self._encode_slice(patches_seq[k])
            else:
                # padding slice → zero vector
                h_k = torch.zeros(self.feat_dim, device=device, dtype=patches_seq.dtype)
                alpha_k = torch.zeros(patches_seq.shape[1], device=device, dtype=patches_seq.dtype)
            h_list.append(h_k)
            alpha_list.append(alpha_k)

        H = torch.stack(h_list, dim=0).unsqueeze(0)  # (1, K, feat_dim)

        z_clamp = z_indices.clamp(min=0)  # (K,)
        pe = self.pos_enc(z_clamp)  # (K, feat_dim)
        H = H + pe.unsqueeze(0)  # (1, K, feat_dim)

        v, beta = self.z_aggregator(H)  # (1, feat_dim), (1, K)
        v = v.squeeze(0)  # (feat_dim,)
        beta = beta.squeeze(0)  # (K,)

        # zero-out beta for padded slices (numerical hygiene)
        if valid_mask is not None:
            beta = beta * valid_mask.float()
            beta_sum = beta.sum().clamp(min=1e-8)
            beta = beta / beta_sum

        logit = self.head(v)  # (1,)

        if return_attn:
            return logit, (beta, alpha_list)
        return logit, None
