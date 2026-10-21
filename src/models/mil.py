"""Tiled multiple-instance learning model.

One fundus photo = one bag of full-resolution tiles. A shared ConvNeXt-Tiny encodes every
tile, gated attention (Ilse et al., 2018) weights the tiles, and the weighted sum feeds the
grade and lesion heads. The tile weights are returned so they can be drawn as a heatmap.
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint_sequential

from src.models.baselines import backbone
from src.models.heads import make_grade_head


class GatedAttentionPool(nn.Module):
    def __init__(self, in_dim, attn_dim):
        super().__init__()
        self.v = nn.Linear(in_dim, attn_dim)
        self.u = nn.Linear(in_dim, attn_dim)
        self.w = nn.Linear(attn_dim, 1)

    def forward(self, h, mask):
        # h: [B, N, F]; mask: [B, N] True for real tiles
        scores = self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=1)
        return (attn.unsqueeze(-1) * h).sum(dim=1), attn


class TiledMIL(nn.Module):
    def __init__(self, encoder="convnext_tiny", pretrained=True, grade_head="ce", num_lesions=7,
                 attn_dim=256, dropout=0.25, grad_checkpointing=False):
        super().__init__()
        self.encoder, f = backbone(encoder, pretrained)
        self.grad_checkpointing = grad_checkpointing and encoder == "convnext_tiny"
        self.pool = GatedAttentionPool(f, attn_dim)
        self.dropout = nn.Dropout(dropout)
        self.grade_head = make_grade_head(grade_head, f)
        self.lesion_head = nn.Linear(f, num_lesions)
        self.feature_dim = f

    def encode(self, tiles):
        if self.grad_checkpointing and self.training and torch.is_grad_enabled():
            enc = self.encoder
            x = checkpoint_sequential(enc.features, 4, tiles, use_reentrant=False)
            return enc.classifier(enc.avgpool(x))
        return self.encoder(tiles)

    def forward(self, x, tile_mask=None):
        b, n = x.shape[:2]
        if tile_mask is None:
            tile_mask = torch.ones(b, n, dtype=torch.bool, device=x.device)
        # Only encode real tiles (padding tiles cost nothing).
        feats = self.encode(x[tile_mask])
        h = feats.new_zeros(b, n, feats.shape[-1])
        h[tile_mask] = feats
        bag, attn = self.pool(h, tile_mask)
        bag = self.dropout(bag)
        return {"grade_logits": self.grade_head(bag), "lesion_logits": self.lesion_head(bag),
                "attention": attn}
