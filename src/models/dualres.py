"""Dual-resolution ConvNeXt-Tiny with attention fusion (base-paper reproduction, Experiment 1)."""
import torch
import torch.nn as nn

from src.models.baselines import backbone
from src.models.heads import make_grade_head


class ResolutionAttentionFusion(nn.Module):
    def __init__(self, feature_dim=768):
        super().__init__()
        hidden = feature_dim // 4
        self.attention = nn.Sequential(nn.Linear(feature_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.projection = nn.Sequential(nn.Linear(feature_dim, feature_dim), nn.LayerNorm(feature_dim),
                                        nn.GELU(), nn.Dropout(0.2))

    def forward(self, low, high):
        branches = torch.stack([low, high], dim=1)                       # [B, 2, F]
        weights = torch.softmax(self.attention(branches).squeeze(-1), dim=1)
        fused = (branches * weights.unsqueeze(-1)).sum(dim=1)
        return self.projection(fused), weights


class DualResConvNeXt(nn.Module):
    def __init__(self, pretrained, grade_head="coral", num_lesions=7):
        super().__init__()
        self.low_branch, f = backbone("convnext_tiny", pretrained)
        self.high_branch, _ = backbone("convnext_tiny", pretrained)
        self.fusion = ResolutionAttentionFusion(f)
        self.grade_head = make_grade_head(grade_head, f)
        self.lesion_head = nn.Linear(f, num_lesions)

    def forward(self, x):
        low, high = x
        fused, weights = self.fusion(self.low_branch(low), self.high_branch(high))
        return {"grade_logits": self.grade_head(fused), "lesion_logits": self.lesion_head(fused),
                "attention": weights}
