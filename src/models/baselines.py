"""Single-backbone multi-task baselines: ResNet-50, ConvNeXt-Tiny, Swin-Tiny."""
import torch.nn as nn
import torchvision.models as tvm

from src.models.heads import make_grade_head


def backbone(name, pretrained):
    """Return (feature extractor that outputs [B, F], F)."""
    if name == "resnet50":
        net = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT if pretrained else None)
        features = net.fc.in_features
        net.fc = nn.Identity()
    elif name == "convnext_tiny":
        net = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Identity()
    elif name == "swin_t":
        net = tvm.swin_t(weights=tvm.Swin_T_Weights.DEFAULT if pretrained else None)
        features = net.head.in_features
        net.head = nn.Identity()
    else:
        raise ValueError("unknown backbone %r" % name)
    return net, features


class MultiTaskBaseline(nn.Module):
    def __init__(self, name, pretrained, grade_head="ce", num_lesions=7):
        super().__init__()
        self.backbone, f = backbone(name, pretrained)
        self.grade_head = make_grade_head(grade_head, f)
        self.lesion_head = nn.Linear(f, num_lesions)

    def forward(self, x):
        feats = self.backbone(x)
        return {"grade_logits": self.grade_head(feats), "lesion_logits": self.lesion_head(feats)}
