"""Grade heads and helpers to turn their outputs into class probabilities."""
import torch
import torch.nn as nn

NUM_GRADES = 5


class CORALHead(nn.Module):
    """CORAL-style shared-weight ordinal head: one score + (K-1) learned biases.

    Note: this shares one weight vector across thresholds, but it does not force the
    biases to stay ordered, so describe it as "CORAL-style", not as a full CORAL proof.
    """

    def __init__(self, in_features, num_classes=NUM_GRADES):
        super().__init__()
        self.fc = nn.Linear(in_features, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(num_classes - 1))

    def forward(self, x):
        return self.fc(x) + self.bias


def make_grade_head(kind, in_features):
    if kind == "ce":
        return nn.Linear(in_features, NUM_GRADES)
    if kind == "coral":
        return CORALHead(in_features)
    raise ValueError("grade_head must be 'ce' or 'coral', got %r" % kind)


def coral_targets(grades, num_classes=NUM_GRADES):
    """Grade 0 -> [0,0,0,0], Grade 2 -> [1,1,0,0], Grade 4 -> [1,1,1,1]."""
    thresholds = torch.arange(num_classes - 1, device=grades.device)
    return (grades.unsqueeze(1) > thresholds).float()


def grade_probabilities(logits, kind):
    """Return [B, 5] class probabilities for either head type."""
    if kind == "ce":
        return torch.softmax(logits.float(), dim=1)
    p_greater = torch.sigmoid(logits.float())                     # P(y > k), k = 0..3
    ones = torch.ones_like(p_greater[:, :1])
    zeros = torch.zeros_like(p_greater[:, :1])
    upper = torch.cat([ones, p_greater], dim=1)                    # P(y > k-1)
    lower = torch.cat([p_greater, zeros], dim=1)                   # P(y > k)
    return (upper - lower).clamp(min=0)


def predict_grades(logits, kind, threshold=0.5):
    if kind == "ce":
        return logits.argmax(dim=1)
    return (torch.sigmoid(logits.float()) > threshold).sum(dim=1)
