"""Multi-task loss: grade loss + lambda * lesion loss, with class-imbalance weights from train data."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.heads import NUM_GRADES, coral_targets


class MultiTaskLoss(nn.Module):
    def __init__(self, cfg, train_df, device):
        super().__init__()
        t = cfg["train"]
        self.kind = cfg["model"]["grade_head"]
        self.lam = t["lambda_lesion"]
        grades = train_df["grade"].values

        if self.kind == "ce":
            w = None
            if t.get("grade_class_weights", "balanced") == "balanced":
                # "balanced" weights n / (K * count); a missing grade gets count 1 instead of crashing
                counts = np.bincount(grades, minlength=NUM_GRADES).clip(min=1)
                w = torch.tensor(len(grades) / (NUM_GRADES * counts), dtype=torch.float32, device=device)
            self.register_buffer("grade_weight", w if w is not None else torch.ones(NUM_GRADES, device=device))
        else:
            pw = None
            if t.get("coral_pos_weight", False):  # Experiment 1 behaviour
                pw = [(grades <= k).sum() / max((grades > k).sum(), 1) for k in range(NUM_GRADES - 1)]
                pw = torch.tensor(pw, dtype=torch.float32, device=device)
            self.register_buffer("coral_pos_weight", pw if pw is not None else torch.ones(NUM_GRADES - 1, device=device))

        lesions = train_df[cfg["lesions"]].values
        pos = lesions.sum(axis=0).clip(min=1)
        neg = len(lesions) - pos
        pw = np.minimum(neg / pos, t["lesion_pos_weight_cap"])
        self.register_buffer("lesion_pos_weight", torch.tensor(pw, dtype=torch.float32, device=device))

    def forward(self, out, batch):
        grades = batch["grade"]
        logits = out["grade_logits"].float()
        if self.kind == "ce":
            grade_loss = F.cross_entropy(logits, grades, weight=self.grade_weight)
        else:
            grade_loss = F.binary_cross_entropy_with_logits(logits, coral_targets(grades),
                                                            pos_weight=self.coral_pos_weight)
        # Lesion loss only on images that have lesion labels.
        has = batch["has_lesions"]
        per = F.binary_cross_entropy_with_logits(out["lesion_logits"].float(), batch["lesions"],
                                                 pos_weight=self.lesion_pos_weight, reduction="none").mean(1)
        lesion_loss = (per * has).sum() / has.sum().clamp(min=1)
        total = grade_loss + self.lam * lesion_loss
        return total, grade_loss.detach(), lesion_loss.detach()
