"""All evaluation metrics. Grade 1 recall is the headline number for this project."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, mean_absolute_error,
                             precision_recall_fscore_support, roc_auc_score)

GRADES = [0, 1, 2, 3, 4]


def grade_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=GRADES, zero_division=0)
    ref_true, ref_pred = y_true >= 2, y_pred >= 2   # referable DR = moderate or worse
    tp = int((ref_true & ref_pred).sum()); fn = int((ref_true & ~ref_pred).sum())
    tn = int((~ref_true & ~ref_pred).sum()); fp = int((~ref_true & ref_pred).sum())
    out = {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=GRADES, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=GRADES, average="weighted", zero_division=0),
        "mae": mean_absolute_error(y_true, y_pred),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic") if len(set(y_true)) > 1 else float("nan"),
        "g1_recall": float(r[1]),
        "referable_sensitivity": tp / max(tp + fn, 1),
        "referable_specificity": tn / max(tn + fp, 1),
        "per_grade": {g: {"precision": float(p[g]), "recall": float(r[g]), "f1": float(f[g]), "support": int(s[g])}
                      for g in GRADES},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=GRADES).tolist(),
    }
    out["g1_recall_macro_f1"] = (out["g1_recall"] + out["macro_f1"]) / 2
    return out


def lesion_metrics(y_true, y_prob, names, threshold=0.5):
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    rows, aucs = {}, []
    for i, name in enumerate(names):
        p, r, f, _ = precision_recall_fscore_support(y_true[:, i], y_pred[:, i], average="binary", zero_division=0)
        auc = roc_auc_score(y_true[:, i], y_prob[:, i]) if len(set(y_true[:, i])) > 1 else float("nan")
        aucs.append(auc)
        rows[name] = {"precision": float(p), "recall": float(r), "f1": float(f), "auc": float(auc),
                      "positives": int(y_true[:, i].sum())}
    return {"per_lesion": rows,
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "mean_auc": float(np.nanmean(aucs)) if not np.all(np.isnan(aucs)) else float("nan")}


def selection_score(name, grade, loss):
    """Higher is better for every option (loss is negated)."""
    return -loss if name == "loss" else grade[name]
