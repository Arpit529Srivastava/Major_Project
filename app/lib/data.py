"""Read-only loaders for the real results in results/ (nothing here is invented)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
CKPT = ROOT / "runs" / "tiled_mil" / "best.pth"

MODELS = {
    "mil": {"dir": "tiled_mil", "label": "Tiled MIL", "long": "Tiled MIL (proposed)"},
    "base": {"dir": "convnext_tiny_baseline", "label": "Baseline", "long": "ConvNeXt-Tiny baseline (224 px)"},
}


def _read_json(path):
    with open(path) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def test_metrics(key):
    return _read_json(RESULTS / MODELS[key]["dir"] / "eval_mmrdr_test" / "metrics.json")


@st.cache_data(show_spinner=False)
def history(key):
    return pd.read_csv(RESULTS / MODELS[key]["dir"] / "history.csv")


@st.cache_data(show_spinner=False)
def selected_epoch(key):
    return int(_read_json(RESULTS / MODELS[key]["dir"] / "best_val_metrics.json")["epoch"])


@st.cache_data(show_spinner=False)
def confusion(key):
    return np.array(test_metrics(key)["grade"]["confusion_matrix"], dtype=int)


@st.cache_data(show_spinner=False)
def predictions(key):
    return pd.read_csv(RESULTS / MODELS[key]["dir"] / "eval_mmrdr_test" / "predictions.csv")


@st.cache_data(show_spinner=False)
def headline(key):
    g = test_metrics(key)["grade"]
    return {
        "accuracy": g["accuracy"],
        "macro_f1": g["macro_f1"],
        "qwk": g["qwk"],
        "g1_recall": g["per_grade"]["1"]["recall"],
        "g1_precision": g["per_grade"]["1"]["precision"],
        "ma_auc": test_metrics(key)["lesion"]["per_lesion"]["microaneurysm"]["auc"],
        "n": g["n"],
    }


@st.cache_data(show_spinner=False)
def ddr_baseline():
    """External check of the baseline on DDR (the tiled model has not been run there yet)."""
    p = RESULTS / "convnext_tiny_baseline" / "eval_ddr" / "metrics.json"
    if not p.exists():
        return None
    g = _read_json(p)["grade"]
    return {"n": g["n"], "accuracy": g["accuracy"], "qwk": g["qwk"], "g1_recall": g["per_grade"]["1"]["recall"]}


def checkpoint_available():
    return CKPT.exists()
