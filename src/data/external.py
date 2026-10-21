"""Loaders for the external datasets. Each returns a table with: image_id, path, grade, dataset.

These datasets are only used for testing (never for training), so they carry no lesion labels.
Expected folder layouts are the ones produced by scripts/download_datasets.sh. If a file is
missing, the error says exactly where it was expected.
"""
import glob
import os

import pandas as pd


def _need(path):
    if not os.path.exists(path):
        raise FileNotFoundError("expected %s (see scripts/download_datasets.sh and docs/DATASETS.md)" % path)
    return path


def _table(ids, paths, grades, name):
    df = pd.DataFrame({"image_id": ids, "path": paths, "grade": grades})
    df["grade"] = df["grade"].astype(int)
    df["dataset"] = name
    df["has_lesions"] = 0
    return df


def load_aptos(root):
    """APTOS 2019 (Kaggle competition). Only the public train.csv has labels (3,662 images)."""
    base = os.path.join(root, "APTOS2019")
    labels = pd.read_csv(_need(os.path.join(base, "train.csv")))
    paths = [os.path.join(base, "train_images", "%s.png" % i) for i in labels["id_code"]]
    return _table(labels["id_code"], paths, labels["diagnosis"], "aptos")


def load_idrid(root):
    """IDRiD disease grading part (516 images, train + test labels). Grades 0 to 4."""
    base = os.path.join(root, "IDRiD", "B. Disease Grading")
    frames = []
    for part, csv_name in [("a. Training Set", "a. IDRiD_Disease Grading_Training Labels.csv"),
                           ("b. Testing Set", "b. IDRiD_Disease Grading_Testing Labels.csv")]:
        csv_path = os.path.join(base, "2. Groundtruths", csv_name)
        labels = pd.read_csv(_need(csv_path))
        labels = labels.loc[:, ~labels.columns.str.startswith("Unnamed")]
        img_dir = os.path.join(base, "1. Original Images", part)
        paths = [os.path.join(img_dir, "%s.jpg" % n) for n in labels["Image name"]]
        frames.append(_table(labels["Image name"], paths, labels["Retinopathy grade"], "idrid"))
    return pd.concat(frames, ignore_index=True)


def load_ddr(root, split="test"):
    """DDR grading part. Label files are '<name> <grade>' per line; grade 5 = ungradable (dropped)."""
    base = os.path.join(root, "DDR", "DR_grading")
    txt = _need(os.path.join(base, "%s.txt" % split))
    rows = [line.split() for line in open(txt) if line.strip()]
    df = _table([os.path.splitext(r[0])[0] for r in rows],
                [os.path.join(base, split, r[0]) for r in rows],
                [int(r[1]) for r in rows], "ddr")
    return df[df["grade"] <= 4].reset_index(drop=True)


def load_messidor2(root):
    """Messidor-2 images (ADCIS) with the adjudicated grades CSV (Krause et al.)."""
    base = os.path.join(root, "Messidor-2")
    labels = pd.read_csv(_need(os.path.join(base, "messidor_data.csv")))
    labels = labels[labels["adjudicated_gradable"] == 1].dropna(subset=["adjudicated_dr_grade"])
    found = {os.path.basename(p): p for p in glob.glob(os.path.join(base, "IMAGES", "*"))}
    paths = [found.get(i, os.path.join(base, "IMAGES", i)) for i in labels["image_id"]]
    ids = [os.path.splitext(i)[0] for i in labels["image_id"]]
    return _table(ids, paths, labels["adjudicated_dr_grade"], "messidor2")


LOADERS = {"aptos": load_aptos, "idrid": load_idrid, "ddr": load_ddr, "messidor2": load_messidor2}


def load_external(name, root):
    if name not in LOADERS:
        raise KeyError("unknown dataset %r; choose from %s" % (name, sorted(LOADERS)))
    return LOADERS[name](root)
