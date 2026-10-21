"""Load the MMRDR colour fundus (CFP) labels into one clean table.

FP.csv columns: type, image, grade, lesion, lr
  image  : "img/tr000001.jpg" (the img/ prefix is part of the value)
  lesion : a 7-element list such as "[1, 0, 0, 0, 0, 0, 0]"
"""
import os

import pandas as pd

LESIONS = ["microaneurysm", "hard_exudate", "intraretinal_hemorrhage", "vb_irma",
           "neovascularization", "vitreous_hemorrhage", "retinal_detachment"]


def parse_lesion(value):
    values = str(value).strip("[]").split(",")
    out = [int(float(v.strip())) for v in values if v.strip() != ""]
    if len(out) != len(LESIONS):
        raise ValueError("expected %d lesion values, got %r" % (len(LESIONS), value))
    return out


def _official_split(df):
    """Return a train/test column if MMRDR's own split can be recovered, else None.

    A published description of MMRDR says it ships with patient-level train/test sets.
    We look for it in the 'type' column first, then in the filename prefix (tr / te / ts).
    """
    if "type" in df.columns:
        values = df["type"].astype(str).str.lower().str.strip()
        mapped = values.map(lambda v: "train" if v.startswith("tr") else
                            ("test" if v.startswith(("te", "ts")) else None))
        if mapped.notna().all() and mapped.nunique() == 2:
            return mapped
    names = df["image"].astype(str).map(os.path.basename).str.lower()
    mapped = names.map(lambda n: "train" if n.startswith("tr") else
                       ("test" if n.startswith(("te", "ts")) else None))
    if mapped.notna().all() and mapped.nunique() == 2:
        return mapped
    return None


def load_mmrdr(root, mmrdr_dir):
    base = os.path.join(root, mmrdr_dir)
    csv_path = os.path.join(base, "FP.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError("FP.csv not found at %s (see scripts/download_datasets.sh)" % csv_path)
    raw = pd.read_csv(csv_path)

    lesion_values = raw["lesion"].apply(parse_lesion)
    df = pd.DataFrame({
        "image_id": raw["image"].astype(str).map(lambda p: os.path.splitext(os.path.basename(p))[0]),
        # FP.csv already contains "img/...", so join with the CFP folder, not with img/.
        "path": raw["image"].astype(str).map(lambda p: os.path.join(base, p)),
        "grade": raw["grade"].astype(int),
        "laterality": raw["lr"] if "lr" in raw.columns else None,
    })
    for i, name in enumerate(LESIONS):
        df[name] = lesion_values.map(lambda v: v[i]).astype(int)
    df["has_lesions"] = 1
    df["dataset"] = "mmrdr"

    official = _official_split(raw)
    df["official_split"] = official if official is not None else "unknown"

    bad = ~df["grade"].between(0, 4)
    if bad.any():
        raise ValueError("%d rows have grades outside 0 to 4" % int(bad.sum()))
    return df
