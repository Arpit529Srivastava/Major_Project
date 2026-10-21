"""End-to-end smoke test on a tiny synthetic dataset (CPU, a few minutes, no downloads).

    python tests/smoke_test.py

Builds fake MMRDR and APTOS folders, then runs preprocessing, splitting, 1 training epoch
for every model config, and evaluation. It checks the plumbing, not the accuracy.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fake_fundus(path, grade, size=420, rng=None):
    # non-square with a black border like real photos; random texture keeps every image unique
    tex = rng.integers(0, 255, (size // 20, size // 20, 3), dtype=np.uint8)
    tex = Image.fromarray(tex).resize((size, size), Image.BICUBIC)
    retina = Image.blend(Image.new("RGB", (size, size), (170, 80, 40)), tex, 0.35)
    circle = Image.new("L", (size, size), 0)
    ImageDraw.Draw(circle).ellipse((0, 0, size, size), fill=255)
    img = Image.new("RGB", (size + 80, size), (0, 0, 0))
    img.paste(retina, (40, 0), circle)
    d = ImageDraw.Draw(img)
    for _ in range(grade * 6):  # more "lesions" for higher grades so the task is learnable
        x, y = rng.integers(120, size - 40), rng.integers(80, size - 80)
        d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(90, 10, 10))
    img.save(path)


def build(root):
    rng = np.random.default_rng(0)
    cfp = os.path.join(root, "MMRDR", "MMRDR-CFP", "img")
    os.makedirs(cfp)
    rows = []
    for i in range(80):
        prefix = "tr" if i < 60 else "ts"
        grade = i % 5
        name = "%s%06d.jpg" % (prefix, i)
        fake_fundus(os.path.join(cfp, name), grade, rng=rng)
        lesion = [int(grade >= 1), int(grade >= 2), int(grade >= 2), int(grade >= 3), int(grade == 4), 0, 0]
        rows.append({"type": "CFP", "image": "img/" + name, "grade": grade, "lesion": str(lesion),
                     "lr": "L" if i % 2 else "R"})
    pd.DataFrame(rows).to_csv(os.path.join(root, "MMRDR", "MMRDR-CFP", "FP.csv"), index=False)

    ap = os.path.join(root, "APTOS2019", "train_images")
    os.makedirs(ap)
    ids = ["ap%03d" % i for i in range(15)]
    for i, k in enumerate(ids):
        fake_fundus(os.path.join(ap, k + ".png"), i % 5, rng=rng)
    pd.DataFrame({"id_code": ids, "diagnosis": [i % 5 for i in range(15)]}).to_csv(
        os.path.join(root, "APTOS2019", "train.csv"), index=False)


def run(args):
    print("\n$ python " + " ".join(args), flush=True)
    subprocess.run([sys.executable] + args, cwd=ROOT, check=True)


def main():
    tmp = tempfile.mkdtemp(prefix="dr_smoke_")
    build(os.path.join(tmp, "data"))
    common = ["data.root=%s/data" % tmp, "data.cache_dir=%s/cache" % tmp, "data.split_dir=%s/splits" % tmp,
              "data.retina_size=256", "data.num_workers=0", "output_dir=%s/runs" % tmp,
              "model.pretrained=false", "train.epochs=1", "train.batch_size=4", "train.amp=false"]
    run(["-m", "src.data.preprocess", "--config", "configs/base.yaml", "--datasets", "mmrdr", "aptos",
         "--set", *common])
    run(["-m", "src.data.splits", "--config", "configs/base.yaml", "--set", *common])

    extra = {
        "baseline_resnet50": ["model.image_size=96"],
        "baseline_convnext_tiny": ["model.image_size=96"],
        "baseline_swin_t": ["model.image_size=96"],
        "dualres": ["model.low_size=64", "model.high_size=96"],
        "mil": ["tiles.size=64", "tiles.stride=64", "tiles.max_tiles=9", "train.grad_accum=2"],
    }
    for name, more in extra.items():
        run(["-m", "src.train", "--config", "configs/%s.yaml" % name,
             "--set", *common, "run_name=%s" % name, *more])
        ck = os.path.join(tmp, "runs", name, "best.pth")
        run(["-m", "src.evaluate", "--checkpoint", ck, "--split", "val", "--set", "data.num_workers=0"])
    # resume and external evaluation, on the MIL model
    run(["-m", "src.train", "--config", "configs/mil.yaml", "--resume", os.path.join(tmp, "runs", "mil", "last.pth"),
         "--set", *common, "train.epochs=2", "tiles.size=64", "tiles.stride=64", "tiles.max_tiles=9"])
    run(["-m", "src.evaluate", "--checkpoint", os.path.join(tmp, "runs", "mil", "best.pth"), "--dataset", "aptos",
         "--set", "data.num_workers=0"])
    print("\nSMOKE TEST PASSED. Temporary files in", tmp)


if __name__ == "__main__":
    main()
