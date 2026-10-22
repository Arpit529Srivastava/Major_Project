# Early-Stage Diabetic Retinopathy Detection Using Deep Learning and Explainable AI

Final-year project, Dept. of ISE, Dayananda Sagar College of Engineering (2026-27).
Team: Aditi, Arpit Srivastava, Astha Mishra, Hritik Kumar P. Guide: Prof. Vijetha.

The goal is to catch **Grade 1 (mild) diabetic retinopathy**, which is defined by tiny
microaneurysms that standard models lose when they shrink photos to 224 to 384 pixels.
The main model is a **tiled multiple-instance learning (MIL)** network that looks at full-detail
tiles of the retina. The headline metric is **Grade 1 recall**.

Full plan and everything done so far: [docs/Early_DR_Project_Plan.pdf](docs/Early_DR_Project_Plan.pdf)

## Models

| Config | Model | Role |
|---|---|---|
| `configs/baseline_resnet50.yaml` | ResNet-50, 224 px | Baseline |
| `configs/baseline_convnext_tiny.yaml` | ConvNeXt-Tiny, 224 px | Baseline |
| `configs/baseline_swin_t.yaml` | Swin-Tiny, 224 px | Baseline |
| `configs/dualres.yaml` | Dual-resolution ConvNeXt-Tiny + CORAL-style head | Base-paper reproduction (Experiment 1; set `train.coral_pos_weight=false` for Experiment 2) |
| `configs/mil.yaml` | Tiled MIL: ConvNeXt-Tiny tile encoder + gated attention | Main model |

All models predict the DR grade (0 to 4) and 7 lesions, and use the same data, split and metrics.

## Quick start

```bash
pip install -r requirements.txt
python tests/smoke_test.py          # tiny fake dataset, checks the whole pipeline (CPU/MPS ok)
```

Real training needs a GPU; see [docs/AWS_SETUP.md](docs/AWS_SETUP.md).

```bash
bash scripts/download_datasets.sh                                    # see docs/DATASETS.md
python -m src.data.preprocess --config configs/mil.yaml --datasets mmrdr aptos ddr
python -m src.data.splits --config configs/base.yaml                 # once, then commit splits/
python -m src.train --config configs/mil.yaml
python -m src.evaluate --checkpoint runs/<run>/best.pth --split val
python -m src.evaluate --checkpoint runs/<run>/best.pth --dataset aptos
```

Any config value can be overridden: `--set train.epochs=5 data.root=/mnt/data s3_uri=s3://bucket/runs`.
Resume an interrupted run: `python -m src.train --config configs/mil.yaml --resume runs/<run>/last.pth`.

## Rules we follow

- The test set is used once per final model, never for tuning. Selection uses validation only.
- `splits/*.csv` are frozen once created.
- Datasets and checkpoints are never committed (see `.gitignore`); checkpoints go to S3.
- Results are reported honestly, including Grade 1 recall and the full confusion matrix.

## Layout

```
configs/      YAML settings per model
src/data/     MMRDR + external loaders, border crop/cache, tiling, splits, PyTorch datasets
src/models/   baselines, dual-resolution model, tiled MIL, grade heads
src/          train.py, evaluate.py, engine.py, losses.py, metrics.py
scripts/      dataset download, S3 sync
tests/        end-to-end smoke test on synthetic data
notebooks/    earlier Kaggle notebooks (baselines and Experiment 1)
docs/         project plan (PDF/Word), diagrams, dataset and AWS guides
splits/       frozen train/val/test CSVs (created by src.data.splits)
```

## Status

First training round (22 Oct 2026, AWS g6e.xlarge, frozen MMRDR split, test = 2,225 images):

| Test metric | ConvNeXt-Tiny baseline (224 px) | Tiled MIL (proposed) |
|---|---|---|
| Accuracy | 0.721 | **0.830** |
| Macro-F1 | 0.653 | **0.743** |
| QWK | 0.866 | **0.906** |
| Grade 1 recall | **0.788** | 0.707 |
| Grade 1 precision | 0.312 | **0.477** |
| Microaneurysm AUC | 0.968 | **0.984** |

Metrics, confusion matrices, predictions and training history are in `results/`; checkpoints are in S3.
Next: fix the checkpoint-selection rule, retrain the other baselines, external tests, mask-scored heatmaps, web app.
