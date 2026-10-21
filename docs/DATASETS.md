# Datasets

Checked on 21 October 2026. "Verified" means the source page was opened or its listing was confirmed;
re-check licences before publishing results.

| Dataset | Role in project | Labels used | Access | Licence / terms | Folder under `data/` |
|---|---|---|---|---|---|
| **MMRDR (CFP part)** | Train / validation / test | DR grade 0 to 4, 7 lesion labels | Kaggle `asthem014/mmrdr-dr-detection` (automated) | Check the Kaggle page | `MMRDR/MMRDR-CFP/` |
| **DDR** | Lesion masks for explanation scoring; external grading test | Grade 0 to 4 (5 = ungradable, dropped), MA / HE / EX / SE masks | Hugging Face `ctmedtech/DDR-dataset` (automated, verified layout) | Mirror card says CC BY 4.0; original repo `nkicsl/DDR-dataset` | `DDR/` |
| **IDRiD** | Lesion masks (incl. microaneurysms, 81 images); external grading test (516 images) | Grade 0 to 4, pixel masks | IEEE DataPort, free login (manual), DOI 10.21227/H25W98 | CC BY 4.0 (cite Porwal et al., 2018) | `IDRiD/` |
| **APTOS 2019** | External grading test | Grade 0 to 4 (3,662 labelled images) | Kaggle competition, accept rules first (automated after that) | Competition rules: non-commercial research, no redistribution | `APTOS2019/` |
| **Messidor-2** | External grading test (optional) | Adjudicated grade 0 to 4 (1,744 gradable) | Images: request to ADCIS (manual). Grades: Kaggle `google-brain/messidor2-dr-grades` (automated, CC0) | ADCIS: research and teaching only | `Messidor-2/` |
| ~~FGADR~~ | Dropped | | No clear public request route found | | |
| EyePACS | Not planned | | Very large; only if more training data is needed | Kaggle competition rules | |
| UWF / OCT (MMRDR) | Not used now | | UWF is optional Phase 7; OCT excluded (DME labels) | | |

## Important finding: MMRDR official split

A 2026 paper that uses MMRDR (arXiv 2608.00586) describes **predefined train and test sets split
at the patient level** (shown for the UWF part). Our earlier notebooks used a random image-level
split, which can put photos of the same patient in both train and test.

`src/data/splits.py` therefore:
1. Uses MMRDR's own train/test split if it can be read from the `type` column or the
   filename prefix (`tr...` / `te...`). It prints which rule it used.
2. Falls back to a stratified 80/10/10 split only if no official split is found.
3. Runs a near-duplicate check (perceptual hash) and removes any train/validation image that
   is a near copy of a test image. The report is saved as `splits/near_duplicates.csv`.

Because of this, numbers from the old notebooks are **not directly comparable** with new runs.
Retrain the baselines on the new split (Phase 2) before comparing.

## Grade mapping

All datasets use the ICDR 0 to 4 scale (0 none, 1 mild NPDR, 2 moderate, 3 severe, 4 PDR).
DDR grade 5 (ungradable) and Messidor-2 images with `adjudicated_gradable = 0` are removed.

## Expected layout after download

```
data/
  MMRDR/MMRDR-CFP/FP.csv, img/
  APTOS2019/train.csv, train_images/
  DDR/DR_grading/{train,valid,test}.txt, {train,valid,test}/
  DDR/lesion_segmentation/{images,annotations}/
  IDRiD/A. Segmentation/, IDRiD/B. Disease Grading/
  Messidor-2/messidor_data.csv, IMAGES/
```

## Sources

- IDRiD: https://ieee-dataport.org/node/956 and https://idrid.grand-challenge.org/Data/
- DDR: https://huggingface.co/datasets/ctmedtech/DDR-dataset
- APTOS 2019: https://www.kaggle.com/competitions/aptos2019-blindness-detection/data
- Messidor-2 images: https://www.adcis.net/en/third-party/messidor2/
- Messidor-2 grades: https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades
- FGADR paper: https://arxiv.org/abs/2008.09772
- MMRDR patient-level split mention: https://arxiv.org/pdf/2608.00586
