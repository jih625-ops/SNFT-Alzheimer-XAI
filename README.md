# SNFT: Can Post-Hoc Explanations Be Trusted on Alzheimer MRI?

A contrastive-principle study evaluating Grad-CAM, Integrated Gradients, and LIME on a ResNet-18 Alzheimer's severity classifier, using the Synthetic-to-Natural Faithfulness Transfer (SNFT) pipeline.

**Course:** DSCI 498 / ECE 350: Explainable AI — Fall 2026  
**Authors:** Jiahao Huang, Shuangshi Qi, Jiansong Wang

## Research Question

> For a radiologist deciding dementia severity from an MRI slice, do contrastive explanations built on Grad-CAM / Integrated Gradients / LIME tell us (i) what the model actually relied on, (ii) in a way that improves the clinician's decision, and (iii) that holds up when the input is not business as usual?

## Repository Structure

```
├── 01_train_model.ipynb              # Train clean & shortcut ResNet-18 models
├── 02_dataset_and_explain.ipynb      # Dataset splits, heatmap generation, stimulus creation
├── 03_data_audit.ipynb               # Data integrity audit & reproducibility gate
├── 04_faithfulness_test.ipynb        # Ground-truth calibration (H1: faithfulness)
├── 05_natural_shortcut.ipynb         # Natural candidate feature discovery & validation
├── 06_transfer_robustness.ipynb      # Synthetic-to-natural transfer & robustness (H3)
├── 07_usefulness.ipynb               # Usefulness evaluation (H2)
├── 08_extended_natural_features.ipynb # Extended natural feature search (5 clinically motivated candidates)
├── 09_usefulness_round2.ipynb        # Usefulness evaluation with round-2 candidates (H2 improved)
├── 10_comprehensive_xai_report.ipynb # Consensus XAI solution & comprehensive trust report
├── runs/                             # All experiment outputs (see below)
└── README.md
```

The `runs/` directory contains all experiment outputs:

```
runs/
├── model_clean.pt            # Clean model weights
├── model_shortcut.pt         # Shortcut model weights
├── splits.json               # Train/val/test split
├── log_clean.json            # Clean model training log
├── log_shortcut.json         # Shortcut model training log
├── faithfulness_summary.json # H1 summary metrics
├── disagreement_h3.json      # H3 method disagreement
├── stimulus_manifest.json    # Stimulus image manifest
├── audit/                    # Data audit outputs (NB03)
├── calibration/              # Faithfulness test outputs (NB04)
├── natural_audit/            # Natural feature audit outputs (NB05)
├── transfer/                 # Transfer & stability scores (NB06)
├── extended_natural/         # Extended natural feature search outputs (NB08)
├── stimulus/                 # Stimulus images for review
└── usefulness/               # H2 review results & stimuli
```

> **Note:** The dataset is not included. Download the [Alzheimer MRI Dataset](https://www.kaggle.com/datasets/sachinkumar413/alzheimer-mri-dataset) and place it on Google Drive (see Setup below).

## Setup & Execution

All notebooks are designed to run on **Google Colab** with data stored on Google Drive.

### Prerequisites

1. Upload the [Alzheimer MRI Dataset](https://www.kaggle.com/datasets/sachinkumar413/alzheimer-mri-dataset) to Google Drive at:
   ```
   /content/drive/MyDrive/ECE 350 Project/Data/
   ```
2. Each notebook auto-installs its dependencies (`grad-cam`, `captum`, `scikit-image`, etc.).
3. Each notebook is **self-contained** — no external `src/` modules required.

### Execution Order

Run notebooks sequentially (01 → 10). Each notebook mounts Google Drive and reads from the shared `runs/` directory.

| Notebook | Purpose | Key Outputs |
|----------|---------|-------------|
| 01 | Train models | `model_clean.pt`, `model_shortcut.pt`, training logs |
| 02 | Dataset & heatmaps | `splits.json`, stimulus images, `faithfulness_summary.json` |
| 03 | Data audit | Reproducibility gate (pass/fail) |
| 04 | Faithfulness test | `faithfulness_metrics.json`, `synthetic_attribution.csv` |
| 05 | Natural features | `natural_candidates.csv`, candidate masks |
| 06 | Transfer & robustness | `transfer_scores.csv`, `stability_scores.csv` |
| 07 | Usefulness (round 1) | `review_results.csv`, stimulus panels |
| 08 | Extended natural features | `extended_natural/` candidate masks, intervention & attribution results |
| 09 | Usefulness (round 2) | `usefulness_r2/review_results.csv`, round-2 stimulus panels |
| 10 | Consensus XAI report | Consensus heatmaps, method-agreement zones, per-case trust levels |

## Key Findings

- **H1 (Truth):** Grad-CAM and IG detect the watermark shortcut (4–7× concentration ratios) but assign most attribution mass elsewhere — only ~5.6% falls on the watermark despite it driving 78% of classification flips. These measure different phenomena (attribution fraction vs. behavioral impact). A Grad-CAM sanity check shows the signal partly survives FC randomization (2.51% vs 3.30%), warranting caution.
- **Transfer:** Five clinically motivated regions show concentration ratios of only 1.1–1.8× (vs. the synthetic shortcut's 4–7×), suggesting area-proportional attribution rather than the concentrated pattern of the shortcut. However, differences in region size and tissue composition prevent a definitive conclusion.
- **H2 (Usefulness):** Mixed results. Adding intervention evidence raises recall from 0.70 to 1.00 but introduces 10 false positives, dropping F1 from 0.82 to 0.80. H2 is not clearly supported.
- **Data caveat:** The dataset contains 399 cross-split exact-duplicate pairs, inflating the 99.2% accuracy. XAI metrics (attribution ratios, method disagreement) are less directly affected but all results carry this caveat.
- **H3 (Hold up):** Pairwise Spearman correlations between methods stay below 0.50 (consistent with Krishna et al. 2022). Heatmaps are stable under brightness and mild noise but degrade under blur (ρ → 0.60, consistent with Ghorbani et al. 2019).
- **Consensus XAI:** Building on Rieger & Hansen's AGG-Mean, we implement a consensus heatmap with discrete three-level method-agreement zones (green/yellow/grey) and per-case labels (LOW/CAUTION/MODERATE). Green indicates method agreement, not clinical confidence.

## Models

| Model | Clean Accuracy | Watermark Flip Rate |
|-------|---------------|-------------------|
| Clean | 99.2% | 0.0% |
| Shortcut | 73.7% (clean) / 46.7% (watermarked) | 78.3% |

## Watermark Specification

- Size: 20×20 pixels, pure white (value 255)
- Position: top-left corner, offset (6, 6)
- Target class: ModerateDemented (class 3)
- Applied only to ModerateDemented training images

## References

Key literature our work builds on and positions against:
- Clark et al. (2024) — XAI-TRIS benchmark (IMA ≤ 0.5)
- Sun et al. (2023) — Planted confounders on CheXpert (LIME scored 0.00)
- Krishna et al. (2022) — The disagreement problem in XAI (84% practitioners affected)
- Ghorbani et al. (2019) — Explanation fragility
- Rieger & Hansen (2019) — AGG-Mean/AGG-Var explanation aggregation

## License

This project is for academic purposes (ECE 350, Fall 2026).
