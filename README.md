# SPKD: Stage-Privileged Knowledge Distillation for Early Procurement Delivery-Delay Warning

Reproducibility codebase for **Privileged Knowledge Distillation for Early Procurement Delivery-Delay Warning**.

## Overview

`SPKD` transfers post-order fulfillment knowledge (shipment mode and ASN/DN-level recovered weight and freight) from completed historical orders to an early-warning student model that relies strictly on fields available at the purchase-order transmission timestamp (`PO Sent to Vendor Date`).

The repository implements:
- **Strict PO-time SCMS evaluation protocol**: Direct Drop cohort with valid PO dates, ASN/DN-level Weight/Freight recovery, `K = 2` expanding OOF window with C/D calibration isolation, independent pilot tail, and `M = 3` outer rolling windows partitioned at distinct PO dates and grouped at the order (`PO / SO #`) level.
- **Confidence-weighted distillation**: temperature-calibrated teacher normalized entropy weighting with hard-label-only dynamic class weighting.
- **Baselines & mechanism controls**: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, FT-Transformer, same-feature self-distillation, Early-only Teacher + Entropy, GD, Matched-mean GD, Shuffled-weight Control, SPKD without hard labels, and ordinary cross-fitting.
- **Business & statistical evaluation**: order-level max/mean aggregation and order-size stratification, Top-10% and Top-5% fixed follow-up budgets vs. Order Value ranking, teacher confidence subgroup calibration, order-level paired cluster bootstrap (`B = 5,000`), and Banerjee (2020) distribution-free MDE sensitivity analysis.
- **SynDelay 3-class cross-benchmark**: One-vs-Rest SPKD across `15` paired random seeds with stratified test-set bootstrap.

## Repository Structure

```text
SPKD-Procurement-Delay-Warning/
├── configs/
│   └── default.yaml              # Hyperparameters, paired seeds, and protocol settings
├── src/
│   ├── config.py                 # Config loader and deterministic seeding
│   ├── data/
│   │   ├── scms.py               # Strict PO-time SCMS cohort, ASN/DN recovery, rolling splits
│   │   └── syndelay.py           # SynDelay 3-class loader and 80:10:10 stratified split
│   ├── models/
│   │   ├── calibration.py        # Teacher temperature-bias & Student logistic calibrators
│   │   ├── baselines.py          # Deployable baselines, early stopping & dynamic weighting
│   │   ├── ft_transformer.py     # PyTorch FT-Transformer tabular baseline
│   │   └── spkd.py               # Binary & 3-class OvR SPKD + mechanism controls
│   └── evaluation/
│       ├── metrics.py            # AP, AP Lift, ROC-AUC, F1, MCC, Brier, Macro/Weighted F1
│       ├── statistics.py         # Paired cluster bootstrap, paired t-CI, Banerjee MDE
│       └── business.py           # Order aggregation, Top-10%/5% budgets, confidence bins
├── scripts/
│   ├── run_scms_main.py          # Main SCMS benchmarks, budgets, confidence & MDE
│   ├── run_scms_ablations.py     # Mechanism controls & hyperparameter sensitivity
│   └── run_syndelay.py           # SynDelay 3-class cross-benchmark
├── requirements.txt
└── LICENSE
```

## Setup

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

## Data Preparation

Download the two public datasets and place them under `data/`:

1. **SCMS Delivery History** (Kaggle):  
   https://www.kaggle.com/datasets/divyeshardeshana/supply-chain-shipment-pricing-data  
   Save as `data/SCMS_Delivery_History_Dataset.csv`.

2. **SynDelay Benchmark** (Supply Chain Data Hub):  
   https://supplychaindatahub.org/datasets/syndelay/  
   Save as `data/syndelay.csv`.

Paths, column overrides (for SynDelay), and hyperparameters can be adjusted in `configs/default.yaml`.

## Reproducing the Experiments

Run all commands from the repository root:

```bash
# 1. Main SCMS benchmark, information-stage comparison, order-level & fixed-budget evaluation,
#    teacher confidence subgroups, paired cluster bootstrap, and Banerjee MDE analysis
python -m scripts.run_scms_main --config configs/default.yaml --output-dir results/scms

# 2. SCMS mechanism controls (Table 8) and hyperparameter sensitivity (T, alpha_max, gamma)
python -m scripts.run_scms_ablations --config configs/default.yaml --output-dir results/ablations

# 3. SynDelay 3-class cross-benchmark (15 paired seeds, confusion matrices, stratified bootstrap)
python -m scripts.run_syndelay --config configs/default.yaml --output-dir results/syndelay
```

All tables and statistical summaries are exported as CSV and JSON files in the specified `--output-dir`.
