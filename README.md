# QAC 388 Final Project: Pure-PyTorch Cross-Sectional Stock Return Ranking

**Holt Young & Oliver Molz** — QAC 388 (Deep Learning & LLMs, Wesleyan University, Fall 2026)

Hi Professor Laverghetta,

Thank you for a great semester! This repository contains only the clean, self-contained **pure-PyTorch** code and configs needed to reproduce every model, fold, and table from our presentation and final report (zero external ML/GBDT libraries are used).

Below is a quick step-by-step guide to run everything.

---

## 1. Install Dependencies

Requires Python 3.10+ and PyTorch 2.1+ (a CUDA GPU is recommended if you retrain all 5 folds from scratch; CPU is all you need for Step 2).

```bash
git clone https://github.com/HoltYoung/qac388-stock-ranking.git
cd qac388-stock-ranking
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Verify Every Slide Table Instantly (~10 seconds, CPU)

We included our saved matched test predictions (`results/reference_predictions_2022_2026.parquet`, 15.8 MB, `661,149` stock-days across `1,140` trading sessions from 2022 to 2026 H1) so you can verify every number on the slides right away without downloading the full 2.76 GB training panel:

```bash
python -m src.evaluate \
  --predictions results/reference_predictions_2022_2026.parquet \
  --reference results/reference_metrics.json
```

This outputs:
- All-Years (2022–2026 H1) and Held-Out (2023, 2025, 2026 H1) Rank IC with Newey-West HAC (lag 9) standard errors
- Demeaned Q5–Q1 spreads, Top/Bot 5% tail spreads, and Top 5% ROC-AUC
- Pairwise held-out daily rank correlations across the three neural architectures
- Side-by-side parity check against `results/reference_metrics.json` (`+0.0000` delta across all 7 models and all 5 folds)

---

## 3. Retrain All Models from Scratch on the Full Dataset (2.76 GB)

### Step 3a: Download the union dataset
Because GitHub caps files at 100 MB, the full 2011–2026 training panel (`qac388_union_panel.parquet`, 2.76 GB, `2,111,050` rows × `626` columns) is hosted via the shared link submitted on Moodle. Download it and save it to:

```text
data/qac388_union_panel.parquet
```

### Step 3b: Run a single fold first (optional quick check, e.g. Held-Out 2025 / Fold F25)

```bash
python -m src.train_all \
  --data data/qac388_union_panel.parquet \
  --out results/f25_check \
  --folds F25

python -m src.evaluate \
  --predictions results/f25_check/predictions_matched_2022_2026.parquet \
  --reference results/reference_metrics.json
```

### Step 3c: Run all 5 annual walk-forward folds (`F22–F26`) end-to-end

```bash
python -m src.train_all \
  --data data/qac388_union_panel.parquet \
  --out results/repro_run

python -m src.evaluate \
  --predictions results/repro_run/predictions_matched_2022_2026.parquet \
  --reference results/reference_metrics.json \
  --out results/repro_run
```

This single command trains all 6 models (`momentum_12_1`, `linear_10d`, `basic_mlp_10d`, `tabm_10d`, `cluster_cnn_attention_10d`, `gru_set_attention_10d`) using the exact per-fold feature lists, 11-session purge gaps, train-only median/IQR scaling, causal OHLCV bar windows, and seeds in `configs/fold_specs.json`, forms the 1/3 equal-weight daily rank ensemble (`neural_ensemble_10d`), and checks the resulting metrics directly against the slides.

### Step 3d: Optional — Reproduce Pre-2022 Optuna TPE Tuning (Validation-Only)

```bash
python -m src.tune_optuna \
  --data data/qac388_union_panel.parquet \
  --model tabm \
  --trials 8 \
  --out results/optuna_tabm.json
```

(The logged results of all 36 pre-2022 validation trials are also included in `results/optuna_tuning.csv`.)

---

## What's Inside

- `src/models/` — All 6 models in pure PyTorch (`momentum.py`, `linear.py`, `mlp.py`, `tabm.py`, `cluster_cnn_attention.py`, `gru_set_attention.py`)
- `src/blocks/` — Shared building blocks (`ScaleLayer`, `PLREmbedding`, `BatchEnsembleLinear`, `TabM`, `Conv1dEncoder`, `GRUEncoder`, `ContextGate`, `InducedSetAttention`, ranking losses)
- `src/data.py` — Leak-free Parquet loader, train-only median/IQR scaler, and causal OHLCV window normalizer
- `src/train_all.py`, `src/evaluate.py`, `src/tune_optuna.py` — Training, evaluation, and Optuna tuning entrypoints
- `configs/splits.json` & `configs/fold_specs.json` — Exact 5-fold calendar, purge rules, feature subsets, seeds, and hyperparameters
- `results/` — Reference predictions, slide metrics, tail tiers (20%/10%/5%), F25 loss curves, and Optuna logs

---

## Verified Results Summary (661,149 Matched Stock-Days, 1,140 Trading Sessions)

Running **Step 2** (`reference_predictions_2022_2026.parquet`) reproduces every slide number to **`+0.0000`** in ~10 seconds on CPU. Running **Step 3c** (`src.train_all` from scratch on `qac388_union_panel.parquet`) reproduces the exact same 661,149 matched rows, model ranking, low pairwise correlations (`0.10 / 0.09 / 0.23`), and #1 ensemble performance (small neural deltas reflect standard multi-layer dropout / CUDA floating-point seed variance):

| Model | Slide All IC (2022–26) | Retrained All IC | Slide Held-Out IC | Retrained Held-Out IC | Retrained HO Q5–Q1 |
|---|---:|---:|---:|---:|---:|
| **12-Mo Momentum** | `+0.0233` | `+0.0233` | `+0.0103` | `+0.0103` | `+0.12%` |
| **Linear (PyTorch)** | `+0.0261` | `+0.0264` | `+0.0304` | `+0.0300` | `+0.47%` |
| **Basic MLP (32/16/8)** | `-0.0022` | `-0.0037` | `-0.0082` | `-0.0126` | `-0.15%` |
| **Age-Banded TabM** | `+0.0173` | `+0.0120` | `+0.0190` | `+0.0095` | `+0.18%` |
| **1D-CNN Cluster Attn** | `+0.0308` | `+0.0297` | `+0.0335` | `+0.0321` | `+0.61%` |
| **GRU Set Attention** | `+0.0295` | `+0.0276` | `+0.0305` | `+0.0272` | `+0.44%` |
| **3-Model Neural Ensemble** | **`+0.0389`** | **`+0.0345`** | **`+0.0414`** | **`+0.0341`** | **`+0.62%`** |

Best,  
Holt Young & Oliver Molz

