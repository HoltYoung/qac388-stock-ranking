"""Evaluate matched predictions and reproduce EVERY table & metric from the QAC 388 slides.

Computes:
  - All Years (2022-2026 H1), Development (2022, 2024), Held-Out (2023, 2025, 2026 H1), and per-year Rank IC
  - Newey-West HAC (lag=9) standard errors for overlapping 10-day returns
  - Demeaned & raw Q5-Q1 spreads, Top/Bot 20% precision & ROC-AUC
  - Tail concentration tiers (20%, 10%, 5%) spreads, precision, lift & ROC-AUC
  - Pairwise held-out daily rank correlation matrix across TabM, 1D-CNN, and GRU
  - Optional automatic side-by-side parity check against `results/reference_metrics.json`

Usage:
    python -m src.evaluate --predictions results/repro_run/predictions_matched_2022_2026.parquet
    python -m src.evaluate --predictions results/repro_run/predictions_matched_2022_2026.parquet --reference results/reference_metrics.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HAC_LAG = 9
MODELS = [
    ("momentum_12_1", "12-Mo Momentum"),
    ("linear_10d", "Linear (PyTorch)"),
    ("basic_mlp_10d", "Basic MLP (32/16/8)"),
    ("tabm_10d", "Age-Banded TabM"),
    ("cluster_cnn_attention_10d", "1D-CNN Cluster Attn"),
    ("gru_set_attention_10d", "GRU Set Attention"),
    ("neural_ensemble_10d", "3-Model Neural Ensemble"),
]


def roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC via rank statistics (zero external ML-library dependency)."""
    y_true = np.asarray(y_true, dtype=bool)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    u = float(ranks[y_true].sum() - n_pos * (n_pos + 1) / 2.0)
    return u / float(n_pos * n_neg)


def newey_west_se(x: np.ndarray, lag: int = HAC_LAG) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    xc = x - x.mean()
    var = float(np.dot(xc, xc) / n)
    L = min(int(lag), n - 1)
    for k in range(1, L + 1):
        w = 1.0 - float(k) / float(L + 1)
        var += 2.0 * w * float(np.dot(xc[k:], xc[:-k]) / n)
    return float(math.sqrt(max(var, 0.0) / n))


def eval_tier(df: pd.DataFrame, score_col: str, pct: float) -> dict:
    q_hi, q_lo = 1.0 - pct, pct
    ics, spreads_d, spreads_r, tp_list, bp_list, tauc_list, bauc_list, ns = [], [], [], [], [], [], [], []
    for _, g in df.groupby("date", sort=True):
        s = g[score_col].to_numpy(dtype=np.float64)
        yd = g["demeaned_10d_return"].to_numpy(dtype=np.float64)
        yr = g["raw_10d_return"].to_numpy(dtype=np.float64)
        ok = np.isfinite(s) & np.isfinite(yd) & np.isfinite(yr)
        n = int(ok.sum())
        if n < 25:
            continue
        s, yd, yr = s[ok], yd[ok], yr[ok]
        ic = float(spearmanr(s, yd).statistic)
        if not math.isfinite(ic):
            continue
        p_top, p_bot = s >= np.quantile(s, q_hi), s <= np.quantile(s, q_lo)
        r_top, r_bot = yd >= np.quantile(yd, q_hi), yd <= np.quantile(yd, q_lo)
        ns.append(n)
        ics.append(ic)
        spreads_d.append(float(yd[p_top].mean() - yd[p_bot].mean()))
        spreads_r.append(float(yr[p_top].mean() - yr[p_bot].mean()))
        tp_list.append(float(r_top[p_top].mean()))
        bp_list.append(float(r_bot[p_bot].mean()))
        tauc_list.append(roc_auc_binary(r_top, s))
        bauc_list.append(roc_auc_binary(r_bot, -s))
    return {
        "n_dates": len(ics),
        "mean_stocks_per_day": round(float(np.mean(ns)), 1),
        "ic_mean": round(float(np.mean(ics)), 5),
        "ic_se_hac": round(newey_west_se(np.array(ics)), 5),
        "spread_demeaned": round(float(np.mean(spreads_d)), 6),
        "spread_demeaned_se_hac": round(newey_west_se(np.array(spreads_d)), 6),
        "spread_raw": round(float(np.mean(spreads_r)), 6),
        "top_prec": round(float(np.mean(tp_list)), 5),
        "top_lift": round(float(np.mean(tp_list)) / pct, 3),
        "bot_prec": round(float(np.mean(bp_list)), 5),
        "top_auc": round(float(np.mean(tauc_list)), 5),
        "bot_auc": round(float(np.mean(bauc_list)), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate matched QAC 388 predictions.")
    ap.add_argument("--predictions", type=str, required=True, help="Path to predictions_matched_2022_2026.parquet")
    ap.add_argument("--out", type=str, default="", help="Optional output directory for metrics_summary.json & tail_tiers.json")
    ap.add_argument("--reference", type=str, default="", help="Optional reference_metrics.json for parity comparison")
    args = ap.parse_args()

    df = pd.read_parquet(args.predictions)
    fold_col = "fold_id" if "fold_id" in df.columns else "fold"
    present = [(k, lbl) for k, lbl in MODELS if f"score_{k}" in df.columns]
    splits = {
        "all_2022_2026": df,
        "dev_2022_2024": df[df[fold_col].isin(["F22", "F24"])],
        "heldout_2023_2025_2026": df[df[fold_col].isin(["F23", "F25", "F26"])],
    }

    summary = {"n_matched_rows": int(len(df)), "n_matched_dates": int(df["date"].nunique()), "models": {}}
    tail_out = {}

    for mkey, mlbl in present:
        col = f"score_{mkey}"
        summary["models"][mkey] = {"label": mlbl, "splits": {}, "by_fold": {}}
        for sk, sdf in splits.items():
            if len(sdf) > 0:
                summary["models"][mkey]["splits"][sk] = eval_tier(sdf, col, 0.20)
        for fid in sorted(df[fold_col].unique()):
            summary["models"][mkey]["by_fold"][fid] = eval_tier(df[df[fold_col] == fid], col, 0.20)

    # Tail tiers (20%, 10%, 5%) on All & Held-Out
    for sk in ("all_2022_2026", "heldout_2023_2025_2026"):
        sdf = splits[sk]
        if len(sdf) == 0:
            continue
        tail_out[sk] = {}
        for tname, pct in (("top_bot_20pct", 0.20), ("top_bot_10pct", 0.10), ("top_bot_5pct", 0.05)):
            tail_out[sk][tname] = {mkey: eval_tier(sdf, f"score_{mkey}", pct) for mkey, _ in present}

    # Pairwise held-out rank correlations
    ho_df = splits["heldout_2023_2025_2026"]
    pairs = [
        ("tabm_10d", "cluster_cnn_attention_10d"),
        ("tabm_10d", "gru_set_attention_10d"),
        ("cluster_cnn_attention_10d", "gru_set_attention_10d"),
    ]
    corrs = {}
    if len(ho_df) > 0:
        for a, b in pairs:
            ca, cb = f"score_{a}", f"score_{b}"
            if ca in ho_df.columns and cb in ho_df.columns:
                vals = []
                for _, g in ho_df.groupby("date"):
                    r = spearmanr(g[ca], g[cb]).statistic
                    if math.isfinite(r):
                        vals.append(float(r))
                corrs[f"{a}__vs__{b}"] = round(float(np.mean(vals)), 4)
    summary["ensemble_pairwise_heldout_rank_corr"] = corrs

    # Print clean slide-ready summary tables
    print(f"\n=== MATCHED SAMPLE: {len(df):,} rows | {df['date'].nunique():,} days ===")
    print(f"{'Model':25s} | {'All IC ± SE':18s} | {'HO IC ± SE':18s} | {'HO Q5-Q1':8s} | {'HO Top5%':8s} | {'HO Top5 AUC':11s}")
    print("-" * 102)
    for mkey, mlbl in present:
        sa = summary["models"][mkey]["splits"].get("all_2022_2026", {})
        sh = summary["models"][mkey]["splits"].get("heldout_2023_2025_2026", {})
        t5 = tail_out.get("heldout_2023_2025_2026", {}).get("top_bot_5pct", {}).get(mkey, {})
        print(
            f"{mlbl:25s} | {sa.get('ic_mean', float('nan')):+.4f} ± {sa.get('ic_se_hac', float('nan')):.4f}  | "
            f"{sh.get('ic_mean', float('nan')):+.4f} ± {sh.get('ic_se_hac', float('nan')):.4f}  | "
            f"{sh.get('spread_demeaned', float('nan'))*100:+6.2f}%  | "
            f"{t5.get('spread_demeaned', float('nan'))*100:+6.2f}%  | "
            f"{t5.get('top_auc', float('nan')):8.4f}"
        )

    if corrs:
        print("\nHeld-Out Pairwise Daily Rank Correlations:", corrs)

    if args.reference:
        ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
        print("\n=== PARITY CHECK vs. REFERENCE SLIDE METRICS ===")
        fids = sorted(df[fold_col].unique())
        if len(fids) == 5:
            print(f"{'Model':25s} | {'All IC (New vs Ref)':22s} | {'HO IC (New vs Ref)':22s} | {'Delta HO':9s}")
            print("-" * 88)
            for mkey, mlbl in present:
                if mkey not in ref["models"]:
                    continue
                na = summary["models"][mkey]["splits"].get("all_2022_2026", {}).get("ic_mean", float("nan"))
                ra = ref["models"][mkey]["splits"]["all_2022_2026"]["ic_mean"]
                nh = summary["models"][mkey]["splits"].get("heldout_2023_2025_2026", {}).get("ic_mean", float("nan"))
                rh = ref["models"][mkey]["splits"]["heldout_2023_2025_2026"]["ic_mean"]
                print(f"{mlbl:25s} | {na:+.4f} vs {ra:+.4f}     | {nh:+.4f} vs {rh:+.4f}     | {nh - rh:+.4f}")
        print("\nPer-Fold Rank IC (New vs Ref):")
        for fid in fids:
            print(f"  -- {fid} --")
            for mkey, mlbl in present:
                if mkey not in ref["models"] or fid not in ref["models"][mkey].get("by_fold", {}):
                    continue
                nf = summary["models"][mkey]["by_fold"][fid]["ic_mean"]
                rf = ref["models"][mkey]["by_fold"][fid]["ic_mean"]
                print(f"    {mlbl:25s} | {nf:+.4f} vs {rf:+.4f} (delta {nf - rf:+.4f})")

    if args.out:
        od = Path(args.out)
        od.mkdir(parents=True, exist_ok=True)
        (od / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (od / "tail_tiers_20_10_5.json").write_text(json.dumps(tail_out, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation JSONs to {od}")


if __name__ == "__main__":
    main()
