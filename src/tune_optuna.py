"""Pre-2022 Optuna TPE hyperparameter & step-budget search (validation-only, zero test leakage).

Evaluates candidate step budgets (`max_steps in {500, 1000, 2000, 4000}`), learning rate,
AdamW weight decay, and dropout strictly on Fold F22's chronological validation window
(2020-12-16 to 2021-12-15), with zero access to any 2022-2026 test session.

Usage:
    python -m src.tune_optuna --data data/qac388_union_panel.parquet --model tabm --trials 8
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch

from src.data import fit_and_apply_robust_standardizer, load_columns_f32, load_panel_index
from src.train_all import train_baseline_seed, train_bespoke_seed
from src.types import ModelSpec

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _mean_spearman_ic(scores: np.ndarray, y: np.ndarray, date_codes: np.ndarray) -> float:
    ics = []
    for dc in np.unique(date_codes):
        m = (date_codes == dc) & np.isfinite(scores) & np.isfinite(y)
        if m.sum() >= 25:
            ics.append(float(pd.Series(scores[m]).corr(pd.Series(y[m]), method="spearman")))
    return float(np.mean(ics)) if ics else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-2022 Optuna TPE validation search on the union panel.")
    ap.add_argument("--data", type=str, required=True, help="Path to qac388_union_panel.parquet")
    ap.add_argument("--specs", type=str, default="configs/fold_specs.json")
    ap.add_argument(
        "--model",
        type=str,
        default="tabm",
        choices=["basic_mlp", "tabm", "cluster_cnn_attention", "gru_set_attention"],
    )
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="results/optuna_repro.json")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    specs = json.loads(Path(args.specs).read_text(encoding="utf-8"))
    f22 = next(f for f in specs["folds"] if f["fold_id"] == "F22")
    mcfg = dict(specs["models"][args.model])
    fspec = mcfg["folds"]["F22"]
    cols = list(fspec["column_names"])

    pidx = load_panel_index(args.data)
    tr0, tr1 = f22["train_codes"]
    va0, va1 = f22["val_codes"]
    train_ds = [d for d, c in enumerate(pidx.uniq_dates) if tr0 <= c <= tr1 and (pidx.ends[d] - pidx.starts[d]) >= 8]
    val_ds = [d for d, c in enumerate(pidx.uniq_dates) if va0 <= c <= va1 and (pidx.ends[d] - pidx.starts[d]) >= 8]
    tr_r0, tr_r1 = int(pidx.starts[train_ds[0]]), int(pidx.ends[train_ds[-1]])
    va_r0, va_r1 = int(pidx.starts[val_ds[0]]), int(pidx.ends[val_ds[-1]])

    tgt_cols = ["demeaned_10d_return", "demeaned_5d_return", "demeaned_21d_return", "target_10d", "target_5d"]
    tgt_mat = load_columns_f32(args.data, tgt_cols)
    tgts_np = {c: tgt_mat[:, i] for i, c in enumerate(tgt_cols)}
    tgts_gpu = {c: torch.from_numpy(tgts_np[c].copy()).to(device) for c in tgt_cols}

    raw = load_columns_f32(args.data, cols)
    x_np, m_np = fit_and_apply_robust_standardizer(raw, tr_r0, tr_r1, clip_sigmas=float(mcfg["clip_sigmas"]))
    X_gpu = torch.from_numpy(x_np).to(device)
    M_gpu = torch.from_numpy(m_np).to(device)
    del raw, x_np, m_np

    bars_gpu = sec_ord_gpu = pos_gpu = None
    if bool(mcfg["raw_bars"]):
        bars_np = load_columns_f32(args.data, ["open", "high", "low", "close", "volume"])
        bars_gpu = torch.from_numpy(bars_np).to(device)
        sec_ord_gpu = torch.from_numpy(pidx.sec_ord).to(device)
        pos_gpu = torch.from_numpy(pidx.pos).to(device)
        del bars_np

    grps = {k: tuple(v) for k, v in (fspec.get("groups") or {}).items()} or None
    if args.model == "tabm":
        spec_targets = ("target_10d", "target_5d")
        y_prim, aux_map, mask_21d_from = tgts_gpu["target_10d"], {"target_5d": tgts_gpu["target_5d"]}, None
    elif args.model == "cluster_cnn_attention":
        spec_targets = ("target_10d",)
        y_prim, aux_map, mask_21d_from = tgts_gpu["demeaned_10d_return"], {}, None
    else:
        spec_targets = ("target_10d", "target_5d", "target_21d")
        y_prim = tgts_gpu["demeaned_10d_return"]
        aux_map = {"target_5d": tgts_gpu["demeaned_5d_return"], "target_21d": tgts_gpu["demeaned_21d_return"]}
        tail_m = int(mcfg.get("mask_21d_tail_sessions", 11))
        mask_21d_from = train_ds[-tail_m] if len(train_ds) > tail_m else train_ds[0]

    mspec = ModelSpec(
        n_columns=len(cols),
        column_names=tuple(cols),
        groups=grps,
        raw_bars=bool(mcfg["raw_bars"]),
        raw_bars_lookback=int(mcfg["raw_bars_lookback"]),
        targets=spec_targets,
    )
    va_codes = pidx.date_codes[va_r0:va_r1]
    y_val_eval = tgts_np["demeaned_10d_return"][va_r0:va_r1]
    tr_slices = [(int(pidx.starts[d]), int(pidx.ends[d])) for d in train_ds]
    va_slices = [(int(pidx.starts[d]), int(pidx.ends[d])) for d in val_ds]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
    # First 4 trials sweep step budget at reference defaults; remaining trials explore via TPE
    for st in (500, 1000, 2000, 4000):
        study.enqueue_trial({
            "max_steps": st,
            "lr": float(mcfg["lr"]),
            "weight_decay": float(mcfg["weight_decay"]),
            "dropout": float(mcfg["dropout"]),
        })

    def objective(trial: optuna.Trial) -> float:
        t0 = time.time()
        cfg_t = dict(mcfg)
        cfg_t["max_steps"] = trial.suggest_categorical("max_steps", [500, 1000, 2000, 4000])
        cfg_t["lr"] = trial.suggest_float("lr", 3e-4, 5e-3, log=True)
        cfg_t["weight_decay"] = trial.suggest_float("weight_decay", 2e-5, 1e-2, log=True)
        cfg_t["dropout"] = trial.suggest_float("dropout", 0.05, 0.30)

        if args.model == "basic_mlp":
            preds = train_baseline_seed("basic_mlp", cfg_t, len(cols), X_gpu, tgts_gpu["target_10d"], tr_slices, va_slices, va_r0, va_r1, 101, device)
        else:
            preds = train_bespoke_seed(
                args.model, cfg_t, mspec, X_gpu, M_gpu, y_prim, aux_map, mask_21d_from,
                pidx, train_ds, val_ds, va_r0, va_r1, bars_gpu, sec_ord_gpu, pos_gpu, 101, device,
            )
        ic = _mean_spearman_ic(preds, y_val_eval, va_codes)
        print(f"  trial {trial.number:2d} | steps={cfg_t['max_steps']:4d} lr={cfg_t['lr']:.5f} wd={cfg_t['weight_decay']:.5f} dp={cfg_t['dropout']:.2f} | val_IC={ic:+.4f} ({time.time()-t0:.1f}s)", flush=True)
        return ic

    study.optimize(objective, n_trials=args.trials)
    out = {
        "model": args.model,
        "validation_window": [f22["val_start"], f22["val_end"]],
        "best_val_ic": round(float(study.best_value), 5),
        "best_params": study.best_params,
        "trials": [
            {"trial": t.number, "val_ic": round(float(t.value), 5), **t.params}
            for t in study.trials
            if t.value is not None
        ],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Optuna results -> {args.out} (best val IC = {out['best_val_ic']:+.4f})")


if __name__ == "__main__":
    main()
