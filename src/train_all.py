"""One-command full 5-fold pure-PyTorch training & matched prediction export.

Reproduces all 6 base models + the 3-model equal-weight neural ensemble directly from
`qac388_union_panel.parquet` and `configs/fold_specs.json`:
  1. momentum_12_1             (causal 12-1m price momentum)
  2. linear_10d                (PyTorch nn.Linear, 3 seeds/fold)
  3. basic_mlp_10d             (PyTorch 32/16/8 MLP, 3 seeds/fold)
  4. tabm_10d                  (Age-Banded 16-member BatchEnsemble TabM, 3 seeds/fold)
  5. cluster_cnn_attention_10d (1D-CNN + Top-24 Co-Movement Cluster Attention, 3/5 seeds/fold)
  6. gru_set_attention_10d     (GRU + 16 Latent Factor Set Attention, 3/5 seeds/fold)
  7. neural_ensemble_10d       (1/3 equal-weight daily percentile rank average)

Usage:
    python -m src.train_all --data data/qac388_union_panel.parquet --out results/repro_run
    python -m src.train_all --data data/qac388_union_panel.parquet --out results/f25_check --folds F25
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from src.data import (
    PanelIndex,
    fit_and_apply_robust_standardizer,
    load_columns_f32,
    load_panel_index,
    normalise_windows_gpu,
)
from src.models import (
    AgeBandTabM,
    BasicMLP,
    ClusterCNNAttentionNet,
    GRUSetAttentionNet,
    LinearRanker,
)
from src.types import CrossSectionBatch, ModelSpec

WARMUP_FRAC = 0.05
SESSIONS_PER_YEAR = 252.0


def pct_rank(vals: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float64)
    ok = np.isfinite(vals)
    n = int(ok.sum())
    if n == 0:
        return out
    out[ok] = (rankdata(vals[ok], method="average") - 0.5) / float(n)
    return out


@torch.no_grad()
def gpu_spearman(s: torch.Tensor, y: torch.Tensor) -> float | None:
    ok = torch.isfinite(s) & torch.isfinite(y)
    if int(ok.sum().item()) < 10:
        return None
    sv = s[ok].float()
    yv = y[ok].float()
    rs = torch.argsort(torch.argsort(sv)).float()
    ry = torch.argsort(torch.argsort(yv)).float()
    rs = rs - rs.mean()
    ry = ry - ry.mean()
    den = torch.sqrt((rs * rs).sum() * (ry * ry).sum()).clamp_min(1e-12)
    return float(((rs * ry).sum() / den).item())


def lr_factor(step: int, total: int) -> float:
    warm = max(1, int(round(WARMUP_FRAC * total)))
    if step < warm:
        return float(step + 1) / float(warm)
    frac = min(1.0, float(step - warm + 1) / float(max(1, total - warm)))
    return 0.5 * (1.0 + math.cos(math.pi * frac))


def checkpoint_steps(total: int, k: int) -> set[int]:
    k = max(1, min(int(k), int(total)))
    every = max(1, int(total) // (4 * k))
    return {int(total) - j * every for j in range(k) if int(total) - j * every >= 1}


def recency_weights(n_train: int, half_life_years: float | None) -> np.ndarray:
    if half_life_years is None or n_train <= 0:
        return np.ones(max(0, n_train), dtype=np.float64)
    age = (n_train - 1) - np.arange(n_train, dtype=np.float64)
    w = 0.5 ** (age / (float(half_life_years) * SESSIONS_PER_YEAR))
    return w / w.mean()


def train_baseline_seed(
    model_key: str,
    cfg: dict,
    d_in: int,
    X_gpu: torch.Tensor,
    y_gpu: torch.Tensor,
    train_slices: list[tuple[int, int]],
    val_slices: list[tuple[int, int]],
    te_r0: int,
    te_r1: int,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    """Train Linear or Basic MLP with exact best-val-IC checkpointing (every 50 steps)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    spec = ModelSpec(n_columns=d_in, column_names=tuple(f"f{i}" for i in range(d_in)), targets=("target_10d",))
    if model_key == "linear":
        model = LinearRanker(spec).to(device)
    else:
        model = BasicMLP(spec, hidden_dims=tuple(cfg["hidden"]), dropout=float(cfg["dropout"])).to(device)

    max_steps = int(cfg["max_steps"])
    dps = int(cfg["dates_per_step"])
    eval_every = int(cfg["eval_every"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    warmup = max(1, max_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: float(st + 1) / warmup if st < warmup else 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, max_steps - warmup))),
    )

    n_train = len(train_slices)
    best_ic = -1e9
    best_state = None

    for step in range(1, max_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        picked = rng.integers(0, n_train, size=dps)
        for pi in picked:
            s, e = train_slices[int(pi)]
            batch = CrossSectionBatch(x=X_gpu[s:e], target=y_gpu[s:e])
            sc = model(batch)
            ok = torch.isfinite(batch.target) & torch.isfinite(sc)
            if int(ok.sum()) >= 2:
                loss = ((sc[ok] - batch.target[ok]) ** 2).mean() / float(dps)
                loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
        opt.step()
        sched.step()

        if step == 1 or step % eval_every == 0 or step == max_steps:
            model.eval()
            ics = []
            with torch.no_grad():
                for s, e in val_slices:
                    sc = model(CrossSectionBatch(x=X_gpu[s:e]))
                    r = gpu_spearman(sc, y_gpu[s:e])
                    if r is not None:
                        ics.append(r)
            mean_ic = float(np.mean(ics)) if ics else 0.0
            if mean_ic > best_ic:
                best_ic = mean_ic
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(te_r0, te_r1, 32768):
            e = min(te_r1, s + 32768)
            outs.append(model(CrossSectionBatch(x=X_gpu[s:e])).float().cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


def train_bespoke_seed(
    model_key: str,
    cfg: dict,
    spec: ModelSpec,
    X_gpu: torch.Tensor,
    M_gpu: torch.Tensor,
    y_primary: torch.Tensor,
    aux_map: dict[str, torch.Tensor],
    mask_21d_from_d: int | None,
    pidx: PanelIndex,
    train_ds: list[int],
    test_ds: list[int],
    te_r0: int,
    te_r1: int,
    bars_gpu: torch.Tensor | None,
    sec_ord_gpu: torch.Tensor | None,
    pos_gpu: torch.Tensor | None,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    """Train Age-Banded TabM, 1D-CNN Cluster Attention, or GRU Set Attention with exact recipe."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    if model_key == "tabm":
        model = AgeBandTabM(spec, dropout=float(cfg["dropout"])).to(device)
    elif model_key == "cluster_cnn_attention":
        model = ClusterCNNAttentionNet(spec, dropout=float(cfg["dropout"])).to(device)
    elif model_key == "gru_set_attention":
        model = GRUSetAttentionNet(spec, dropout=float(cfg["dropout"])).to(device)
    else:
        raise ValueError(f"Unknown model {model_key}")

    max_steps = int(cfg["max_steps"])
    dps = min(int(cfg["dates_per_step"]), len(train_ds))
    k_avg = int(cfg["checkpoint_average_last_k"])
    ck_steps = checkpoint_steps(max_steps, k_avg)
    w_date = recency_weights(len(train_ds), cfg.get("recency_half_life_years"))
    use_bars = bool(spec.raw_bars) and int(spec.raw_bars_lookback) > 0
    lb = int(spec.raw_bars_lookback)

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    base_lr = float(cfg["lr"])
    grad_clip = float(cfg["grad_clip"])

    # Precompute valid-target row masks per train day once on CPU (avoids GPU-CPU sync per step)
    y_prim_fin = torch.isfinite(y_primary)
    y_prim_fin_cpu = y_prim_fin.cpu().numpy()
    day_has_target = {d: bool(y_prim_fin_cpu[int(pidx.starts[d]) : int(pidx.ends[d])].any()) for d in train_ds}

    def make_batch(d_idx: int, with_target: bool) -> CrossSectionBatch | None:
        s, e = int(pidx.starts[d_idx]), int(pidx.ends[d_idx])
        if not with_target:
            bars_t, bars_m = None, None
            if use_bars:
                bars_t, bars_m = normalise_windows_gpu(pos_gpu, bars_gpu, sec_ord_gpu, d_idx, s, e, lb)
            return CrossSectionBatch(x=X_gpu[s:e], mask=M_gpu[s:e], bars=bars_t, bars_mask=bars_m)

        if not day_has_target.get(d_idx, True):
            return None
        yp = y_primary[s:e]
        keep = y_prim_fin[s:e]
        bars_t, bars_m = None, None
        if use_bars:
            bars_t, bars_m = normalise_windows_gpu(pos_gpu, bars_gpu, sec_ord_gpu, d_idx, s, e, lb)
            bars_t = bars_t[keep]
            bars_m = bars_m[keep]
        aux_t = {}
        aux_m = {}
        for k_aux, y_arr in aux_map.items():
            yv = y_arr[s:e][keep]
            if k_aux == "target_21d" and mask_21d_from_d is not None and d_idx >= mask_21d_from_d:
                aux_t[k_aux] = torch.zeros_like(yv)
                aux_m[k_aux] = torch.ones_like(yv, dtype=torch.bool)
            else:
                am = ~torch.isfinite(yv)
                aux_t[k_aux] = torch.where(am, torch.zeros_like(yv), yv)
                aux_m[k_aux] = am
        return CrossSectionBatch(
            x=X_gpu[s:e][keep],
            mask=M_gpu[s:e][keep],
            bars=bars_t,
            bars_mask=bars_m,
            target=yp[keep],
            aux_targets=aux_t or None,
            aux_target_masks=aux_m or None,
        )

    avg_state: dict[str, torch.Tensor] | None = None
    n_avg = 0
    model.train()

    for step in range(max_steps):
        f = lr_factor(step, max_steps)
        for g in opt.param_groups:
            g["lr"] = base_lr * f
        pick = rng.choice(len(train_ds), size=dps, replace=False)
        opt.zero_grad(set_to_none=True)
        for pi in pick:
            d_idx = train_ds[int(pi)]
            w = float(w_date[int(pi)])
            batch = make_batch(d_idx, with_target=True)
            if batch is None:
                continue
            scores = model(batch)
            loss = model.compute_loss(scores, batch)
            (loss * w / float(dps)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        if (step + 1) in ck_steps:
            st = {k: v.detach().clone().to(torch.float64) for k, v in model.state_dict().items() if torch.is_floating_point(v)}
            if avg_state is None:
                avg_state = st
            else:
                for k, v in st.items():
                    avg_state[k] += v
            n_avg += 1

    if avg_state is not None and n_avg > 0:
        sd = model.state_dict()
        for k, v in avg_state.items():
            sd[k] = (v / float(n_avg)).to(dtype=sd[k].dtype)
        model.load_state_dict(sd)

    model.eval()
    preds = np.full(te_r1 - te_r0, np.nan, dtype=np.float32)
    with torch.no_grad():
        for d_idx in test_ds:
            s, e = int(pidx.starts[d_idx]), int(pidx.ends[d_idx])
            batch = make_batch(d_idx, with_target=False)
            preds[s - te_r0 : e - te_r0] = model(batch).float().cpu().numpy()
    return preds


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce all QAC 388 models end-to-end on the union panel.")
    ap.add_argument("--data", type=str, required=True, help="Path to qac388_union_panel.parquet")
    ap.add_argument("--specs", type=str, default="configs/fold_specs.json", help="Path to fold_specs.json")
    ap.add_argument("--out", type=str, default="results/repro_run", help="Output directory")
    ap.add_argument("--folds", nargs="+", default=["F22", "F23", "F24", "F25", "F26"], help="Folds to run")
    ap.add_argument(
        "--models",
        nargs="+",
        default=["linear", "basic_mlp", "tabm", "cluster_cnn_attention", "gru_set_attention"],
        help="Models to train",
    )
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t_global = time.time()
    device = torch.device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = json.loads(Path(args.specs).read_text(encoding="utf-8"))

    print(f"Device: {device} | Data: {args.data} | Folds: {args.folds} | Models: {args.models}", flush=True)
    pidx = load_panel_index(args.data)
    print(f"Indexed {pidx.n_rows:,} rows across {len(pidx.uniq_dates):,} trading days ({time.time()-t_global:.1f}s)", flush=True)

    # Load shared target & OHLCV arrays once
    tgt_cols = ["momentum_12_1", "raw_10d_return", "demeaned_10d_return", "demeaned_5d_return", "demeaned_21d_return", "target_10d", "target_5d"]
    tgt_mat = load_columns_f32(args.data, tgt_cols)
    tgts_np = {c: tgt_mat[:, i] for i, c in enumerate(tgt_cols)}
    del tgt_mat

    tgts_gpu = {c: torch.from_numpy(tgts_np[c].copy()).to(device) for c in tgt_cols if c != "momentum_12_1"}

    need_bars = any(m in args.models for m in ("cluster_cnn_attention", "gru_set_attention"))
    bars_gpu = sec_ord_gpu = pos_gpu = None
    if need_bars:
        bars_np = load_columns_f32(args.data, ["open", "high", "low", "close", "volume"])
        bars_gpu = torch.from_numpy(bars_np).to(device)
        sec_ord_gpu = torch.from_numpy(pidx.sec_ord).to(device)
        pos_gpu = torch.from_numpy(pidx.pos).to(device)
        del bars_np

    code_to_d = {int(c): d for d, c in enumerate(pidx.uniq_dates)}
    fold_list = [f for f in specs["folds"] if f["fold_id"] in args.folds]

    model_name_map = {
        "linear": "linear_10d",
        "basic_mlp": "basic_mlp_10d",
        "tabm": "tabm_10d",
        "cluster_cnn_attention": "cluster_cnn_attention_10d",
        "gru_set_attention": "gru_set_attention_10d",
    }

    fold_dfs = []
    for f in fold_list:
        fid = f["fold_id"]
        tr0, tr1 = f["train_codes"]
        va0, va1 = f["val_codes"]
        te0, te1 = f["test_codes"]
        train_ds = [d for d, c in enumerate(pidx.uniq_dates) if tr0 <= c <= tr1 and (pidx.ends[d] - pidx.starts[d]) >= 8]
        val_ds = [d for d, c in enumerate(pidx.uniq_dates) if va0 <= c <= va1 and (pidx.ends[d] - pidx.starts[d]) >= 8]
        test_ds = [d for d, c in enumerate(pidx.uniq_dates) if te0 <= c <= te1]

        tr_r0, tr_r1 = int(pidx.starts[train_ds[0]]), int(pidx.ends[train_ds[-1]])
        te_r0, te_r1 = int(pidx.starts[test_ds[0]]), int(pidx.ends[test_ds[-1]])
        n_te = te_r1 - te_r0
        print(f"\n=== Fold {fid} ({f['year']}, {f['role']}) | train={len(train_ds)}d val={len(val_ds)}d test={len(test_ds)}d ({n_te:,} rows) ===", flush=True)

        fold_scores: dict[str, np.ndarray] = {"momentum_12_1": tgts_np["momentum_12_1"][te_r0:te_r1].copy()}
        te_codes = pidx.date_codes[te_r0:te_r1]

        # Cache linear/mlp standardized matrix since both share exact 144 cols
        lm_cache = None

        for mkey in args.models:
            t_m = time.time()
            mcfg = specs["models"][mkey]
            fspec = mcfg["folds"][fid]
            cols = list(fspec["column_names"])
            seeds = [int(s) for s in fspec["seeds"]]
            out_key = model_name_map[mkey]

            if mkey in ("linear", "basic_mlp"):
                if lm_cache is None:
                    raw = load_columns_f32(args.data, cols)
                    x_np, _ = fit_and_apply_robust_standardizer(raw, tr_r0, tr_r1, clip_sigmas=float(mcfg["clip_sigmas"]))
                    lm_cache = torch.from_numpy(x_np).to(device)
                    del raw, x_np
                tr_slices = [(int(pidx.starts[d]), int(pidx.ends[d])) for d in train_ds]
                va_slices = [(int(pidx.starts[d]), int(pidx.ends[d])) for d in val_ds]
                seed_preds = []
                for sd in seeds:
                    p = train_baseline_seed(mkey, mcfg, len(cols), lm_cache, tgts_gpu["target_10d"], tr_slices, va_slices, te_r0, te_r1, sd, device)
                    seed_preds.append(p)
            else:
                raw = load_columns_f32(args.data, cols)
                x_np, m_np = fit_and_apply_robust_standardizer(raw, tr_r0, tr_r1, clip_sigmas=float(mcfg["clip_sigmas"]))
                X_gpu = torch.from_numpy(x_np).to(device)
                M_gpu = torch.from_numpy(m_np).to(device)
                del raw, x_np, m_np

                grps = {k: tuple(v) for k, v in (fspec.get("groups") or {}).items()} or None
                if mkey == "tabm":
                    spec_targets = ("target_10d", "target_5d")
                    y_prim = tgts_gpu["target_10d"]
                    aux_map = {"target_5d": tgts_gpu["target_5d"]}
                    mask_21d_from = None
                elif mkey == "cluster_cnn_attention":
                    spec_targets = ("target_10d",)
                    y_prim = tgts_gpu["demeaned_10d_return"]
                    aux_map = {}
                    mask_21d_from = None
                else:  # gru_set_attention
                    spec_targets = ("target_10d", "target_5d", "target_21d")
                    y_prim = tgts_gpu["demeaned_10d_return"]
                    aux_map = {
                        "target_5d": tgts_gpu["demeaned_5d_return"],
                        "target_21d": tgts_gpu["demeaned_21d_return"],
                    }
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
                seed_preds = []
                for si, sd in enumerate(seeds, 1):
                    t_s = time.time()
                    p = train_bespoke_seed(
                        mkey, mcfg, mspec, X_gpu, M_gpu, y_prim, aux_map, mask_21d_from,
                        pidx, train_ds, test_ds, te_r0, te_r1, bars_gpu, sec_ord_gpu, pos_gpu, sd, device,
                    )
                    seed_preds.append(p)
                    print(f"    {out_key} {fid} seed {si}/{len(seeds)} ({sd}) done in {time.time()-t_s:.1f}s", flush=True)
                del X_gpu, M_gpu
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Save raw seed predictions and compute per-day equal-rank average across seeds
            mdir = out_dir / "seeds" / out_key / fid
            mdir.mkdir(parents=True, exist_ok=True)
            for sd, sp in zip(seeds, seed_preds):
                sp.tofile(mdir / f"seed{sd}.f32")

            stacked = np.vstack(seed_preds)  # [n_seeds, n_te]
            ranked = np.full_like(stacked, np.nan, dtype=np.float64)
            for dc in np.unique(te_codes):
                dm = te_codes == dc
                for si in range(stacked.shape[0]):
                    ranked[si, dm] = pct_rank(stacked[si, dm])
            avg_score = np.nanmean(ranked, axis=0).astype(np.float32)
            fold_scores[out_key] = avg_score

            # Quick diagnostic test IC on demeaned_10d_return
            y_eval = tgts_np["demeaned_10d_return"][te_r0:te_r1]
            ics = []
            for dc in np.unique(te_codes):
                m = (te_codes == dc) & np.isfinite(avg_score) & np.isfinite(y_eval)
                if m.sum() >= 25:
                    ics.append(float(pd.Series(avg_score[m]).corr(pd.Series(y_eval[m]), method="spearman")))
            print(f"  [{out_key:26s}] seeds={len(seeds)} wall={time.time()-t_m:5.1f}s fold_test_IC={np.mean(ics):+.4f}", flush=True)

        if lm_cache is not None:
            del lm_cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Assemble matched fold DataFrame
        df_f = pd.DataFrame({
            "fold_id": fid,
            "year": f["year"],
            "role": f["role"],
            "date": pidx.dates[te_r0:te_r1],
            "date_code": te_codes,
            "ticker": pidx.tickers[te_r0:te_r1],
            "demeaned_10d_return": tgts_np["demeaned_10d_return"][te_r0:te_r1],
            "raw_10d_return": tgts_np["raw_10d_return"][te_r0:te_r1],
        })
        for k_s, arr in fold_scores.items():
            df_f[f"score_{k_s}"] = arr

        # 3-Model Equal-Weight Neural Ensemble (1/3 daily percentile rank average)
        ens_cols = ["score_tabm_10d", "score_cluster_cnn_attention_10d", "score_gru_set_attention_10d"]
        if all(c in df_f.columns for c in ens_cols):
            ens_arr = np.full(len(df_f), np.nan, dtype=np.float32)
            for dc in np.unique(te_codes):
                dm = te_codes == dc
                r_sum = np.zeros(int(dm.sum()), dtype=np.float64)
                for ec in ens_cols:
                    r_sum += pct_rank(df_f.loc[dm, ec].to_numpy(dtype=np.float64))
                ens_arr[dm] = (r_sum / 3.0).astype(np.float32)
            df_f["score_neural_ensemble_10d"] = ens_arr

        # Keep exact matched rows where all available models & targets are finite
        req_cols = ["demeaned_10d_return", "raw_10d_return"] + [c for c in df_f.columns if c.startswith("score_")]
        ok = np.ones(len(df_f), dtype=bool)
        for c in req_cols:
            ok &= np.isfinite(df_f[c].to_numpy(dtype=np.float64))
        df_f = df_f.loc[ok].reset_index(drop=True)
        fold_dfs.append(df_f)

    full_df = pd.concat(fold_dfs, ignore_index=True)
    pred_path = out_dir / "predictions_matched_2022_2026.parquet"
    full_df.to_parquet(pred_path, index=False, compression="zstd")
    print(f"\nALL DONE in {time.time()-t_global:.1f}s | Saved {len(full_df):,} matched rows -> {pred_path}", flush=True)


if __name__ == "__main__":
    main()
