"""Revision-1 analyses of existing and new results (no new model training).

  seeds    : seed-level variability of the forecasters (mean, SD, 95 % CI, min, max, rank per seed)
  dm       : DM tests with 95 % CI of the loss differential and TOST equivalence (margin +/-2 % RMSE)
  ramp     : accuracy during ramp / high-variability periods and residual distributions
  leakage  : leakage audit (interpolated samples, training-only normalisation)
  linkseed : per-seed SNR thresholds (link PER = 1 %; end-to-end within 1 % of error-free)
Outputs in results/rev1/.
"""
import json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

import data
from metrics import dm_test, metrics

RES = Path(__file__).resolve().parents[1] / "results"; OUT = RES / "rev1"; OUT.mkdir(exist_ok=True)
DISP = {"GWO-RBFNN (no FW)": "GWO-RBFNN", "GWO-RBFNN": "GWO-RBFNN + FW", "RBFNN": "RBFNN (untuned)"}
REF = "GWO-RBFNN (no FW)"


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2: return (np.nan, np.nan)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def seeds():
    r = pd.read_csv(RES / "forecast_runs.csv"); r = r[r.dataset == "HYB-P2"]
    out = []
    for h, g in r.groupby("horizon"):
        # rank of every model within each seed index (deterministic models use their single run for every seed)
        piv = g.pivot_table(index="seed", columns="model", values="RMSE")
        for c in piv.columns:
            piv[c] = piv[c].fillna(piv[c].dropna().iloc[0]) if piv[c].notna().sum() == 1 else piv[c]
        ranks = piv.rank(axis=1)
        for m, gm in g.groupby("model"):
            lo, hi = ci95(gm.RMSE)
            out.append(dict(horizon=h, model=DISP.get(m, m), runs=len(gm), mean=gm.RMSE.mean(), sd=gm.RMSE.std(ddof=1) if len(gm) > 1 else 0.0,
                            ci_lo=lo, ci_hi=hi, best=gm.RMSE.min(), worst=gm.RMSE.max(),
                            rank_mean=ranks[m].mean(), rank_best=ranks[m].min(), rank_worst=ranks[m].max(),
                            MAE=gm.MAE.mean(), nRMSE=gm["nRMSE_%"].mean(), R2=gm.R2.mean(), MAPE=gm["MAPE_%"].mean(),
                            time_s=gm.time_s.mean()))
    d = pd.DataFrame(out); d.to_csv(OUT / "seed_variability.csv", index=False); return d


def dm_tost(y, p_ref, p_m, h, margin=0.02):
    """DM statistic/P plus 95 % CI of mean loss differential (HAC, HLN-corrected t) expressed as % of the
    reference MSE, and TOST equivalence P for |RMSE_m/RMSE_ref - 1| < margin (bounds on the MSE ratio)."""
    e1, e2 = (p_ref - y) ** 2, (p_m - y) ** 2
    d = e2 - e1; n = len(d); dbar = d.mean()
    gam = [np.sum((d[k:] - dbar) * (d[: n - k] - dbar)) / n for k in range(h)]
    se = np.sqrt((gam[0] + 2 * sum(gam[1:])) / n) / np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    tq = stats.t.ppf(0.975, n - 1); mse = e1.mean()
    stat, p = dm_test(y, p_ref, p_m, h=h)
    lo_b, hi_b = mse * ((1 - margin) ** 2 - 1), mse * ((1 + margin) ** 2 - 1)
    p_tost = max(stats.t.sf((dbar - lo_b) / se, n - 1), stats.t.sf((hi_b - dbar) / se, n - 1))
    return dict(DM=stat, P=p, diff_pct=100 * dbar / mse, ci_lo_pct=100 * (dbar - tq * se) / mse, ci_hi_pct=100 * (dbar + tq * se) / mse, P_TOST=p_tost)


def dm():
    out = []
    for h in (1, 4):
        P = pd.read_csv(RES / f"preds_HYB-P2_h{h}.csv")
        for m in [c for c in P.columns if c not in ("time", "actual", REF)]:
            out.append(dict(horizon=h, model=DISP.get(m, m), **dm_tost(P.actual.values, P[REF].values, P[m].values, h)))
    d = pd.DataFrame(out); d.to_csv(OUT / "dm_tost.csv", index=False); return d


def ramp():
    out, err = [], []
    for h in (1, 4):
        P = pd.read_csv(RES / f"preds_HYB-P2_h{h}.csv", parse_dates=["time"])
        y = P.actual.values
        dy = np.abs(y - P["Persistence"].values)  # |P(t+h) - P(t)|: the ramp the forecaster must anticipate
        ramp_m = dy >= np.quantile(dy, 0.9)
        hour = P.time.dt.hour + P.time.dt.minute / 60
        day = ((hour >= 6) & (hour < 18.5)).values
        rs = pd.Series(y).rolling(8, min_periods=4).std().values
        hv = rs >= np.nanquantile(rs, 0.75)
        for m in [c for c in P.columns if c not in ("time", "actual")]:
            p = P[m].values; e = p - y
            row = dict(horizon=h, model=DISP.get(m, m), RMSE_all=np.sqrt(np.mean(e ** 2)),
                       RMSE_ramp=np.sqrt(np.mean(e[ramp_m] ** 2)), MAE_ramp=np.mean(np.abs(e[ramp_m])),
                       RMSE_day=np.sqrt(np.mean(e[day] ** 2)), RMSE_highvar=np.sqrt(np.mean(e[hv] ** 2)),
                       n_ramp=int(ramp_m.sum()), n_highvar=int(hv.sum()))
            if m != REF:
                row["P_ramp"] = dm_test(y[ramp_m], P[REF].values[ramp_m], p[ramp_m], h=1)[1]  # non-contiguous subset: lag-0 variance
            out.append(row)
            err += [dict(horizon=h, model=DISP.get(m, m), error=v, ramp=bool(r)) for v, r in zip(e, ramp_m)]
    pd.DataFrame(out).to_csv(OUT / "ramp_eval.csv", index=False); pd.DataFrame(err).to_csv(OUT / "residuals.csv", index=False)
    return pd.DataFrame(out)


def leakage():
    """Audit: (1) samples whose target or inputs were filled by interpolation, per split; (2) test metrics with those
    samples removed; (3) normalisation by the training-period 99.9th percentile instead of the full record."""
    import forecast_experiments as F
    rows = []
    for plant in (2,):
        pv_raw = data.load_pv(plant); w_raw = data.load_wind()
        hyb = data.build_hybrid(plant)
        shift = pd.DateOffset(years=2)
        wwin = w_raw.loc[pv_raw.index.min() - shift: pv_raw.index.max() - shift].copy(); wwin.index = wwin.index + shift
        raw = pv_raw.join(wwin, how="left")
        filled = raw[data.SENSORS].isna() & hyb[data.SENSORS].notna()  # values created by interpolation or night-zero fill
        night0 = filled & hyb.night.values[:, None]
        interp = filled & ~night0
        for h in (1, 4):
            D = F.load_dataset(f"HYB-P{plant}", h)
            idx = D["X"].index; tr, va, te = D["tr"], D["va"], D["te"]
            origin = idx - pd.Timedelta(minutes=15 * h)
            tgt_interp = interp[["pv_ac", "w_p"]].any(axis=1).reindex(idx).fillna(False).values
            win = interp.any(axis=1).astype(int).rolling(16, min_periods=1).max().reindex(origin).fillna(0).values.astype(bool)
            for nm, ii in [("train", tr), ("validation", va), ("test", te)]:
                rows.append(dict(plant=plant, horizon=h, split=nm, n=len(ii), target_interpolated=int(tgt_interp[ii].sum()),
                                 inputs_interpolated=int(win[ii].sum())))
            P = pd.read_csv(RES / f"preds_HYB-P{plant}_h{h}.csv")
            keep = ~(tgt_interp[te] | win[te])
            cap_full = pv_raw.attrs["cap_kw"]
            pv_tr = (pv_raw.pv_ac * cap_full).loc[: idx[tr[-1]]]
            cap_tr = pv_tr.quantile(0.999)
            for m in ["GWO-RBFNN (no FW)", "LSTM", "GRU", "SVR", "Persistence"]:
                a = metrics(P.actual.values, P[m].values)["RMSE"]; b = metrics(P.actual.values[keep], P[m].values[keep])["RMSE"]
                rows.append(dict(plant=plant, horizon=h, split="test-metric", model=DISP.get(m, m), RMSE_all=a, RMSE_clean_only=b,
                                 n_kept=int(keep.sum()), cap_full_kW=cap_full, cap_train_kW=cap_tr))
    d = pd.DataFrame(rows); d.to_csv(OUT / "leakage_audit.csv", index=False); return d


def _thr(snr, val, target):
    """Smallest SNR at which `val` falls to <= target (log-linear interpolation between grid points)."""
    snr, val = np.asarray(snr), np.asarray(val)
    for i in range(len(snr)):
        if val[i] <= target:
            if i == 0: return snr[0]
            v0, v1 = np.log10(max(val[i - 1], 1e-9)), np.log10(max(val[i], 1e-9))
            return snr[i - 1] + (np.log10(target) - v0) / (v1 - v0) * (snr[i] - snr[i - 1])
    return np.nan


def linkseed():
    L = pd.read_csv(RES / "link_vs_snr.csv"); out = []
    for (m, s, sd), g in L.groupby(["method", "scheme", "seed"]):
        g = g.sort_values("snr_db")
        out.append(dict(kind="link PER=1%", method=m, scheme=s, seed=sd, threshold_dB=_thr(g.snr_db, g.PER, 0.01)))
    E = pd.read_csv(RES / "e2e.csv"); E = E[(E.model == "GWO-RBFNN") & (E.horizon == 1)]
    ref = E[E.method == "ideal"].RMSE.iloc[0]
    for (m, s, sd), g in E[E.method != "ideal"].groupby(["method", "scheme", "seed"]):
        g = g.sort_values("snr_db"); ok = g.RMSE.values <= 1.005 * ref
        thr = next((v for v, o, rest in zip(g.snr_db, ok, [ok[i:].all() for i in range(len(ok))]) if rest), np.nan)
        out.append(dict(kind="e2e within 0.5%", method=m, scheme=s, seed=sd, threshold_dB=thr))
    d = pd.DataFrame(out); d.to_csv(OUT / "threshold_seeds.csv", index=False)
    return d.groupby(["kind", "method", "scheme"]).threshold_dB.agg(["mean", "std", "min", "max"])


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["seeds", "dm", "ramp", "leakage", "linkseed"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        for p in parts:
            print(f"==== {p}"); print(globals()[p]().round(4).to_string())
