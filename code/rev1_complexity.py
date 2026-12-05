"""Revision-1: computational cost of forecasters and detectors (single thread).

Forecasters (Plant 2 hybrid, 15 min): parameters, memory, analytic FLOPs per forecast, measured inference time
per forecast (batch of the test set and single-sample latency), mean training time (from the main experiment).
Detectors (Nt = 8, Nr = 4, 24 symbols per packet): analytic real FLOPs per frame and measured run time per frame
(single transmission, and full simulation incl. HARQ at 0 dB).
Output: results/rev1/complexity_forecasters.csv, complexity_detectors.csv
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, pickle, time
from pathlib import Path
import numpy as np
import pandas as pd

import data, rbfnn, baselines as B, comms as C
import forecast_experiments as F

RES = Path(__file__).resolve().parents[1] / "results"; OUT = RES / "rev1"
try:
    import torch; torch.set_num_threads(1)
except ImportError:
    torch = None


def timeit(fn, reps=7):
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return float(np.median(t))


def forecasters():
    D = F.load_dataset("HYB-P2", 1)
    Xs, y, tr, va, te = D["Xs"], D["y"], D["tr"], D["va"], D["te"]
    d = Xs.shape[1]; S, Cc = D["S"], D["C"]; L, ch = S.shape[1], S.shape[2]
    runs = pd.read_csv(RES / "forecast_runs.csv"); runs = runs[(runs.dataset == "HYB-P2") & (runs.horizon == 1)]
    ttrain = runs.groupby("model").time_s.mean()
    rows = []

    def add(name, model_key, n_par, flops, f_batch, f_one, bytes_per=8):
        rows.append(dict(model=name, parameters=int(n_par), memory_kB=n_par * bytes_per / 1024, flops_per_forecast=float(flops),
                         infer_ms_per_forecast_batch=1e3 * timeit(f_batch) / len(te), infer_ms_single=1e3 * timeit(f_one, 25),
                         train_s=float(ttrain.get(model_key, np.nan))))

    r0 = pickle.load(open(RES / "runs" / "HYB-P2_h1_GWO-RBFNN_no_FW_s0.pkl", "rb"))[0]
    m = rbfnn.RBFNN(r0["K"], r0["rho"], r0["lam"], np.ones(d), seed=0).fit(Xs[tr], y[tr]); K = m.C.shape[0]
    add(f"GWO-RBFNN (K = {K})", "GWO-RBFNN (no FW)", K * d + K + K + 1, K * (3 * d + 1) + K * 15 + 2 * K,
        lambda: m.predict(Xs[te]), lambda: m.predict(Xs[te[:1]]))
    rd = B.fit_ridge(Xs[tr], y[tr], Xs[va], y[va])
    add("Ridge", "Ridge", d + 1, 2 * d, lambda: rd.predict(Xs[te]), lambda: rd.predict(Xs[te[:1]]))
    sv = B.fit_svr(Xs[tr], y[tr], Xs[va], y[va]); nsv = sv.support_vectors_.shape[0]
    add(f"SVR ({nsv} support vectors)", "SVR", nsv * (d + 1) + 1, nsv * (3 * d + 1) + nsv * 15 + 2 * nsv,
        lambda: sv.predict(Xs[te]), lambda: sv.predict(Xs[te[:1]]))
    gb = B.fit_gbm(Xs[tr], y[tr], Xs[va], y[va], seed=0)
    nodes = sum(len(p[0].nodes) for p in gb._predictors); depth = np.mean([p[0].nodes["depth"].max() for p in gb._predictors])
    add(f"GBM ({len(gb._predictors)} trees)", "GBM", nodes * 3, len(gb._predictors) * (depth + 1),
        lambda: gb.predict(Xs[te]), lambda: gb.predict(Xs[te[:1]]))
    for name, key, fit in [("ANN (64)", "ANN", B.fit_ann), ("DNN (128-64-32)", "DNN", B.fit_dnn)]:
        nn_ = fit(Xs[tr], y[tr], Xs[va], y[va], seed=0)
        npar = sum(w.size for w in nn_.coefs_) + sum(b.size for b in nn_.intercepts_)
        add(name, key, npar, 2 * sum(w.size for w in nn_.coefs_), lambda nn_=nn_: nn_.predict(Xs[te]), lambda nn_=nn_: nn_.predict(Xs[te[:1]]))
    for kind in ["RNN", "LSTM", "GRU", "CNN"]:
        sm = B.SeqModel(kind, seed=0, epochs=3).fit(S[tr], Cc[tr], y[tr], S[va], Cc[va], y[va])  # architecture only (timing)
        npar = sum(p.numel() for p in sm.net.parameters())
        hdim = 64; gates = {"RNN": 1, "LSTM": 4, "GRU": 3}.get(kind, 0)
        if kind == "CNN":
            fl = L * (2 * 3 * ch * 32 + 2 * 3 * 32 * 32) + 2 * (34 * 32 + 32)
        else:
            fl = L * (2 * gates * hdim * (ch + hdim) + 10 * gates * hdim) + 2 * (66 * 32 + 32)
        add(f"{kind}", kind, npar, fl, lambda sm=sm: sm.predict(S[te], Cc[te]), lambda sm=sm: sm.predict(S[te[:1]], Cc[te[:1]]), bytes_per=4)
    d_ = pd.DataFrame(rows); d_.to_csv(OUT / "complexity_forecasters.csv", index=False); return d_


def detectors():
    prm = json.load(open(RES / "gwo_rbf_detector.json"))["params"]
    nt, nr, n, M = C.NT, C.NR, C.NSYM, 2 ** C.NT
    cplx_mac = 8  # real FLOPs per complex multiply-accumulate
    fl = {
        "MMSE": cplx_mac * (nt * nt * nr + nt ** 3 / 3 + n * nt * nr + n * nt * nt),
        "MMSE-SIC": cplx_mac * sum(k * k * nr + k ** 3 + n * k * nr for k in range(nt, 0, -1)),
        "ML": cplx_mac * M * nt * nr + n * M * nr * 8 + n * M,
        "RBF": cplx_mac * M * nt * nr + n * M * nr * 8 + n * M * (15 + 2 * nt),
    }
    refine = cplx_mac * (nr * nt * (C.NP + n) + nt * nt * (C.NP + n) + nt ** 3)
    fl["GWO-RBF"] = (1 + prm["n_dd"]) * fl["RBF"] + prm["n_dd"] * refine
    pay = np.random.default_rng(1).integers(0, 2, (512, nt, C.NB)).astype(np.int8)
    rows = []
    for name, (meth, p) in {"MMSE": ("mmse", None), "MMSE-SIC": ("mmse_sic", None), "ML": ("ml", None),
                            "RBF": ("rbf", None), "GWO-RBF": ("gwo_rbf", prm)}.items():
        t1 = timeit(lambda: C.simulate(pay, 6, meth, "none", prm=p, seed=0), 3) / len(pay)
        row = dict(detector=name, flops_per_frame_single_round=fl[name], ms_per_frame_single_round=1e3 * t1,
                   memory_kB=(M * nr * 16 / 1024) if name in ("ML", "RBF", "GWO-RBF") else (nt * nr * 16 / 1024))
        if name in ("ML", "GWO-RBF"):
            for sch in ("cc", "nc"):
                row[f"ms_per_frame_{sch}_0dB"] = 1e3 * timeit(lambda: C.simulate(pay, 0, meth, sch, prm=p, seed=0), 3) / len(pay)
        rows.append(row)
    d_ = pd.DataFrame(rows); d_.to_csv(OUT / "complexity_detectors.csv", index=False); return d_


if __name__ == "__main__":
    with pd.option_context("display.width", 220):
        print(forecasters().round(4).to_string()); print(detectors().round(4).to_string())
