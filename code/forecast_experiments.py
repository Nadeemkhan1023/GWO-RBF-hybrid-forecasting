"""Forecasting experiments: proposed GWO-RBFNN vs. metaheuristic and learning baselines.

Usage:  python forecast_experiments.py [--seeds 10] [--agents 20] [--iters 40] [--datasets HYB-P2 HYB-P1 WIND-T1]
Outputs (../results):
  forecast_runs.csv            one row per (dataset, horizon, model, seed) with test metrics
  curves.csv                   convergence curves of the optimisers (validation RMSE per iteration)
  preds_<ds>_h<h>.csv          test predictions (seed 0) of every model
  gwo_rbfnn_<ds>_h<h>.json     tuned hyper-parameters of the proposed model (seed 0)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import pickle
import data, rbfnn, metaheuristics as mh
from metrics import metrics

OUT = Path(__file__).resolve().parents[1] / "results"; OUT.mkdir(exist_ok=True)


def load_dataset(name, horizon):
    import baselines as B
    if name.startswith("HYB"):
        df = data.build_hybrid(int(name[-1])); target = "hyb"
    elif name == "WIND-T1":
        df = data.fill_short_gaps(data.load_wind()); target = "w_p"
    else:
        raise ValueError(name)
    X, y = data.make_features(df, horizon=horizon, target=target)
    S, C = B.make_sequences(df, X.index, horizon, target=target)
    ok = ~np.isnan(S).any(axis=(1, 2))
    X, y, S, C = X[ok], y[ok], S[ok], C[ok]
    tr, va, te = data.split_chrono(len(y))
    sc = data.MinMax().fit(X.values[tr])
    return dict(df=df, X=X, Xs=sc.transform(X.values), y=y.values, S=S, C=C, tr=tr, va=va, te=te,
                feat=list(X.columns), scaler=sc, target=target)


CKPT = OUT / "runs"; CKPT.mkdir(exist_ok=True)
SEQUENCE = ["RNN", "LSTM", "GRU", "CNN"]
TABULAR = ["Ridge", "SVR", "GBM", "ANN", "DNN"]


def ckpt_path(ds, h, model, seed):
    return CKPT / f"{ds}_h{h}_{model.replace(' ', '_').replace('(', '').replace(')', '')}_s{seed}.pkl"


def run_task(ds, h, model, seed, budget):
    """Run one experiment and checkpoint it to disk (skipped if the checkpoint exists)."""
    cp = ckpt_path(ds, h, model, seed)
    if cp.exists():
        return str(cp)
    out = _run_task(ds, h, model, seed, budget)
    with open(cp.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(out, fh)
    cp.with_suffix(".tmp").replace(cp)
    return str(cp)


def _run_task(ds, h, model, seed, budget):
    D = load_dataset(ds, h)
    Xs, y, tr, va, te = D["Xs"], D["y"], D["tr"], D["va"], D["te"]
    t0 = time.time(); curve = None; extra = {}
    if model == "Persistence":
        p = D["X"].values[te, 0]
    elif model in TABULAR:
        import baselines as B
        m = B.TABULAR[model](Xs[tr], y[tr], Xs[va], y[va], seed=seed); p = m.predict(Xs[te])
    elif model in SEQUENCE:
        import baselines as B
        m = B.SeqModel(model, seed=seed).fit(D["S"][tr], D["C"][tr], y[tr], D["S"][va], D["C"][va], y[va])
        p = m.predict(D["S"][te], D["C"][te])
    elif model == "RBFNN":
        p = rbfnn.heuristic_rbfnn(Xs[tr], y[tr], seed=seed).predict(Xs[te])
    else:  # "<OPT>-RBFNN" or "GWO-RBFNN (no FW)"
        opt = model.split("-")[0]; fw = "no FW" not in model
        nf = Xs.shape[1]; Dm = rbfnn.dim(nf, fw)
        f = rbfnn.make_fitness(Xs[tr], y[tr], Xs[va], y[va], feature_weights=fw, seed=seed)
        best, bf, curve = mh.OPTIMISERS[opt](f, np.zeros(Dm), np.ones(Dm), n_agents=budget[0], n_iter=budget[1], seed=seed)
        prm = rbfnn.decode(best if fw else np.r_[best, np.ones(nf)], nf)
        p = rbfnn.RBFNN(**prm, seed=seed).fit(Xs[tr], y[tr]).predict(Xs[te])
        extra = dict(K=prm["n_centers"], rho=prm["rho"], lam=prm["lam"], val_rmse=bf)
        if model == "GWO-RBFNN" and seed == 0:
            json.dump(dict(dataset=ds, horizon=h, theta=best.tolist(), K=prm["n_centers"], rho=prm["rho"], lam=prm["lam"],
                           feat_w=dict(zip(D["feat"], prm["feat_w"].round(4).tolist())), val_rmse=bf),
                      open(OUT / f"gwo_rbfnn_{ds}_h{h}.json", "w"), indent=1)
    p = np.clip(p, 0, None)
    r = dict(dataset=ds, horizon=h, model=model, seed=seed, time_s=time.time() - t0, **metrics(y[te], p), **extra)
    return r, (p if seed == 0 else None), curve, D["X"].index[te], y[te]


DETERMINISTIC = {"Persistence", "Ridge", "SVR"}
MODELS_MAIN = ["Persistence", "Ridge", "SVR", "GBM", "ANN", "DNN", "RNN", "LSTM", "GRU", "CNN", "RBFNN",
               "RS-RBFNN", "PSO-RBFNN", "WOA-RBFNN", "GWO-RBFNN", "GWO-RBFNN (no FW)"]
MODELS_SECONDARY = ["Persistence", "Ridge", "GBM", "ANN", "DNN", "LSTM", "GRU", "CNN", "RBFNN", "PSO-RBFNN", "WOA-RBFNN", "GWO-RBFNN", "GWO-RBFNN (no FW)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--agents", type=int, default=20)
    ap.add_argument("--iters", type=int, default=40); ap.add_argument("--horizons", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--datasets", nargs="+", default=["HYB-P2", "HYB-P1", "WIND-T1"])
    ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tasks = []
    for ds in a.datasets:
        models = MODELS_MAIN if ds == "HYB-P2" else MODELS_SECONDARY
        seeds = a.seeds if ds == "HYB-P2" else max(3, a.seeds // 2)
        for h in a.horizons:
            for m in models:
                for s in ([0] if m in DETERMINISTIC else range(seeds)):
                    tasks.append((ds, h, m, s))
    # Longest tasks first for better load balancing
    tasks.sort(key=lambda t: (t[0] != "WIND-T1", "RBFNN" not in t[2] or t[2] == "RBFNN"))
    print(f"{len(tasks)} tasks on {a.jobs} workers", flush=True)
    paths = Parallel(n_jobs=a.jobs, verbose=10)(delayed(run_task)(*t, (a.agents, a.iters)) for t in tasks)
    rows, curves, preds = [], [], {}
    for path in paths:
        with open(path, "rb") as fh:
            r, p, c, idx, yte = pickle.load(fh)
        rows.append(r)
        if c is not None:
            curves += [dict(dataset=r["dataset"], horizon=r["horizon"], model=r["model"], seed=r["seed"], iter=i + 1, val_rmse=v) for i, v in enumerate(c)]
        if p is not None:
            k = (r["dataset"], r["horizon"])
            preds.setdefault(k, pd.DataFrame({"time": idx, "actual": yte}))[r["model"]] = p
    pd.DataFrame(rows).to_csv(OUT / f"forecast_runs{a.tag}.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / f"curves{a.tag}.csv", index=False)
    for (ds, h), d in preds.items():
        d.to_csv(OUT / f"preds_{ds}_h{h}{a.tag}.csv", index=False)
    summ = pd.DataFrame(rows).groupby(["dataset", "horizon", "model"])[["MAE", "RMSE", "nRMSE_%", "MAPE_%", "R2"]].agg(["mean", "std"])
    summ.to_csv(OUT / f"forecast_summary{a.tag}.csv")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(pd.DataFrame(rows).groupby(["dataset", "horizon", "model"])[["MAE", "RMSE", "MAPE_%", "R2"]].mean().round(4))


if __name__ == "__main__":
    main()
