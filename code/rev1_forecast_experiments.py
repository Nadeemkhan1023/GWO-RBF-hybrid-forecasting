"""Revision-1 forecasting experiments (reviewer/editor requests). Each task is checkpointed in results/rev1/fc_ckpt/.

  opt3   : all optimisers in the same 3-parameter space (GWO, I-GWO, PSO, WOA, RS, Bayesian optimisation), equal budgets
  tuned  : baselines re-tuned by random search (15 configurations on the validation set, then 5 seeds of the best)
  lc     : learning curves (10/25/50/100 % of the most recent training data)
  roll   : rolling-origin evaluation on the Plant 2 hybrid (4 consecutive test windows covering the last half of the record)
  alt    : sensitivity to the constructed PV-wind pairing (5 alternative 2018 wind windows) and the PV-only series
Usage: python rev1_forecast_experiments.py --parts opt3 tuned lc roll alt --jobs 2
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse, json, pickle, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import data, rbfnn, metaheuristics as mh
from metrics import metrics

RES = Path(__file__).resolve().parents[1] / "results"
OUT = RES / "rev1"; OUT.mkdir(parents=True, exist_ok=True)
CK = OUT / "fc_ckpt"; CK.mkdir(exist_ok=True)
ALT_OFFSETS = {"W-Jan": -120, "W-Mar": -60, "W-Jul": 60, "W-Sep": 120, "W-Nov": 180}
_CACHE = {}


# ------------------------------------------------------------------ data
def build_df(name):
    """HYB-P2 (main), HYB-P2-W-<mon> (alternative wind window), PV-P2 (PV plant only)."""
    if name == "HYB-P2":
        return data.build_hybrid(2), "hyb"
    if name.startswith("HYB-P2-W-"):
        return data.build_hybrid(2, ALT_OFFSETS[name[len("HYB-P2-"):]]), "hyb"
    if name == "PV-P2":
        pv = data.fill_short_gaps(data.load_pv(2)); night = data.is_night(pv.index)
        for c in ["pv_ac", "pv_dc", "irr"]:
            pv.loc[night & pv[c].isna(), c] = 0.0
        return pv, "pv_ac"
    raise ValueError(name)


def load(name, h, L=16):
    key = (name, h, L)
    if key in _CACHE:
        return _CACHE[key]
    import baselines as B
    df, target = build_df(name)
    X, y = data.make_features(df, horizon=h, target=target)
    S, Cc = B.make_sequences(df, X.index, h, L=16, target=target)
    ok = ~np.isnan(S).any(axis=(1, 2))  # identical row set to the main experiment (L = 16)
    X, y, Cc = X[ok], y[ok], Cc[ok]
    if L != 16:
        S, _ = B.make_sequences(df, X.index, h, L=L, target=target)
    else:
        S = S[ok]
    D = dict(df=df, X=X, y=y.values, S=S, C=Cc, feat=list(X.columns), target=target, index=X.index)
    _CACHE[key] = D
    return D


def splits(n, kind="main", fold=0):
    if kind == "main":
        return data.split_chrono(n)
    # rolling origin: test windows [0.50,0.625), [0.625,0.75), [0.75,0.875), [0.875,1.0]; validation = preceding 10 %
    t0 = int(n * (0.50 + 0.125 * fold)); t1 = int(n * (0.625 + 0.125 * fold)) if fold < 3 else n
    v0 = t0 - int(0.10 * n)
    return np.arange(0, v0), np.arange(v0, t0), np.arange(t0, t1)


# ------------------------------------------------------------------ models
def fit_predict(model, D, tr, va, te, seed, cfg=None):
    """Returns (test prediction, info dict). cfg: hyper-parameters for tuned baselines."""
    import baselines as B
    X, y = D["X"].values, D["y"]
    sc = data.MinMax().fit(X[tr]); Xs = sc.transform(X)
    info = {}
    if model == "Persistence":
        return X[te, 0], info
    if model == "Ridge":
        m = B.fit_ridge(Xs[tr], y[tr], Xs[va], y[va]); info["alpha"] = m.alpha
        return m.predict(Xs[te]), info
    if model == "SVR" and cfg is None:
        m = B.fit_svr(Xs[tr], y[tr], Xs[va], y[va]); info.update(C=m.C, epsilon=m.epsilon)
        return m.predict(Xs[te]), info
    if model in ("LSTM", "GRU", "CNN", "RNN") and cfg is None:
        m = B.SeqModel(model, seed=seed).fit(D["S"][tr], D["C"][tr], y[tr], D["S"][va], D["C"][va], y[va])
        info.update(epochs=m.epochs_run, val_rmse=float(np.sqrt(m.best_val_mse)))
        return m.predict(D["S"][te], D["C"][te]), info
    if model.endswith("-RBFNN3"):  # optimiser-tuned RBFNN in the 3-parameter space
        opt = model.split("-")[0]
        f = rbfnn.make_fitness(Xs[tr], y[tr], Xs[va], y[va], feature_weights=False, seed=seed)
        best, bf, curve = mh.OPTIMISERS[opt](f, np.zeros(3), np.ones(3), n_agents=20, n_iter=40, seed=seed)
        prm = rbfnn.decode(np.r_[best, np.ones(X.shape[1])], X.shape[1]); prm["feat_w"] = np.ones(X.shape[1])
        m = rbfnn.RBFNN(**prm, seed=seed).fit(Xs[tr], y[tr])
        info.update(K=prm["n_centers"], rho=prm["rho"], lam=prm["lam"], val_rmse=bf, curve=curve.tolist())
        return m.predict(Xs[te]), info
    if cfg is not None:  # tuned baselines
        return fit_cfg(model, cfg, D, Xs, y, tr, va, te, seed, info)
    raise ValueError(model)


def fit_cfg(model, cfg, D, Xs, y, tr, va, te, seed, info):
    import baselines as B
    from sklearn.svm import SVR
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    if model == "SVR":
        m = SVR(C=cfg["C"], epsilon=cfg["epsilon"], gamma=cfg["gamma"]).fit(Xs[tr], y[tr])
        pv = m.predict(Xs[va]); pt = m.predict(Xs[te])
    elif model == "GBM":
        m = HistGradientBoostingRegressor(max_iter=2000, learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
                                          min_samples_leaf=cfg["min_leaf"], l2_regularization=cfg["l2"],
                                          early_stopping=True, validation_fraction=0.15, n_iter_no_change=30,
                                          random_state=seed).fit(Xs[tr], y[tr])
        pv = m.predict(Xs[va]); pt = m.predict(Xs[te]); info["n_iter"] = int(m.n_iter_)
    elif model == "MLP":
        m = MLPRegressor(hidden_layer_sizes=tuple([cfg["width"]] * cfg["layers"]), alpha=cfg["alpha"],
                         learning_rate_init=cfg["lr"], max_iter=1000, early_stopping=True, n_iter_no_change=30,
                         random_state=seed).fit(Xs[tr], y[tr])
        pv = m.predict(Xs[va]); pt = m.predict(Xs[te])
    elif model in ("LSTM", "GRU"):
        Dl = load(D["name"], D["h"], cfg["L"])
        m = B.SeqModel(model, seed=seed, lr=cfg["lr"], hidden=cfg["hidden"], layers=cfg["layers"],
                       dropout=cfg["dropout"], wd=cfg["wd"]).fit(Dl["S"][tr], Dl["C"][tr], y[tr], Dl["S"][va], Dl["C"][va], y[va])
        pv = m.predict(Dl["S"][va], Dl["C"][va]); pt = m.predict(Dl["S"][te], Dl["C"][te]); info["epochs"] = m.epochs_run
    else:
        raise ValueError(model)
    info["val_rmse"] = float(np.sqrt(np.mean((np.clip(pv, 0, None) - y[va]) ** 2)))
    return pt, info


def sample_cfg(model, rng):
    lu = lambda a, b: float(10 ** rng.uniform(np.log10(a), np.log10(b)))
    if model == "SVR":
        return dict(C=lu(0.01, 100), epsilon=lu(1e-3, 0.05), gamma=lu(0.01, 1.0))
    if model == "GBM":
        return dict(lr=lu(0.01, 0.3), leaves=int(rng.choice([7, 15, 31, 63])), min_leaf=int(rng.choice([5, 10, 20, 50])), l2=lu(1e-4, 1.0))
    if model == "MLP":
        return dict(layers=int(rng.integers(1, 4)), width=int(rng.choice([32, 64, 128, 256])), alpha=lu(1e-6, 1e-2), lr=lu(1e-4, 1e-2))
    if model in ("LSTM", "GRU"):
        return dict(hidden=int(rng.choice([16, 32, 64, 128])), layers=int(rng.choice([1, 2])), dropout=float(rng.choice([0.0, 0.1, 0.2])),
                    lr=lu(3e-4, 3e-3), L=int(rng.choice([8, 16, 24])), wd=float(rng.choice([0.0, 1e-5, 1e-4])))
    raise ValueError(model)


# ------------------------------------------------------------------ tasks
def run(part, name, h, model, seed, kind="main", fold=0, frac=1.0, cfg=None, tag=""):
    key = json.dumps([part, name, h, model, seed, kind, fold, frac, cfg, tag], sort_keys=True, default=str)
    cp = CK / (hashlib.md5(key.encode()).hexdigest() + ".pkl")
    if cp.exists():
        return pickle.load(open(cp, "rb"))
    D = dict(load(name, h)); D["name"], D["h"] = name, h
    tr, va, te = splits(len(D["y"]), kind, fold)
    if frac < 1.0:
        tr = tr[-max(int(round(frac * len(tr))), 50):]  # most recent part of the training period
    if cfg and "L" in cfg and cfg["L"] > 16:  # longer look-back: drop the first rows without full history
        Sl = load(name, h, cfg["L"])["S"]; good = ~np.isnan(Sl).any(axis=(1, 2)); tr = tr[good[tr]]
    t0 = time.time()
    p, info = fit_predict(model, D, tr, va, te, seed, cfg)
    p = np.clip(p, 0, None)
    row = dict(part=part, dataset=name, horizon=h, model=model, seed=seed, split=kind, fold=fold, frac=frac,
               n_train=len(tr), tag=tag, time_s=time.time() - t0, **metrics(D["y"][te], p),
               **{k: v for k, v in info.items() if k != "curve"})
    out = dict(row=row, pred=p, y=D["y"][te], index=D["index"][te], curve=info.get("curve"), cfg=cfg)
    pickle.dump(out, open(cp.with_suffix(".tmp"), "wb")); cp.with_suffix(".tmp").replace(cp)
    return out


KEY_MODELS = ["Persistence", "Ridge", "SVR", "LSTM", "GRU", "GWO-RBFNN3"]
DET = {"Persistence", "Ridge", "SVR"}


def jobs(part):
    J = []
    if part == "opt3":
        for h in (1, 4):
            for opt in ["PSO", "WOA", "RS", "IGWO", "BO"]:
                for s in range(5):
                    J.append(dict(part=part, name="HYB-P2", h=h, model=f"{opt}-RBFNN3", seed=s))
    elif part == "roll":
        for fold in range(4):
            for h in (1,):
                for m in KEY_MODELS:
                    for s in ([0] if m in DET else range(3)):
                        J.append(dict(part=part, name="HYB-P2", h=h, model=m, seed=s, kind="roll", fold=fold))
    elif part == "alt":
        for name in ["HYB-P2-W-Jan", "HYB-P2-W-Jul", "HYB-P2-W-Nov", "PV-P2"]:
            for h in (1,):
                for m in KEY_MODELS:
                    for s in ([0] if m in DET else range(3)):
                        J.append(dict(part=part, name=name, h=h, model=m, seed=s))
    elif part == "lc":
        for frac in (0.1, 0.25, 0.5, 1.0):
            for m in ["Ridge", "SVR", "LSTM", "GRU", "GWO-RBFNN3"]:
                for s in ([0] if m in DET else range(3)):
                    J.append(dict(part=part, name="HYB-P2", h=1, model=m, seed=s, frac=frac))
    return J


def tuned_part(n_jobs):
    """Random-search tuning (15 configurations, seed 0, validation RMSE), then 5 seeds of the selected configuration."""
    models = ["SVR", "GBM", "MLP", "LSTM", "GRU"]
    search = []
    for h in (1, 4):
        for m in models:
            rng = np.random.default_rng(1000 + h)
            for i in range(15):
                search.append(dict(part="tuned-search", name="HYB-P2", h=h, model=m, seed=0, cfg=sample_cfg(m, rng), tag=f"cfg{i}"))
    search.sort(key=lambda j: j["model"] in ("LSTM", "GRU"), reverse=True)
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run)(**j) for j in search)
    rows = pd.DataFrame([dict(r["row"], cfg=json.dumps(r["cfg"])) for r in res])
    rows.to_csv(OUT / "fc_tuned_search.csv", index=False)
    final = []
    for (h, m), g in rows.groupby(["horizon", "model"]):
        best = json.loads(g.sort_values("val_rmse").iloc[0].cfg)
        for s in ([0] if m == "SVR" else range(5)):
            final.append(dict(part="tuned", name="HYB-P2", h=int(h), model=m, seed=s, cfg=best, tag="best"))
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run)(**j) for j in final)
    pd.DataFrame([dict(r["row"], cfg=json.dumps(r["cfg"])) for r in res]).to_csv(OUT / "fc_tuned.csv", index=False)
    save_preds(res, "fc_tuned")


def save_preds(res, name):
    """Seed-0 test predictions per (dataset, horizon, split, fold, frac): needed for DM tests."""
    P = {}
    for r in res:
        R = r["row"]
        if R["seed"] != 0: continue
        k = (R["dataset"], R["horizon"], R["split"], R["fold"], R["frac"])
        P.setdefault(k, {"index": r["index"], "actual": r["y"]})[R["model"]] = r["pred"]
    pickle.dump(P, open(OUT / f"{name}_preds.pkl", "wb"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["opt3", "tuned", "lc", "roll", "alt"])
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    for part in a.parts:
        if part == "tuned":
            tuned_part(a.jobs); continue
        J = jobs(part)
        J.sort(key=lambda j: ("RBFNN" in j["model"]) or j["model"] in ("LSTM", "GRU"), reverse=True)
        print(part, len(J), "tasks", flush=True)
        res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run)(**j) for j in J)
        pd.DataFrame([r["row"] for r in res]).to_csv(OUT / f"fc_{part}.csv", index=False)
        if part == "opt3":
            cur = [dict(horizon=r["row"]["horizon"], model=r["row"]["model"], seed=r["row"]["seed"], iter=i + 1, val_rmse=v)
                   for r in res if r["curve"] for i, v in enumerate(r["curve"])]
            pd.DataFrame(cur).to_csv(OUT / "fc_opt3_curves.csv", index=False)
        save_preds(res, f"fc_{part}")
        print("saved", part, flush=True)


if __name__ == "__main__":
    main()
