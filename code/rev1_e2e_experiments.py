"""Revision-1 end-to-end experiments (15-min horizon, Plant 2 hybrid test period).

  decomp   : attribution of the end-to-end gain to detector refinement, GWO tuning, retransmission and network coding
  chan     : end-to-end forecast error under non-i.i.d. channels (correlated, Rician, quasi-static, combined)
  oh       : NC-HARQ with imperfect intra-cluster overhearing
  aware    : clean-trained vs link-aware forecasters (trained on link-corrupted, zero-order-held data, optionally with
             a per-sensor packet-age (staleness) indicator)
Outputs results/rev1/e2e_<part>.csv; per-configuration checkpoints in results/rev1/e2e_ckpt/.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse, json, pickle, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import data, rbfnn, baselines as B, comms as C, metaheuristics as mh
from metrics import metrics
from e2e_experiments import Forecasters, quantise, dequantise, L_SEQ
from rev1_link_experiments import CHANNELS, VARIANTS

RES = Path(__file__).resolve().parents[1] / "results"
OUT = RES / "rev1"; CK = OUT / "e2e_ckpt"; CK.mkdir(parents=True, exist_ok=True)
SNRS = [-4, -2, 0, 2, 4, 6, 8, 10]
AGE_CAP = 8  # packet age (in 15-min steps) is capped and scaled to [0, 1]


def transmit(span, variant, scheme, snr, seed, chan="iid", p_oh=0.0):
    """Send the sensor readings of `span` over the link; return received frame (ZOH-repaired) and packet ages."""
    bits = quantise(span[data.SENSORS]); nan_mask = span[data.SENSORS].isna().to_numpy()
    if variant == "ideal":
        rx_bits, deliv = bits, np.ones(bits.shape[:2], bool); st = dict(PER=0.0, loss_rate=0.0, undetected=0.0)
    else:
        method, prm = VARIANTS[variant]
        r = C.simulate(bits, snr, method, scheme, prm=prm, seed=seed, chan=CHANNELS[chan], p_oh=p_oh)
        rx_bits, deliv = r["rx"], r["delivered"]; st = {k: r[k] for k in ["PER", "loss_rate", "undetected"]}
    rx = dequantise(rx_bits, nan_mask); rx.index = span.index
    age = np.zeros(deliv.shape)
    for i, s in enumerate(data.SENSORS):
        ok = deliv[:, i] | nan_mask[:, i]
        rx[s] = rx[s].where(ok).ffill().bfill()
        rx.loc[nan_mask[:, i], s] = np.nan
        a = 0
        for t in range(len(ok)):
            a = 0 if ok[t] else a + 1; age[t, i] = a
    age = pd.DataFrame(np.minimum(age, AGE_CAP) / AGE_CAP, index=span.index, columns=[f"age_{s}" for s in data.SENSORS])
    return rx, age, st


# ------------------------------------------------------------------ standard configurations (clean-trained models)
_FC = {}


def fc(h=1):
    if h not in _FC: _FC[h] = Forecasters(h)
    return _FC[h]


def run_cfg(part, variant, scheme, snr, seed, chan="iid", p_oh=0.0, h=1):
    key = f"{part}|{variant}|{scheme}|{snr}|{seed}|{chan}|{p_oh}|{h}"
    cp = CK / (hashlib.md5(key.encode()).hexdigest() + ".pkl")
    if cp.exists(): return pickle.load(open(cp, "rb"))
    F = fc(h); df = F.df
    t0 = F.te_index[0] - pd.Timedelta(minutes=15 * (h + L_SEQ + 8))
    span = df.loc[t0:].copy()
    rx, _, st = transmit(span, variant, scheme, snr, seed, chan, p_oh)
    df_rx = df.copy(); df_rx.loc[span.index, data.SENSORS] = rx[data.SENSORS].to_numpy()
    res = F.evaluate(df_rx)
    rows = [dict(part=part, horizon=h, variant=variant, scheme=scheme, snr_db=snr, seed=seed, channel=chan, p_oh=p_oh,
                 model=m, **st, **v) for m, v in res.items()]
    pickle.dump(rows, open(cp, "wb"))
    return rows


def cfgs(part):
    """Reference configurations (error-free link; GWO-RBF none/CC/NC, ML none, MMSE, MMSE-SIC under i.i.d. fading)
    are taken from results/e2e.csv (original experiment); only new configurations run here."""
    J = []
    if part == "decomp":
        links = [("RBF + refinement (untuned)", "none"), ("RBF + refinement (untuned)", "nc"), ("ML", "cc"), ("ML", "nc")]
        J = [("decomp", v, s, snr, sd) for v, s in links for snr in SNRS for sd in range(3)]
    elif part == "chan":
        for ch in ["corr0.5", "static", "pathloss6", "combined"]:
            for v, s in [("GWO-RBF", "none"), ("GWO-RBF", "cc"), ("GWO-RBF", "nc")]:
                J += [("chan", v, s, snr, sd, ch) for snr in SNRS for sd in range(3)]
    elif part == "oh":
        for p in [0.2, 0.5]:
            J += [("oh", "GWO-RBF", "nc", snr, sd, "iid", p) for snr in [-4, -2, 0, 2] for sd in range(3)]
    return J


def run_block(J):
    out = []
    for j in J: out += run_cfg(*j)
    return out


# ------------------------------------------------------------------ link-aware forecasters
TRAIN_SNRS = [-4, -2, 0, 2, 4, 6, 8]


def features(df_rx, age, h, index):
    X, _ = data.make_features(df_rx, horizon=h)
    X = X.reindex(index)
    A = age.reindex(index - pd.Timedelta(minutes=15 * h)).fillna(0.0).to_numpy()  # age at the forecast origin
    return np.nan_to_num(X.values, nan=0.0), A


def seq_with_age(df_rx, age, h, index):
    d = df_rx.copy()
    for c in age.columns: d[c] = age[c].reindex(d.index).fillna(0.0)
    S, Cc = B.make_sequences(d, index, h)
    Sa = np.stack([d[list(age.columns)].to_numpy(float)[p - L_SEQ + 1: p + 1] for p in d.index.get_indexer(index - pd.Timedelta(minutes=15 * h))])
    return np.nan_to_num(np.concatenate([S, Sa], -1)), Cc


def build_aware(h=1):
    cp = OUT / f"aware_models_h{h}.pkl"
    if cp.exists(): return pickle.load(open(cp, "rb"))
    F = fc(h); df = F.df
    X, y = data.make_features(df, horizon=h)
    S, _ = B.make_sequences(df, X.index, h); ok = ~np.isnan(S).any(axis=(1, 2)); idx = X.index[ok]; y = y.values[ok]
    tr, va, te = data.split_chrono(len(y))
    copies = [("clean", None)] + [(f"snr{s}", s) for s in TRAIN_SNRS]
    Xs_all, A_all, S_all, C_all = [], [], [], []
    for k, (name, snr) in enumerate(copies):
        if snr is None:
            rx, age = df[data.SENSORS].copy(), pd.DataFrame(0.0, index=df.index, columns=[f"age_{s}" for s in data.SENSORS])
        else:
            rx, age, _ = transmit(df, "GWO-RBF", "none", snr, seed=900 + k)
        d = df.copy(); d[data.SENSORS] = rx[data.SENSORS].to_numpy()
        Xc, Ac = features(d, age, h, idx); Sc, Cc = seq_with_age(d, age, h, idx)
        Xs_all.append(F.sc.transform(Xc)); A_all.append(Ac); S_all.append(Sc); C_all.append(Cc)
    nC = len(copies)
    TR = np.concatenate([tr + k * len(y) for k in range(nC)]); VA = np.concatenate([va + k * len(y) for k in range(nC)])
    Xs = np.vstack(Xs_all); A = np.vstack(A_all); Y = np.tile(y, nC); Sx = np.vstack(S_all); Cx = np.vstack(C_all)
    XA = np.hstack([Xs, A])
    models = {}
    for name, Xm in [("GWO-RBFNN, link-aware", Xs), ("GWO-RBFNN, link-aware + age", XA)]:
        f = rbfnn.make_fitness(Xm[TR], Y[TR], Xm[VA], Y[VA], feature_weights=False, seed=0)
        best, bf, _ = mh.gwo(f, np.zeros(3), np.ones(3), n_agents=20, n_iter=40, seed=0)
        prm = rbfnn.decode(np.r_[best, np.ones(Xm.shape[1])], Xm.shape[1]); prm["feat_w"] = np.ones(Xm.shape[1])
        models[name] = ("rbf_age" if "age" in name else "rbf", rbfnn.RBFNN(**prm, seed=0).fit(Xm[TR], Y[TR]), dict(K=prm["n_centers"], val=bf))
    models["Ridge, link-aware + age"] = ("rbf_age", B.fit_ridge(XA[TR], Y[TR], XA[VA], Y[VA]), {})
    lstm = B.SeqModel("LSTM", seed=0).fit(Sx[TR], Cx[TR], Y[TR], Sx[VA], Cx[VA], Y[VA])
    models["LSTM, link-aware + age"] = ("seq_age", lstm, {})
    pickle.dump(models, open(cp, "wb"))
    return models


def aware_cfg(variant, scheme, snr, seed, h=1):
    cp = CK / (hashlib.md5(f"aware|{variant}|{scheme}|{snr}|{seed}|{h}".encode()).hexdigest() + ".pkl")
    if cp.exists(): return pickle.load(open(cp, "rb"))
    F = fc(h); df = F.df; M = build_aware(h)
    t0 = F.te_index[0] - pd.Timedelta(minutes=15 * (h + L_SEQ + 8))
    span = df.loc[t0:].copy()
    rx, age_s, st = transmit(span, variant, scheme, snr, seed)
    df_rx = df.copy(); df_rx.loc[span.index, data.SENSORS] = rx[data.SENSORS].to_numpy()
    age = pd.DataFrame(0.0, index=df.index, columns=age_s.columns); age.loc[span.index] = age_s.to_numpy()
    out = F.evaluate(df_rx)
    Xc, A = features(df_rx, age, h, F.te_index); Xs = F.sc.transform(Xc); Sx, Cx = seq_with_age(df_rx, age, h, F.te_index)
    for name, (kind, m, _) in M.items():
        p = m.predict(Xs) if kind == "rbf" else (m.predict(np.hstack([Xs, A])) if kind == "rbf_age" else m.predict(Sx, Cx))
        out[name] = metrics(F.y_te, np.clip(p, 0, None))
    rows = [dict(part="aware", horizon=h, variant=variant, scheme=scheme, snr_db=snr, seed=seed, model=k, **st, **v) for k, v in out.items()]
    pickle.dump(rows, open(cp, "wb"))
    return rows


def aware_block(J):
    out = []
    for j in J: out += aware_cfg(*j)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["aware", "decomp", "oh", "chan"])
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    for part in a.parts:
        if part == "aware":
            build_aware(1)
            J = [(v, s, snr, sd) for v, s in [("GWO-RBF", "none"), ("GWO-RBF", "nc"), ("ideal", "none")]
                 for snr in (SNRS if v != "ideal" else [np.inf]) for sd in (range(5) if v != "ideal" else [0])]
            blocks = [J[i::a.jobs] for i in range(a.jobs)]
            res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(aware_block)(b) for b in blocks)
        else:
            J = cfgs(part)
            blocks = [J[i::max(a.jobs * 4, 1)] for i in range(max(a.jobs * 4, 1))]
            res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_block)(b) for b in blocks)
        pd.DataFrame([r for b in res for r in b]).to_csv(OUT / f"e2e_{part}.csv", index=False)
        print("saved", part, flush=True)


if __name__ == "__main__":
    main()
