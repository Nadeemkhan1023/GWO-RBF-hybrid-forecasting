"""End-to-end experiment: sensor data delivered over the overloaded uplink -> power forecast.

For every 15-min stamp of the HYB-P2 test period (plus the look-back window), the eight sensor nodes
quantise their reading to 16 bits and transmit one packet each in the same overloaded MIMO frame.
Packets not delivered after HARQ are replaced at the gateway by the last delivered value of that
sensor (zero-order hold); CRC-undetected errors pass through as corrupted readings. The forecasters,
trained on clean data, then predict from the received data; errors are computed against the true power.

Output: results/e2e.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import data, rbfnn, baselines as B, comms as C
from metrics import metrics

OUT = Path(__file__).resolve().parents[1] / "results"
L_SEQ = 16


def quantise(df):
    Q = np.zeros((len(df), len(data.SENSORS)), dtype=np.int64)
    for i, s in enumerate(data.SENSORS):
        lo, hi = data.SENSOR_RANGE[s]
        v = np.clip(df[s].to_numpy(float), lo, hi)
        Q[:, i] = np.round(np.nan_to_num((v - lo) / (hi - lo)) * (2 ** C.NB - 1)).astype(np.int64)
    bits = ((Q[..., None] >> np.arange(C.NB - 1, -1, -1)) & 1).astype(np.int8)  # (T, Nt, NB) MSB first
    return bits


def dequantise(bits, nan_mask):
    Q = (bits.astype(np.int64) << np.arange(C.NB - 1, -1, -1)).sum(-1)
    out = {}
    for i, s in enumerate(data.SENSORS):
        lo, hi = data.SENSOR_RANGE[s]
        v = lo + Q[:, i] / (2 ** C.NB - 1) * (hi - lo)
        v[nan_mask[:, i]] = np.nan
        out[s] = v
    return pd.DataFrame(out)


class Forecasters:
    """Models trained once on clean HYB-P2 data for a given horizon."""
    def __init__(self, h):
        self.h = h
        df = data.build_hybrid(2); self.df = df
        X, y = data.make_features(df, horizon=h)
        S, Cc = B.make_sequences(df, X.index, h)
        ok = ~np.isnan(S).any(axis=(1, 2)); X, y, S, Cc = X[ok], y[ok], S[ok], Cc[ok]
        tr, va, te = data.split_chrono(len(y)); self.te_index = X.index[te]; self.y_te = y.values[te]
        self.sc = data.MinMax().fit(X.values[tr]); Xs = self.sc.transform(X.values)
        js = json.load(open(OUT / f"gwo_rbfnn_HYB-P2_h{h}.json"))
        prm = rbfnn.decode(np.array(js["theta"]), X.shape[1])
        import pickle
        r0 = pickle.load(open(OUT / "runs" / f"HYB-P2_h{h}_GWO-RBFNN_no_FW_s0.pkl", "rb"))[0]
        nofw = dict(n_centers=r0["K"], rho=r0["rho"], lam=r0["lam"], feat_w=np.ones(X.shape[1]))
        self.models = {
            "GWO-RBFNN": ("tab", rbfnn.RBFNN(**nofw, seed=0).fit(Xs[tr], y.values[tr])),
            "GWO-RBFNN (FW)": ("tab", rbfnn.RBFNN(**prm, seed=0).fit(Xs[tr], y.values[tr])),
            "Ridge": ("tab", B.fit_ridge(Xs[tr], y.values[tr], Xs[va], y.values[va])),
            "LSTM": ("seq", B.SeqModel("LSTM", seed=0).fit(S[tr], Cc[tr], y.values[tr], S[va], Cc[va], y.values[va])),
        }

    def evaluate(self, df_rx):
        X, _ = data.make_features(df_rx, horizon=self.h)
        X = X.reindex(self.te_index)
        S, Cc = B.make_sequences(df_rx, self.te_index, self.h)
        Xv = np.nan_to_num(X.values, nan=0.0)
        out = {}
        for name, (kind, m) in self.models.items():
            p = m.predict(self.sc.transform(Xv)) if kind == "tab" else m.predict(np.nan_to_num(S), Cc)
            out[name] = metrics(self.y_te, np.clip(p, 0, None))
        return out


def run_cfg(h, method, scheme, snr, seed, prm, fc=None):
    fc = fc or Forecasters(h)
    df = fc.df
    t0 = fc.te_index[0] - pd.Timedelta(minutes=15 * (h + L_SEQ + 8))
    span = df.loc[t0:].copy()
    bits = quantise(span[data.SENSORS])
    nan_mask = span[data.SENSORS].isna().to_numpy()
    if method == "ideal":
        rx_bits, deliv = bits, np.ones(bits.shape[:2], bool); st = dict(PER=0.0, loss_rate=0.0, undetected=0.0, throughput=np.nan)
    else:
        r = C.simulate(bits, snr, method, scheme, prm=prm if method == "gwo_rbf" else None, seed=seed)
        rx_bits, deliv = r["rx"], r["delivered"]; st = {k: r[k] for k in ["PER", "loss_rate", "undetected", "throughput"]}
    rx = dequantise(rx_bits, nan_mask); rx.index = span.index
    for i, s in enumerate(data.SENSORS):  # zero-order hold for undelivered packets
        col = rx[s].where(deliv[:, i] | nan_mask[:, i])
        rx[s] = col.ffill().bfill()
        rx.loc[nan_mask[:, i], s] = np.nan
    df_rx = df.copy(); df_rx.loc[span.index, data.SENSORS] = rx[data.SENSORS].to_numpy()
    res = fc.evaluate(df_rx)
    return [dict(horizon=h, method=method, scheme=scheme, snr_db=snr, seed=seed, model=m, **st, **v) for m, v in res.items()]


def run_block(h, cfgs, prm):
    fc = Forecasters(h)
    rows = []
    for c in cfgs:
        rows += run_cfg(h, *c, prm, fc=fc)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    prm = json.load(open(OUT / "gwo_rbf_detector.json"))["params"]
    links = [("mmse", "none"), ("mmse_sic", "none"), ("ml", "none"), ("gwo_rbf", "none"), ("gwo_rbf", "cc"), ("gwo_rbf", "nc")]
    snrs = [-4, -2, 0, 2, 4, 6, 8, 10]
    blocks = []  # one block per (horizon, link): forecasters are trained once per block
    for h in (1, 4):
        for k, (m, s) in enumerate(links):
            cf = [(m, s, snr, sd) for snr in snrs for sd in range(a.seeds)]
            if k == 0: cf = [("ideal", "none", np.inf, 0)] + cf
            blocks.append((h, cf))
    res = Parallel(n_jobs=a.jobs, verbose=2)(delayed(run_block)(h, cf, prm) for h, cf in blocks)
    df = pd.DataFrame([r for b in res for r in b]); df.to_csv(OUT / "e2e.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(df[df.model == "GWO-RBFNN"].groupby(["horizon", "method", "scheme", "snr_db"])[["PER", "RMSE"]].mean().unstack([1, 2]).round(4))


if __name__ == "__main__":
    main()
