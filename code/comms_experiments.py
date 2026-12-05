"""Link-level experiments for the overloaded sensor uplink.

  1. GWO tuning of the RBF detector (alpha, eta, n_dd)            -> results/gwo_rbf_detector.json, det_curve.csv
  2. BER / PER / throughput / energy vs SNR for detector x HARQ   -> results/link_vs_snr.csv
  3. Loading-factor sweep (Nr = 3..8 for Nt = 8) at fixed SNR      -> results/link_vs_load.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import comms as C

OUT = Path(__file__).resolve().parents[1] / "results"; OUT.mkdir(exist_ok=True)
KEYS = ["BER", "PER", "loss_rate", "undetected", "throughput", "avg_rounds", "energy_per_bit"]


def task(method, scheme, snr, n_frames, seed, prm, nr=4):
    C.set_nr(nr)
    pay = np.random.default_rng(10_000 + seed).integers(0, 2, (n_frames, C.NT, C.NB)).astype(np.int8)
    r = C.simulate(pay, snr, method, scheme, prm=prm if method == "gwo_rbf" else None, seed=seed)
    return dict(method=method, scheme=scheme, snr_db=snr, Nr=nr, seed=seed, n_frames=n_frames, **{k: r[k] for k in KEYS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=1000); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--skip-tune", action="store_true")
    a = ap.parse_args()

    pj = OUT / "gwo_rbf_detector.json"
    if a.skip_tune and pj.exists():
        prm = json.load(open(pj))["params"]
    else:
        prm, bf, curve = C.tune_gwo_rbf(snrs=(2, 6), n_frames=192, agents=8, iters=12)
        json.dump(dict(params=prm, train_mean_PER=bf, snrs=[2, 6], n_frames=192, agents=8, iters=12), open(pj, "w"), indent=1)
        pd.DataFrame({"iter": np.arange(1, len(curve) + 1), "train_PER": curve}).to_csv(OUT / "det_curve.csv", index=False)
        print("tuned detector:", prm, "train PER", bf, flush=True)

    snrs = list(range(-4, 15, 2))
    combos = [(m, "none") for m in ["mmse", "mmse_sic", "ml", "rbf", "gwo_rbf"]] + \
             [(m, s) for m in ["mmse_sic", "ml", "gwo_rbf"] for s in ["cc", "nc"]]
    jobs = [(m, s, snr, a.frames, sd, prm) for (m, s) in combos for snr in snrs for sd in range(a.seeds)]
    res = Parallel(n_jobs=a.jobs, verbose=2)(delayed(task)(*j) for j in jobs)
    pd.DataFrame(res).to_csv(OUT / "link_vs_snr.csv", index=False)

    jobs = [(m, s, 6, a.frames // 2, sd, prm, nr) for nr in [3, 4, 5, 6, 8]
            for (m, s) in [("mmse", "none"), ("mmse_sic", "none"), ("ml", "none"), ("gwo_rbf", "none"), ("gwo_rbf", "nc")]
            for sd in range(a.seeds)]
    res = Parallel(n_jobs=a.jobs, verbose=2)(delayed(task)(*j) for j in jobs)
    pd.DataFrame(res).to_csv(OUT / "link_vs_load.csv", index=False)
    print(pd.read_csv(OUT / "link_vs_snr.csv").groupby(["method", "scheme", "snr_db"])[["PER", "throughput"]].mean().unstack(0).round(4).to_string())


if __name__ == "__main__":
    main()
