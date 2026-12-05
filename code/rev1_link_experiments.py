"""Revision-1 link-level experiments (reviewer/editor requests).

  chan   : channel sensitivity - i.i.d. Rayleigh vs spatially correlated (Kronecker, exponential rho = 0.5 / 0.8),
           Rician (K = 3 / 10 dB), unequal large-scale gains (log-normal, sigma = 6 dB), quasi-static fading over
           HARQ rounds, and a combined 'realistic' model                               -> results/rev1/link_channels.csv
  oh     : imperfect intra-cluster overhearing for NC-HARQ (p_oh = 0..1)              -> results/rev1/link_overhearing.csv
  decomp : factorial attribution of the gains (detector variant x HARQ scheme)        -> results/rev1/link_decomposition.csv
  pilots : pilot length Np = 8 / 16 / 32                                              -> results/rev1/link_pilots.csv
  tune   : sensitivity of the GWO-tuned detector parameters to the number of tuning frames
                                                                                        -> results/rev1/detector_tuning_size.csv
Every task is checkpointed (results/rev1/link_ckpt/), so an interrupted run resumes.
Usage: python rev1_link_experiments.py --parts chan oh decomp pilots tune --jobs 2
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse, json, pickle, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import comms as C

RES = Path(__file__).resolve().parents[1] / "results"
OUT = RES / "rev1"; OUT.mkdir(parents=True, exist_ok=True)
CK = OUT / "link_ckpt"; CK.mkdir(exist_ok=True)
KEYS = ["BER", "PER", "loss_rate", "undetected", "throughput", "avg_rounds", "energy_per_bit",
        "feedback_bits_per_frame", "helper_tx_per_frame", "overhear_fail_per_frame", "tx_symbols_per_frame"]
PRM = json.load(open(RES / "gwo_rbf_detector.json"))["params"]

CHANNELS = {
    "iid": None,
    "corr0.5": dict(rho_r=0.5, rho_t=0.5),
    "corr0.8": dict(rho_r=0.8, rho_t=0.8),
    "rician3": dict(K_db=3),
    "rician10": dict(K_db=10),
    "pathloss6": dict(sigma_db=6),
    "static": dict(rho_time=1.0),
    "combined": dict(rho_r=0.5, rho_t=0.5, K_db=3, sigma_db=3, rho_time=0.9),
}
# detector variants: (method, parameters)
VARIANTS = {
    "ML": ("ml", None),
    "RBF (alpha=1)": ("rbf", None),
    "RBF, GWO width only": ("gwo_rbf", dict(alpha=PRM["alpha"], eta=0.0, n_dd=0)),
    "RBF + refinement (untuned)": ("gwo_rbf", dict(alpha=1.0, eta=1.0, n_dd=1)),
    "RBF + refinement (alpha=1)": ("gwo_rbf", dict(alpha=1.0, eta=PRM["eta"], n_dd=PRM["n_dd"])),
    "GWO-RBF": ("gwo_rbf", PRM),
    "MMSE-SIC": ("mmse_sic", None),
    "MMSE": ("mmse", None),
}


def task(part, variant, scheme, snr, n_frames, seed, chan_name="iid", p_oh=0.0, n_pilot=8):
    key = f"{part}|{variant}|{scheme}|{snr}|{n_frames}|{seed}|{chan_name}|{p_oh}|{n_pilot}"
    cp = CK / (hashlib.md5(key.encode()).hexdigest() + ".pkl")
    if cp.exists():
        return pickle.load(open(cp, "rb"))
    C.set_np(n_pilot)
    method, prm = VARIANTS[variant]
    pay = np.random.default_rng(10_000 + seed).integers(0, 2, (n_frames, C.NT, C.NB)).astype(np.int8)
    r = C.simulate(pay, snr, method, scheme, prm=prm, seed=seed, chan=CHANNELS[chan_name], p_oh=p_oh)
    row = dict(part=part, variant=variant, scheme=scheme, snr_db=snr, channel=chan_name, p_oh=p_oh, Np=n_pilot,
               seed=seed, n_frames=n_frames, **{k: r[k] for k in KEYS})
    pickle.dump(row, open(cp.with_suffix(".tmp"), "wb")); cp.with_suffix(".tmp").replace(cp)
    return row


def jobs_for(part):
    """i.i.d.-Rayleigh, single-pilot-length and error-free-overhearing reference points are taken from
    results/link_vs_snr.csv (original experiment, same simulator and seeds); only new configurations run here."""
    J = []
    snrs = [-4, -2, 0, 2, 4, 6, 8, 10]
    if part == "chan":
        combos = [("MMSE-SIC", "none"), ("ML", "none"), ("GWO-RBF", "none"), ("GWO-RBF", "cc"), ("GWO-RBF", "nc")]
        for ch in ["corr0.5", "corr0.8", "rician10", "pathloss6", "static", "combined"]:
            for v, s in combos:
                for snr in snrs:
                    for sd in range(2):
                        J.append(("chan", v, s, snr, 500, sd, ch))
    elif part == "oh":
        for p in [0.1, 0.2, 0.5]:
            for snr in [-4, -2, 0, 2]:
                for sd in range(3):
                    J.append(("oh", "GWO-RBF", "nc", snr, 1000, sd, "iid", p))
    elif part == "decomp":
        for s in ["none", "cc", "nc"]:
            for snr in snrs:
                for sd in range(3):
                    J.append(("decomp", "RBF + refinement (untuned)", s, snr, 1000, sd))
    elif part == "pilots":
        for npl in [16, 32]:
            for v in ["ML", "GWO-RBF"]:
                for snr in range(-4, 15, 2):
                    for sd in range(2):
                        J.append(("pilots", v, "none", snr, 500, sd, "iid", 0.0, npl))
    return J


def tune_size(n_frames, seed):
    cp = CK / f"tune_{n_frames}_{seed}.json"
    if cp.exists():
        return json.load(open(cp))
    C.set_np(8)
    prm, bf, curve = C.tune_gwo_rbf(snrs=(2, 6), n_frames=n_frames, agents=8, iters=12, seed=123 + seed)
    ev = {}
    for snr in (2, 4, 6):
        pay = np.random.default_rng(20_000 + seed).integers(0, 2, (1000, C.NT, C.NB)).astype(np.int8)
        ev[f"PER_{snr}dB"] = C.simulate(pay, snr, "gwo_rbf", "none", prm=prm, seed=500 + seed)["PER"]
    row = dict(n_frames=n_frames, seed=seed, alpha=prm["alpha"], eta=prm["eta"], n_dd=prm["n_dd"], train_PER=bf, **ev)
    json.dump(row, open(cp, "w"))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["chan", "oh", "decomp", "pilots", "tune"])
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    for part in a.parts:
        if part == "tune":
            res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(tune_size)(n, s) for n in [48, 96, 384] for s in range(2))
            pd.DataFrame(res).to_csv(OUT / "detector_tuning_size.csv", index=False)
            continue
        J = jobs_for(part)
        J.sort(key=lambda j: j[1] in ("GWO-RBF", "RBF + refinement (alpha=1)"), reverse=True)  # slow first
        print(part, len(J), "tasks", flush=True)
        res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(task)(*j) for j in J)
        name = {"chan": "link_channels", "oh": "link_overhearing", "decomp": "link_decomposition", "pilots": "link_pilots"}[part]
        pd.DataFrame(res).to_csv(OUT / f"{name}.csv", index=False)
        print("saved", name, flush=True)


if __name__ == "__main__":
    main()
