"""All manuscript figures and tables (Scientific Reports style: sans-serif, white background,
lower-case bold panel letters, vector PDF + 300 dpi PNG)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import data
from metrics import dm_test

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"; FIG.mkdir(exist_ok=True)

# Reference categorical palette (fixed order) + text/axis neutrals
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]
LS = ["-", "--", "-.", ":", "-", "--", "-.", ":"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 7,
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "figure.dpi": 150, "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def panel(ax, letter):
    ax.text(-0.13, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", color=INK)


# ------------------------------------------------------------------ Fig 1: framework
def fig_framework():
    fig, ax = plt.subplots(figsize=(7.2, 2.1)); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(-4, 26)
    def box(x, y, w, h, title, body, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc="white", ec=col, lw=1.4))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=6.0, color=INK2, linespacing=1.4)
    def arrow(x0, y0, x1, y1, txt=""):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=INK2, lw=1.1))
        if txt: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.3, txt, ha="center", fontsize=6, color=INK2)
    box(1, 4, 19, 19, "Hybrid PV-wind plant", "8 sensor nodes: PV AC/DC,\nirradiance, $T_{amb}$, $T_{mod}$,\nwind power, speed, direction\n16-bit reading + CRC-8", PAL[0])
    box(25, 4, 21, 19, "Overloaded uplink", r"$N_t=8$ nodes $\rightarrow$ $N_r=4$" "\nantennas (loading factor 2)\nRayleigh fading, BPSK\nLS pilot channel estimation", PAL[1])
    box(51, 4, 22, 19, "Gateway receiver", "GWO-tuned RBF detector\n" r"($\alpha$, $\eta$, refinement passes)" "\nNC-HARQ: decoded nodes\nsend XOR of failed packets", PAL[2])
    box(78, 4, 21, 19, "GWO-RBFNN forecaster", r"GWO tunes $K$, $\rho$, $\lambda$ and" "\nper-feature input weights\nridge output layer\n" r"$\hat{P}_{hyb}(t+h)$, $h$ = 15 min, 1 h", PAL[6])
    arrow(20.5, 13.5, 24.5, 13.5, "")
    arrow(46.5, 13.5, 50.5, 13.5, "")
    arrow(73.5, 13.5, 77.5, 13.5, "")
    ax.add_patch(FancyArrowPatch((62, 3.0), (35.5, 3.0), connectionstyle="arc3,rad=-0.25", arrowstyle="-|>", mutation_scale=9, color=MUTED, lw=1, ls="--"))
    ax.text(48.8, -3.9, r"NACK $\rightarrow$ HARQ retransmission round ($r \leq 3$)", ha="center", fontsize=6, color=INK2)
    save(fig, "Fig1_framework")


# ------------------------------------------------------------------ Fig 2: data
def fig_data():
    df = data.build_hybrid(2)
    X, y = data.make_features(df); tr, va, te = data.split_chrono(len(y)); idx = X.index
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 3.8), sharex=True, gridspec_kw=dict(hspace=0.22))
    ax = axs[0]
    ax.plot(df.index, df.pv_ac, color=PAL[3], lw=0.8, label="PV (Plant 2)")
    ax.plot(df.index, df.w_p, color=PAL[0], lw=0.8, label="Wind turbine")
    ax.set_ylabel("Power (p.u.)"); ax.set_ylim(0, 1.32); ax.legend(ncol=2, loc="upper left"); panel(ax, "a")
    ax = axs[1]
    ax.plot(df.index, df.hyb, color=INK2, lw=0.8)
    for (s, lab, c) in [(tr, "train", PAL[2]), (va, "validation", PAL[3]), (te, "test", PAL[1])]:
        ax.axvspan(idx[s[0]], idx[s[-1]], color=c, alpha=0.10, lw=0)
        ax.text(idx[s[len(s) // 2]], 0.93, lab, ha="center", fontsize=7, color=INK2)
    ax.set_ylabel("Hybrid power (p.u.)"); ax.set_ylim(0, 1.0); panel(ax, "b")
    fig.autofmt_xdate()
    save(fig, "Fig2_data")


# ------------------------------------------------------------------ Table 1 + Fig 3: forecasting
# Display names: the proposed model is GWO tuning of (K, rho, lambda); the 28-dim variant with feature weights is an ablation.
DISP = {"GWO-RBFNN (no FW)": "GWO-RBFNN", "GWO-RBFNN": "GWO-RBFNN + FW", "RBFNN": "RBFNN (untuned)"}
PROPOSED = "GWO-RBFNN (no FW)"
ORDER = ["Persistence", "Ridge", "SVR", "GBM", "ANN", "DNN", "RNN", "LSTM", "GRU", "CNN", "RBFNN",
         "RS-RBFNN", "PSO-RBFNN", "WOA-RBFNN", "GWO-RBFNN", "GWO-RBFNN (no FW)"]
d_ = lambda m: DISP.get(m, m)


def table_forecast():
    r = pd.read_csv(RES / "forecast_runs.csv")
    out = []
    for (ds, h), g in r.groupby(["dataset", "horizon"]):
        preds = pd.read_csv(RES / f"preds_{ds}_h{h}.csv")
        ref = PROPOSED if PROPOSED in preds else "GWO-RBFNN"
        for m in [m for m in ORDER if m in g.model.unique()]:
            gm = g[g.model == m]; sd = lambda k: gm[k].std(ddof=1) if len(gm) > 1 else 0.0
            row = dict(dataset=ds, horizon_min=15 * h, model=d_(m), runs=len(gm))
            for k in ["MAE", "MSE", "RMSE", "R2"]:
                row[k] = f"{gm[k].mean():.4f} ± {sd(k):.4f}"
            row["MAPE_%"] = f"{gm['MAPE_%'].mean():.2f} ± {sd('MAPE_%'):.2f}"
            row["train_time_s"] = f"{gm.time_s.mean():.1f}"
            if m != ref and m in preds:
                st, p = dm_test(preds.actual.values, preds[ref].values, preds[m].values, h=h)
                row["DM_stat"], row["DM_p"] = round(st, 2), (f"{p:.3f}" if p >= 1e-3 else f"{p:.1e}")
            out.append(row)
    t = pd.DataFrame(out); t.to_csv(RES / "Table_forecast.csv", index=False)
    return t


def fig_forecast():
    r = pd.read_csv(RES / "forecast_runs.csv"); r = r[r.dataset == "HYB-P2"]
    fig = plt.figure(figsize=(7.2, 5.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.45, wspace=0.08)
    ax = fig.add_subplot(gs[0, :])
    pr = pd.read_csv(RES / "preds_HYB-P2_h1.csv", parse_dates=["time"]); w = pr.iloc[-3 * 96:]
    ax.plot(w.time, w.actual, color=INK, lw=1.4, label="Measured")
    for i, (m, c, ls) in enumerate([(PROPOSED, PAL[4], "-"), ("LSTM", PAL[0], "--"), ("Persistence", MUTED, ":")]):
        ax.plot(w.time, w[m], color=c, lw=1.1, ls=ls, label=d_(m))
    ax.set_ylabel("Hybrid power (p.u.)"); ax.legend(ncol=4, loc="upper left"); panel(ax, "a")
    ax.set_title("Last three test days, 15-min-ahead forecasts", loc="left", fontweight="normal", color=INK2)
    ms = [m for m in ORDER if m in r.model.unique()]
    for j, h in enumerate([1, 4]):
        ax = fig.add_subplot(gs[1, j]); g = r[r.horizon == h]
        mu = np.array([g[g.model == m].RMSE.mean() for m in ms])
        sd = np.array([g[g.model == m].RMSE.std(ddof=1) if (g.model == m).sum() > 1 else 0 for m in ms])
        col = [PAL[4] if m == PROPOSED else ("#c9a3b6" if "RBFNN" in m else "#b5b3ab") for m in ms]
        y = np.arange(len(ms))
        ax.barh(y, mu, xerr=sd, color=col, height=0.62, error_kw=dict(ecolor=INK2, lw=0.8, capsize=1.8))
        ax.set_yticks(y, [d_(m) for m in ms] if j == 0 else []); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_xlim(mu.min() * 0.9, mu.max() * 1.04)
        ax.set_xlabel("Test RMSE (p.u.)"); ax.set_title(f"Horizon {15 * h} min", loc="left")
        k = ms.index(PROPOSED); ax.text(mu[k] + sd[k], k, f" {mu[k]:.4f}", va="center", fontsize=6.5, color=INK)
        panel(ax, "bc"[j])
    save(fig, "Fig3_forecast")


def fig_optimiser():
    c = pd.read_csv(RES / "curves.csv"); c = c[(c.dataset == "HYB-P2") & (c.horizon == 1)]
    r = pd.read_csv(RES / "forecast_runs.csv"); r = r[(r.dataset == "HYB-P2") & r.val_rmse.notna()]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    series = [("GWO-RBFNN (no FW)", PAL[4], "-"), ("GWO-RBFNN", PAL[0], "--"), ("PSO-RBFNN", PAL[1], "-."), ("WOA-RBFNN", PAL[2], ":"), ("RS-RBFNN", MUTED, "-")]
    for m, col, ls in series:
        g = c[c.model == m].groupby("iter").val_rmse; mu, sd = g.mean(), g.std()
        ax.plot(mu.index, mu, color=col, ls=ls, label=d_(m)); ax.fill_between(mu.index, mu - sd, mu + sd, color=col, alpha=0.10, lw=0)
    ax.set_xlabel("Iteration"); ax.set_ylabel("Best validation RMSE (p.u.)"); ax.legend(fontsize=6); panel(ax, "a")
    ax.set_title("Convergence, 15 min ahead (10 seeds)", loc="left", fontweight="normal", color=INK2)
    ax = axs[1]
    for (m, col, mk) in [("GWO-RBFNN (no FW)", PAL[4], "v"), ("GWO-RBFNN", PAL[0], "o"), ("PSO-RBFNN", PAL[1], "s"), ("WOA-RBFNN", PAL[2], "^"), ("RS-RBFNN", MUTED, "D")]:
        g = r[(r.model == m) & (r.horizon == 1)]
        ax.scatter(g.val_rmse, g.RMSE, s=16, color=col, marker=mk, label=d_(m), edgecolor="white", linewidth=0.4)
    lo, hi = r[r.horizon == 1][["val_rmse", "RMSE"]].min().min(), r[r.horizon == 1][["val_rmse", "RMSE"]].max().max()
    ax.set_xlabel("Validation RMSE (p.u.)"); ax.set_ylabel("Test RMSE (p.u.)"); panel(ax, "b")
    ax.legend(fontsize=6, loc="upper right", handletextpad=0.2)
    ax.set_title("Each point is one seed", loc="left", fontweight="normal", color=INK2)
    save(fig, "Fig6_ablation")


# ------------------------------------------------------------------ Fig 5-6: link
# colour = detector (fixed across all figures), line style / marker fill = HARQ scheme
DET_COL = {"mmse": PAL[0], "mmse_sic": PAL[1], "ml": PAL[2], "rbf": PAL[3], "gwo_rbf": PAL[4]}
DET_MK = {"mmse": "o", "mmse_sic": "s", "ml": "^", "rbf": "D", "gwo_rbf": "v"}
DET_LBL = {"mmse": "MMSE", "mmse_sic": "MMSE-SIC", "ml": "ML (est. CSI)", "rbf": "RBF", "gwo_rbf": "GWO-RBF"}
SCH_LS = {"none": "-", "cc": "--", "nc": ":"}
SCH_LBL = {"none": "", "cc": " + CC-HARQ", "nc": " + NC-HARQ"}


def _line(ax, x, y, det, sch, log=False, floor=None):
    x, y = np.asarray(x), np.asarray(y, float)
    if floor is not None:
        y = np.where(y > 0, y, np.nan)  # zero observed errors are not plotted (below resolution)
    (ax.semilogy if log else ax.plot)(x, y, color=DET_COL[det], ls=SCH_LS[sch], marker=DET_MK[det],
                                      mfc="white" if sch == "cc" else DET_COL[det], label=DET_LBL[det] + SCH_LBL[sch])


def fig_link():
    d = pd.read_csv(RES / "link_vs_snr.csv"); g = d.groupby(["method", "scheme", "snr_db"]).mean(numeric_only=True).reset_index()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.1), gridspec_kw=dict(wspace=0.42))
    for det in ["mmse", "mmse_sic", "ml", "rbf", "gwo_rbf"]:
        s = g[(g.method == det) & (g.scheme == "none")]
        _line(axs[0], s.snr_db, s.BER, det, "none", log=True, floor=True)
        _line(axs[1], s.snr_db, s.PER, det, "none", log=True, floor=True)
    axs[0].set_ylabel("Bit error rate"); axs[1].set_ylabel("Packet error rate (single round)")
    for ax in axs[:2]: ax.set_xlabel("SNR (dB)")
    axs[0].legend(loc="lower left", fontsize=6); panel(axs[0], "a"); panel(axs[1], "b")
    ax = axs[2]
    for det, sch in [("gwo_rbf", "none"), ("gwo_rbf", "cc"), ("gwo_rbf", "nc"), ("ml", "nc"), ("mmse_sic", "nc")]:
        s = g[(g.method == det) & (g.scheme == sch)]
        _line(ax, s.snr_db, s.throughput, det, sch)
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Goodput (bit per channel use)"); ax.set_ylim(0, 4.3); panel(ax, "c")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=6, bbox_to_anchor=(0.5, -0.02))
    save(fig, "Fig5_link")


def fig_load():
    d = pd.read_csv(RES / "link_vs_load.csv"); g = d.groupby(["method", "scheme", "Nr"]).mean(numeric_only=True).reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.32))
    for det, sch in [("mmse", "none"), ("mmse_sic", "none"), ("ml", "none"), ("gwo_rbf", "none"), ("gwo_rbf", "nc")]:
        s = g[(g.method == det) & (g.scheme == sch)]; lf = 8 / s.Nr
        _line(axs[0], lf, s.PER, det, sch, log=True, floor=True)
        _line(axs[1], lf, s.throughput, det, sch)
    for ax in axs:
        ax.set_xlabel(r"Loading factor $N_t/N_r$"); ax.axvline(1.0, color=MUTED, lw=0.8, ls=":")
    axs[0].set_ylabel("Packet error rate"); axs[1].set_ylabel("Goodput (bit per channel use)")
    axs[0].set_ylim(8e-5, 1.6)
    axs[0].text(1.03, 1.15e-4, "GWO-RBF + NC-HARQ: no packet errors observed\n" r"for $N_t/N_r \leq 2$ (single point at 2.67)", fontsize=5.8, color=INK2)
    axs[1].legend(fontsize=6, loc="lower left"); panel(axs[0], "a"); panel(axs[1], "b")
    save(fig, "Fig6_loading")


def fig_link_combined():
    """Fig. 4: (a) BER, (b) PER, (c) goodput vs SNR; (d) PER and (e) goodput vs loading factor at 6 dB."""
    d = pd.read_csv(RES / "link_vs_snr.csv"); g = d.groupby(["method", "scheme", "snr_db"]).mean(numeric_only=True).reset_index()
    L = pd.read_csv(RES / "link_vs_load.csv"); gl = L.groupby(["method", "scheme", "Nr"]).mean(numeric_only=True).reset_index()
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 6, hspace=0.55, wspace=1.6)
    ax = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
          fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6])]
    dets = ["mmse", "mmse_sic", "ml", "rbf", "gwo_rbf"]
    for det in dets:
        s_ = g[(g.method == det) & (g.scheme == "none")]
        _line(ax[0], s_.snr_db, s_.BER, det, "none", log=True, floor=True)
        _line(ax[1], s_.snr_db, s_.PER, det, "none", log=True, floor=True)
    for det, sch in [("gwo_rbf", "cc"), ("gwo_rbf", "nc"), ("ml", "nc"), ("mmse_sic", "nc")]:
        s_ = g[(g.method == det) & (g.scheme == sch)]
        _line(ax[2], s_.snr_db, s_.throughput, det, sch)
    s_ = g[(g.method == "gwo_rbf") & (g.scheme == "none")]; _line(ax[2], s_.snr_db, s_.throughput, "gwo_rbf", "none")
    ax[0].set_ylabel("Bit error rate"); ax[1].set_ylabel("Packet error rate"); ax[2].set_ylabel("Goodput (bit/c.u.)")
    for a_ in ax[:3]: a_.set_xlabel("SNR (dB)")
    ax[2].set_ylim(0, 4.3)
    for det, sch in [("mmse", "none"), ("mmse_sic", "none"), ("ml", "none"), ("gwo_rbf", "none"), ("gwo_rbf", "nc")]:
        s_ = gl[(gl.method == det) & (gl.scheme == sch)]; lf = 8 / s_.Nr
        _line(ax[3], lf, s_.PER, det, sch, log=True, floor=True)
        _line(ax[4], lf, s_.throughput, det, sch)
    for a_ in ax[3:]:
        a_.set_xlabel(r"Loading factor $N_t/N_r$ (SNR 6 dB)"); a_.axvline(1.0, color=MUTED, lw=0.8, ls=":")
    ax[3].set_ylabel("Packet error rate"); ax[4].set_ylabel("Goodput (bit/c.u.)"); ax[3].set_ylim(8e-5, 1.6)
    ax[3].text(1.03, 1.15e-4, "GWO-RBF + NC-HARQ: no errors observed\n" r"for $N_t/N_r \leq 2$", fontsize=5.6, color=INK2)
    for a_, l in zip(ax, "abcde"): panel(a_, l)
    hs, ls_ = [], []
    for a_ in (ax[1], ax[2]):
        for h_, l_ in zip(*a_.get_legend_handles_labels()):
            if l_ not in ls_: hs.append(h_); ls_.append(l_)
    fig.legend(hs, ls_, loc="upper center", ncol=4, fontsize=6, bbox_to_anchor=(0.5, 1.02))
    save(fig, "Fig4_link")


# ------------------------------------------------------------------ Fig 7: end-to-end
def fig_e2e():
    d = pd.read_csv(RES / "e2e.csv"); ideal = d[d.method == "ideal"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.4))
    for j, h in enumerate([1, 4]):
        ax = axs[j]; dh = d[(d.horizon == h) & (d.model == "GWO-RBFNN")]
        for det, sch in [("mmse", "none"), ("mmse_sic", "none"), ("ml", "none"), ("gwo_rbf", "none"), ("gwo_rbf", "cc"), ("gwo_rbf", "nc")]:
            s = dh[(dh.method == det) & (dh.scheme == sch)].groupby("snr_db").RMSE.mean()
            _line(ax, s.index, s.values, det, sch)
        iv = ideal[(ideal.horizon == h) & (ideal.model == "GWO-RBFNN")].RMSE.mean()
        ax.axhline(iv, color=INK, lw=0.9, ls=":"); ax.text(10, iv * 0.985, "error-free link", va="top", ha="right", fontsize=6, color=INK)
        ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Forecast RMSE (p.u.)"); ax.set_title(f"GWO-RBFNN, {15 * h} min ahead", loc="left")
        panel(ax, "ab"[j])
    axs[0].legend(fontsize=5.6, loc="upper right")
    ax = axs[2]; dh = d[(d.horizon == 1) & (d.method == "gwo_rbf") & (d.scheme == "none")]
    for i, m in enumerate(["GWO-RBFNN", "LSTM", "Ridge"]):
        s = dh[dh.model == m].groupby("snr_db").RMSE.mean()
        ax.semilogy(s.index, s.values, color=[INK, MUTED, PAL[6]][i], marker=["o", "s", "^"][i], ls=["-", "--", "-."][i], label=m)
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Forecast RMSE (p.u., log)"); ax.set_title("Forecasters, GWO-RBF link", loc="left")
    ax.legend(fontsize=6); panel(ax, "c")
    save(fig, "Fig5_end_to_end")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["framework", "data", "forecast", "link_combined", "e2e", "optimiser"]
    for w in which:
        if w == "forecast": table_forecast()
        globals()[f"fig_{w}"](); print("done", w)
