"""Revised figures (Revision 1) -> figures/rev1/. Figs 1 and 2 are unchanged and copied; Figs 3-6 gain panels:
  Fig 3d residual distributions (whole test period and ramp periods)
  Fig 4f channel sensitivity, Fig 4g imperfect overhearing
  Fig 5d clean-trained vs link-aware forecasters
  Fig 6c optimisers in the three-parameter space (incl. I-GWO and Bayesian optimisation), Fig 6d learning curves
"""
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import figures as F
from figures import PAL, INK, INK2, MUTED, panel, _line, d_, PROPOSED, ORDER

ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"; R1 = RES / "rev1"
OUT = ROOT / "figures" / "rev1"; OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3():
    r = pd.read_csv(RES / "forecast_runs.csv"); r = r[r.dataset == "HYB-P2"]
    fig = plt.figure(figsize=(7.2, 7.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.25, 1.0], hspace=0.5, wspace=0.08)
    ax = fig.add_subplot(gs[0, :])
    pr = pd.read_csv(RES / "preds_HYB-P2_h1.csv", parse_dates=["time"]); w = pr.iloc[-3 * 96:]
    ax.plot(w.time, w.actual, color=INK, lw=1.4, label="Measured")
    for m, c, ls in [(PROPOSED, PAL[4], "-"), ("LSTM", PAL[0], "--"), ("Persistence", MUTED, ":")]:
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
    ax = fig.add_subplot(gs[2, :])
    e = pd.read_csv(R1 / "residuals.csv"); e = e[e.horizon == 1]
    models = ["GWO-RBFNN", "GRU", "LSTM", "SVR", "Ridge", "GBM", "Persistence"]
    pos, data_, cols = [], [], []
    for i, m in enumerate(models):
        for k, sub in enumerate([e[e.model == m], e[(e.model == m) & e.ramp]]):
            pos.append(i * 3 + k); data_.append(sub.error.values); cols.append(PAL[4] if m == "GWO-RBFNN" else ("#b5b3ab" if k == 0 else "#7a7870"))
    bp = ax.boxplot(data_, positions=pos, widths=0.8, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.0), boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for patch, c, p in zip(bp["boxes"], cols, pos):
        patch.set_facecolor(c); patch.set_alpha(0.55 if p % 3 == 0 else 0.95)
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.set_xticks([i * 3 + 0.5 for i in range(len(models))], models); ax.set_ylabel("Forecast error (p.u.)")
    ax.set_title("Error distribution, 15 min ahead: left box all test samples, right box 10% largest ramps", loc="left",
                 fontweight="normal", color=INK2)
    ax.grid(axis="x", visible=False); panel(ax, "d")
    save(fig, "Fig3_forecast")


def _chan_df():
    base = pd.read_csv(RES / "link_vs_snr.csv")
    base = base[(base.method == "gwo_rbf")].assign(channel="iid")
    base = base.rename(columns={"method": "variant"}); base["variant"] = "GWO-RBF"
    c = pd.read_csv(R1 / "link_channels.csv")
    return pd.concat([base[["variant", "scheme", "snr_db", "channel", "seed", "PER", "throughput"]],
                      c[["variant", "scheme", "snr_db", "channel", "seed", "PER", "throughput"]]])


CH_LBL = {"iid": "i.i.d. Rayleigh", "corr0.5": "correlated (0.5)", "corr0.8": "correlated (0.8)", "rician10": "Rician (10 dB)",
          "pathloss6": "unequal path loss (6 dB)", "static": "quasi-static", "combined": "combined"}
CH_COL = {"iid": INK, "corr0.5": PAL[0], "corr0.8": PAL[6], "rician10": PAL[2], "pathloss6": PAL[1], "static": PAL[3], "combined": PAL[7]}


def fig4():
    d = pd.read_csv(RES / "link_vs_snr.csv"); g = d.groupby(["method", "scheme", "snr_db"]).mean(numeric_only=True).reset_index()
    L = pd.read_csv(RES / "link_vs_load.csv"); gl = L.groupby(["method", "scheme", "Nr"]).mean(numeric_only=True).reset_index()
    fig = plt.figure(figsize=(7.2, 8.6))
    gs = fig.add_gridspec(3, 6, hspace=0.75, wspace=1.6)
    ax = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
          fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6]), fig.add_subplot(gs[2, 0:3]), fig.add_subplot(gs[2, 3:6])]
    for det in ["mmse", "mmse_sic", "ml", "rbf", "gwo_rbf"]:
        s_ = g[(g.method == det) & (g.scheme == "none")]
        _line(ax[0], s_.snr_db, s_.BER, det, "none", log=True, floor=True)
        _line(ax[1], s_.snr_db, s_.PER, det, "none", log=True, floor=True)
    for det, sch in [("gwo_rbf", "cc"), ("gwo_rbf", "nc"), ("ml", "nc"), ("mmse_sic", "nc"), ("gwo_rbf", "none")]:
        s_ = g[(g.method == det) & (g.scheme == sch)]; _line(ax[2], s_.snr_db, s_.throughput, det, sch)
    ax[0].set_ylabel("Bit error rate"); ax[1].set_ylabel("Packet error rate"); ax[2].set_ylabel("Goodput (bit/c.u.)")
    for a_ in ax[:3]: a_.set_xlabel("SNR (dB)")
    ax[2].set_ylim(0, 4.3)
    for det, sch in [("mmse", "none"), ("mmse_sic", "none"), ("ml", "none"), ("gwo_rbf", "none"), ("gwo_rbf", "nc")]:
        s_ = gl[(gl.method == det) & (gl.scheme == sch)]; lf = 8 / s_.Nr
        _line(ax[3], lf, s_.PER, det, sch, log=True, floor=True); _line(ax[4], lf, s_.throughput, det, sch)
    for a_ in ax[3:5]:
        a_.set_xlabel(r"Loading factor $N_t/N_r$ (SNR 6 dB)"); a_.axvline(1.0, color=MUTED, lw=0.8, ls=":")
    ax[3].set_ylabel("Packet error rate"); ax[4].set_ylabel("Goodput (bit/c.u.)"); ax[3].set_ylim(8e-5, 1.6)
    ax[3].text(1.03, 1.15e-4, "GWO-RBF + NC-HARQ: no errors observed\n" r"for $N_t/N_r \leq 2$", fontsize=5.6, color=INK2)
    # (f) channel sensitivity
    c = _chan_df(); gc = c.groupby(["channel", "scheme", "snr_db"]).PER.mean().reset_index()
    for ch in ["iid", "corr0.5", "static", "pathloss6", "combined"]:
        for sch, ls in [("none", "-"), ("nc", ":")]:
            s_ = gc[(gc.channel == ch) & (gc.scheme == sch)]; y = np.where(s_.PER > 0, s_.PER, np.nan)
            ax[5].semilogy(s_.snr_db, y, color=CH_COL[ch], ls=ls, marker="o" if sch == "none" else "v", ms=3,
                           mfc=CH_COL[ch], label=CH_LBL[ch] if sch == "none" else None)
    ax[5].set_xlabel("SNR (dB)"); ax[5].set_ylabel("Packet error rate (GWO-RBF)"); ax[5].set_ylim(5e-5, 1.5)
    ax[5].legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False); ax[5].text(0.98, 0.97, "solid: no HARQ\ndotted: NC-HARQ", transform=ax[5].transAxes,
                                                            ha="right", va="top", fontsize=5.6, color=INK2)
    # (g) overhearing
    o = pd.read_csv(R1 / "link_overhearing.csv")
    base = d[(d.method == "gwo_rbf") & (d.scheme.isin(["nc", "cc"])) & (d.snr_db <= 2)].copy()
    base["p_oh"] = np.where(base.scheme == "nc", 0.0, 1.0)
    o = pd.concat([o[["p_oh", "snr_db", "PER"]], base[["p_oh", "snr_db", "PER"]]])
    go = o.groupby(["snr_db", "p_oh"]).PER.mean().reset_index()
    for i, snr in enumerate([-4, -2, 0, 2]):
        s_ = go[go.snr_db == snr]; y = np.where(s_.PER > 0, s_.PER, np.nan)
        ax[6].semilogy(s_.p_oh, y, color=PAL[i], marker="o", label=f"{snr} dB")
    ax[6].set_xlabel(r"Overhearing failure probability $p_{oh}$"); ax[6].set_ylabel("Packet error rate (NC-HARQ)")
    ax[6].set_ylim(2e-4, 2.5); ax[6].legend(fontsize=6, loc="upper center", ncol=4, title="SNR", title_fontsize=6, frameon=False)
    for a_, l in zip(ax, "abcdefg"): panel(a_, l)
    hs, ls_ = [], []
    for a_ in (ax[1], ax[2]):
        for h_, l_ in zip(*a_.get_legend_handles_labels()):
            if l_ not in ls_: hs.append(h_); ls_.append(l_)
    fig.legend(hs, ls_, loc="upper center", ncol=4, fontsize=6, bbox_to_anchor=(0.5, 1.0))
    save(fig, "Fig4_link")


def fig5():
    d = pd.read_csv(RES / "e2e.csv"); ideal = d[d.method == "ideal"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), gridspec_kw=dict(wspace=0.3, hspace=0.45)); axs = axs.ravel()
    for j, h in enumerate([1, 4]):
        ax = axs[j]; dh = d[(d.horizon == h) & (d.model == "GWO-RBFNN")]
        for det, sch in [("mmse", "none"), ("mmse_sic", "none"), ("ml", "none"), ("gwo_rbf", "none"), ("gwo_rbf", "cc"), ("gwo_rbf", "nc")]:
            s = dh[(dh.method == det) & (dh.scheme == sch)].groupby("snr_db").RMSE.mean(); _line(ax, s.index, s.values, det, sch)
        iv = ideal[(ideal.horizon == h) & (ideal.model == "GWO-RBFNN")].RMSE.mean()
        ax.axhline(iv, color=INK, lw=0.9, ls=":"); ax.set_ylim(iv * 0.94, None); ax.text(1.0, iv * 0.99, "error-free link", va="top", ha="center", fontsize=6, color=INK)
        ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Forecast RMSE (p.u.)"); ax.set_title(f"GWO-RBFNN, {15 * h} min ahead", loc="left")
        panel(ax, "ab"[j])
    axs[0].legend(fontsize=5.6, loc="upper right")
    ax = axs[2]; dh = d[(d.horizon == 1) & (d.method == "gwo_rbf") & (d.scheme == "none")]
    for i, m in enumerate(["GWO-RBFNN", "LSTM", "Ridge"]):
        s = dh[dh.model == m].groupby("snr_db").RMSE.mean()
        ax.semilogy(s.index, s.values, color=[INK, MUTED, PAL[6]][i], marker=["o", "s", "^"][i], ls=["-", "--", "-."][i], label=m)
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Forecast RMSE (p.u., log)"); ax.set_title("Forecasters, GWO-RBF link", loc="left")
    ax.legend(fontsize=6); panel(ax, "c")
    ax = axs[3]; a = pd.read_csv(R1 / "e2e_aware.csv"); a = a[(a.variant == "GWO-RBF") & (a.scheme == "none")]
    for name, col, ls, mk in [("GWO-RBFNN", INK, "-", "o"), ("GWO-RBFNN, link-aware", PAL[4], "--", "s"),
                              ("GWO-RBFNN, link-aware + age", PAL[4], "-", "v"), ("LSTM", MUTED, "--", "s"),
                              ("LSTM, link-aware + age", PAL[0], "-", "D"), ("Ridge, link-aware + age", PAL[6], "-.", "^")]:
        s = a[a.model == name].groupby("snr_db").RMSE.mean()
        if len(s): ax.plot(s.index, s.values, color=col, ls=ls, marker=mk, ms=3.5, label=name + ("" if "aware" in name else " (clean-trained)"))
    iv = ideal[(ideal.horizon == 1) & (ideal.model == "GWO-RBFNN")].RMSE.mean(); ax.axhline(iv, color=INK, lw=0.9, ls=":")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Forecast RMSE (p.u.)"); ax.set_title("Link-aware training, GWO-RBF link, no HARQ", loc="left")
    ax.legend(fontsize=5.4); panel(ax, "d")
    save(fig, "Fig5_end_to_end")


def fig6():
    c = pd.read_csv(RES / "curves.csv"); c = c[(c.dataset == "HYB-P2") & (c.horizon == 1)]
    r = pd.read_csv(RES / "forecast_runs.csv"); r = r[(r.dataset == "HYB-P2") & r.val_rmse.notna()]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8), gridspec_kw=dict(wspace=0.3, hspace=0.45)); axs = axs.ravel()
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
    ax.set_xlabel("Validation RMSE (p.u.)"); ax.set_ylabel("Test RMSE (p.u.)"); panel(ax, "b")
    ax.legend(fontsize=6, loc="upper right", handletextpad=0.2)
    ax.set_title("Each point is one seed", loc="left", fontweight="normal", color=INK2)
    ax = axs[2]
    o = pd.read_csv(R1 / "fc_opt3.csv"); o = o[o.horizon == 1]
    g0 = r[(r.model == "GWO-RBFNN (no FW)") & (r.horizon == 1)]
    groups = [("GWO", g0.RMSE.values)] + [(k, o[o.model == f"{k}-RBFNN3"].RMSE.values) for k in ["IGWO", "BO", "PSO", "WOA", "RS"]]
    lbl = {"IGWO": "I-GWO"}
    bp = ax.boxplot([v for _, v in groups], widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color=INK))
    for i, patch in enumerate(bp["boxes"]): patch.set_facecolor(PAL[4] if i == 0 else "#c9a3b6"); patch.set_alpha(0.7)
    for i, (_, v) in enumerate(groups): ax.scatter(np.full(len(v), i + 1) + np.linspace(-0.12, 0.12, len(v)), v, s=7, color=INK, zorder=3)
    ax.set_xticks(range(1, len(groups) + 1), [lbl.get(k, k) for k, _ in groups]); ax.set_ylabel("Test RMSE (p.u.)")
    ax.set_title("Three-parameter search, 820 evaluations", loc="left", fontweight="normal", color=INK2); ax.grid(axis="x", visible=False)
    panel(ax, "c")
    ax = axs[3]; l = pd.read_csv(R1 / "fc_lc.csv")
    for m, col, mk in [("GWO-RBFNN3", PAL[4], "v"), ("LSTM", PAL[0], "s"), ("GRU", PAL[2], "^"), ("SVR", PAL[1], "D"), ("Ridge", MUTED, "o")]:
        g = l[l.model == m].groupby("frac").RMSE; mu, sd = g.mean(), g.std().fillna(0)
        ax.errorbar(100 * mu.index, mu, yerr=sd, color=col, marker=mk, ms=3.5, capsize=2, lw=1.2, label="GWO-RBFNN" if m == "GWO-RBFNN3" else m)
    ax.set_xscale("log"); ax.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
    ax.set_xlabel("Training data used (% of training period)"); ax.set_ylabel("Test RMSE (p.u.)"); ax.legend(fontsize=6)
    ax.set_title("Learning curves, 15 min ahead", loc="left", fontweight="normal", color=INK2); panel(ax, "d")
    save(fig, "Fig6_ablation")


if __name__ == "__main__":
    import sys
    for n in ("Fig1_framework", "Fig2_data"):
        for ext in ("png", "pdf"):
            shutil.copy(ROOT / "figures" / f"{n}.{ext}", OUT / f"{n}.{ext}")
    for w in (sys.argv[1:] or ["fig3", "fig4", "fig5", "fig6"]):
        globals()[w](); print("done", w)
