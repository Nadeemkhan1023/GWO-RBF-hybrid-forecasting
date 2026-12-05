"""Supplementary Information for Revision 1 -> Rev1/Supplementary_Information_Rev1.docx

Tables S1-S4 as in the original submission; S5-S21 new (revision). Algorithms S1-S4 (pseudocode).
Tables whose result files are missing are reported and skipped (rerun after the experiments finish).
Usage: python build_supplementary_rev1.py
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT

ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"; R1 = RES / "rev1"
sys.path.insert(0, str(ROOT / "code"))
from metrics import dm_test

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
sec = doc.sections[0]
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.0); s.top_margin = s.bottom_margin = Cm(2.0)
doc.add_heading("Supplementary Information", 0)
doc.add_paragraph("Grey wolf-optimised radial basis function learning for overloaded sensor uplinks and hybrid "
                  "solar-wind power forecasting").runs[0].bold = True
doc.add_paragraph("Khawaja T. Tasneem, Sharmila A. J. Francis and Nadeem A. Khan")
doc.add_paragraph("Contents: Supplementary Tables S1-S21 and Supplementary Algorithms S1-S4. Tables S1-S4 were part of the original "
                  "submission; Tables S5-S21 and the algorithms were added in the revision. All values are computed by the code in the "
                  "Zenodo deposit (see Code availability); every table states the script and result file it comes from.")
MISSING = []
NAMES = {"mmse": "MMSE", "mmse_sic": "MMSE-SIC", "ml": "ML", "rbf": "RBF", "gwo_rbf": "GWO-RBF"}
SCH = {"none": "single transmission", "cc": "CC-HARQ", "nc": "NC-HARQ"}
DISP = {"GWO-RBFNN (no FW)": "GWO-RBFNN", "GWO-RBFNN": "GWO-RBFNN + FW", "RBFNN": "RBFNN (untuned)",
        "GWO-RBFNN3": "GWO-RBFNN", "PSO-RBFNN3": "PSO-RBFNN", "WOA-RBFNN3": "WOA-RBFNN", "RS-RBFNN3": "RS-RBFNN",
        "IGWO-RBFNN3": "I-GWO-RBFNN", "BO-RBFNN3": "BO-RBFNN"}
pct = lambda v: f"{100 * v:.2f}%"
f4 = lambda v: "-" if pd.isna(v) else f"{v:.4f}"
pfmt = lambda p: "-" if p is None or pd.isna(p) else (f"{p:.3f}" if p >= 1e-3 else f"{p:.1e}")


def table(df, caption, note=None, size=8):
    p = doc.add_paragraph(); p.add_run(caption.split(".")[0] + ".").bold = True; p.add_run(caption[len(caption.split(".")[0]) + 1:])
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"
    for i, c in enumerate(df.columns):
        t.rows[0].cells[i].text = str(c)
        for r in t.rows[0].cells[i].paragraphs[0].runs: r.bold = True
    for _, r in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(r): cells[i].text = str(v)
    for row in t.rows:
        for c in row.cells:
            for pp in c.paragraphs:
                for rr in pp.runs: rr.font.size = Pt(size)
    if note: doc.add_paragraph(note).runs[0].font.size = Pt(8)
    doc.add_paragraph()


def need(*files):
    miss = [f for f in files if not (R1 / f).exists() and not (RES / f).exists()]
    if miss: MISSING.extend(miss)
    return not miss


def rd(f):
    return pd.read_csv(R1 / f if (R1 / f).exists() else RES / f)


def mean_sd(s, nd=4):
    s = pd.Series(s).dropna()
    return f"{s.mean():.{nd}f}" + (f" ± {s.std(ddof=1):.{nd}f}" if len(s) > 1 else "")


link = pd.read_csv(RES / "link_vs_snr.csv")
runs = pd.read_csv(RES / "forecast_runs.csv")

# ---------------------------------------------------------------- S1-S4 (original submission)
ft = pd.read_csv(RES / "Table_forecast.csv"); ft = ft[ft.dataset == "HYB-P2"]
ft = ft.copy()
for c in ["RMSE", "MAE", "MSE", "R2", "MAPE_%"]:
    ft[c] = [str(v).replace(" ± 0.0000", "").replace(" ± 0.00", "") if r == 1 else v for v, r in zip(ft[c], ft["runs"])]
ft = ft[["horizon_min", "model", "runs", "RMSE", "MAE", "MSE", "R2", "MAPE_%", "DM_p", "train_time_s"]].fillna("-")
ft.columns = ["Horizon (min)", "Model", "Runs", "RMSE", "MAE", "MSE", "R²", "MAPE (%)", "P (DM)", "Time (s)"]
table(ft, "Supplementary Table S1. Forecasting accuracy of all models on the Plant 2 hybrid test period (482 samples at 15 min, 481 at 1 h; mean ± standard "
          "deviation over 10 seeds; single run for deterministic models). MAPE over samples above 5% of capacity. P: two-sided "
          "Diebold-Mariano test (Harvey-Leybourne-Newbold correction) against the proposed GWO-RBFNN. Time: training incl. tuning, one CPU thread.")

g = link.groupby(["method", "scheme", "snr_db"]).mean(numeric_only=True).reset_index(); g = g[g.snr_db.isin([-2, 0, 4, 8])]
s2 = pd.DataFrame({"Receiver": g.method.map(NAMES), "HARQ": g.scheme.map({"none": "-", "cc": "CC-HARQ", "nc": "NC-HARQ"}),
                   "SNR (dB)": g.snr_db.astype(int), "PER": g.PER.map(pct), "Goodput (bit/c.u.)": g.throughput.round(2),
                   "Mean rounds": g.avg_rounds.round(2), "Energy/bit": g.energy_per_bit.round(2), "Undetected": g.undetected.map(pct)})
table(s2, "Supplementary Table S2. Link-level results at selected SNRs (mean of 3 seeds × 1,000 frames; Nt = 8, Nr = 4, i.i.d. Rayleigh, "
          "error-free overhearing). Energy per correctly delivered payload bit in units of the symbol energy; undetected = CRC-undetected packet errors.")

ORDER = ["Persistence", "Ridge", "GBM", "ANN", "DNN", "LSTM", "GRU", "CNN", "RBFNN", "PSO-RBFNN", "WOA-RBFNN", "GWO-RBFNN", "GWO-RBFNN (no FW)"]
rows, preds = [], {}
for f in sorted((RES / "runs").glob("*.pkl")):
    if not f.name.startswith(("HYB-P1", "WIND-T1")): continue
    r, p, c, idx, yte = pickle.load(open(f, "rb")); rows.append(r)
    if p is not None: preds.setdefault((r["dataset"], r["horizon"]), {"actual": yte})[r["model"]] = p
d = pd.DataFrame(rows); out = []
for ds, label in [("HYB-P1", "Hybrid, PV Plant 1 + wind"), ("WIND-T1", "Wind turbine, full year 2018")]:
    for m in [m for m in ORDER if m in set(d[d.dataset == ds].model)]:
        row = {"Data set": label, "Model": DISP.get(m, m)}
        for h, hl in [(1, "15 min"), (4, "1 h")]:
            gg = d[(d.dataset == ds) & (d.horizon == h) & (d.model == m)]
            if gg.empty: row[f"RMSE {hl}"] = row[f"P {hl}"] = "n/a"; continue
            row[f"RMSE {hl}"] = mean_sd(gg.RMSE)
            P = preds.get((ds, h), {}); ref = "GWO-RBFNN (no FW)"
            row[f"P {hl}"] = pfmt(dm_test(P["actual"], P[ref], P[m], h=h)[1]) if (m != ref and m in P and ref in P) else "-"
        out.append(row)
table(pd.DataFrame(out), "Supplementary Table S3. Generalisation: test RMSE (p.u.; mean ± s.d. over 5 seeds) on a hybrid built from PV Plant 1 "
      "and on the full-year wind turbine. P: Diebold-Mariano test against the GWO-RBFNN. Same features, 70/15/15 chronological splits and budgets as the main experiment.")

a = pd.read_csv(RES / "detector_ablation.csv").groupby(["snr", "variant"]).PER.mean().unstack()[["alpha only", "dd, alpha=1", "full"]]
ml = link[(link.method == "ml") & (link.scheme == "none")].groupby("snr_db").PER.mean()
table(pd.DataFrame({"SNR (dB)": a.index.astype(int), "ML (est. CSI)": [pct(ml[s]) for s in a.index],
                    "GWO width, no refinement": a["alpha only"].map(pct).values, "Refinement, default width": a["dd, alpha=1"].map(pct).values,
                    "GWO-RBF (width + refinement)": a["full"].map(pct).values}),
      "Supplementary Table S4. Ablation of the GWO-RBF detector: single-round PER (3 seeds × 1,000 frames). Tuned width α = 1.13, "
      "refinement weight η = 0.96, three refinement passes; 'default width' uses α = 1. See Table S16 for the factorial attribution.")

# ---------------------------------------------------------------- S5 seed variability
sv = rd("seed_variability.csv")
sv["Model"] = sv.model
s5 = pd.DataFrame({"Horizon": sv.horizon.map({1: "15 min", 4: "1 h"}), "Model": sv.Model, "Runs": sv.runs,
                   "RMSE mean": sv["mean"].map(f4), "s.d.": sv.sd.map(f4), "95% CI": [f"{a:.4f}-{b:.4f}" if r > 1 else "-" for a, b, r in zip(sv.ci_lo, sv.ci_hi, sv.runs)],
                   "Best": sv.best.map(f4), "Worst": sv.worst.map(f4),
                   "Rank mean (best-worst)": [f"{a:.1f} ({int(b)}-{int(c)})" for a, b, c in zip(sv.rank_mean, sv.rank_best, sv.rank_worst)]})
s5 = s5.sort_values(["Horizon", "RMSE mean"], ascending=[False, True])
table(s5, "Supplementary Table S5. Seed-level variability of test RMSE (p.u.) on the main data set. 95% CI: Student-t interval of the mean "
          "over seeds. Rank: rank of the model among all 16 forecasters within each seed (deterministic models enter every seed with "
          "their single result). Source: rev1_analysis.py, seed_variability.csv.")

# ---------------------------------------------------------------- S6 DM + TOST
dm = rd("dm_tost.csv"); dm["Model"] = dm.model
table(pd.DataFrame({"Horizon": dm.horizon.map({1: "15 min", 4: "1 h"}), "Competitor": dm.Model, "DM statistic": dm.DM.round(2),
                    "P (DM)": dm.P.map(pfmt), "MSE difference (%)": dm.diff_pct.round(1),
                    "95% CI (%)": [f"{a:+.1f} to {b:+.1f}" for a, b in zip(dm.ci_lo_pct, dm.ci_hi_pct)], "P (TOST, ±2% RMSE)": dm.P_TOST.map(pfmt)}),
      "Supplementary Table S6. Significance and equivalence tests against the GWO-RBFNN (seed-0 predictions, 482 test samples at 15 min, 481 at 1 h). MSE difference: "
      "mean loss differential (competitor minus GWO-RBFNN) relative to the GWO-RBFNN's MSE; positive = competitor worse. TOST: two one-sided "
      "tests of equivalence within ±4% MSE (≈ ±2% RMSE); P < 0.05 would establish equivalence. A non-significant DM test with a large TOST P "
      "value means the data cannot distinguish the models, not that they are equivalent. Source: dm_tost.csv.")

# ---------------------------------------------------------------- S7 ramp
rp = rd("ramp_eval.csv"); rp["Model"] = rp.model
table(pd.DataFrame({"Horizon": rp.horizon.map({1: "15 min", 4: "1 h"}), "Model": rp.Model, "RMSE all": rp.RMSE_all.map(f4),
                    "RMSE ramp": rp.RMSE_ramp.map(f4), "MAE ramp": rp.MAE_ramp.map(f4), "RMSE daytime": rp.RMSE_day.map(f4),
                    "RMSE high variability": rp.RMSE_highvar.map(f4), "P ramp (DM)": rp.P_ramp.map(pfmt)}).sort_values(["Horizon", "RMSE ramp"], ascending=[False, True]),
      f"Supplementary Table S7. Error in ramp and high-variability periods (seed 0). Ramp: the 10% of test samples (n = {int(rp.n_ramp.iloc[0])}) "
      f"with the largest |P(t+h) - P(t)|; daytime: actual output > 5% of capacity; high variability: top quartile of the 4-h rolling standard "
      f"deviation (n = {int(rp.n_highvar.iloc[0])}). P ramp: DM test (lag-0 variance) against the GWO-RBFNN on ramp samples. Source: ramp_eval.csv.")

# ---------------------------------------------------------------- S8 thresholds per seed
th = rd("threshold_seeds.csv")
th = th[th.method.isin(["gwo_rbf", "ml", "mmse_sic"])]
s8 = []
for (k, m, s), gg in th.groupby(["kind", "method", "scheme"]):
    v = gg.threshold_dB.dropna()
    if v.empty: rng_ = "not reached"
    elif k.startswith("e2e"): rng_ = f"{v.min():.0f}-{v.max():.0f} dB" if v.min() != v.max() else f"{v.min():.0f} dB"
    else: rng_ = f"{v.min():.1f} to {v.max():.1f} dB"
    s8.append({"Criterion": "Link: PER = 1%" if k.startswith("link") else "End to end: RMSE within 0.5% of error-free",
               "Receiver": NAMES[m], "Scheme": SCH[s], "Seeds": len(gg), "Range over seeds": rng_,
               "Mean": "-" if v.empty else f"{v.mean():.1f} dB"})
table(pd.DataFrame(s8), "Supplementary Table S8. Seed dependence of the SNR thresholds. Link: SNR at which PER = 1% (log-linear interpolation; "
      "3 seeds × 1,000 frames). End to end: lowest SNR on the 2-dB grid from which the forecast RMSE stays within 0.5% of the error-free "
      "reference (5 seeds). Source: rev1_analysis.py, threshold_seeds.csv.")

# ---------------------------------------------------------------- S9 tuning budgets and selected configurations
base = runs[runs.dataset == "HYB-P2"]
gw = base[base.model == "GWO-RBFNN (no FW)"]
orig = [
    ("GWO-RBFNN", "K ∈ [8, 160], ρ ∈ [0.1, 10] (log), λ ∈ [1e-8, 1] (log); GWO 20 wolves × 40 it.", "820 (closed-form fits)",
     lambda h: (lambda g: f"K = {g.K.min():.0f}-{g.K.max():.0f}, ρ = {g.rho.min():.2f}-{g.rho.max():.2f}, "
                         f"λ = {g.lam.min():.1e}-{g.lam.max():.1e} (range over seeds)")(gw[gw.horizon == h]), "GWO-RBFNN (no FW)"),
    ("Ridge", "α ∈ {1e-4, ..., 10} (6 values)", "6", lambda h: "grid optimum (validation)", "Ridge"),
    ("SVR", "C ∈ {0.1, 1, 10} × ε ∈ {0.005, 0.02}, RBF kernel, γ = scale", "6", lambda h: "grid optimum (validation)", "SVR"),
    ("GBM", "fixed: lr 0.05, 31 leaves, min. 20 per leaf, ≤500 it.", "1 + early stopping", lambda h: "-", "GBM"),
    ("DNN (ANN: same protocol, 64 units)", "fixed: 128-64-32 ReLU, L2 1e-4", "1 + early stopping", lambda h: "-", "DNN"),
    ("LSTM (RNN, GRU, CNN: same protocol)", "fixed: 64 units (CNN: 32 filters), head 32", "1 + early stopping", lambda h: "-", "LSTM"),
]
s9 = []
for h, hl in [(1, "15 min"), (4, "1 h")]:
    for name, space, n, sel, key in orig:
        gg = base[(base.horizon == h) & (base.model == key)]
        vr = gg.val_rmse.dropna()
        s9.append({"Horizon": hl, "Protocol": "original", "Model": name, "Search space": space, "Configs": n, "Selected": sel(h),
                   "Val. RMSE": f4(vr.mean()) if len(vr) else "-", "Test RMSE": mean_sd(gg.RMSE), "Train time (s)": f"{gg.time_s.mean():.1f}"})
SPACES = {"SVR": "C ∈ [0.01, 100], ε ∈ [1e-3, 0.05], γ ∈ [0.01, 1] (log-uniform)",
          "GBM": "lr ∈ [0.01, 0.3], leaves ∈ {7, 15, 31, 63}, min. leaf ∈ {5, 10, 20, 50}, L2 ∈ [1e-4, 1]",
          "MLP": "1-3 layers, width ∈ {32, 64, 128, 256}, L2 ∈ [1e-6, 1e-2], lr ∈ [1e-4, 1e-2]",
          "LSTM": "hidden ∈ {16, 32, 64, 128}, layers ∈ {1, 2}, dropout ∈ {0, 0.1, 0.2}, weight decay, lr, look-back L",
          "GRU": "as LSTM"}
if need("fc_tuned_search.csv", "fc_tuned.csv"):
    ts, tf = rd("fc_tuned_search.csv"), rd("fc_tuned.csv")
    for (h, m), gg in tf.groupby(["horizon", "model"]):
        srch = ts[(ts.horizon == h) & (ts.model == m)]
        best = srch.sort_values("val_rmse").iloc[0]
        cfg = json.loads(best.cfg)
        cfg_s = ", ".join(f"{k} = {v:.3g}" if isinstance(v, float) else f"{k} = {v}" for k, v in cfg.items())
        s9.append({"Horizon": {1: "15 min", 4: "1 h"}[h], "Protocol": "random search", "Model": m, "Search space": SPACES[m],
                   "Configs": str(len(srch)), "Selected": cfg_s, "Val. RMSE": f4(best.val_rmse), "Test RMSE": mean_sd(gg.RMSE),
                   "Train time (s)": f"{srch.time_s.sum():.0f} search + {gg.time_s.mean():.1f}"})
table(pd.DataFrame(s9), "Supplementary Table S9. Tuning protocols, budgets and selected hyper-parameters on the main data set. 'Original': the "
      "protocol of the main comparison (Table S1); 'random search': the re-tuned baselines added in the revision (15 configurations on validation "
      "RMSE with seed 0, then 5 seeds of the selected configuration; SVR is deterministic). Val. RMSE: validation-set RMSE of the selected "
      "configuration ('-': not recorded for the original protocol; test RMSE of all models in Table S1). Train time: mean per run (one CPU thread); for random search, total search time + time of the final fit. "
      "Sources: forecast_runs.csv, fc_tuned_search.csv, fc_tuned.csv.", size=7)

# ---------------------------------------------------------------- S10 complexity
if need("complexity_forecasters.csv", "complexity_detectors.csv"):
    cf, cd = rd("complexity_forecasters.csv"), rd("complexity_detectors.csv")
    table(pd.DataFrame({"Forecaster": cf.model, "Parameters": cf.parameters.map(lambda v: f"{v:,}"), "Memory (kB)": cf.memory_kB.round(1),
                        "FLOPs / forecast": cf.flops_per_forecast.map(lambda v: f"{v:,.0f}"),
                        "Inference, batch (µs / forecast)": (1e3 * cf.infer_ms_per_forecast_batch).round(1),
                        "Inference, single (ms)": cf.infer_ms_single.round(2), "Training (s)": cf.train_s.round(1)}),
          "Supplementary Table S10a. Computational cost of the forecasters (Plant 2 hybrid, 15 min ahead). FLOPs: analytic count per forecast "
          "(multiply and add counted separately; exponential = 15 FLOPs). Inference: median of repeated runs, single CPU thread (AMD Ryzen 5 "
          "7530U), batch = whole test set, single = one sample incl. framework overhead. Training: mean incl. tuning (Table S1). Memory: model "
          "parameters (float64; float32 for PyTorch models). Source: rev1_complexity.py.")
    cols = {"detector": "Detector", "flops_per_frame_single_round": "FLOPs / frame", "ms_per_frame_single_round": "ms / frame (single round)",
            "ms_per_frame_cc_0dB": "ms / frame, CC-HARQ at 0 dB", "ms_per_frame_nc_0dB": "ms / frame, NC-HARQ at 0 dB", "memory_kB": "Memory (kB)"}
    cd = cd[[c for c in cols if c in cd]].rename(columns=cols)
    cd["FLOPs / frame"] = cd["FLOPs / frame"].map(lambda v: f"{v:,.0f}")
    table(cd.round(3).fillna("-"), "Supplementary Table S10b. Computational cost of the detectors per frame (8 nodes × 24 data symbols plus 8 pilot symbols, "
          "Nr = 4). FLOPs: analytic real operations for one detection round incl. channel estimation (complex multiply-accumulate = 8 FLOPs); "
          "for GWO-RBF incl. the refinement passes. Time: measured per frame in the Python simulator (incl. channel generation), single "
          "thread; HARQ columns incl. all retransmission rounds. Memory: candidate set or filter matrix (complex128).")

# ---------------------------------------------------------------- S11 rolling origin
KEYM = ["Persistence", "Ridge", "SVR", "LSTM", "GRU", "GWO-RBFNN3"]
if need("fc_roll.csv"):
    rl = rd("fc_roll.csv")
    piv = rl.groupby(["model", "fold"]).RMSE.mean().unstack()
    piv["All windows"] = rl.groupby("model").RMSE.mean()
    rk = rl.groupby(["fold", "model"]).RMSE.mean().groupby(level=0).rank().groupby(level=1).mean()
    piv = piv.reindex([m for m in KEYM if m in piv.index])
    s11 = pd.DataFrame({"Model": [DISP.get(m, m) for m in piv.index]})
    for c in piv.columns:
        s11[f"Window {c + 1}" if not isinstance(c, str) else c] = piv[c].map(f4).values
    s11["Mean rank"] = rk.reindex(piv.index).round(1).values
    table(s11, "Supplementary Table S11. Rolling-origin evaluation, 15 min ahead: test RMSE (p.u.) in four consecutive windows covering the last "
          "half of the main record (each ≈ 4 days; preceding 10% for validation, all earlier data for training). Mean of 3 seeds for stochastic "
          "models. Mean rank over windows. Source: fc_roll.csv.")

# ---------------------------------------------------------------- S12 alternative pairings
if need("fc_alt.csv"):
    al = rd("fc_alt.csv")
    LBL = {"HYB-P2-W-Jan": "Wind Jan", "HYB-P2-W-Jul": "Wind Jul", "HYB-P2-W-Nov": "Wind Nov", "PV-P2": "PV only"}
    piv = al.groupby(["model", "dataset"]).RMSE.mean().unstack()
    r2 = al.groupby(["model", "dataset"]).R2.mean().unstack()
    main = base[base.horizon == 1].groupby("model").RMSE.mean()
    piv = piv.reindex([m for m in KEYM if m in piv.index])
    s12 = pd.DataFrame({"Model": [DISP.get(m, m) for m in piv.index]})
    s12["Main (Jun wind)"] = [f4(main.get("GWO-RBFNN (no FW)" if m == "GWO-RBFNN3" else m, np.nan)) for m in piv.index]
    for c in ["HYB-P2-W-Jan", "HYB-P2-W-Jul", "HYB-P2-W-Nov", "PV-P2"]:
        if c in piv: s12[LBL[c]] = [f"{a:.4f} ({b:.2f})" for a, b in zip(piv[c], r2.reindex(piv.index)[c])]
    table(s12, "Supplementary Table S12. Sensitivity to the PV-wind pairing, 15 min ahead: test RMSE (p.u.) and, in brackets, R², for PV Plant 2 "
          "paired with other 2018 wind windows of the same calendar length (mid-January, mid-July, mid-November; same calendar-day alignment rule) and for "
          "the PV plant alone. Because of wind outages, the training sets of the alternative pairings contain 1,702 (January), 2,233 (July) and "
          "1,948 (November) samples, against 2,247 for the main benchmark. Mean of 3 seeds for stochastic models; main-benchmark column from Table S1 (10 seeds). Source: fc_alt.csv.")

# ---------------------------------------------------------------- S13 literature context
table(pd.DataFrame([
    {"Record": "Wind turbine (Erisen, Kaggle; Yalova, 2018)", "Study": "Matrenin et al. 2024", "Task": "power-curve estimation (current output from simultaneous wind speed + previous output)", "Split": "hold-out", "Reported": "RMSE ≈ 3% of rated power"},
    {"Record": "Wind turbine", "Study": "Hua 2026", "Task": "power-curve estimation from SCADA wind speed", "Split": "chronological", "Reported": "R² = 0.933"},
    {"Record": "Wind turbine", "Study": "This work", "Task": "15-min-ahead forecast of turbine output, full year", "Split": "chronological 70/15/15", "Reported": "nRMSE 7.1%, R² = 0.965"},
    {"Record": "PV Plant 1 (Kannal, Kaggle)", "Study": "Siddiqa et al. 2025", "Task": "2-h-ahead PV forecast, transformer", "Split": "random", "Reported": "R² = 0.97"},
    {"Record": "PV Plant 2 (Kannal, Kaggle)", "Study": "Siddiqa et al. 2025", "Task": "2-h-ahead PV forecast, transformer", "Split": "random", "Reported": "R² = 0.80"},
    {"Record": "PV Plant 1 + wind (constructed)", "Study": "This work", "Task": "15-min-ahead hybrid forecast", "Split": "chronological", "Reported": "R² = 0.87"},
    {"Record": "PV Plant 2 + wind (constructed)", "Study": "This work", "Task": "15-min-ahead hybrid forecast", "Split": "chronological", "Reported": "R² = 0.82"},
]), "Supplementary Table S13. Published results on the same public records, for context only. The studies differ in target, horizon and split "
    "(random splits leak temporal information and inflate accuracy), so the comparison establishes plausibility, not superiority.")

# ---------------------------------------------------------------- S14 pilots + tuning-set size
s14_parts = []
if need("link_pilots.csv"):
    lp = rd("link_pilots.csv")
    ref = link[(link.method.isin(["gwo_rbf", "ml"])) & (link.scheme == "none")].assign(Np=8)
    ref["variant"] = ref.method.map({"gwo_rbf": "GWO-RBF", "ml": "ML"})
    allp = pd.concat([lp[["variant", "snr_db", "Np", "PER"]], ref[["variant", "snr_db", "Np", "PER"]]])
    pv = allp[allp.snr_db.isin([0, 4, 8])].groupby(["variant", "Np", "snr_db"]).PER.mean().unstack()
    s14 = pv.reset_index(); s14.columns = ["Receiver", "Pilots Np"] + [f"PER at {int(c)} dB" for c in pv.columns]
    for c in s14.columns[2:]: s14[c] = s14[c].map(pct)
    table(s14, "Supplementary Table S14a. Pilot length: single-round PER versus the number of pilot symbols (2 seeds × 500 frames; orthogonal Hadamard pilots; payload "
          "unchanged, so the maximum goodput falls to 128/(24 + Np) bit per channel use). Np = 8 from Table S2. Source: rev1_link_experiments.py, link_pilots.csv.")
if need("detector_tuning_size.csv"):
    dt = rd("detector_tuning_size.csv")
    evc = [c for c in dt.columns if c.startswith("PER_")]
    agg = dt.groupby("n_frames").agg(**{"α": ("alpha", "mean"), "η": ("eta", "mean"), "n_dd": ("n_dd", "mean")},
                                     **{c: (c, "mean") for c in evc}).reset_index()
    for c in evc: agg[c] = agg[c].map(pct)
    agg = agg.rename(columns={"n_frames": "Tuning frames", **{c: "Test PER at " + c.replace("PER_", "").replace("dB", " dB") for c in evc}})
    table(agg.round(2), "Supplementary Table S14b. Amount of tuning data for the detector: GWO tuning of (α, η, n_dd) on 48, 96 or 384 frames "
          "(mean over 2 tuning seeds), evaluated on independent test frames. Source: detector_tuning_size.csv.")

# ---------------------------------------------------------------- S15 leakage audit
la = rd("leakage_audit.csv")
sp = la[la.split.isin(["train", "validation", "test"])]
tm = la[la.split == "test-metric"]
table(pd.DataFrame({"Horizon": sp.horizon.map({1: "15 min", 4: "1 h"}), "Split": sp.split, "Samples": sp.n.astype(int), "Target interpolated": sp.target_interpolated.astype(int),
                    "Any input interpolated": sp.inputs_interpolated.astype(int)}),
      "Supplementary Table S15a. Leakage audit (Plant 2 hybrid, 15 min and 1 h ahead): samples whose target or any input value was filled by "
      "interpolation across a gap of at most 1 h (the only pre-processing step that uses a later time stamp). Source: rev1_analysis.py, leakage_audit.csv.")
if not tm.empty:
    table(pd.DataFrame({"Horizon": tm.horizon.map({1: "15 min", 4: "1 h"}), "Model": tm.model, "RMSE, all test samples": tm.RMSE_all.map(f4),
                        "RMSE, excl. interpolated": tm.RMSE_clean_only.map(f4), "Samples kept": tm.n_kept.astype(int)}),
          f"Supplementary Table S15b. Test RMSE with and without the samples affected by interpolation. Capacity normalisation: PV capacity "
          f"from the full-record 99.9th percentile {tm.cap_full_kW.iloc[0]:,.0f} kW versus training-period-only {tm.cap_train_kW.iloc[0]:,.0f} kW "
          f"({100 * (tm.cap_train_kW.iloc[0] / tm.cap_full_kW.iloc[0] - 1):+.1f}%), i.e. a uniform rescaling of the target.")

# ---------------------------------------------------------------- S16 decomposition (link + e2e)
if need("link_decomposition.csv"):
    ld = rd("link_decomposition.csv")
    ref = link.copy(); ref["variant"] = ref.method.map({"ml": "ML (no refinement)", "rbf": "RBF (α = 1, no refinement)", "gwo_rbf": "GWO-RBF (tuned α, η, n_dd)"})
    ref = ref.dropna(subset=["variant"])
    allv = pd.concat([ld[["variant", "scheme", "snr_db", "PER"]], ref[["variant", "scheme", "snr_db", "PER"]]])
    allv = allv[allv.snr_db.isin([-4, -2, 0, 4, 8])]
    pv = allv.groupby(["scheme", "variant", "snr_db"]).PER.mean().unstack().reset_index()
    order = ["ML (no refinement)", "RBF (α = 1, no refinement)", "RBF, GWO width only", "RBF + refinement (untuned)", "RBF + refinement (alpha=1)", "GWO-RBF (tuned α, η, n_dd)"]
    pv["o"] = pv.variant.map({v: i for i, v in enumerate(order)}); pv = pv.sort_values(["scheme", "o"]).drop(columns="o")
    pv["scheme"] = pv.scheme.map(SCH)
    pv.columns = ["Scheme", "Receiver"] + [f"PER at {int(c)} dB" for c in pv.columns[2:]]
    for c in pv.columns[2:]: pv[c] = pv[c].map(lambda v: "-" if pd.isna(v) else pct(v))
    table(pv, "Supplementary Table S16a. Attribution of the link gains (PER; 3 seeds × 1,000 frames). Rows: ML detection, the RBF detector with "
          "α = 1 (single transmission only), decision-directed centre refinement without tuning (α = 1, η = 1, one pass) and the fully tuned "
          "GWO-RBF receiver (the GWO-tuned width without refinement is in Table S4); schemes separate single transmission, retransmission (CC) and network coding (NC). Source: link_decomposition.csv, link_vs_snr.csv.")
    oh = ld[ld.scheme != "none"].groupby(["scheme", "snr_db"])[["avg_rounds", "feedback_bits_per_frame", "helper_tx_per_frame",
                                                            "tx_symbols_per_frame", "energy_per_bit", "throughput"]].mean().reset_index()
    oh = oh[oh.snr_db.isin([-4, -2, 0, 2, 4, 8])]
    oh["scheme"] = oh.scheme.map(SCH)
    oh.columns = ["Scheme", "SNR (dB)", "Mean rounds", "Feedback bits / frame", "Helper transmissions / frame",
                  "Transmitted symbols / frame", "Energy / delivered bit", "Goodput (bit/c.u.)"]
    OH_TABLE = oh.round(2)
if need("e2e_decomp.csv"):
    ed = rd("e2e_decomp.csv"); e0 = pd.read_csv(RES / "e2e.csv")
    e0 = e0[(e0.horizon == 1)].rename(columns={"method": "variant"}); e0["variant"] = e0.variant.map(lambda v: NAMES.get(v, v))
    ee = pd.concat([ed[["variant", "scheme", "snr_db", "model", "RMSE"]], e0[["variant", "scheme", "snr_db", "model", "RMSE"]]])
    ee = ee[ee.model == "GWO-RBFNN"]
    refv = ee[ee.variant == "ideal"].RMSE.mean()
    pv = ee[ee.snr_db.isin([-4, -2, 0, 2, 4, 8])].groupby(["variant", "scheme", "snr_db"]).RMSE.mean().unstack().reset_index()
    pv = pv[pv.variant != "ideal"]; pv["scheme"] = pv.scheme.map(SCH)
    pv.columns = ["Receiver", "Scheme"] + [f"RMSE at {int(c)} dB" for c in pv.columns[2:]]
    for c in pv.columns[2:]: pv[c] = pv[c].map(f4)
    table(pv, f"Supplementary Table S16b. Attribution of the end-to-end gains: forecast RMSE (GWO-RBFNN, 15 min, mean of 3-5 link seeds) for "
          f"receiver/scheme combinations; error-free link {refv:.4f} p.u. (0.5% criterion: {1.005 * refv:.4f}). Source: e2e_decomp.csv, e2e.csv.")

if "OH_TABLE" in globals():
    table(OH_TABLE, "Supplementary Table S16c. Communication overhead of CC- and NC-HARQ (refined RBF receiver, α = 1, η = 1, one pass; "
      "3 seeds × 1,000 frames). Feedback: 8-bit ACK bitmap per frame and round with failed packets (identical signalling for both "
      "schemes; the NC helper assignment is derived from the bitmap). Transmitted symbols include pilots (8 nodes × 32 symbols = 256 "
      "per round without HARQ). Energy per correctly delivered payload bit in units of the symbol energy (transmit side only).")

# ---------------------------------------------------------------- S17 channels (link + e2e)
CHL = {"iid": "i.i.d. Rayleigh", "corr0.5": "Correlated, ρ = 0.5", "corr0.8": "Correlated, ρ = 0.8", "rician10": "Rician, K = 10 dB",
       "rician3": "Rician, K = 3 dB", "pathloss6": "Unequal path loss, σ = 6 dB", "static": "Quasi-static across rounds",
       "combined": "Combined (ρ = 0.5, K = 3 dB, σ = 3 dB, temporal 0.9)"}
VN = {"MMSE-SIC": "MMSE-SIC", "ML": "ML", "GWO-RBF": "GWO-RBF"}
if need("link_channels.csv"):
    lc = rd("link_channels.csv")
    ref = link[link.method.isin(["mmse_sic", "ml", "gwo_rbf"])].copy(); ref["variant"] = ref.method.map(NAMES); ref["channel"] = "iid"
    ref = ref[~((ref.method != "gwo_rbf") & (ref.scheme != "none"))]
    allc = pd.concat([lc[["channel", "variant", "scheme", "snr_db", "PER"]], ref[["channel", "variant", "scheme", "snr_db", "PER"]]])
    pv = allc[allc.snr_db.isin([0, 4, 8, 10])].groupby(["channel", "variant", "scheme", "snr_db"]).PER.mean().unstack().reset_index()
    pv["o"] = pv.channel.map({k: i for i, k in enumerate(CHL)}); pv = pv.sort_values(["o", "variant", "scheme"]).drop(columns="o")
    pv["channel"] = pv.channel.map(CHL); pv["scheme"] = pv.scheme.map(SCH)
    pv.columns = ["Channel", "Receiver", "Scheme"] + [f"PER at {int(c)} dB" for c in pv.columns[3:]]
    for c in pv.columns[3:]: pv[c] = pv[c].map(lambda v: "-" if pd.isna(v) else pct(v))
    table(pv, "Supplementary Table S17a. Channel sensitivity, link level (PER; 2 seeds × 500 frames; i.i.d. rows 3 seeds × 1,000 frames; average received SNR held fixed). "
          "Correlation: Kronecker exponential model at the gateway and among nodes; Rician: ULA line-of-sight component; unequal path loss: "
          "log-normal per-node gain, no power control; quasi-static: same channel in all HARQ rounds (i.i.d.: independent per round). "
          "Source: link_channels.csv; i.i.d. rows from Table S2.", size=7)
if need("e2e_chan.csv"):
    ec = rd("e2e_chan.csv"); ec = ec[ec.model == "GWO-RBFNN"]
    e0 = pd.read_csv(RES / "e2e.csv"); e0 = e0[(e0.horizon == 1) & (e0.model == "GWO-RBFNN") & (e0.method == "gwo_rbf")].assign(channel="iid")
    allc = pd.concat([ec[["channel", "scheme", "snr_db", "RMSE", "PER"]], e0[["channel", "scheme", "snr_db", "RMSE", "PER"]]])
    refv = pd.read_csv(RES / "e2e.csv").query("method == 'ideal' and horizon == 1 and model == 'GWO-RBFNN'").RMSE.mean()
    pv = allc[allc.snr_db.isin([-2, 0, 2, 4, 8])].groupby(["channel", "scheme", "snr_db"]).RMSE.mean().unstack().reset_index()
    thr = []
    for (chn, sc), gg in allc.groupby(["channel", "scheme"]):
        mm = gg.groupby("snr_db").RMSE.mean().sort_index(); ok = mm <= 1.005 * refv
        t = next((s for s in mm.index if ok.loc[s:].all()), None); thr.append((chn, sc, "not reached" if t is None else f"{t:.0f} dB"))
    pv = pv.merge(pd.DataFrame(thr, columns=["channel", "scheme", "Threshold (0.5%)"]), on=["channel", "scheme"])
    pv["o"] = pv.channel.map({k: i for i, k in enumerate(CHL)}); pv = pv.sort_values(["o", "scheme"]).drop(columns="o")
    pv["channel"] = pv.channel.map(CHL); pv["scheme"] = pv.scheme.map(SCH)
    pv.columns = ["Channel", "Scheme"] + [f"RMSE at {int(c)} dB" if not isinstance(c, str) else c for c in pv.columns[2:]]
    for c in pv.columns[2:-1]: pv[c] = pv[c].map(f4)
    table(pv, f"Supplementary Table S17b. Channel sensitivity, end to end: forecast RMSE of the GWO-RBFNN (15 min; GWO-RBF receiver; mean of "
          f"3 seeds; i.i.d. rows 5 seeds) and the SNR from which RMSE stays within 0.5% of the error-free value ({refv:.4f} p.u.). Source: e2e_chan.csv.", size=7)

# ---------------------------------------------------------------- S18 overhearing
if need("link_overhearing.csv"):
    lo = rd("link_overhearing.csv")
    ref = link[(link.method == "gwo_rbf") & (link.scheme.isin(["cc", "nc"]))].copy()
    ref["p_oh"] = np.where(ref.scheme == "cc", 1.0, 0.0)
    allo = pd.concat([lo[["p_oh", "snr_db", "PER", "throughput", "helper_tx_per_frame", "energy_per_bit"]],
                      ref[["p_oh", "snr_db", "PER", "throughput", "energy_per_bit"]]])
    pv = allo[allo.snr_db.isin([-4, -2, 0, 2])].groupby(["p_oh", "snr_db"]).PER.mean().unstack().reset_index()
    pv["p_oh"] = pv.p_oh.map(lambda p: "0 (ideal NC-HARQ)" if p == 0 else ("1 (= CC-HARQ)" if p == 1 else f"{p:.1f}"))
    pv.columns = ["Overhearing failure p_oh"] + [f"PER at {int(c)} dB" for c in pv.columns[1:]]
    for c in pv.columns[1:]: pv[c] = pv[c].map(pct)
    table(pv, "Supplementary Table S18a. Imperfect overhearing, link level (GWO-RBF receiver, NC-HARQ, 3 seeds × 1,000 frames): each helper "
          "fails to overhear its assigned packet with probability p_oh (detected by its CRC) and stays silent. Source: link_overhearing.csv.")
if need("e2e_oh.csv"):
    eo = rd("e2e_oh.csv"); eo = eo[eo.model == "GWO-RBFNN"]
    e0 = pd.read_csv(RES / "e2e.csv"); e0 = e0[(e0.horizon == 1) & (e0.model == "GWO-RBFNN") & (e0.method == "gwo_rbf") & e0.scheme.isin(["cc", "nc"])].copy()
    e0["p_oh"] = np.where(e0.scheme == "cc", 1.0, 0.0)
    allo = pd.concat([eo[["p_oh", "snr_db", "RMSE"]], e0[["p_oh", "snr_db", "RMSE"]]])
    pv = allo[allo.snr_db.isin([-4, -2, 0, 2])].groupby(["p_oh", "snr_db"]).RMSE.mean().unstack().reset_index()
    pv["p_oh"] = pv.p_oh.map(lambda p: "0 (ideal NC-HARQ)" if p == 0 else ("1 (= CC-HARQ)" if p == 1 else f"{p:.1f}"))
    pv.columns = ["Overhearing failure p_oh"] + [f"RMSE at {int(c)} dB" for c in pv.columns[1:]]
    for c in pv.columns[1:]: pv[c] = pv[c].map(f4)
    table(pv, "Supplementary Table S18b. Imperfect overhearing, end to end: forecast RMSE of the GWO-RBFNN (15 min; mean of 3 seeds; ideal NC-HARQ and CC-HARQ rows 5 seeds from the main experiment). Source: e2e_oh.csv, e2e.csv.")

# ---------------------------------------------------------------- S19 link-aware
if need("e2e_aware.csv"):
    ea = rd("e2e_aware.csv")
    ea["link"] = ea.variant + " / " + ea.scheme.map(SCH)
    ea.loc[ea.variant == "ideal", "link"] = "error-free"
    ref = ea[ea.variant == "ideal"].set_index("model").RMSE
    pv = ea[ea.variant != "ideal"].groupby(["link", "model", "snr_db"]).RMSE.mean().unstack()
    pv = pv[[c for c in pv.columns if c in (-4, -2, 0, 2, 4, 8, 10)]].reset_index()
    pv.insert(2, "Error-free", pv.model.map(ref).map(f4))
    pv.columns = ["Link", "Forecaster"] + ["Error-free link"] + [f"RMSE at {int(c)} dB" for c in pv.columns[3:]]
    for c in pv.columns[3:]: pv[c] = pv[c].map(f4)
    table(pv, "Supplementary Table S19. Clean-trained versus link-aware forecasters (15 min ahead; test links with seeds disjoint from training; "
          "mean of 5 seeds). Clean: trained on error-free data (as in the main text). Link-aware: trained on clean data stacked with copies "
          "corrupted by the GWO-RBF link without HARQ at seven SNRs and repaired by zero-order hold; '+ age': with the per-sensor packet-age "
          "indicator. Source: rev1_e2e_experiments.py, e2e_aware.csv.", size=7)

# ---------------------------------------------------------------- S20 learning curves
if need("fc_lc.csv"):
    lc_ = rd("fc_lc.csv")
    pv = lc_.groupby(["model", "frac"]).RMSE.agg(["mean", "std"]).reset_index()
    nt = lc_.groupby("frac").n_train.first()
    s20 = pd.DataFrame({"Model": [DISP.get(m, m) for m in pv.model.unique()]})
    for fr in sorted(pv.frac.unique()):
        s = pv[pv.frac == fr].set_index("model")
        s20[f"{int(100 * fr)}% ({nt[fr]} samples)"] = [mean_sd(lc_[(lc_.model == m) & (lc_.frac == fr)].RMSE) for m in pv.model.unique()]
    table(s20, "Supplementary Table S20. Learning curves, 15 min ahead: test RMSE (p.u.; mean ± s.d. over 3 seeds for stochastic models) when "
          "training on the most recent 10%, 25%, 50% or 100% of the training period; validation and test sets fixed. Source: fc_lc.csv.")

# ---------------------------------------------------------------- S21 optimiser comparison (3-D)
if need("fc_opt3.csv"):
    o3 = rd("fc_opt3.csv")
    g0 = base[base.model == "GWO-RBFNN (no FW)"].assign(model="GWO-RBFNN3")
    allo = pd.concat([o3[["horizon", "model", "seed", "RMSE", "time_s", "val_rmse"]], g0[["horizon", "model", "seed", "RMSE", "time_s", "val_rmse"]]])
    P = {}
    s21 = []
    for (h, m), gg in allo.groupby(["horizon", "model"]):
        s21.append({"Horizon": {1: "15 min", 4: "1 h"}[h], "Optimiser": DISP.get(m, m), "Seeds": len(gg), "Val. RMSE": mean_sd(gg.val_rmse),
                    "Test RMSE": mean_sd(gg.RMSE), "Time (s)": f"{gg.time_s.mean():.0f}"})
    s21 = pd.DataFrame(s21).sort_values(["Horizon", "Test RMSE"], ascending=[False, True])
    table(s21, "Supplementary Table S21. Optimiser comparison in the three-parameter space (K, ρ, λ) of the proposed model with 820 fitness "
          "evaluations each (main data set). GWO: 10 seeds from the main experiment; others 5 seeds. BO: Gaussian-process Bayesian optimisation "
          "with expected improvement. Val. RMSE is the tuning objective. Source: fc_opt3.csv; test-RMSE distributions in Fig. 6c.")

# ---------------------------------------------------------------- Algorithms
doc.add_page_break()
doc.add_heading("Supplementary Algorithms", 1)
ALGS = [
("Algorithm S1. GWO-RBFNN tuning", """Input: training set (X_tr, y_tr), validation set (X_va, y_va); θ ∈ [0, 1]³ decoded as
       K = round(8 + 152 θ₁), ρ = 10^(-1 + 2 θ₂), λ = 10^(-8 + 8 θ₃); N = 20 wolves, T = 40 iterations
Output: tuned network
 1  Min-max scale inputs with training-set statistics
 2  function fitness(θ):
 3      C ← k-means(X_tr, K) centres (fixed seed; at most 4,000 training samples)
 4      s_k ← ρ · mean distance from c_k to its 2 nearest centres
 5      Φ[i,k] ← exp(-||x_i - c_k||² / (2 s_k²));  append bias column
 6      w ← (ΦᵀΦ + λ n I')⁻¹ Φᵀ y_tr                       # closed-form ridge, bias unpenalised
 7      return RMSE on the validation set
 8  Initialise N wolves uniformly in the unit box; evaluate fitness
 9  for ℓ = 0..T-1:
10      a ← 2 (1 - ℓ/T); identify α, β, δ (three best wolves)
11      for each wolf j and leader L ∈ {α, β, δ}:
12          A ← 2a·r₁ - a;  C ← 2·r₂;  D_L ← |C ⊙ x_L - x_j|;  X_L ← x_L - A ⊙ D_L
13      x_j ← clip((X_α + X_β + X_δ)/3, 0, 1); evaluate fitness
14  Refit the network on the training set with the best θ (the test set is never used)"""),
("Algorithm S2. GWO-RBF detection with decision-directed centre refinement (one frame, all HARQ rounds so far)", """Input: per round r: received pilots Y_p,r, payload Y_r, pilot matrix P (Nt × Np), active transmitters;
       packets already decoded; noise N0; tuned (α, η, n_dd)
Output: bit decisions and CRC flags of the still-unknown packets
 1  Ĥ_r ← Y_p,r Pᵀ (P Pᵀ)⁻¹ for every round                # LS estimate from orthogonal pilots
 2  Build the stacked effective model over rounds: subtract the contribution of decoded packets;
    a helper v sending s_v ⊙ s_f contributes column ĥ_v s_v to unknown packet f (s_v known)
 3  Ñ0 ← N0 (1 + n_tx / Np)                                # CSI-error-aware variance
 4  for pass = 0..n_dd:
 5      centres c_m ← Ĝ s_m for every candidate vector s_m of the unknown packets (2^Nt at most)
 6      for each symbol y: w_m ← exp(-||y - c_m||² / (α Ñ0))
 7          LLR_k ← log Σ_{m: s_m,k = +1} w_m - log Σ_{m: s_m,k = -1} w_m;  ŝ_k ← sign(LLR_k)
 8      if pass < n_dd:                                      # decision-directed centre refinement
 9          X_r ← symbols transmitted in round r according to ŝ
10          Ĥ_r ← (Y_p,r Pᵀ + η Y_r X_rᵀ)(P Pᵀ + η X_r X_rᵀ)⁻¹;  rebuild Ĝ
11  Check the CRC-8 of each node's 16-bit payload"""),
("Algorithm S3. One HARQ round with network-coded helper assignment", """Input: per frame, failed set F and decoded set D (from the gateway's 8-bit ACK bitmap), round r ≤ R = 3,
       overhearing failure probability p_oh
Output: transmissions of round r
 1  Gateway broadcasts the ACK bitmap (identical for CC- and NC-HARQ)
 2  every node f ∈ F retransmits its own packet
 3  CC-HARQ: no further transmissions; nodes in D stay silent
 4  NC-HARQ: order D and F by node index; for the j-th node v ∈ D:
 5      f ← F[j mod |F|]                                    # round-robin, derived from the bitmap: no signalling
 6      with probability p_oh, v failed to overhear f (detected by v's CRC) → v stays silent
 7      otherwise v transmits its packet XOR f's packet (BPSK: s_v ⊙ s_f)
 8  Gateway detects the unknown packets jointly over all rounds (Algorithm S2), using its decoded copy of s_v
 9  Packets that pass the CRC move from F to D; stop when F = ∅ or r = R"""),
("Algorithm S4. End-to-end corrupted-feature generation", """Input: clean 15-min sensor table (8 streams), link configuration (receiver, scheme, SNR, channel, p_oh), seed
Output: received sensor table, packet-age indicator, forecaster input features
 1  for each 15-min slot t (one frame; one 16-bit packet per sensor):
 2      quantise each sensor reading to 16 bits on its physical range; append CRC-8
 3      transmit all 8 packets simultaneously over the overloaded uplink (Algorithms S2, S3)
 4      for each sensor i:
 5          if packet delivered with valid CRC: x̃_i(t) ← dequantised payload; age_i(t) ← 0
 6          elif CRC passed but payload wrong (undetected error): x̃_i(t) ← wrong value; age_i(t) ← 0
 7          else: x̃_i(t) ← x̃_i(t-1) (zero-order hold); age_i(t) ← age_i(t-1) + 1
 8  Build lagged/rolling features from x̃ exactly as from clean data (inputs at or before t)
 9  Link-aware models only: append min(age_i, 8)/8 per sensor as an extra input
10  Forecast with models trained on clean (or clean + corrupted) data; score against the true target"""),
]
for title, body in ALGS:
    doc.add_paragraph().add_run(title).bold = True
    p = doc.add_paragraph()
    for i, line in enumerate(body.split("\n")):
        r = p.add_run(line); r.font.name = "Consolas"; r.font.size = Pt(8)
        if i < len(body.split("\n")) - 1: r.add_break()
    doc.add_paragraph()

out = ROOT / "Rev1" / "Supplementary_Information_Rev1.docx"
doc.save(out)
print("saved", out)
if MISSING: print("MISSING (tables skipped):", sorted(set(MISSING)))
