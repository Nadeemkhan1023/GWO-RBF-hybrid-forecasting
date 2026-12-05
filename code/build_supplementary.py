"""Supplementary Information (Word): S1 full forecasting table, S2 link-level results, S3 generalisation, S4 detector ablation."""
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"
doc = Document(); st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
doc.add_heading("Supplementary Information", 0)
doc.add_paragraph("Grey wolf optimised radial basis function learning for overloaded sensor uplinks and hybrid solar-wind power forecasting")


def table(df, caption):
    doc.add_paragraph().add_run(caption).bold = True
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"
    for i, c in enumerate(df.columns): t.rows[0].cells[i].text = str(c)
    for _, r in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(r): cells[i].text = str(v)
    doc.add_paragraph()


link = pd.read_csv(RES / "link_vs_snr.csv")

# Table S1: full forecasting results on the main data set (moved from the main text)
ft = pd.read_csv(RES / "Table_forecast.csv"); ft = ft[ft.dataset == "HYB-P2"]
ft = ft[["horizon_min", "model", "runs", "RMSE", "MAE", "MSE", "R2", "MAPE_%", "DM_p", "train_time_s"]].fillna("-")
ft.columns = ["Horizon (min)", "Model", "Runs", "RMSE", "MAE", "MSE", "R2", "MAPE (%)", "P (DM)", "Time (s)"]
table(ft, "Supplementary Table S1. Forecasting accuracy of all models on the Plant 2 hybrid test period (mean +/- standard deviation over 10 seeds; "
          "single run for deterministic models). MAPE over samples above 5% of capacity. P: two-sided Diebold-Mariano test against the proposed GWO-RBFNN.")

# Table S2: link-level results at selected SNRs
g = link.groupby(["method", "scheme", "snr_db"]).mean(numeric_only=True).reset_index()
g = g[g.snr_db.isin([-2, 0, 4, 8])]
names = {"mmse": "MMSE", "mmse_sic": "MMSE-SIC", "ml": "ML", "rbf": "RBF", "gwo_rbf": "GWO-RBF"}
sch = {"none": "-", "cc": "CC-HARQ", "nc": "NC-HARQ"}
s1 = pd.DataFrame({"Receiver": g.method.map(names), "HARQ": g.scheme.map(sch), "SNR (dB)": g.snr_db.astype(int),
                   "PER": g.PER.map(lambda v: f"{100 * v:.2f}%"), "Goodput (bit/c.u.)": g.throughput.round(2),
                   "Mean rounds": g.avg_rounds.round(2), "Energy/bit": g.energy_per_bit.round(2),
                   "Undetected": g.undetected.map(lambda v: f"{100 * v:.2f}%")})
table(s1, "Supplementary Table S2. Link-level results at selected SNRs (mean of 3 seeds x 1,000 frames; Nt = 8, Nr = 4). "
          "Energy per correctly delivered payload bit in units of the symbol energy; undetected = CRC-undetected packet errors.")

# Table S3: generalisation to a second PV plant and a full-year wind turbine (built from per-task checkpoints)
import pickle, sys
sys.path.insert(0, str(ROOT / "code"))
from metrics import dm_test
DISP = {"GWO-RBFNN (no FW)": "GWO-RBFNN", "GWO-RBFNN": "GWO-RBFNN + FW", "RBFNN": "RBFNN (untuned)"}
ORDER = ["Persistence", "Ridge", "GBM", "ANN", "DNN", "LSTM", "GRU", "CNN", "RBFNN", "PSO-RBFNN", "WOA-RBFNN", "GWO-RBFNN", "GWO-RBFNN (no FW)"]
rows, preds = [], {}
for f in sorted((RES / "runs").glob("*.pkl")):
    if not f.name.startswith(("HYB-P1", "WIND-T1")): continue
    r, p, c, idx, yte = pickle.load(open(f, "rb")); rows.append(r)
    if p is not None: preds.setdefault((r["dataset"], r["horizon"]), {"actual": yte})[r["model"]] = p
if rows:
    d = pd.DataFrame(rows); out = []
    for ds, label in [("HYB-P1", "Hybrid, PV Plant 1 + wind"), ("WIND-T1", "Wind turbine, full year 2018")]:
        for m in [m for m in ORDER if m in set(d[d.dataset == ds].model)]:
            row = {"Data set": label, "Model": DISP.get(m, m)}
            for h, hl in [(1, "15 min"), (4, "1 h")]:
                g = d[(d.dataset == ds) & (d.horizon == h) & (d.model == m)]
                if g.empty:
                    row[f"RMSE {hl}"] = row[f"P {hl}"] = "n/a"; continue
                sd = g.RMSE.std(ddof=1) if len(g) > 1 else None
                row[f"RMSE {hl}"] = f"{g.RMSE.mean():.4f}" + (f" ({sd:.4f})" if sd is not None else "")
                P = preds.get((ds, h), {}); ref = "GWO-RBFNN (no FW)"
                if m != ref and m in P and ref in P:
                    pv = dm_test(P["actual"], P[ref], P[m], h=h)[1]; row[f"P {hl}"] = f"{pv:.3f}" if pv >= 1e-3 else f"{pv:.1e}"
                else:
                    row[f"P {hl}"] = "-"
            out.append(row)
    table(pd.DataFrame(out), "Supplementary Table S3. Generalisation: test RMSE (per unit; mean (standard deviation) over 5 seeds, single run for deterministic models) "
          "on a hybrid plant built from PV Plant 1 and on the full-year single wind turbine (target: turbine output). P: two-sided Diebold-Mariano test "
          "against the proposed GWO-RBFNN. Same features, splits (70/15/15 chronological), budgets and settings as in the main experiment.")

# Table S4: detector ablation
a = pd.read_csv(RES / "detector_ablation.csv").groupby(["snr", "variant"]).PER.mean().unstack()
a = a[["alpha only", "dd, alpha=1", "full"]]
ml = link[(link.method == "ml") & (link.scheme == "none")].groupby("snr_db").PER.mean()
s2 = pd.DataFrame({"SNR (dB)": a.index.astype(int),
                   "ML (est. CSI)": [f"{100 * ml[s]:.2f}%" for s in a.index],
                   "GWO width, no refinement": a["alpha only"].map(lambda v: f"{100 * v:.2f}%").values,
                   "Refinement, default width": a["dd, alpha=1"].map(lambda v: f"{100 * v:.2f}%").values,
                   "GWO-RBF (width + refinement)": a["full"].map(lambda v: f"{100 * v:.2f}%").values})
table(s2, "Supplementary Table S4. Ablation of the GWO-RBF detector: single-round packet error rate (Nt = 8, Nr = 4, 3 seeds x 1,000 frames). "
          "Tuned width alpha = 1.13, refinement weight eta = 0.96, three refinement passes; 'default width' uses alpha = 1.")

doc.save(ROOT / "manuscript" / "Supplementary_Information.docx"); print("saved")
