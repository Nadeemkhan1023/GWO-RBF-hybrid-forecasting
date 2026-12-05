"""Data loading, cleaning and feature construction for the hybrid PV-wind forecasting study.

Datasets (see README):
  * Kaggle "Solar Power Generation Data" (anikannal): two Indian PV plants, 22 inverters each, 15-min, 15 May-17 Jun 2020.
  * Kaggle "Wind Turbine SCADA Dataset" (berkerisen): one turbine, Turkey, 10-min, 2018.

The hybrid plant is built with equal installed capacity of PV and wind (0.5 p.u. each), so the
hybrid output in per-unit is P_h = 0.5 * P_pv/C_pv + 0.5 * P_w/C_w.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOLAR = ROOT / "data" / "solar_kaggle" / "archive"
WIND = ROOT / "data" / "wind_kaggle" / "archive (7)" / "T1.csv"

# The eight sensor streams that the plant's field nodes transmit over the uplink (one node per stream).
SENSORS = ["pv_ac", "pv_dc", "irr", "t_amb", "t_mod", "w_p", "w_ws", "w_dir"]
# Physical ranges used for 16-bit quantisation at the sensor node (fixed a priori, not data-fitted).
SENSOR_RANGE = {
    "pv_ac": (0.0, 1.05), "pv_dc": (0.0, 1.05), "irr": (0.0, 1.4), "t_amb": (0.0, 60.0),
    "t_mod": (0.0, 90.0), "w_p": (0.0, 1.05), "w_ws": (0.0, 30.0), "w_dir": (0.0, 360.0),
}
WIND_RATED_KW = 3600.0
MAX_GAP = 4  # interpolate gaps up to 1 h (4 x 15 min); longer gaps are dropped from training windows


def load_pv(plant: int) -> pd.DataFrame:
    """Plant-level PV series on a regular 15-min grid (AC/DC in p.u. of observed plant capacity)."""
    gen = pd.read_csv(SOLAR / f"Plant_{plant}_Generation_Data.csv")
    wea = pd.read_csv(SOLAR / f"Plant_{plant}_Weather_Sensor_Data.csv")
    gfmt = "%d-%m-%Y %H:%M" if plant == 1 else "%Y-%m-%d %H:%M:%S"
    gen["t"] = pd.to_datetime(gen.DATE_TIME, format=gfmt)
    wea["t"] = pd.to_datetime(wea.DATE_TIME, format="%Y-%m-%d %H:%M:%S")
    n_inv = gen.SOURCE_KEY.nunique()
    if plant == 1:  # Plant-1 DC values are recorded x10 (known dataset artefact; DC/AC median ~10.2)
        gen["DC_POWER"] = gen.DC_POWER / 10.0
    g = gen.groupby("t").agg(ac=("AC_POWER", "sum"), dc=("DC_POWER", "sum"), n=("SOURCE_KEY", "nunique"))
    # Stamps where only part of the fleet reported are rescaled to the full fleet (mean per inverter x n_inv)
    g["ac"] = g.ac / g.n * n_inv
    g["dc"] = g.dc / g.n * n_inv
    g.loc[g.n < n_inv // 2, ["ac", "dc"]] = np.nan  # too few inverters -> treat as missing
    w = wea.set_index("t")[["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]]
    df = g[["ac", "dc"]].join(w, how="outer")
    df.columns = ["pv_ac", "pv_dc", "irr", "t_amb", "t_mod"]
    grid = pd.date_range(df.index.min().floor("D"), df.index.max().ceil("D") - pd.Timedelta("15min"), freq="15min")
    df = df.reindex(grid)
    cap = df.pv_ac.quantile(0.999)
    df["pv_ac"] /= cap
    df["pv_dc"] /= cap
    df.attrs["cap_kw"] = float(cap)
    return df


def load_wind(clean: bool = True) -> pd.DataFrame:
    """Wind turbine series resampled to 15 min; power in p.u. of rated (3.6 MW)."""
    w = pd.read_csv(WIND)
    w.columns = ["t", "p", "ws", "p_th", "wd"]
    w["t"] = pd.to_datetime(w.t, format="%d %m %Y %H:%M")
    w = w.set_index("t")
    w["p"] = w.p.clip(lower=0.0)
    if clean:
        # Remove outage/curtailment records: (near-)zero output although theoretical curve says >5 % rated
        bad = (w.p < 0.01 * WIND_RATED_KW) & (w.p_th > 0.05 * WIND_RATED_KW)
        w.loc[bad, ["p"]] = np.nan
    # Circular mean for direction
    rad = np.deg2rad(w.wd)
    r = pd.DataFrame({"p": w.p, "ws": w.ws, "s": np.sin(rad), "c": np.cos(rad)}).resample("15min").mean()
    out = pd.DataFrame({
        "w_p": r.p / WIND_RATED_KW,
        "w_ws": r.ws,
        "w_dir": (np.rad2deg(np.arctan2(r.s, r.c)) + 360) % 360,
    })
    return out


def is_night(idx: pd.DatetimeIndex) -> np.ndarray:
    """Clock-based night mask for the Indian PV sites (no irradiance before 05:30 or after 19:00 local)."""
    h = idx.hour + idx.minute / 60.0
    return np.asarray((h < 5.5) | (h >= 19.0))


def fill_short_gaps(df: pd.DataFrame, limit: int = MAX_GAP) -> pd.DataFrame:
    return df.interpolate(limit=limit, limit_area="inside")


def build_hybrid(plant: int = 2, wind_offset_days: int = 0) -> pd.DataFrame:
    """Hybrid plant: PV plant `plant` (2020) + wind turbine over the same calendar window (2018 -> shifted to 2020).
    wind_offset_days != 0 (revision 1, sensitivity to the constructed pairing) takes the 34-day wind window that
    many days later (earlier if negative) in 2018 and aligns it to the PV window by the same clock time of day."""
    pv = load_pv(plant)
    wind = load_wind()
    shift = pd.DateOffset(years=2)
    if wind_offset_days == 0:
        wwin = wind.loc[pv.index.min() - shift: pv.index.max() - shift].copy()
        wwin.index = wwin.index + shift
    else:
        lo = pv.index.min() - shift + pd.Timedelta(days=wind_offset_days)
        hi = pv.index.max() - shift + pd.Timedelta(days=wind_offset_days)
        wwin = wind.loc[lo:hi].copy()
        wwin.index = wwin.index + (pv.index.min() - lo)
    df = pv.join(wwin, how="left")
    df = fill_short_gaps(df)
    df["night"] = is_night(df.index)
    # PV is physically zero at night: fill remaining night gaps with 0 for PV power
    for c in ["pv_ac", "pv_dc", "irr"]:
        df.loc[df.night & df[c].isna(), c] = 0.0
    df["hyb"] = 0.5 * df.pv_ac + 0.5 * df.w_p
    df.attrs.update(pv.attrs)
    return df


def make_features(df: pd.DataFrame, horizon: int = 1, n_lags: int = 8, target: str = "hyb"):
    """Supervised matrix from sensor streams only (so that the same pipeline can ingest link-corrupted data).

    Features at time t (forecast for t+h):
      * target lags y(t), ..., y(t-n_lags+1)
      * PV and wind power lags (4 each)
      * current exogenous readings: irr, t_amb, t_mod, pv_dc, w_ws, sin/cos(w_dir)
      * calendar of the target time: sin/cos(time-of-day)
    Returns X, y, index (target time), feature names; rows with any NaN are dropped.
    """
    d = df.copy()
    if target == "hyb":
        d["hyb"] = 0.5 * d.pv_ac + 0.5 * d.w_p
    cols = {}
    for k in range(n_lags):
        cols[f"{target}_lag{k}"] = d[target].shift(k)
    if target == "hyb":
        for k in range(4):
            cols[f"pv_lag{k}"] = d.pv_ac.shift(k)
            cols[f"w_lag{k}"] = d.w_p.shift(k)
    for c in ["irr", "t_amb", "t_mod", "pv_dc", "w_ws"]:
        if c in d:
            cols[c] = d[c]
    if "w_dir" in d:
        cols["wdir_sin"] = np.sin(np.deg2rad(d.w_dir))
        cols["wdir_cos"] = np.cos(np.deg2rad(d.w_dir))
    tt = d.index + pd.Timedelta(minutes=15 * horizon)
    tod = (tt.hour * 60 + tt.minute) / 1440.0
    cols["tod_sin"] = np.sin(2 * np.pi * tod)
    cols["tod_cos"] = np.cos(2 * np.pi * tod)
    X = pd.DataFrame(cols, index=d.index)
    y = d[target].shift(-horizon)
    m = X.notna().all(axis=1) & y.notna()
    X, y = X[m], y[m]
    X.index = X.index + pd.Timedelta(minutes=15 * horizon)  # index = target time
    y.index = X.index
    return X, y


def split_chrono(n: int, frac=(0.70, 0.15, 0.15)):
    a = int(n * frac[0]); b = int(n * (frac[0] + frac[1]))
    return np.arange(0, a), np.arange(a, b), np.arange(b, n)


class MinMax:
    """Feature scaler fitted on training rows only."""
    def fit(self, X):
        self.lo = X.min(0); self.hi = X.max(0); self.rng = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        return self
    def transform(self, X):
        return (X - self.lo) / self.rng


def wind_fullyear(horizon: int = 1, n_lags: int = 8):
    """Secondary benchmark: full-year single-turbine wind power (15-min)."""
    w = fill_short_gaps(load_wind())
    return make_features(w, horizon=horizon, n_lags=n_lags, target="w_p")


def pv_only(plant: int, horizon: int = 1, n_lags: int = 8):
    """Secondary benchmark: PV plant only."""
    pv = fill_short_gaps(load_pv(plant))
    night = is_night(pv.index)
    for c in ["pv_ac", "pv_dc", "irr"]:
        pv.loc[night & pv[c].isna(), c] = 0.0
    return make_features(pv, horizon=horizon, n_lags=n_lags, target="pv_ac")


if __name__ == "__main__":
    for p in (1, 2):
        h = build_hybrid(p)
        print(f"Plant {p}: cap={h.attrs['cap_kw']:.0f} kW rows={len(h)} NaN per col:\n{h.isna().sum().to_dict()}")
        X, y = make_features(h)
        print("  supervised:", X.shape, "target range", round(y.min(), 3), round(y.max(), 3))
    X, y = wind_fullyear(); print("wind full-year:", X.shape)
