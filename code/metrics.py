"""Point-forecast metrics and the Diebold-Mariano test."""
import numpy as np
from scipy import stats


def metrics(y, p, cap=1.0, mape_floor=0.05):
    """MAE/MSE/RMSE in the units of y; nRMSE in % of capacity; MAPE only where y > mape_floor*cap
    (MAPE is undefined at night when PV output is zero, so it is reported on daytime/producing samples)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    m = y > mape_floor * cap
    return {
        "MAE": np.mean(np.abs(e)),
        "MSE": np.mean(e ** 2),
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "nRMSE_%": 100 * np.sqrt(np.mean(e ** 2)) / cap,
        "MAPE_%": 100 * np.mean(np.abs(e[m]) / y[m]) if m.any() else np.nan,
        "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
    }


def dm_test(y, p1, p2, h=1, power=2):
    """Diebold-Mariano test with Harvey-Leybourne-Newbold small-sample correction.
    H0: equal accuracy. Negative statistic -> model 1 more accurate. Returns (DM, two-sided p)."""
    y = np.asarray(y); d = np.abs(p1 - y) ** power - np.abs(p2 - y) ** power
    n = len(d); dbar = d.mean()
    gam = [np.sum((d[k:] - dbar) * (d[: n - k] - dbar)) / n for k in range(h)]
    v = (gam[0] + 2 * sum(gam[1:])) / n
    dm = dbar / np.sqrt(v)
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * corr
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return stat, p
