"""Benchmark forecasters. Tabular models use the same feature matrix as the RBFNN; sequence models
(RNN/LSTM/GRU/CNN) receive the last L time steps of the same sensor-derived channels."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.svm import SVR

try:  # torch is only needed by the sequence models; import lazily-cheap fallback keeps tabular workers light
    import torch
    from torch import nn
    torch.set_num_threads(1)
    _Module = nn.Module
except ImportError:  # pragma: no cover
    torch = None; _Module = object


# ---------------------------------------------------------------- tabular
def fit_ridge(Xtr, ytr, Xva, yva, seed=0):
    best = None
    for a in (1e-4, 1e-3, 1e-2, 1e-1, 1, 10):
        m = Ridge(alpha=a).fit(Xtr, ytr); r = np.mean((m.predict(Xva) - yva) ** 2)
        if best is None or r < best[0]: best = (r, m)
    return best[1]


def fit_svr(Xtr, ytr, Xva, yva, seed=0):
    best = None
    for C in (0.1, 1, 10):
        for eps in (0.005, 0.02):
            m = SVR(C=C, epsilon=eps, gamma="scale").fit(Xtr, ytr); r = np.mean((m.predict(Xva) - yva) ** 2)
            if best is None or r < best[0]: best = (r, m)
    return best[1]


def fit_gbm(Xtr, ytr, Xva, yva, seed=0):
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=True,
                                         validation_fraction=0.15, random_state=seed).fit(Xtr, ytr)


def fit_ann(Xtr, ytr, Xva, yva, seed=0):  # shallow ANN (one hidden layer), as in the base study's "ANN"
    return MLPRegressor(hidden_layer_sizes=(64,), learning_rate_init=1e-3, max_iter=1000, early_stopping=True,
                        n_iter_no_change=30, random_state=seed).fit(Xtr, ytr)


def fit_dnn(Xtr, ytr, Xva, yva, seed=0):  # deep MLP (three hidden layers), the base study's "DNN"
    return MLPRegressor(hidden_layer_sizes=(128, 64, 32), learning_rate_init=1e-3, max_iter=1000, early_stopping=True,
                        n_iter_no_change=30, random_state=seed).fit(Xtr, ytr)


TABULAR = {"Ridge": fit_ridge, "SVR": fit_svr, "GBM": fit_gbm, "ANN": fit_ann, "DNN": fit_dnn}


# ---------------------------------------------------------------- sequence models
SEQ_CHANNELS_HYB = ["hyb", "pv_ac", "w_p", "irr", "t_amb", "t_mod", "pv_dc", "w_ws", "wdir_sin", "wdir_cos"]


def make_sequences(df, index, horizon, L=16, target="hyb"):
    """Tensor (n, L, C) of past channels ending at forecast origin (index - h), plus target-time calendar."""
    d = df.copy()
    if target == "hyb": d["hyb"] = 0.5 * d.pv_ac + 0.5 * d.w_p
    if "w_dir" in d:
        d["wdir_sin"] = np.sin(np.deg2rad(d.w_dir)); d["wdir_cos"] = np.cos(np.deg2rad(d.w_dir))
    chans = [c for c in (SEQ_CHANNELS_HYB if target == "hyb" else [target] + [c for c in SEQ_CHANNELS_HYB[3:] if c in d]) if c in d]
    A = d[chans].to_numpy(float)
    pos = d.index.get_indexer(index - pd.Timedelta(minutes=15 * horizon))
    seq = np.stack([A[p - L + 1: p + 1] if p - L + 1 >= 0 else np.full((L, len(chans)), np.nan) for p in pos])
    tod = ((index.hour * 60 + index.minute) / 1440.0).to_numpy()
    cal = np.c_[np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod)]
    return seq, cal


class SeqNet(_Module):
    """Recurrent (RNN/LSTM/GRU, tanh/gated cells) or 1-D CNN encoder + MLP head (ReLU); PyTorch default init.
    Defaults (hidden=64, layers=1, dropout=0) are the configuration of the original submission."""
    def __init__(self, kind, c_in, hidden=64, layers=1, dropout=0.0):
        super().__init__()
        self.kind = kind
        if kind == "CNN":
            self.body = nn.Sequential(nn.Conv1d(c_in, 32, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
            out = 32
        else:
            cell = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind]
            self.body = cell(c_in, hidden, num_layers=layers, dropout=dropout if layers > 1 else 0.0, batch_first=True); out = hidden
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Sequential(nn.Linear(out + 2, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, cal):
        if self.kind == "CNN":
            z = self.body(x.transpose(1, 2)).squeeze(-1)
        else:
            z = self.body(x)[0][:, -1]
        return self.head(torch.cat([self.drop(z), cal], 1)).squeeze(-1)


class SeqModel:
    def __init__(self, kind, seed=0, epochs=300, patience=25, lr=1e-3, bs=64, hidden=64, layers=1, dropout=0.0, wd=0.0):
        self.kind, self.seed, self.epochs, self.patience, self.lr, self.bs = kind, seed, epochs, patience, lr, bs
        self.hidden, self.layers, self.dropout, self.wd = hidden, layers, dropout, wd

    def fit(self, Str, Ctr, ytr, Sva, Cva, yva):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.lo = Str.reshape(-1, Str.shape[2]).min(0); hi = Str.reshape(-1, Str.shape[2]).max(0)
        self.rng = np.where(hi > self.lo, hi - self.lo, 1.0)
        T = lambda a: torch.tensor(a, dtype=torch.float32)
        Xt, Ct, Yt = T(self._s(Str)), T(Ctr), T(ytr); Xv, Cv, Yv = T(self._s(Sva)), T(Cva), T(yva)
        self.net = SeqNet(self.kind, Str.shape[2], self.hidden, self.layers, self.dropout)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        best, state, bad = np.inf, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(Xt), generator=g).split(self.bs):
                opt.zero_grad(); loss = ((self.net(Xt[idx], Ct[idx]) - Yt[idx]) ** 2).mean(); loss.backward(); opt.step()
            self.net.eval()
            with torch.no_grad(): v = ((self.net(Xv, Cv) - Yv) ** 2).mean().item()
            if v < best - 1e-7: best, bad = v, 0; state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience: break
        self.net.load_state_dict(state); self.epochs_run = ep + 1; self.best_val_mse = best
        return self

    def _s(self, S): return (S - self.lo) / self.rng

    def predict(self, S, C):
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.tensor(self._s(S), dtype=torch.float32), torch.tensor(C, dtype=torch.float32)).numpy()


SEQUENCE = ["RNN", "LSTM", "GRU", "CNN"]
