"""Gaussian RBF neural network regressor and its metaheuristic hyper-parameter encoding.

Hidden layer: K Gaussian units phi_j(x) = exp(-||w*(x - c_j)||^2 / (2 s_j^2)), centres c_j from k-means
on feature-weighted inputs, widths s_j = rho * mean distance to the P nearest centres.
Output layer: linear weights + bias solved in closed form by ridge regression (lambda).

Metaheuristic decision vector theta (all in [0,1] except where noted):
    theta[0] -> K in [K_MIN, K_MAX]           (number of hidden units)
    theta[1] -> log10(rho) in [-1, 1]          (width multiplier)
    theta[2] -> log10(lambda) in [-8, 0]       (ridge penalty)
    theta[3:] -> per-feature input weights w_d in [0, 1] (soft feature selection)
"""
import numpy as np
from sklearn.cluster import KMeans

K_MIN, K_MAX = 8, 160


class RBFNN:
    def __init__(self, n_centers=40, rho=1.0, lam=1e-4, feat_w=None, p_nn=2, seed=0):
        self.K, self.rho, self.lam, self.fw, self.p_nn, self.seed = int(n_centers), rho, lam, feat_w, p_nn, seed

    def _phi(self, X):
        Z = X * self.fw
        d2 = (Z ** 2).sum(1)[:, None] - 2 * Z @ self.C.T + (self.C ** 2).sum(1)[None, :]
        return np.exp(-np.maximum(d2, 0) / (2 * self.s ** 2)[None, :])

    def fit(self, X, y):
        if self.fw is None:
            self.fw = np.ones(X.shape[1])
        Z = X * self.fw
        Zk = Z if len(Z) <= 4000 else Z[np.random.default_rng(self.seed).choice(len(Z), 4000, replace=False)]
        K = min(self.K, len(np.unique(Zk.round(6), axis=0)))
        self.C = KMeans(K, n_init=1, max_iter=60, random_state=self.seed).fit(Zk).cluster_centers_
        dc = np.sqrt(((self.C[:, None] - self.C[None]) ** 2).sum(-1)); np.fill_diagonal(dc, np.inf)
        nn = np.sort(dc, 1)[:, : min(self.p_nn, K - 1)] if K > 1 else np.ones((1, 1))
        self.s = np.maximum(self.rho * nn.mean(1), 1e-3)
        H = np.hstack([self._phi(X), np.ones((len(X), 1))])
        A = H.T @ H + self.lam * len(X) * np.eye(H.shape[1]); A[-1, -1] -= self.lam * len(X)  # bias unpenalised
        self.W = np.linalg.solve(A, H.T @ y)
        return self

    def predict(self, X):
        return np.hstack([self._phi(X), np.ones((len(X), 1))]) @ self.W


def decode(theta, n_feat):
    th = np.asarray(theta)
    K = int(round(K_MIN + th[0] * (K_MAX - K_MIN)))
    rho = 10 ** (-1 + 2 * th[1])
    lam = 10 ** (-8 + 8 * th[2])
    fw = th[3:3 + n_feat] if len(th) > 3 else np.ones(n_feat)
    return dict(n_centers=K, rho=rho, lam=lam, feat_w=np.asarray(fw, float))


def dim(n_feat, feature_weights=True):
    return 3 + (n_feat if feature_weights else 0)


def make_fitness(Xtr, ytr, Xva, yva, feature_weights=True, seed=0):
    """Validation RMSE of an RBFNN built from theta (the metaheuristic objective)."""
    nf = Xtr.shape[1]
    def f(theta):
        p = decode(theta if feature_weights else np.r_[theta[:3]], nf)
        if not feature_weights: p["feat_w"] = np.ones(nf)
        if p["feat_w"].sum() < 1e-3: return 1e3
        try:
            m = RBFNN(**p, seed=seed).fit(Xtr, ytr)
            r = np.sqrt(np.mean((m.predict(Xva) - yva) ** 2))
        except np.linalg.LinAlgError:
            return 1e3
        return r if np.isfinite(r) else 1e3
    return f


def heuristic_rbfnn(Xtr, ytr, seed=0):
    """Untuned reference RBFNN: K = 40, rho = 1, lambda = 1e-4, equal feature weights."""
    return RBFNN(40, 1.0, 1e-4, np.ones(Xtr.shape[1]), seed=seed).fit(Xtr, ytr)
