"""Population-based optimisers on a box [lb, ub]^D (minimisation), with identical evaluation budgets.

GWO follows Mirjalili et al., Adv. Eng. Softw. 69, 46-61 (2014); WOA follows Mirjalili & Lewis,
Adv. Eng. Softw. 95, 51-67 (2016); PSO is the inertia-weight variant.
"""
import numpy as np


def _init(n, lb, ub, rng):
    return lb + rng.random((n, len(lb))) * (ub - lb)


def gwo(f, lb, ub, n_agents=20, n_iter=40, seed=0, callback=None):
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    X = _init(n_agents, lb, ub, rng)
    fit = np.array([f(x) for x in X])
    order = np.argsort(fit)
    leaders = X[order[:3]].copy(); lf = fit[order[:3]].copy()
    curve = []
    for t in range(n_iter):
        a = 2.0 * (1 - t / n_iter)  # Eq. a = 2(1 - t/T), linearly decreasing from 2 to 0
        for i in range(n_agents):
            Xn = np.zeros_like(X[i])
            for L in leaders:  # alpha, beta, delta
                A = 2 * a * rng.random(len(lb)) - a
                C = 2 * rng.random(len(lb))
                D = np.abs(C * L - X[i])
                Xn += L - A * D
            X[i] = np.clip(Xn / 3.0, lb, ub)
            fit[i] = f(X[i])
        allX = np.vstack([leaders, X]); allf = np.concatenate([lf, fit])
        o = np.argsort(allf)[:3]
        leaders, lf = allX[o].copy(), allf[o].copy()
        curve.append(lf[0])
        if callback: callback(t, lf[0])
    return leaders[0], lf[0], np.array(curve)


def pso(f, lb, ub, n_agents=20, n_iter=40, seed=0, w=(0.9, 0.4), c1=2.0, c2=2.0, callback=None):
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    X = _init(n_agents, lb, ub, rng); V = np.zeros_like(X)
    fit = np.array([f(x) for x in X])
    P, pf = X.copy(), fit.copy(); g = P[np.argmin(pf)].copy(); gf = pf.min()
    vmax = 0.2 * (ub - lb); curve = []
    for t in range(n_iter):
        wt = w[0] - (w[0] - w[1]) * t / n_iter
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = np.clip(wt * V + c1 * r1 * (P - X) + c2 * r2 * (g - X), -vmax, vmax)
        X = np.clip(X + V, lb, ub)
        fit = np.array([f(x) for x in X])
        imp = fit < pf; P[imp], pf[imp] = X[imp], fit[imp]
        if pf.min() < gf: gf = pf.min(); g = P[np.argmin(pf)].copy()
        curve.append(gf)
        if callback: callback(t, gf)
    return g, gf, np.array(curve)


def woa(f, lb, ub, n_agents=20, n_iter=40, seed=0, b=1.0, callback=None):
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    X = _init(n_agents, lb, ub, rng)
    fit = np.array([f(x) for x in X]); g = X[np.argmin(fit)].copy(); gf = fit.min(); curve = []
    for t in range(n_iter):
        a = 2.0 * (1 - t / n_iter)
        for i in range(n_agents):
            A = 2 * a * rng.random() - a; C = 2 * rng.random(); p = rng.random(); l = rng.uniform(-1, 1)
            if p < 0.5:
                ref = g if abs(A) < 1 else X[rng.integers(n_agents)]
                X[i] = ref - A * np.abs(C * ref - X[i])
            else:
                X[i] = np.abs(g - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + g
            X[i] = np.clip(X[i], lb, ub)
            fit[i] = f(X[i])
            if fit[i] < gf: gf = fit[i]; g = X[i].copy()
        curve.append(gf)
        if callback: callback(t, gf)
    return g, gf, np.array(curve)


def random_search(f, lb, ub, n_agents=20, n_iter=40, seed=0, callback=None):
    """Same budget as the metaheuristics: n_agents * (n_iter + 1) evaluations."""
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    best, bf, curve = None, np.inf, []
    X = _init(n_agents, lb, ub, rng)
    for x in X:
        v = f(x)
        if v < bf: bf, best = v, x.copy()
    for t in range(n_iter):
        for x in _init(n_agents, lb, ub, rng):
            v = f(x)
            if v < bf: bf, best = v, x.copy()
        curve.append(bf)
    return best, bf, np.array(curve)


def igwo(f, lb, ub, n_agents=20, n_iter=40, seed=0, callback=None):
    """Improved GWO with dimension learning-based hunting (I-GWO; Nadimi-Shahraki, Taghian & Mirjalili,
    Expert Syst. Appl. 166, 113917, 2021). Each wolf evaluates two candidates per iteration (GWO move and
    DLH move), so the number of iterations is halved to keep the evaluation budget n_agents*(n_iter+1)."""
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    T = max(1, n_iter // 2)
    X = _init(n_agents, lb, ub, rng)
    fit = np.array([f(x) for x in X]); curve = []
    for t in range(T):
        a = 2.0 * (1 - t / T)
        o = np.argsort(fit); leaders = X[o[:3]].copy()
        Xg = np.zeros_like(X)
        for i in range(n_agents):
            Xn = np.zeros(len(lb))
            for L in leaders:
                A = 2 * a * rng.random(len(lb)) - a; C = 2 * rng.random(len(lb))
                Xn += L - A * np.abs(C * L - X[i])
            Xg[i] = np.clip(Xn / 3.0, lb, ub)
        Xd = np.zeros_like(X)
        for i in range(n_agents):
            R = np.linalg.norm(X[i] - Xg[i])
            nb = np.where(np.linalg.norm(X - X[i], axis=1) <= R)[0]
            for d in range(len(lb)):
                n = rng.choice(nb); r = rng.integers(n_agents)
                Xd[i, d] = X[i, d] + rng.random() * (X[n, d] - X[r, d])
            Xd[i] = np.clip(Xd[i], lb, ub)
        fg = np.array([f(x) for x in Xg]); fd = np.array([f(x) for x in Xd])
        for i in range(n_agents):
            cand, fc = (Xg[i], fg[i]) if fg[i] < fd[i] else (Xd[i], fd[i])
            if fc < fit[i]: X[i], fit[i] = cand, fc
        curve += [fit.min()] * (n_iter // T)
        if callback: callback(t, fit.min())
    b = np.argmin(fit)
    return X[b].copy(), fit[b], np.array(curve[:n_iter])


def bayes_opt(f, lb, ub, n_agents=20, n_iter=40, seed=0, n_init=None, refit_every=20, pool=2000, callback=None):
    """Sequential Gaussian-process Bayesian optimisation with expected improvement (Matern-5/2 ARD kernel,
    hyper-parameters re-estimated every `refit_every` evaluations), same budget n_agents*(n_iter+1)."""
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
    import warnings
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float); D = len(lb)
    budget = n_agents * (n_iter + 1); n_init = n_init or n_agents
    X = list(_init(n_init, lb, ub, rng)); y = [f(x) for x in X]
    kern = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.full(D, 0.3), (1e-2, 1e1), nu=2.5) + WhiteKernel(1e-4, (1e-8, 1e-1))
    gp = None; curve = []
    while len(y) < budget:
        Xa = np.array(X); ya = np.array(y); ya = np.minimum(ya, np.percentile(ya, 95))  # cap failed fits
        mu0, sd0 = ya.mean(), ya.std() + 1e-12; yz = (ya - mu0) / sd0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if gp is None or (len(y) - n_init) % refit_every == 0:
                gp = GaussianProcessRegressor(kern, normalize_y=False, n_restarts_optimizer=1, random_state=seed).fit((Xa - lb) / (ub - lb), yz)
                kern_fit = gp.kernel_
            else:
                gp = GaussianProcessRegressor(kern_fit, optimizer=None, normalize_y=False).fit((Xa - lb) / (ub - lb), yz)
            best = yz.min()
            C = np.vstack([rng.random((pool, D)),
                           np.clip(((Xa[np.argsort(ya)[:5]] - lb) / (ub - lb))[rng.integers(5, size=pool // 2)]
                                   + 0.05 * rng.standard_normal((pool // 2, D)), 0, 1)])
            m, s = gp.predict(C, return_std=True); s = np.maximum(s, 1e-9)
            z = (best - m) / s; ei = (best - m) * norm.cdf(z) + s * norm.pdf(z)
        xn = lb + C[np.argmax(ei)] * (ub - lb)
        X.append(xn); y.append(f(xn))
        if (len(y) - n_init) % n_agents == 0:
            curve.append(min(y))
            if callback: callback(len(curve), min(y))
    b = int(np.argmin(y))
    return np.array(X[b]), y[b], np.array(curve[:n_iter])


OPTIMISERS = {"GWO": gwo, "PSO": pso, "WOA": woa, "RS": random_search, "IGWO": igwo, "BO": bayes_opt}
