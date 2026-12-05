"""Overloaded MIMO uplink for plant sensor nodes: detection and (network-coded) HARQ.

System: Nt single-antenna sensor nodes -> gateway with Nr antennas (Nt > Nr: overloaded), BPSK,
i.i.d. Rayleigh block fading (independent per HARQ round), LS channel estimation from Np orthogonal
(Hadamard) pilots per round, packets of 16 payload bits + CRC-8 (poly 0x07).

HARQ schemes (max R rounds):
  none : single transmission.
  cc   : Chase-combining HARQ - failed nodes repeat their packet; the receiver jointly detects the
         still-unknown packets from the stacked observations of all rounds (decoded nodes are silent).
  nc   : network-coded HARQ - failed nodes repeat their packet and every already-decoded node v
         transmits the XOR of its own packet with the packet of an assigned failed node f(v)
         (overheard over the short-range intra-cluster link). Because s_v is known at the gateway,
         the helper's BPSK symbol s_v * s_f is linear in s_f, adding distributed transmit diversity
         without adding unknowns; overloaded rounds thus become critically/under-loaded.

Detectors (all operate on the stacked, known-symbol-cancelled multi-round model):
  mmse, mmse_sic, ml (joint ML with estimated CSI), rbf (Gaussian-kernel per-bit Bayesian detector,
  kernel width = CSI-error-aware noise variance), gwo_rbf (kernel-width scale alpha, decision-directed
  centre refinement weight eta and number of refinement passes tuned by GWO).
"""
import numpy as np

NT, NR, NB, NCRC = 8, 4, 16, 8
NSYM = NB + NCRC
_H8 = np.array([[1]])
for _ in range(3):
    _H8 = np.block([[_H8, _H8], [_H8, -_H8]])
PILOT = _H8.astype(float)  # (Nt, Np) rows orthogonal
NP = PILOT.shape[1]
CAND = 1 - 2 * ((np.arange(2 ** NT)[:, None] >> np.arange(NT)[None, :]) & 1).astype(float)  # (256, Nt) in {+1,-1}


def set_nr(n):
    """Change the number of gateway antennas (loading factor Nt/Nr) for this process."""
    global NR
    NR = int(n)


def set_np(n):
    """Change the pilot length (multiple of 8: Hadamard pilots repeated) for this process."""
    global PILOT, NP
    reps = max(1, int(n) // _H8.shape[1])
    PILOT = np.tile(_H8.astype(float), (1, reps)); NP = PILOT.shape[1]


# ------------------------------------------------------------------ channel models (revision 1)
def _exp_corr(n, rho):
    i = np.arange(n)
    return rho ** np.abs(i[:, None] - i[None, :])


def _sqrtm_psd(R):
    w, V = np.linalg.eigh(R)
    return (V * np.sqrt(np.maximum(w, 0))) @ V.conj().T


class ChannelState:
    """Per-frame channel generator for one chunk of frames, consistent across HARQ rounds.

    chan keys (all optional): rho_r, rho_t (exponential receive / transmit-side correlation, Kronecker model),
    K_db (Rician K-factor; LoS from a half-wavelength ULA, angle of arrival per node ~ U[-aoa, aoa] deg),
    aoa (default 60), sigma_db (log-normal per-node large-scale gain imbalance, normalised to unit mean),
    rho_time (correlation of the scattered component between HARQ rounds: 0 = independent block fading,
    1 = quasi-static over all rounds).
    """
    def __init__(self, rng, F, chan):
        self.rng, self.F, self.c = rng, F, chan
        self.Rr = _sqrtm_psd(_exp_corr(NR, chan.get("rho_r", 0.0)))
        self.Rt = _sqrtm_psd(_exp_corr(NT, chan.get("rho_t", 0.0)))
        K = 10 ** (chan["K_db"] / 10) if chan.get("K_db") is not None else 0.0
        self.a_los, self.a_nlos = np.sqrt(K / (K + 1)), np.sqrt(1 / (K + 1))
        if K > 0:
            th = np.deg2rad(rng.uniform(-chan.get("aoa", 60), chan.get("aoa", 60), (F, NT)))
            ph = rng.uniform(0, 2 * np.pi, (F, NT))
            n = np.arange(NR)[None, :, None]
            self.Hlos = np.exp(1j * (np.pi * n * np.sin(th)[:, None, :] + ph[:, None, :]))
        else:
            self.Hlos = 0.0
        sd = chan.get("sigma_db", 0.0)
        if sd > 0:
            g = 10 ** (rng.normal(0, sd, (F, NT)) / 10)
            g /= np.exp((sd * np.log(10) / 10) ** 2 / 2)  # unit-mean large-scale gain
            self.beta = np.sqrt(g)[:, None, :]
        else:
            self.beta = 1.0
        self.W = None

    def next_round(self):
        rho = self.c.get("rho_time", 0.0)
        Wn = cn(self.rng, (self.F, NR, NT))
        self.W = Wn if self.W is None else rho * self.W + np.sqrt(1 - rho ** 2) * Wn
        Hs = self.Rr[None] @ self.W @ self.Rt.T[None]
        return self.beta * (self.a_los * self.Hlos + self.a_nlos * Hs)


# ------------------------------------------------------------------ CRC / mapping
def crc8(bits):
    """bits: (..., NB) {0,1} -> (..., 8) CRC-8 (x^8+x^2+x+1)."""
    reg = np.zeros(bits.shape[:-1] + (8,), dtype=np.int8)
    poly = np.array([0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int8)  # x^2+x+1 (MSB first, x^8 implicit)
    for i in range(bits.shape[-1]):
        fb = reg[..., 0] ^ bits[..., i]
        reg = np.concatenate([reg[..., 1:], np.zeros(reg.shape[:-1] + (1,), np.int8)], -1)
        reg ^= (fb[..., None] * poly).astype(np.int8)
    return reg


def bits_to_sym(b): return 1.0 - 2.0 * b
def sym_to_bits(s): return (s < 0).astype(np.int8)


# ------------------------------------------------------------------ channel
def cn(rng, shape, var=1.0):
    return np.sqrt(var / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def transmit_round(rng, S_tx, active, N0, H=None):
    """S_tx: (F, Nt, NSYM) transmitted BPSK symbols (0 for silent); active: (F, Nt) bool.
    Returns Y (F, Nr, NSYM), H_hat (F, Nr, Nt), H (F, Nr, Nt). H=None: i.i.d. Rayleigh (original model)."""
    F = S_tx.shape[0]
    if H is None:
        H = cn(rng, (F, NR, NT))
    Yd = H @ S_tx + cn(rng, (F, NR, NSYM), N0)
    Pm = PILOT[None] * active[..., None]
    Yp = H @ Pm + cn(rng, (F, NR, NP), N0)
    Hhat = Yp @ PILOT.T / NP  # LS with orthogonal pilots
    return Yd, Hhat, H


# ------------------------------------------------------------------ detection core
def effective_model(rounds, known_mask, known_sym):
    """Build per-symbol effective model y_r[n] - o_r[n] = G_r[n] s[n] for every round.
    rounds: list of dicts with Y (F,Nr,n), Hh (F,Nr,Nt), own (F,Nt) bool, helper_of (F,Nt) int (-1 none),
            helper_sym (F,Nt,n) known symbols of the helper.
    known_mask (F,Nt) bool, known_sym (F,Nt,n).
    Returns Ys (F,n,R*Nr), G (F,n,R*Nr,Nt) acting on the FULL symbol vector (known columns handled by caller)."""
    Ys, Gs = [], []
    for rd in rounds:
        Hh = rd["Hh"]; F = Hh.shape[0]
        # coefficient matrix M (F, n, Nt_tx, Nt_sym): transmitted x_k = sum_m M[k,m] s_m
        M = np.zeros((F, NSYM, NT, NT))
        idx = np.arange(NT)
        own = rd["own"]
        M[:, :, idx, idx] = own[:, None, :].astype(float)
        hf = rd["helper_of"]
        fr, vk = np.nonzero(hf >= 0)
        if len(fr):
            M[fr, :, vk, hf[fr, vk]] = rd["helper_sym"][fr, vk, :]
        G = np.einsum("frk,fnkm->fnrm", Hh, M)  # (F,n,Nr,Nt)
        Gs.append(G); Ys.append(np.transpose(rd["Y"], (0, 2, 1)))
    Ys = np.concatenate(Ys, -1); G = np.concatenate(Gs, 2)
    # cancel known symbols
    off = np.einsum("fnrm,fmn->fnr", G * known_mask[:, None, None, :], known_sym)
    return Ys - off, G * (~known_mask)[:, None, None, :]


def _cand_dist(Yc, G, known_mask):
    """Squared distances to all 2^Nt candidate centres; known users restricted to +1 (their columns are zero)."""
    C = np.einsum("fnrm,jm->fnjr", G, CAND)  # (F,n,256,R*Nr)
    d = (np.abs(Yc[:, :, None, :] - C) ** 2).sum(-1)
    invalid = ((CAND[None] < 0) & known_mask[:, None, :]).any(-1)  # (F,256)
    d[np.broadcast_to(invalid[:, None, :], d.shape)] = np.inf
    return d


def detect(method, rounds, known_mask, known_sym, N0, prm=None):
    """Return hard symbol estimates (F,Nt,n) for all users (known users keep their known symbols)."""
    Yc, G = effective_model(rounds, known_mask, known_sym)
    F = Yc.shape[0]
    if method in ("ml", "rbf", "gwo_rbf"):
        d = _cand_dist(Yc, G, known_mask)
        if method == "ml":
            s = CAND[np.argmin(d, -1)]  # (F,n,Nt)
        else:
            n_tx = np.mean([rd["own"].sum(1) + (rd["helper_of"] >= 0).sum(1) for rd in rounds], 0)
            n0_eff = N0 * (1 + n_tx / NP)  # CSI-error-aware kernel width
            alpha = prm["alpha"] if (prm and method == "gwo_rbf") else 1.0
            z = -d / (alpha * n0_eff)[:, None, None]
            w = np.exp(z - z.max(-1, keepdims=True))  # normalised kernel activations (F,n,256)
            p_pos = w @ (CAND > 0).astype(float)          # per-bit posterior mass of s_k=+1
            p_neg = w @ (CAND < 0).astype(float)
            s = np.where(p_pos >= p_neg, 1.0, -1.0)
        s = np.transpose(s, (0, 2, 1))
    else:
        RN = G.shape[2]
        Gh = np.conj(np.swapaxes(G, -1, -2))
        A = Gh @ G + N0 * np.eye(NT)
        if method == "mmse":
            x = np.linalg.solve(A, (Gh @ Yc[..., None]))[..., 0]
            s = np.transpose(np.where(x.real >= 0, 1.0, -1.0), (0, 2, 1))
        elif method == "mmse_sic":
            s = np.zeros((F, NT, NSYM)); done = known_mask.copy(); Yr = Yc.copy(); Gr = G.copy()
            for _ in range(NT):
                if done.all(): break
                Gh = np.conj(np.swapaxes(Gr, -1, -2)); A = Gh @ Gr + N0 * np.eye(NT)
                Ainv = np.linalg.inv(A)
                x = (Ainv @ (Gh @ Yr[..., None]))[..., 0]
                mse = np.real(np.diagonal(Ainv, axis1=-2, axis2=-1)).mean(1) * N0  # (F,Nt)
                mse[done] = np.inf
                k = np.argmin(mse, 1); fr = np.where(~done.all(1))[0]; k = k[fr]
                sk = np.where(x[fr, :, k].real >= 0, 1.0, -1.0)  # (f,n)
                s[fr, k] = sk
                Yr[fr] -= Gr[fr, :, :, k] * sk[..., None]
                Gr[fr, :, :, k] = 0; done[fr, k] = True
        else:
            raise ValueError(method)
    return np.where(known_mask[..., None], known_sym, s)


def refine_channels(rounds, s_hat, eta):
    """Decision-directed LS re-estimation of each round's channel (= RBF centre refinement)."""
    out = []
    for rd in rounds:
        # transmitted symbols implied by the current decisions
        X = s_hat * rd["own"][..., None]
        hf = rd["helper_of"]; fr, vk = np.nonzero(hf >= 0)
        if len(fr):
            X[fr, vk] = rd["helper_sym"][fr, vk] * s_hat[fr, hf[fr, vk]]
        Pm = PILOT[None] * (rd["own"] | (hf >= 0))[..., None]
        num = rd["Yp_LS"] + eta * rd["Y"] @ np.swapaxes(X, 1, 2)
        den = Pm @ np.swapaxes(Pm, 1, 2) + eta * X @ np.swapaxes(X, 1, 2) + 1e-6 * np.eye(NT)
        r2 = dict(rd); r2["Hh"] = num @ np.linalg.inv(den)
        out.append(r2)
    return out


def detect_full(method, rounds, known_mask, known_sym, N0, prm=None):
    s = detect(method, rounds, known_mask, known_sym, N0, prm)
    if method == "gwo_rbf" and prm and prm.get("n_dd", 0) > 0 and prm.get("eta", 0) > 0:
        for _ in range(int(prm["n_dd"])):
            s = detect(method, refine_channels(rounds, s, prm["eta"]), known_mask, known_sym, N0, prm)
    return s


# ------------------------------------------------------------------ HARQ link simulation
def simulate(payload, snr_db, method="ml", scheme="none", R=3, prm=None, seed=0, chunk=64, chan=None, p_oh=0.0):
    """payload: (F, Nt, NB) {0,1}. Returns dict with per-packet outcome arrays and summary statistics.
    chan: None (i.i.d. Rayleigh block fading, original model) or dict for ChannelState (revision 1).
    p_oh: probability that a decoded helper fails to overhear its assigned failed packet over the
          intra-cluster link (NC-HARQ only); such a helper stays silent in that round (revision 1)."""
    rng = np.random.default_rng(seed)
    rng_oh = np.random.default_rng(seed + 7919)
    n_fb = 0; n_helper = 0; n_oh_fail = 0
    F = payload.shape[0]; N0 = 10 ** (-snr_db / 10)
    rx = np.zeros_like(payload); deliv = np.zeros((F, NT), bool); rounds_used = np.zeros(F, int)
    tx_energy = np.zeros(F)
    for a in range(0, F, chunk):
        b = slice(a, min(a + chunk, F)); P = payload[b]; f = P.shape[0]
        bits = np.concatenate([P, crc8(P)], -1)  # (f,Nt,NSYM)
        s_true = bits_to_sym(bits)
        known = np.zeros((f, NT), bool); ksym = np.zeros((f, NT, NSYM))
        rounds = []; s_hat = None; ru = np.zeros(f, int)
        cs = ChannelState(rng, f, chan) if chan is not None else None
        for r in range(R if scheme != "none" else 1):
            pending = ~known.all(1)
            if r > 0 and not pending.any(): break
            own = (~known) & pending[:, None]
            helper_of = -np.ones((f, NT), int); helper_sym = np.zeros((f, NT, NSYM))
            if r > 0 and scheme == "nc":
                for i in np.where(pending)[0]:
                    failed = np.where(~known[i])[0]; helpers = np.where(known[i])[0]
                    for j, v in enumerate(helpers):
                        if p_oh > 0 and rng_oh.random() < p_oh:
                            n_oh_fail += 1; continue  # overhearing failed (CRC) -> helper silent
                        helper_of[i, v] = failed[j % len(failed)]
                    helper_sym[i, helpers] = s_true[i, helpers]  # helper sends its true symbols (XOR)
            S_tx = s_true * own[..., None]
            hv = np.where(helper_of >= 0)
            if len(hv[0]):
                S_tx[hv] = helper_sym[hv] * s_true[hv[0], helper_of[hv]]
            active = own | (helper_of >= 0)
            if r > 0:
                n_fb += int(pending.sum()) * NT  # one ACK/NACK bit per node per feedback message
            n_helper += int((helper_of >= 0).sum())
            Y, Hh, _ = transmit_round(rng, S_tx, active, N0, cs.next_round() if cs is not None else None)
            # receiver-side helper symbols are its *decoded* copies of the helper packets
            rd_helper_sym = np.where((helper_of >= 0)[..., None], ksym, 0.0)
            rounds_r = dict(Y=Y, Hh=Hh, own=own, helper_of=helper_of, helper_sym=rd_helper_sym,
                            Yp_LS=NP * Hh * active[:, None, :])  # = Y_p P_active^T (pilot sufficient statistic)
            rounds.append(rounds_r)
            ru[pending] = r + 1
            tx_energy[b] += (active.sum(1) * (NSYM + NP)) * pending
            s_hat = detect_full(method, rounds, known, ksym, N0, prm)
            b_hat = sym_to_bits(s_hat)
            ok = (crc8(b_hat[..., :NB]) == b_hat[..., NB:]).all(-1) & ~known & pending[:, None]
            known |= ok; ksym[ok] = s_hat[ok]
            rx_b = rx[b]; rx_b[ok] = b_hat[ok][:, :NB]; rx[b] = rx_b
        deliv[b] = known; rounds_used[b] = ru
        # undelivered packets keep the last hard decision (flagged as not delivered)
        rx_b = rx[b]; nd = ~known; rx_b[nd] = sym_to_bits(s_hat)[nd][:, :NB]; rx[b] = rx_b
    correct = deliv & (rx == payload).all(-1)
    cu = rounds_used * (NSYM + NP)
    return dict(
        rx=rx, delivered=deliv, correct=correct,
        BER=float(np.mean(rx != payload)),
        PER=float(1 - correct.mean()),
        loss_rate=float(1 - deliv.mean()),
        undetected=float((deliv & ~correct).mean()),
        throughput=float(correct.sum() * NB / cu.sum()),  # bits per channel use (incl. pilots)
        avg_rounds=float(rounds_used.mean()),
        energy_per_bit=float(tx_energy.sum() / max(correct.sum() * NB, 1)),
        feedback_bits_per_frame=float(n_fb / F),
        helper_tx_per_frame=float(n_helper / F),
        overhear_fail_per_frame=float(n_oh_fail / F),
        tx_symbols_per_frame=float(tx_energy.sum() / F),
    )


def tune_gwo_rbf(snrs=(0, 4, 8), n_frames=256, agents=10, iters=15, seed=123, scheme="none"):
    """GWO search of (log10 alpha, eta, n_dd) minimising mean PER on training frames (common random numbers)."""
    from metaheuristics import gwo
    rng = np.random.default_rng(seed)
    pay = rng.integers(0, 2, (n_frames, NT, NB)).astype(np.int8)
    def decode(th): return dict(alpha=10 ** (-1 + 2 * th[0]), eta=th[1], n_dd=int(round(th[2] * 3)))
    def f(th):
        p = decode(th)
        return float(np.mean([simulate(pay, s, "gwo_rbf", scheme, prm=p, seed=seed + i)["PER"] for i, s in enumerate(snrs)]))
    best, bf, curve = gwo(f, np.zeros(3), np.ones(3), n_agents=agents, n_iter=iters, seed=seed)
    return decode(best), bf, curve
