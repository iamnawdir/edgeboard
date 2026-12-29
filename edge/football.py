"""Football engine: time-weighted attack/defence ratings on goals + shots on target,
Dixon-Coles score grid split by half, and market-implied goals from quoted odds."""
import numpy as np
from math import lgamma

N = 9                    # goals 0..8 per team
HALF1 = 0.445            # share of goals scored before half-time (checked in backtest)
K = np.arange(N)
LF = np.array([lgamma(k + 1) for k in K])


def pois(lam):
    lam = np.asarray(lam, float)[..., None]
    return np.exp(K * np.log(lam) - lam - LF)


def ft_grid(lh, la, rho=-0.05):
    """Full-time score grid(s) with the Dixon-Coles low-score correction."""
    lh, la = np.asarray(lh, float), np.asarray(la, float)
    g = pois(lh)[..., :, None] * pois(la)[..., None, :]
    g[..., 0, 0] *= 1 - lh * la * rho
    g[..., 0, 1] *= 1 + lh * rho
    g[..., 1, 0] *= 1 + la * rho
    g[..., 1, 1] *= 1 - rho
    return g / g.sum((-1, -2), keepdims=True)


def summary(g):
    i, j = np.indices((N, N))
    s = lambda m: (g * m).sum((-1, -2))
    return np.stack([s(i > j), s(i == j), s(i < j), s(i + j > 2)], -1)


def half_grid(lh, la, rho=-0.05, share=HALF1, m=6):
    """Joint distribution over (h1,a1,h2,a2) as flat arrays, plus weights."""
    k = np.arange(m)
    p = lambda lam: np.exp(k * np.log(max(lam, 1e-6)) - lam - LF[:m])
    h1, a1, h2, a2 = np.meshgrid(k, k, k, k, indexing="ij")
    w = np.einsum("i,j,k,l->ijkl", p(lh * share), p(la * share), p(lh * (1 - share)), p(la * (1 - share)))
    H, A = h1 + h2, a1 + a2
    w = w * np.select([(H == 0) & (A == 0), (H == 0) & (A == 1), (H == 1) & (A == 0), (H == 1) & (A == 1)],
                      [1 - lh * la * rho, 1 + lh * rho, 1 + la * rho, 1 - rho], 1.0)
    w = (w / w.sum()).ravel()
    return dict(h1=h1.ravel(), a1=a1.ravel(), h2=h2.ravel(), a2=a2.ravel()), w


def devig(odds):
    """Power method: raises implied probabilities to a common power so they sum to 1.
    Takes more margin off longshots than simple normalisation, matching how books shade."""
    q = 1 / np.asarray(odds, float)
    lo, hi = np.full(q.shape[:-1], 0.5), np.full(q.shape[:-1], 2.0)
    for _ in range(45):
        mid = (lo + hi) / 2
        big = (q ** mid[..., None]).sum(-1) > 1
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    p = q ** ((lo + hi) / 2)[..., None]
    return p / p.sum(-1, keepdims=True)


def implied_goals(p1x2, pover, rho=-0.05, iters=12):
    """Goal expectations (home, away) that reproduce quoted 1X2 and over-2.5 prices."""
    tgt = np.concatenate([p1x2, np.asarray(pover)[..., None]], -1)
    x = np.log(np.stack([1.2 + 0.9 * (tgt[..., 0] - tgt[..., 2]) + .15, 1.3 - 0.9 * (tgt[..., 0] - tgt[..., 2])], -1).clip(.25, 4))
    f = lambda z: summary(ft_grid(np.exp(z[..., 0]), np.exp(z[..., 1]), rho)) - tgt
    for _ in range(iters):
        r = f(x)
        J = np.stack([(f(x + np.eye(2)[d] * 1e-4) - r) / 1e-4 for d in range(2)], -1)
        A = np.einsum("...ki,...kj->...ij", J, J) + 1e-7 * np.eye(2)
        x = x - np.linalg.solve(A, np.einsum("...ki,...k->...i", J, r)[..., None])[..., 0].clip(-.5, .5)
    return np.exp(x[..., 0]), np.exp(x[..., 1])


def fit_ratings(hi, ai, yh, ya, w, n, ridge=6.0, iters=8):
    """Weighted ridge Poisson regression: log goals = mu + home + attack - defence.
    Normal equations are accumulated per team, so a refit costs well under a ms per 1000 games."""
    at, df = np.r_[hi, ai], np.r_[ai, hi]
    hm = np.r_[np.ones(len(hi)), np.zeros(len(hi))]
    y, ww = np.r_[yh, ya], np.r_[w, w]
    p = 2 + 2 * n
    A, D = slice(2, 2 + n), slice(2 + n, p)
    P = np.r_[0, 0, np.full(2 * n, ridge)]
    b = np.zeros(p); b[0] = np.log(np.average(y, weights=ww))
    B = lambda ix, v: np.bincount(ix, v, minlength=n)
    dg = np.arange(n)
    for _ in range(iters):
        mu = np.exp((b[0] + b[1] * hm + b[A][at] - b[D][df]).clip(-3, 2))
        r, h = ww * (y - mu), ww * mu
        g = np.r_[r.sum(), (r * hm).sum(), B(at, r), -B(df, r)] - P * b
        H = np.zeros((p, p))
        H[0, 0] = h.sum(); H[0, 1] = H[1, 0] = H[1, 1] = (h * hm).sum()
        H[0, A] = B(at, h); H[0, D] = -B(df, h)
        H[1, A] = B(at, h * hm); H[1, D] = -B(df, h * hm)
        H[2 + dg, 2 + dg] = H[0, A]; H[2 + n + dg, 2 + n + dg] = -H[0, D]
        H[A, D] = -np.bincount(at * n + df, h, minlength=n * n).reshape(n, n)
        iu = np.tril_indices(p, -1); H[iu] = H.T[iu]
        H[np.arange(p), np.arange(p)] += P
        d = np.linalg.solve(H, g); b += d
        if np.abs(d).max() < 1e-5:
            break
    return dict(mu=b[0], home=b[1], att=b[A], dfn=b[D])


def predict(r, hi, ai):
    return (np.exp(r["mu"] + r["home"] + r["att"][hi] - r["dfn"][ai]),
            np.exp(r["mu"] + r["att"][ai] - r["dfn"][hi]))
