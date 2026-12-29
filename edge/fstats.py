"""Corners, cards, fouls, shots: negative-binomial counts from recent team rates + how lopsided the market says the game is."""
import numpy as np, pandas as pd
from scipy.stats import nbinom
from sklearn.linear_model import PoissonRegressor

STATS = dict(corners=("HomeCorners", "AwayCorners"), cards=("HomeCards", "AwayCards"), fouls=("HomeFouls", "AwayFouls"),
             shots=("HomeShots", "AwayShots"), sot=("HomeTarget", "AwayTarget"))
HL = 12  # half-life in matches


def prep(d):
    d = d.sort_values("date").reset_index(drop=True).copy()
    d["HomeCards"] = d.HomeYellow + d.HomeRed; d["AwayCards"] = d.AwayYellow + d.AwayRed
    return d


def features(d, h, a):
    """Each team's exponentially weighted rate for and against, before kick-off, shrunk to the league's running mean."""
    n = len(d); base = ((d[h] + d[a]) / 2).fillna(0)
    lg = base.groupby(d.Division).transform(lambda s: s.shift().ewm(halflife=150, min_periods=20).mean())
    long = pd.concat([pd.DataFrame(dict(i=np.arange(n), s=0, t=d.HomeTeam, f=d[h], g=d[a])), pd.DataFrame(dict(i=np.arange(n), s=1, t=d.AwayTeam, f=d[a], g=d[h]))])
    long["lg"] = lg.values[long.i]; long = long.sort_values(["i", "s"])
    out = {}
    for c in ("f", "g"):
        dev = (long[c] - long.lg)
        gdev = dev.groupby(long.t)
        k = gdev.cumcount(); e = gdev.transform(lambda s: s.shift().ewm(halflife=HL, ignore_na=True).mean())
        long[c + "r"] = (e.fillna(0) * k / (k + 5)) / long.lg
    p = long.pivot(index="i", columns="s", values=["fr", "gr"])
    sup, tot = np.log(d.mh / d.ma), np.log(d.mh + d.ma)
    mk = lambda s, o, sg, hm: np.c_[np.log(lg), p["fr"][s], p["gr"][o], sg * sup, sup.abs(), tot, np.full(n, hm)]
    return np.nan_to_num(mk(0, 1, 1, 1.)), np.nan_to_num(mk(1, 0, -1, 0.)), lg.notna().values


def fit(X, y):
    m = PoissonRegressor(alpha=1e-4, max_iter=500).fit(X, y); mu = m.predict(X)
    a = max(((y - mu) ** 2 - mu).sum() / (mu ** 2).sum(), 1e-4)   # var = mu + a mu^2
    return m, a


def pmf(mu, a, K=45):
    r = 1 / a; mu = np.asarray(mu)[..., None]
    p = nbinom.pmf(np.arange(K), r, r / (r + mu)); return p / p.sum(-1, keepdims=True)


def conv(p, q):
    return np.stack([np.convolve(x, y) for x, y in zip(p, q)])
