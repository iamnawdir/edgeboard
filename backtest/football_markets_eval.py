"""Calibration of every derived football market, on 2022/23+ matches, inside the 1.5-2.6 fair-odds window."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, ".")
from edge.football import *
from edge import football as F
from edge.football_markets import catalog
from edge.dsl import holds
q = pd.read_parquet("data/fb_eval.parquet").dropna(subset=["HTHome", "HTAway"])
q = q[(q.HTHome <= q.FTHome) & (q.HTAway <= q.FTAway)].reset_index(drop=True)
tr = q.season <= 2021
share = float((q.HTHome + q.HTAway)[tr].sum() / (q.FTHome + q.FTAway)[tr].sum()); print("1st-half goal share (train):", round(share, 4))
def ll(rho):
    g = ft_grid(q.mh[tr].values, q.ma[tr].values, rho); i = q.FTHome[tr].astype(int).clip(upper=8).values; j = q.FTAway[tr].astype(int).clip(upper=8).values
    return -np.log(g[np.arange(len(i)), i, j]).mean()
rho = min(np.arange(-.12, .041, .02), key=ll); print("rho (train):", round(rho, 3))
t = q[~tr].reset_index(drop=True); C = catalog()
V, _ = half_grid(1.4, 1.1); M = np.stack([holds(c["win"], V) for c in C], 1).astype(float)
W = np.stack([half_grid(a, b, rho, share)[1] for a, b in zip(t.mh, t.ma)]); P = W @ M
act = dict(h1=t.HTHome.values, a1=t.HTAway.values, h2=(t.FTHome - t.HTHome).values, a2=(t.FTAway - t.HTAway).values)
Y = np.stack([holds(c["win"], act) for c in C], 1)
rows = []
for k, c in enumerate(C):
    m = (P[:, k] > 1 / 2.6) & (P[:, k] < 1 / 1.5)
    rows.append(pd.DataFrame(dict(market=c["market"], pick=c["pick"], p=P[m, k], y=Y[m, k])))
D = pd.concat(rows)
g = D.groupby("market").agg(n=("y", "size"), pred=("p", "mean"), hit=("y", "mean")); g["gap"] = g.hit - g.pred
b = D.assign(bin=pd.cut(D.p, np.linspace(1/2.6, 1/1.5, 5))).groupby(["market", "bin"], observed=True).agg(n=("y", "size"), p=("p", "mean"), h=("y", "mean")).reset_index()
b["e"] = b.n * (b.p - b.h).abs(); g["ece"] = b.groupby("market").e.sum() / b.groupby("market").n.sum()
g = g.sort_values("ece"); print(g.round(3).to_string())
print("\nall legs in window:", len(D), "pred", D.p.mean().round(4), "hit", D.y.mean().round(4))
s = D.groupby(["market", "pick"]).agg(n=("y", "size"), pred=("p", "mean"), hit=("y", "mean")).reset_index(); s["gap"] = s.hit - s.pred; s["z"] = s.gap / np.sqrt(s.pred * (1 - s.pred) / s.n)
print(s[(s.n > 800) & (s.z.abs() > 3.5)].sort_values("z").round(3).to_string())
json.dump(dict(share=share, rho=float(rho), markets=g.round(4).reset_index().to_dict("records"), picks=s.round(4).to_dict("records")), open("data/fb_markets.json", "w"))
