"""Football backtest. Weights are fitted on seasons 2018-2021; everything printed is 2022/23 onwards."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, ".")
from edge.football import *
from scipy.optimize import minimize
q = pd.read_parquet("data/fb_wf.parquet").dropna(subset=["OddHome", "OddDraw", "OddAway", "Over25", "Under25"]).reset_index(drop=True)
q = q[(q[["OddHome", "OddDraw", "OddAway", "Over25", "Under25"]] > 1).all(axis=1)].reset_index(drop=True)
mk = devig(q[["OddHome", "OddDraw", "OddAway"]].values); mo = devig(q[["Over25", "Under25"]].values)[:, 0]
mh, ma = implied_goals(mk, mo)
q["mh"], q["ma"] = mh, ma
chk = summary(ft_grid(mh, ma)); print("fit error to quoted 1X2/O2.5:", np.abs(chk - np.c_[mk, mo]).mean(0).round(4))
y = np.select([q.FTHome > q.FTAway, q.FTHome == q.FTAway], [0, 1], 2); ov = (q.FTHome + q.FTAway > 2).values
tr, te = (q.season <= 2021).values, (q.season >= 2022).values
def losses(lh, la, m):
    p = summary(ft_grid(lh[m], la[m])); i = np.arange(m.sum()); po = p[:, 3].clip(.01, .99)
    return -np.log(p[i, y[m]]).mean(), -np.where(ov[m], np.log(po), np.log(1 - po)).mean()
# blend = market^w * model^(1-w) on goal expectations
grid = [(w, sum(losses(mh**w * q.lh.values**(1-w), ma**w * q.la.values**(1-w), tr))) for w in np.linspace(0, 1, 11)]
w = min(grid, key=lambda t: t[1])[0]; print("market weight chosen on training seasons:", w)
bh, ba = mh**w * q.lh.values**(1-w), ma**w * q.la.values**(1-w)
base = np.bincount(y[tr], minlength=3) / tr.sum(); 
print("\nTEST 2022/23+  n =", te.sum(), "  (1X2 log-loss, O2.5 log-loss; lower is better)")
print("  base rates      ", round(-np.log(base[y[te]]).mean(), 4))
for n, a, b in (("own model", q.lh.values, q.la.values), ("market implied", mh, ma), ("blend", bh, ba)): print(f"  {n:16}", *np.round(losses(a, b, te), 4))
# ROI at B365 and at best price, odds 1.5-2.6
def bets(lh, la, src):
    p = summary(ft_grid(lh, la)); out = []
    cols = dict(b365=("OddHome", "OddDraw", "OddAway", "Over25", "Under25"), best=("MaxHome", "MaxDraw", "MaxAway", "MaxOver25", "MaxUnder25"))[src]
    P = np.c_[p, 1 - p[:, 3]]; W = np.c_[y == 0, y == 1, y == 2, ov, ~ov]
    return pd.concat([pd.DataFrame(dict(sel=s, p=P[:, k], o=q[c].values, w=W[:, k], season=q.season, div=q.Division)) for k, (s, c) in enumerate(zip(("Home", "Draw", "Away", "Over 2.5", "Under 2.5"), cols))])
def roi(b): r = np.where(b.w, b.o - 1, -1.0); return dict(n=len(b), hit=round(b.w.mean(), 3), roi=round(100 * r.mean(), 2), se=round(100 * r.std() / max(len(b), 1) ** .5, 2))
res = {}
for src in ("b365", "best"):
    for nm, a, b in (("model", q.lh.values, q.la.values), ("market", mh, ma), ("blend", bh, ba)):
        B = bets(a, b, src); B = B[(B.season >= 2022) & B.o.between(1.5, 2.6)]; B["ev"] = B.p * B.o - 1
        for thr in (-9, 0, .03, .06):
            r = roi(B[B.ev > thr]); res[f"{src}|{nm}|{thr}"] = r; print(src, nm, "all" if thr < 0 else f"EV>{thr:.0%}", r)
# arbitrage: how often do best prices across ~17 books guarantee a profit, and how big
s3 = (1 / q[["MaxHome", "MaxDraw", "MaxAway"]]).sum(axis=1)[te]; s2 = (1 / q[["MaxOver25", "MaxUnder25"]]).sum(axis=1)[te]
for n, s in (("1X2", s3), ("O/U 2.5", s2)): print("ARB", n, "share of matches", round((s < 1).mean(), 3), "median profit", round(((1 / s[s < 1]) - 1).median() * 100, 2), "% ; >2%:", round((s < .98).mean(), 4))
q["bh"], q["ba"] = bh, ba; q.to_parquet("data/fb_eval.parquet"); json.dump(dict(w=float(w), res=res), open("data/fb_backtest.json", "w"))
