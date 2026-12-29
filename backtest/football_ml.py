"""Can gradient boosting beat the market price? Walk-forward by season; market log-odds are offered as a start point."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, ".")
from edge.football import *
q = pd.read_parquet("data/fb_eval.parquet").sort_values("date").reset_index(drop=True)
P = summary(ft_grid(q.mh.values, q.ma.values)); M = summary(ft_grid(q.lh.values, q.la.values))
L = lambda p: np.log(p / (1 - p))
long = pd.concat([pd.DataFrame(dict(i=q.index, t=q[f"{s}Team"], d=q.date)) for s in ("Home", "Away")]).sort_values(["t", "d"])
long["rest"] = long.groupby("t").d.diff().dt.days.clip(upper=21)
rest = [long[long.t.eq(q[f"{s}Team"].reindex(long.i).values)].set_index("i").rest.reindex(q.index) for s in ("Home", "Away")]
X = pd.DataFrame(dict(sup=np.log(q.lh / q.la), tot=q.lh + q.la, msup=np.log(q.mh / q.ma), mtot=q.mh + q.ma, elo=q.HomeElo - q.AwayElo, f5=q.Form5Home - q.Form5Away, f3=q.Form3Home - q.Form3Away, rh=rest[0], ra=rest[1], lg=q.Division.astype("category").cat.codes, ah=q.HandiSize, dis=np.log(q.lh / q.la) - np.log(q.mh / q.ma)))
for name, k, y in (("Home win", 0, q.FTHome > q.FTAway), ("Over 2.5", 3, q.FTHome + q.FTAway > 2)):
    y = y.values.astype(int); r = []
    for s in range(2022, 2027):
        tr, te = q.season < s, q.season == s
        va = tr & (q.season == s - 1); ft = tr & ~va
        d = lgb.Dataset(X[ft], y[ft], init_score=L(P[ft, k])); dv = lgb.Dataset(X[va], y[va], init_score=L(P[va, k]), reference=d)
        m = lgb.train(dict(objective="binary", learning_rate=.01, num_leaves=7, min_data_in_leaf=400, lambda_l2=50, verbose=-1, num_threads=4, seed=1), d, 600, valid_sets=[dv], callbacks=[lgb.early_stopping(50, verbose=False)])
        z = L(P[te, k]) + m.predict(X[te], raw_score=True); p = 1 / (1 + np.exp(-z)); yy = y[te]
        f = lambda p: -(yy * np.log(p) + (1 - yy) * np.log(1 - p))
        r.append((f(p) - f(P[te, k]), m.best_iteration))
    dl = np.concatenate([a for a, _ in r]); print(f"{name}: ML minus market log-loss = {dl.mean():+.5f} (se {dl.std()/len(dl)**.5:.5f}); trees kept per season {[b for _, b in r]}")
