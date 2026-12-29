"""EuroLeague: are the simulated markets calibrated? Ratings and shape use only games before each test month."""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import json, sys, datetime as dt, numpy as np, pandas as pd
sys.path.insert(0, ".")
from edge import feeds
from edge.bball import VARS, fit_sim, ratings
from edge.bball_markets import catalog
from edge.dsl import holds
rows = feeds.euroleague(dt.date.today().year - (dt.date.today().month < 8), back=5); d = pd.DataFrame(rows); d["date"] = pd.to_datetime(d.t, utc=True); d = d[d.played & (d.hl.map(sum) > 30)].sort_values("date").reset_index(drop=True)
for q in range(4): d[f"h{q+1}"], d[f"a{q+1}"] = d.hl.str[q], d.al.str[q]
d["ho"], d["ao"] = d.hs - d[["h1", "h2", "h3", "h4"]].sum(axis=1), d.as_ - d[["a1", "a2", "a3", "a4"]].sum(axis=1); d = d[d.ho.between(0, 60) & d.ao.between(0, 60)].reset_index(drop=True)
c = pd.Categorical(pd.concat([d.home, d.away])); m = len(d); hi, ai = c.codes[:m].astype(int), c.codes[m:].astype(int); mg, tt = (d.hs - d.as_).values, (d.hs + d.as_).values; mon = d.date.dt.strftime("%Y-%m").values; out, E = [], []
for k in sorted(set(mon)):
    te = mon == k; tr = (d.date < d.date[te].min()).values
    if tr.sum() < 600: continue
    age = (d.date[te].min() - d.date).dt.days.values; u = tr & (age < 450); rt = ratings(hi[u], ai[u], mg[u].clip(-28, 28), tt[u], np.exp(-age[u] / 120), len(c.categories), 6., 8.); e = lambda i, j: (rt["hca"] + rt["r"][i] - rt["r"][j], rt["mu"] + rt["t"][i] + rt["t"][j])
    em, et = e(hi[u], ai[u]); sim = fit_sim(d[VARS].values[u], em, et, (9.6, 3.3), n=3000)
    for g in np.flatnonzero(te):
        a, b = e(hi[g], ai[g]); E.append((mg[g] - a, tt[g] - b)); v = sim.run(float(a), float(b)); act = {x: np.array([d[x][g]]) for x in (*VARS, "ho", "ao")}
        for x in catalog(float(a), float(b)):
            p, y = holds(x["win"], v).mean(), holds(x["win"], act)[0]
            if x.get("push"):
                if holds(x["push"], act)[0]: continue
                p /= max(1 - holds(x["push"], v).mean(), 1e-6)
            if 1 / 2.6 <= p <= 1 / 1.5: out.append((x["market"], p, y))
o = pd.DataFrame(out, columns=["market", "p", "y"]); R = []
for k, z in [("All", o), *o.groupby("market")]:
    b = pd.cut(z.p, 6); g = z.groupby(b, observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size")); R.append(dict(market=k, n=len(z), pred=round(z.p.mean(), 4), hit=round(z.y.mean(), 4), ece=round(float((abs(g.p - g.y) * g.n).sum() / g.n.sum()), 4)))
E = np.array(E); json.dump(dict(games=len(E), rmse=np.sqrt((E ** 2).mean(0)).round(2).tolist(), all=R[0], markets=sorted(R[1:], key=lambda r: r["ece"])), open("data/euro_backtest.json", "w")); print(len(E), "games", np.sqrt((E ** 2).mean(0)).round(2), R[0]); print([(r["market"], r["n"], r["pred"], r["hit"], r["ece"]) for r in sorted(R[1:], key=lambda r: r["ece"]) if r["n"] > 1000][-6:])
