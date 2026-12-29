import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "."); from edge.props import *
p = project(load([f"data/raw/nba_player_box_{y}.parquet" for y in (2025, 2026, 2027)]))
tr, te = p[p.season == 2025], p[(p.season >= 2026) & (p.gp >= 10) & (p.m_hat >= 18)]
disp = fit_disp(tr); json.dump(disp, open("data/props_disp.json", "w")); rows = []; naive = []
g = p.groupby("athlete_id")
for s in STATS:
    b, a = disp[s]; mu = te["mu_" + s].values * b; y = te[s].values
    L10 = np.stack([g[s].shift(k).reindex(te.index).values for k in range(1, 11)], 1)
    P, Y = [], []
    for off in (-.25, -.1, 0, .1, .25):
        ln = np.floor(mu * (1 + off)) + .5; po = over(mu, a, ln)
        for pr, w in ((po, y > ln), (1 - po, y < ln)):
            k = (pr > 1 / 2.6) & (pr < 1 / 1.5); P.append(pr[k]); Y.append(w[k])
        hr = (L10 > ln[:, None]).mean(1); naive.append(pd.DataFrame(dict(s=s, off=off, hr=hr.round(1), w=y > ln, p=po)))
    P, Y = np.concatenate(P), np.concatenate(Y); e = pd.DataFrame(dict(p=P, y=Y)); e = e.groupby(pd.cut(e.p, 6), observed=True).agg(n=("p", "size"), p=("p", "mean"), y=("y", "mean"))
    med = np.floor(mu) + .5; rows.append(dict(market=s, n=len(P), pred=P.mean().round(4), hit=Y.mean().round(4), ece=round(float((e.n * (e.p - e.y).abs()).sum() / e.n.sum()), 4), mae=round(np.abs(y - mu).mean(), 3), mae_last10=round(np.abs(y - L10.mean(1)).mean(), 3)))
print(pd.DataFrame(rows).to_string()); N = pd.concat(naive); N = N[N.off.between(-.11, .11)]
h = N.groupby("hr").agg(n=("w", "size"), next_game=("w", "mean"), model=("p", "mean")).round(3); print("\nHow often the over lands after going over in X of the last 10:"); print(h.to_string())
json.dump(dict(rows=rows, last10=h.reset_index().to_dict("records")), open("data/props_backtest.json", "w"))
