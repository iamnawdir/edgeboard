"""NBA 2011-2022: walk-forward ratings vs closing lines, then quarter-simulation calibration. Fitted <=2016/17, tested after."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "."); from edge.bball import *; from edge.bball_markets import catalog; from edge.dsl import prob, settle, holds
d = pd.DataFrame(json.load(open("data/raw/nba_sbr.json")))
qc = [f"{s}_{q}Qtr" for s in ("home", "away") for q in ("1st", "2nd", "3rd", "4th")]
for c in qc + ["home_final", "away_final", "home_close_spread", "close_over_under", "home_close_ml", "away_close_ml"]: d[c] = pd.to_numeric(d[c], errors="coerce")
d["date"] = pd.to_datetime(d.date.astype("Int64").astype(str), errors="coerce"); d = d.dropna(subset=qc + ["date", "home_final", "away_final", "home_close_spread", "close_over_under"]).sort_values("date")
d = d[(d.home_close_spread.abs() < 25) & d.close_over_under.between(165, 260) & (d.home_final > 60)].drop_duplicates(["date", "home_team"]).reset_index(drop=True)
Q = d[qc].values.astype(float); mg, tt = (d.home_final - d.away_final).values, (d.home_final + d.away_final).values
bad = np.abs(Q.sum(1) - tt) > 60; assert bad.mean() < .01
t = pd.Categorical(pd.concat([d.home_team, d.away_team])); n = len(t.categories); hi, ai = t.codes[:len(d)].astype(int), t.codes[len(d):].astype(int)
day = (d.date - d.date.min()).dt.days.values
last = {}; b2 = np.zeros((len(d), 2))
for i in range(len(d)):
    for s, x in enumerate((hi[i], ai[i])): b2[i, s] = day[i] - last.get(x, -9) == 1; last[x] = day[i]
pm, pt = np.full(len(d), np.nan), np.full(len(d), np.nan)
for k in np.unique(day):
    tr = (day < k) & (day > k - 400)
    if tr.sum() < 400: continue
    r = ratings(hi[tr], ai[tr], mg[tr].clip(-28, 28), tt[tr], np.exp(-(k - day[tr]) / 90), n); ix = np.where(day == k)[0]
    pm[ix] = r["hca"] + r["r"][hi[ix]] - r["r"][ai[ix]]; pt[ix] = r["mu"] + r["t"][hi[ix]] + r["t"][ai[ix]]
pm = pm - 2.0 * b2[:, 0] + 2.0 * b2[:, 1]
sp, ou = -d.home_close_spread.values, d.close_over_under.values
ok = ~np.isnan(pm); tr, te = ok & (d.season <= 2016).values, ok & (d.season >= 2017).values
rm = lambda e: round(float(np.sqrt((e ** 2).mean())), 3)
print("n test", te.sum(), "| margin RMSE ours", rm((pm - mg)[te]), "closing line", rm((sp - mg)[te]), "| total RMSE ours", rm((pt - tt)[te]), "closing", rm((ou - tt)[te]))
A = np.c_[pm, sp][tr]; print("best mix (ours, line) on train:", np.linalg.lstsq(A, mg[tr], rcond=None)[0].round(3))
res = dict(rmse=dict(ours=rm((pm - mg)[te]), line=rm((sp - mg)[te]), t_ours=rm((pt - tt)[te]), t_line=rm((ou - tt)[te])), ats=[])
for nm, e, o in (("spread", pm - sp, mg - sp), ("total", pt - ou, tt - ou)):
    for th in (0, 2, 4, 6):
        k = te & (np.abs(e) > th) & (o != 0); w = np.sign(e[k]) == np.sign(o[k]); r = dict(market=nm, min_gap=th, n=int(k.sum()), win=round(w.mean(), 4), roi=round(100 * (w.mean() * 1.909 - 1), 2)); res["ats"].append(r); print(r)
sim = fit_sim(Q[tr], sp[tr], ou[tr], n=8000)
rng = np.random.default_rng(1); T_ = rng.choice(np.where(te)[0], 1500, replace=False); rows = []; ot = []; me = []
def one(i):
    rows, v = [], sim.run(sp[i], ou[i]); w = np.full(len(v["ho"]), 1 / len(v["ho"]))
    act = {k: Q[i, j] for j, k in enumerate(VARS)}; act["ho"], act["ao"] = d.home_final[i] - Q[i, :4].sum(), d.away_final[i] - Q[i, 4:].sum()
    for c in catalog(sp[i], ou[i]):
        p, push = prob(c, v, w)
        if 1 / 2.6 < p < 1 / 1.5:
            s = settle(c, act)
            if s != "push": rows.append((i, c["market"], c["pick"].split()[0], p, s == "won"))
    m = (sum(v[k] for k in VARS[:4]) + v["ho"] - sum(v[k] for k in VARS[4:]) - v["ao"]).mean() - sp[i]
    return rows, m, (v["ho"] + v["ao"] > 0).mean()
from multiprocessing import get_context
with get_context("fork").Pool(4) as pool:
    for r, m, o in pool.imap_unordered(one, T_, chunksize=25): rows += r; me.append(m); ot.append(o)
print("sim margin minus input margin: mean", np.mean(me).round(3), "max abs", np.abs(me).max().round(3)); assert np.abs(me).max() < 1.2
print("overtime rate: sim", round(np.mean(ot), 4), "actual", round((np.abs(Q[:, :4].sum(1) - Q[:, 4:].sum(1)) == 0)[te].mean(), 4))
D = pd.DataFrame(rows, columns=["g", "market", "side", "p", "y"])
g = D.groupby("market").agg(n=("y", "size"), pred=("p", "mean"), hit=("y", "mean"))
D["b"] = pd.cut(D.p, np.linspace(1/2.6, 1/1.5, 5)); e = D.groupby(["market", "b"], observed=True).agg(n=("y", "size"), p=("p", "mean"), h=("y", "mean")).reset_index(); e["e"] = e.n * (e.p - e.h).abs()
g["ece"] = e.groupby("market").e.sum() / e.groupby("market").n.sum(); g = g.sort_values("ece"); print(g.round(3).to_string()); print("all", len(D), D.p.mean().round(4), D.y.mean().round(4))
json.dump({**res, "markets": g.round(4).reset_index().to_dict("records")}, open("data/nba_backtest.json", "w"))
json.dump(dict(sh=sim.sh.tolist(), sa=sim.sa.tolist(), cov=np.cov(sim.e.T).tolist()), open("data/nba_sim.json", "w"))
