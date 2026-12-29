"""Walk-forward football ratings: every match is predicted from earlier matches only."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, ".")
from edge.football import *
LEAGUES = ["E0", "SP1", "I1", "D1", "F1", "N1", "P1", "B1", "T1", "SC0"]

def load():
    d = pd.read_csv("data/raw/club.csv", low_memory=False)
    d["date"] = pd.to_datetime(d.MatchDate)
    d = d[d.Division.isin(LEAGUES) & (d.date >= "2016-07-01")].dropna(subset=["FTHome", "FTAway"]).sort_values("date")
    d["season"] = d.date.dt.year - (d.date.dt.month < 7)
    return d.reset_index(drop=True)

def run(args):
    d, xi, wg, ridge = args
    d = d.reset_index(drop=True)
    t = pd.Categorical(pd.concat([d.HomeTeam, d.AwayTeam]))
    n, m = len(t.categories), len(d)
    hi, ai = t.codes[:m].astype(int), t.codes[m:].astype(int)
    day = (d.date - d.date.min()).dt.days.values
    gh, ga = d.FTHome.values, d.FTAway.values
    sh, sa = d.HomeTarget.values.astype(float), d.AwayTarget.values.astype(float)
    conv = np.nansum(gh + ga) / np.nansum(sh + sa)
    yh = np.where(np.isnan(sh), gh, wg * gh + (1 - wg) * sh * conv)
    ya = np.where(np.isnan(sa), ga, wg * ga + (1 - wg) * sa * conv)
    out = np.full((m, 2), np.nan)
    start = np.searchsorted(day, 700)
    for wk in np.unique(day[start:] // 7):
        ix = np.where(day // 7 == wk)[0]
        tr = np.where((day < ix.min() * 0 + wk * 7) & (day > wk * 7 - 1100))[0]
        r = fit_ratings(hi[tr], ai[tr], yh[tr], ya[tr], np.exp(-xi * (wk * 7 - day[tr])), n, ridge)
        out[ix] = np.stack(predict(r, hi[ix], ai[ix]), -1)
    return d.assign(lh=out[:, 0], la=out[:, 1])

def walk(d, xi=.0022, wg=.35, ridge=5.0):
    with ProcessPoolExecutor(4) as ex:
        return pd.concat(ex.map(run, [(g, xi, wg, ridge) for _, g in d.groupby("Division")])).dropna(subset=["lh"])

if __name__ == "__main__":
    d = load()
    y = lambda q: np.select([q.FTHome > q.FTAway, q.FTHome == q.FTAway], [0, 1], 2)
    def ll(q, a, b):
        p = summary(ft_grid(a, b)); return -np.log(p[np.arange(len(q)), y(q)]).mean()
    # tune on seasons 2018-2021 only; 2022+ stays untouched for testing
    best = None
    for xi in (.0012, .0022, .0035):
        for wg in (1., .5, .25):
            for ridge in (3., 8.):
                q = walk(d[d.season <= 2021], xi, wg, ridge)
                s = ll(q, q.lh, q.la); print(xi, wg, ridge, round(s, 5), flush=True)
                if best is None or s < best[0]: best = (s, xi, wg, ridge)
    print("best", best)
    q = walk(d, *best[1:])
    q.to_parquet("data/fb_wf.parquet"); print(len(q))
