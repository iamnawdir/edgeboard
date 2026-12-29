import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "."); from edge.fstats import *
d = prep(pd.read_parquet("data/fb_eval.parquet")); res = {}
for nm, (h, a) in STATS.items():
    XH, XA, ok = features(d, h, a); g = ok & d[h].notna().values & d[a].notna().values
    tr, te = g & (d.season <= 2021).values, g & (d.season >= 2022).values
    X = np.r_[XH[tr], XA[tr]]; y = np.r_[d[h][tr], d[a][tr]]; m, al = fit(X, y)
    mh, ma = m.predict(XH[te]), m.predict(XA[te]); yh, ya = d[h][te].values, d[a][te].values
    r = np.corrcoef(yh - mh, ya - ma)[0, 1]
    vt = ((yh + ya - mh - ma) ** 2).mean(); at = max((vt - (mh + ma).mean()) / ((mh + ma) ** 2).mean(), 1e-4)
    # total uses its own dispersion (home/away counts are correlated), estimated on training rows
    mt = m.predict(XH[tr]) + m.predict(XA[tr]); yt = (d[h] + d[a])[tr].values; at = max(((yt - mt) ** 2 - mt).sum() / (mt ** 2).sum(), 1e-4)
    PT, PH, PA = pmf(mh + ma, at, 90), pmf(mh, al, 60), pmf(ma, al, 60)
    base = pmf(np.full(1, yt.mean()), max((yt.var() - yt.mean()) / yt.mean() ** 2, 1e-4), 90)
    out = []
    for lab, P, y in (("Total", PT, yh + ya), ("Team", np.r_[PH, PA], np.r_[yh, ya])):
        pp, yy, bb = [], [], []
        for l in np.arange(.5, 50):
            u = P[:, :int(l + .5)].sum(1)
            for pr, w in ((1 - u, y > l), (u, y < l)):
                k = (pr > 1 / 2.6) & (pr < 1 / 1.5); pp.append(pr[k]); yy.append(w[k])
        p, w = np.concatenate(pp), np.concatenate(yy)
        b = pd.DataFrame(dict(p=p, w=w)); e = b.groupby(pd.cut(b.p, 6), observed=True).agg(n=("p", "size"), p=("p", "mean"), w=("w", "mean")); ece = (e.n * (e.p - e.w).abs()).sum() / e.n.sum()
        out.append(dict(kind=lab, n=len(p), pred=round(p.mean(), 3), hit=round(w.mean(), 3), ece=round(float(ece), 4)))
    # skill: does it know more than the league average?
    i = (yh + ya).astype(int); ll = -np.log(PT[np.arange(len(i)), i]).mean(); lb = -np.log(base[0, i]).mean()
    print(nm, "resid corr", round(r, 3), "| log-loss model", round(ll, 4), "average-only", round(lb, 4), out)
    res[nm] = dict(corr=float(r), ll=ll, base=lb, rows=out)
json.dump(res, open("data/fb_stats.json", "w"))
