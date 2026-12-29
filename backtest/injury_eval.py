"""Do absences explain results beyond the ratings? Uses who actually sat out, 2025-26 and 2026-27."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "."); from edge.props import load; from edge.bball import ratings
d = load([f"data/raw/nba_player_box_{y}.parquet" for y in (2025, 2026, 2027)])
s = pd.concat([pd.read_parquet(f"data/raw/nba_sched_{y}.parquet") for y in (2025, 2026, 2027)]); s = s[s.status_type_name == "STATUS_FINAL"].copy(); s["t"] = pd.to_datetime(s.game_date_time, utc=True); s = s.sort_values("t").reset_index(drop=True)
s["game_id"] = s.game_id.astype(int); mg = (s.home_score.astype(float) - s.away_score.astype(float)).values; tt = (s.home_score.astype(float) + s.away_score.astype(float)).values
ids = pd.Categorical(pd.concat([s.home_id.astype(int), s.away_id.astype(int)])); n = len(ids.categories); hi, ai = ids.codes[:len(s)].astype(int), ids.codes[len(s):].astype(int)
day = (s.t - s.t.min()).dt.days.values; pm = np.full(len(s), np.nan)
for k in np.unique(day):
    tr = (day < k) & (day > k - 400)
    if tr.sum() < 300: continue
    r = ratings(hi[tr], ai[tr], mg[tr].clip(-28, 28), tt[tr], np.exp(-(k - day[tr]) / 90), n); ix = day == k; pm[ix] = r["hca"] + r["r"][hi[ix]] - r["r"][ai[ix]]
# player value: box-score impact per game (points above what an average player adds in those minutes)
d["v"] = d.PTS + .7 * d.REB + .9 * d.AST + 1.5 * (d.steals + d.blocks) - 1.2 * d.turnovers - .75 * d.field_goals_attempted
pl = {}; miss = np.zeros((len(s), 2)); by = {k: g for k, g in d.groupby(["game_id", "team_id"])}
for i, r in s.iterrows():
    for c, tid in enumerate((int(r.home_id), int(r.away_id))):
        g = by.get((r.game_id, tid))
        if g is None: continue
        played = {a: (m, v) for a, m, v in zip(g.athlete_id, g.minutes, g.v) if m > 0}; roster = pl.setdefault(tid, {})
        for a, x in roster.items():
            if a not in played and x["n"] >= 5 and i - x["i"] < 500: miss[i, c] += max(x["v"], 0) * min(x["m"] / 24, 1.3) * .985 ** max(0, (r.t - x["t"]).days - 1)
        for a, (m, v) in played.items():
            x = roster.setdefault(a, dict(m=m, v=v, n=0, i=i, t=r.t)); x["m"] += .15 * (m - x["m"]); x["v"] += .1 * (v - x["v"]); x.update(n=x["n"] + 1, i=i, t=r.t)
            for o, R in pl.items():
                if o != tid and a in R: R.pop(a)
x = miss[:, 0] - miss[:, 1]; yr = s.season.values; ok = ~np.isnan(pm); tr, te = ok & (yr == 2026), ok & (yr == 2027)
b = np.linalg.lstsq(np.c_[x[tr], pm[tr]], mg[tr], rcond=None)[0]; f = lambda p: np.sqrt(((p - mg[te]) ** 2).mean()).round(3)
print("points lost per unit of missing value:", b.round(3), "| test games", te.sum(), "RMSE without absences", f(pm[te]), "with", f(b[0] * x[te] + b[1] * pm[te]), "| avg missing", miss[ok].mean().round(1))
json.dump(dict(coef=b.tolist(), rmse0=float(f(pm[te])), rmse1=float(f(b[0] * x[te] + b[1] * pm[te])), n=int(te.sum())), open("data/nba_injury.json", "w"))
