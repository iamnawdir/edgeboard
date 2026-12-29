"""NBA player props: recency-weighted minutes x per-minute rate, shrunk, with negative-binomial spread."""
import numpy as np, pandas as pd
from scipy.stats import nbinom

COLS = dict(PTS="points", REB="rebounds", AST="assists", **{"3PM": "three_point_field_goals_made"})
STATS = ["PTS", "REB", "AST", "3PM", "PRA", "PR", "AR"]
HL_MIN, HL_RATE = 5, 18


def load(paths):
    d = pd.concat([pd.read_parquet(p, columns=["game_id", "season", "season_type", "game_date_time", "athlete_id", "athlete_display_name", "team_id", "team_abbreviation", "opponent_team_id", "home_away", "minutes", "starter", "did_not_play", *COLS.values(), "steals", "blocks", "turnovers", "field_goals_attempted"]) for p in paths])
    d = d.rename(columns={v: k for k, v in COLS.items()}); d["t"] = pd.to_datetime(d.game_date_time, utc=True)
    for c in ["minutes", *COLS, "steals", "blocks", "turnovers", "field_goals_attempted"]: d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    d["PRA"] = d.PTS + d.REB + d.AST; d["PR"] = d.PTS + d.REB; d["AR"] = d.AST + d.REB
    return d.dropna(subset=["athlete_id"]).sort_values("t").reset_index(drop=True)


def _ew(g, hl):
    return g.transform(lambda s: s.shift().ewm(halflife=hl).mean())


def project(d):
    """Pre-game projections for every player-game actually played (pass a future row with minutes=NaN-like 1 to project it)."""
    p = d[d.minutes > 0].copy(); g = p.groupby("athlete_id")
    p["gp"] = g.cumcount(); p["m_hat"] = _ew(g.minutes, HL_MIN); p["m_dev"] = (p.minutes - p.m_hat).abs(); p["m_dev"] = _ew(p.groupby("athlete_id").m_dev, 10)
    md = g.minutes.transform(lambda s: s.shift().ewm(halflife=HL_RATE).mean())
    for s in STATS:
        r = g[s].transform(lambda x: x.shift().ewm(halflife=HL_RATE).mean()) / md
        lg = p[s].sum() / p.minutes.sum(); k = p.gp / (p.gp + 4)
        opp = p.groupby(["opponent_team_id", "game_id"], sort=False)[s].sum().reset_index()
        opp["o"] = opp.groupby("opponent_team_id")[s].transform(lambda x: x.shift().ewm(halflife=15, min_periods=5).mean()); mean = opp[s].mean()
        o = p[["opponent_team_id", "game_id"]].merge(opp[["opponent_team_id", "game_id", "o"]], how="left").o.values
        f = np.nan_to_num(o / mean, nan=1.0).clip(.85, 1.15)
        p["mu_" + s] = (k * r + (1 - k) * lg) * p.m_hat * f
    return p


def fit_disp(p):
    out = {}
    for s in STATS:
        q = p[(p.gp >= 10) & (p.m_hat >= 18) & (p["mu_" + s] > .3)]; mu = q["mu_" + s].values; b = float((q[s] * mu).sum() / (mu * mu).sum())
        mu = mu * b; a = max((((q[s] - mu) ** 2 - mu)).sum() / (mu ** 2).sum(), 1e-3); out[s] = (b, float(a))
    return out


def over(mu, a, line):
    r = 1 / a; return nbinom.sf(np.floor(line), r, r / (r + mu))
