"""Daily run: fixtures -> reference price -> simulate -> price every market -> compare with SportyBet -> pick -> grade.
    python -m edge.run [--days 3] [--offline]"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import argparse, datetime as dt, json, re, warnings, numpy as np, pandas as pd
from . import feeds, football as F, fstats, props as P, sporty
from .bball import VARS, Sim, fit_sim, ratings
from .bball_markets import catalog as bcat
from .football_markets import catalog as fcat
from .dsl import holds, prob, settle
from collections import Counter
from statistics import NormalDist
from .names import best
warnings.filterwarnings("ignore")
UTC = dt.timezone.utc
LO, HI = 1.5, 2.6           # the odds window you asked for
MAX_EDGE = .12              # beyond this the likelier story is a wrong line or a mismatched game
PER_GAME = 3               # options shown for each game
USE, BAND, HERE = .2, .04, .015      # how hard to push for variety: markets, odds, odds within a game
MIN_EDGE = .02              # a price must beat fair by this much to be called value
OUT = "site/data"
jload = lambda p, d=None: json.load(open(p)) if os.path.exists(p) else d
R = lambda x, n=3: None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def lines(x):
    """Quarter points from any of the formats the schedule files use."""
    if x is None or isinstance(x, float): return []
    if isinstance(x, str): return [float(v) for v in re.findall(r"['\"]value['\"]\s*:\s*([\d.]+)", x)]
    return [float(i["value"]) if isinstance(i, dict) else float(i) for i in x]


def reliability():
    """Calibration error per market from the backtests (lower = more trustworthy)."""
    r = {m["market"]: m["ece"] for m in jload("data/fb_markets.json", dict(markets=[]))["markets"] if m["n"] >= 1000}
    r.update({m["market"]: m["ece"] for m in jload("data/nba_backtest.json", dict(markets=[]))["markets"] if m["n"] >= 1000})
    return r


REL = reliability()


REF_SCOPE = {"Result", "Handicap", "Goals", "Team goals", "Combos", "Main", "Totals", "Team totals"}
MODEL_W = .25               # weight on our own number where no outside bookmaker vouches for it (full-game tests put it at 0-.08)


def blend(p, theirs, group, kind, ind=None):
    """An outside price covers the full game only. Halves, quarters, corners, cards and players are our own estimate, and
    our own estimates lost money against bookmakers in testing, so they are pulled most of the way to SportyBet's number."""
    if theirs is None or (kind == "market" and group in REF_SCOPE and not ind): return p
    return MODEL_W * p + (1 - MODEL_W) * theirs


def leg(gid, c, p, push=0., **k):
    d = dict(id=f"{gid}|{c['market']}|{c['pick']}", group=c["group"], market=c["market"], pick=c["pick"], p=R(p, 4), rel=R(REL.get(c["market"]), 4), **k)
    if push > 0: d["pushp"] = R(push, 4)
    for x in ("win", "push"):
        if c.get(x) and not k.get("ind"): d[x] = c[x]
    return d


def keep(p, odds=None):
    """Drop options far outside the odds window, so the page stays quick to load."""
    return LO * .85 <= odds <= HI * 1.25 if odds else 1 / (HI * 1.25) < p < 1 / (LO * .85)


def recent(c, H, A, n=10):
    """How often this exact bet landed in each side's last n games, with that side placed at its own end."""
    f = lambda V: None if not V or not len(next(iter(V.values()))) else [int(np.sum(holds(c["win"], {k: v[:n] for k, v in V.items()}))), min(n, len(next(iter(V.values()))))]
    return [f(H), f(A)]


def view(d, team, side, cols, hcol, acol):
    """Last 10 games of `team`, columns swapped so the team always sits on `side`."""
    q = d[(d[hcol] == team) | (d[acol] == team)].tail(10)[::-1]; own = (q[hcol] == team).values
    keep = own if side == "h" else ~own; o = {}
    for a, b in cols:
        x, y = q[a].values.astype(float), q[b].values.astype(float); o[a], o[b] = np.where(keep, x, y), np.where(keep, y, x)
    return o, q, own


def form_row(q, own, hs, as_, hcol, acol):
    f, g = np.where(own, q[hs], q[as_]), np.where(own, q[as_], q[hs])
    return [dict(d=str(t)[:10], o=(a if o else h), h=bool(o), s=f"{int(x)}-{int(y)}", r="W" if x > y else "L" if x < y else "D") for t, h, a, o, x, y in zip(q.date, q[hcol], q[acol], own, f, g)][:10]


# ------------------------------------------------------------------ football
def football(d0, d1, offline, hist):
    fx = None if offline else feeds.espn_football(d0, d1)
    if not offline: sporty.load([k for k in feeds.FB if any(x["lg"] == k and x["state"] == "pre" for x in fx or [])])
    if not fx: return []
    games = []; cal = jload("data/fb_markets.json"); rho, share = cal["rho"], cal["share"]; C = fcat()
    V, _ = F.half_grid(1.3, 1.1); M = np.stack([holds(c["win"], V) for c in C], 1).astype(float); MP = np.stack([holds(c["push"], V) if c.get("push") else np.zeros(len(V["h1"]), bool) for c in C], 1).astype(float)
    H = hist.sort_values("date").reset_index(drop=True); own, stats_models = {}, fit_fstats(H)
    for lg, (div, name, country) in feeds.FB.items():
        h = H[(H.Division == div) & (H.date > pd.Timestamp(d0.date()) - pd.Timedelta(days=1100))]
        if len(h) < 100: continue
        t = pd.Categorical(pd.concat([h.HomeTeam, h.AwayTeam])); m = len(h); cat = list(t.categories); age = (h.date.max() - h.date).dt.days.values
        conv = np.nansum(h.FTHome + h.FTAway) / np.nansum(h.HomeTarget + h.AwayTarget)
        y = [(.5 * h[g] + .5 * h[s] * conv).fillna(h[g]).values for g, s in (("FTHome", "HomeTarget"), ("FTAway", "AwayTarget"))]
        cur = set(h[h.date >= f"{d0.year - (d0.month < 7)}-07-01"][["HomeTeam", "AwayTeam"]].values.ravel()); own[lg] = (F.fit_ratings(t.codes[:m].astype(int), t.codes[m:].astype(int), y[0], y[1], np.exp(-.0022 * age), len(cat), 3.0), cat, sorted(cur) or cat, h)
    for e in fx:
        if e["state"] == "post" or e["lg"] not in own: continue
        r, cat, cur, h = own[e["lg"]]; hn, an = best(e["home"], cur), best(e["away"], cur)
        if not hn or not an: feeds.STATUS.append(dict(name="team match", ok=False, rows=0, note=f"{e['home']} v {e['away']}")); continue
        i, j = cat.index(hn), cat.index(an); lh, la = (float(x[0]) for x in F.predict(r, np.array([i]), np.array([j])))
        div, name, country = feeds.FB[e["lg"]]; gid = "f" + e["id"]; g = dict(id=gid, sport="football", comp=name, country=country, t=e["t"], home=e["home"], away=e["away"], venue=e["venue"])
        sb = sporty.find(e["lg"], e); link(g, sb); g["check"] = check(e, sb); prices = sb["prices"] if sb else {}
        ref, src = None, "Own ratings only"
        o = e["odds"]
        if o and o["home"] and o["draw"] and o["away"]:
            p3 = F.devig([o["home"], o["draw"], o["away"]]); tot = o.get("total")
            pov = F.devig([o["over"], o["under"]])[0] if o.get("over") and o.get("under") else None
            ref, src = (p3, tot if pov is not None else None, pov), o["book"] or "ESPN odds"
        k = lambda m, p: prices.get((m, p))
        if ref is None and all(k("1X2", x) for x in ("Home", "Draw", "Away")):
            p3 = F.devig([k("1X2", x) for x in ("Home", "Draw", "Away")]); pov = F.devig([k("Over/Under", "Over 2.5"), k("Over/Under", "Under 2.5")])[0] if k("Over/Under", "Over 2.5") and k("Over/Under", "Under 2.5") else None
            ref, src = (p3, 2.5 if pov is not None else None, pov), "SportyBet main lines"
        if ref is not None: lh, la = fit_goals(*ref, lh, la, rho)
        _, w = F.half_grid(lh, la, rho, share); pr, pu = w @ M, w @ MP
        g["fd"] = [div, hn, an]; g["ref"] = dict(src=src, lh=R(lh), la=R(la), rho=R(rho), share=R(share, 4)); g["kind"] = "own" if src.startswith("Own") else "sporty" if src.startswith("Sporty") else "market"
        cols = [("FTHome", "FTAway"), ("HTHome", "HTAway")]; hv, hq, ho = view(H[H.Division == div], hn, "h", cols, "HomeTeam", "AwayTeam"); av, aq, ao = view(H[H.Division == div], an, "a", cols, "HomeTeam", "AwayTeam")
        tr = lambda v: dict(h1=v["HTHome"], a1=v["HTAway"], h2=v["FTHome"] - v["HTHome"], a2=v["FTAway"] - v["HTAway"]); hv, av = tr(hv), tr(av)
        g["form"] = [form_row(hq, ho, "FTHome", "FTAway", "HomeTeam", "AwayTeam"), form_row(aq, ao, "FTHome", "FTAway", "HomeTeam", "AwayTeam")]; g["legs"] = []
        if sb and sb["bets"]: todo = [(c, *prob(c, V, w)) for c in sb["bets"]]; todo = [(c, blend(q, sb["fair"].get((c["market"], c["pick"])), c["group"], g["kind"]), u) for c, q, u in todo]
        else: todo = [(c, pr[n] / max(1 - pu[n], 1e-9), pu[n]) for n, c in enumerate(C)]
        for c, q, pu_ in todo:
            if keep(q, prices.get((c["market"], c["pick"]))): g["legs"].append(leg(gid, c, q, pu_, odds=prices.get((c["market"], c["pick"])), recent=recent(c, hv, av)))
        g["legs"] += fstat_legs(gid, stats_models, H, div, hn, an, lh, la, prices, sb["fair"] if sb else {}); g["inj"] = [[], []]; games.append(finish(g))
    return games


def fit_goals(p3, line, pov, lh, la, rho):
    """Goal expectations matching the quoted 1X2 and total. Without a total, keep our own total and move only the balance."""
    from scipy.optimize import minimize
    tot = lh + la
    def f(z):
        g = F.ft_grid(np.exp(z[0]), np.exp(z[1]), rho); s = F.summary(g); i, j = np.indices(g.shape); e = ((s[:3] - p3) ** 2).sum()
        if pov is None: return e + .002 * (np.exp(z[0]) + np.exp(z[1]) - tot) ** 2
        up, eq = g[i + j > line].sum(), g[i + j == line].sum()
        if line % 1 in (.25, .75): a, b = np.floor(line * 2) / 2, np.ceil(line * 2) / 2; q = np.mean([g[i + j > x].sum() / max(1 - g[i + j == x].sum(), .01) for x in (a, b)])
        else: q = up / max(1 - eq, .01)
        return e + (q - pov) ** 2
    z = minimize(f, np.log([lh, la]), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-9)).x
    return float(np.exp(z[0])), float(np.exp(z[1]))


def fit_fstats(H):
    d = fstats.prep(H.dropna(subset=["OddHome", "OddDraw", "OddAway", "Over25", "Under25"])); d["mh"], d["ma"] = F.implied_goals(F.devig(d[["OddHome", "OddDraw", "OddAway"]].values), F.devig(d[["Over25", "Under25"]].values)[:, 0]); out = dict(d=d)
    for k, (h, a) in fstats.STATS.items():
        XH, XA, ok = fstats.features(d, h, a); g = ok & d[h].notna().values & d[a].notna().values; m, al = fstats.fit(np.r_[XH[g], XA[g]], np.r_[d[h][g], d[a][g]])
        mt, yt = m.predict(XH[g]) + m.predict(XA[g]), (d[h] + d[a])[g].values; out[k] = (m, al, max(((yt - mt) ** 2 - mt).sum() / (mt ** 2).sum(), 1e-4))
    return out


NICE = dict(corners="Corners", cards="Cards", fouls="Fouls", shots="Total Shots", sot="Shots on Target")


def fstat_legs(gid, S, H, div, hn, an, lh, la, prices, fair):
    d = S["d"]; d = d[d.Division == div].tail(700); row = {c: np.nan for c in d.columns}; row.update(Division=div, HomeTeam=hn, AwayTeam=an, date=d.date.max() + pd.Timedelta(days=1), mh=lh, ma=la); d = pd.concat([d, pd.DataFrame([row])], ignore_index=True); out = []
    for k, (h, a) in fstats.STATS.items():
        m, al, at = S[k]; XH, XA, _ = fstats.features(d, h, a); mh, ma = m.predict(XH[-1:])[0], m.predict(XA[-1:])[0]
        for lab, mu, disp, who in ((f"{NICE[k]} - Over/Under", mh + ma, at, "t"), (f"Home Team {NICE[k]}", mh, al, "h"), (f"Away Team {NICE[k]}", ma, al, "a")):
            pm = fstats.pmf(np.array([mu]), disp, 90)[0]
            def rec(team, side):
                q = d[(d.HomeTeam == team) | (d.AwayTeam == team)].iloc[:-1].tail(10); own = (q.HomeTeam == team).values; f, g = np.where(own, q[h], q[a]), np.where(own, q[a], q[h])
                return f + g if who == "t" else (f if (who == side) else g)
            rh, ra = rec(hn, "h"), rec(an, "a")
            quoted = {float(p.split()[-1]) for (m_, p) in prices if m_ == lab}
            for l in quoted or ({np.floor(mu) + .5 + s for s in (-1, 0, 1)} if not prices else ()):
                u = pm[:int(l + .5)].sum()
                for pk, p, op in ((f"Over {l:g}", 1 - u, np.greater), (f"Under {l:g}", u, np.less)):
                    p = blend(p, fair.get((lab, pk)), "", "", k)
                    if l > 0 and keep(p, prices.get((lab, pk))): out.append(leg(gid, dict(group="Corners, cards & shots", market=lab, pick=pk), p, odds=prices.get((lab, pk)), ind=k, recent=[[int(op(rh, l).sum()), len(rh)], [int(op(ra, l).sum()), len(ra)]]) | dict(rel=.003, exp=R(mu, 1)))
    return out


# ---------------------------------------------------------------- basketball
def basketball(d0, d1, offline):
    return nba(d0, d1, offline) + euro(d0, d1, offline)


LINE_SD = tuple(jload("data/nba_backtest.json", dict(rmse=dict(line=12.97, t_line=18.32)))["rmse"][k] for k in ("line", "t_line"))   # results vs closing lines, 5,798 games


def bsim(Q, em, et, cov_scale, ot):
    """Quarter simulator whose spread matches how far results land from bookmaker lines, not from our weaker ratings.
    cov_scale is either one factor or the target (margin, total) standard deviations."""
    s = fit_sim(Q, em, et, ot, n=8000)
    if np.isscalar(cov_scale): s.e *= cov_scale ** .5; return s
    for _ in range(3):
        v = s.run(0., float(np.mean(et))); h, a = (sum(v[k] for k in (*(f"{t}{i}" for i in range(1, 5)), t + "o")) for t in "ha"); kd, kt = cov_scale[0] / (h - a).std(), cov_scale[1] / (h + a).std()
        d, t = (s.e[:, :4] - s.e[:, 4:]) * kd, (s.e[:, :4] + s.e[:, 4:]) * kt; s.e = np.c_[(t + d) / 2, (t - d) / 2]
    return s


def price_bball(g, sim, mg, tot, sb, hv, av, props=()):
    prices = sb["prices"] if sb else {}
    v = sim.run(mg, tot); w = np.full(len(v["ho"]), 1 / len(v["ho"])); g["ref"].update(margin=R(mg, 1), total=R(tot, 1)); g["legs"] = []
    for c in sb["bets"] if sb and sb["bets"] else bcat(mg, tot):
        q, pu = prob(c, v, w); q = blend(q, sb and sb["fair"].get((c["market"], c["pick"])), c["group"], g["kind"])
        if keep(q, prices.get((c["market"], c["pick"]))): g["legs"].append(leg(g["id"], c, q, pu, odds=prices.get((c["market"], c["pick"])), recent=recent(c, hv, av)))
    g["legs"] += list(props); return finish(g)


def nba(d0, d1, offline):
    season = d0.year + (d0.month >= 8); files = feeds.nba_files(season, refresh=not offline)
    if not files: return []
    s = pd.concat([pd.read_parquet(f) for f in files if "sched" in f]); s["date"] = pd.to_datetime(s.game_date_time, utc=True); s = s.sort_values("date").reset_index(drop=True); s["game_id"] = s.game_id.astype(str)
    done = s[(s.status_type_name == "STATUS_FINAL")].copy(); L = done[["home_linescores", "away_linescores"]].map(lines)
    done = done[(L.home_linescores.str.len() >= 4) & (L.away_linescores.str.len() >= 4)]; L = L.loc[done.index]
    for k, c in (("h", "home"), ("a", "away")):
        for q in range(4): done[f"{k}{q+1}"] = [x[q] for x in L[f"{c}_linescores"]]
        done[f"{k}o"] = done[f"{c}_score"].astype(float) - done[[f"{k}{q}" for q in range(1, 5)]].sum(axis=1)
    ids = pd.Categorical(pd.concat([done.home_display_name, done.away_display_name])); m = len(done); names = list(ids.categories); hi, ai = ids.codes[:m].astype(int), ids.codes[m:].astype(int)
    mg, tt = (done.home_score - done.away_score).astype(float).values, (done.home_score + done.away_score).astype(float).values; age = (done.date.max() - done.date).dt.total_seconds().values / 86400; k = age < 400
    rt = ratings(hi[k], ai[k], mg[k].clip(-28, 28), tt[k], np.exp(-age[k] / 90), len(names)); e = lambda i, j: (rt["hca"] + rt["r"][i] - rt["r"][j], rt["mu"] + rt["t"][i] + rt["t"][j])
    em, et = e(hi[k], ai[k]); sim = bsim(done[VARS].values[k], em, et, LINE_SD, (11.3, 3.5))
    live = None if offline else feeds.espn_nba(d0, d1); inj = None if offline else feeds.espn_injuries()
    if live is None:
        f = s[(s.date >= pd.Timestamp(d0)) & (s.date < pd.Timestamp(d1)) & (s.status_type_name == "STATUS_SCHEDULED")]
        live = [dict(id=r.game_id, t=r.date.strftime("%Y-%m-%dT%H:%MZ"), home=r.home_display_name, away=r.away_display_name, hid=r.home_id, aid=r.away_id, state="pre", odds=None, venue=r.venue_full_name) for r in f.itertuples()]
    sched = {r.game_id: r.date for r in s.itertuples()}; players = Players([f for f in files if "player_box" in f]); games = []; last = {}
    for r in done.itertuples(): last[r.home_display_name] = last[r.away_display_name] = r.date
    for x in live:
        if x["state"] == "post" or x["home"] not in names or x["away"] not in names: continue
        i, j = names.index(x["home"]), names.index(x["away"]); gid = "b" + x["id"]; g = dict(id=gid, sport="basketball", comp="NBA", country="USA", t=x["t"], home=x["home"], away=x["away"], venue=x["venue"])
        sb = sporty.find("nba", x); link(g, sb); prices = sb["prices"] if sb else {}; alt = sched.get(x["id"]); g["check"] = check(x, sb, alt)
        m0, t0 = e(i, j); t = pd.Timestamp(x["t"]); b2b = [t - last.get(n, t - pd.Timedelta(days=9)) < pd.Timedelta(hours=34) for n in (x["home"], x["away"])]; m0 += -2. * b2b[0] + 2. * b2b[1]; g["b2b"] = b2b
        mm, tm, src = market_line(x["odds"], prices, sim); g["ref"] = dict(src=src or "Own ratings only", own_margin=R(m0, 1), own_total=R(t0, 1)); g["kind"] = "own" if not src else "sporty" if src.startswith("Sporty") else "market"
        cols = [(a, "a" + a[1:]) for a in ("h1", "h2", "h3", "h4", "ho")]; hv, hq, ho = view(done, x["home"], "h", cols, "home_display_name", "away_display_name"); av, aq, ao = view(done, x["away"], "a", cols, "home_display_name", "away_display_name")
        g["form"] = [form_row(hq, ho, "home_score", "away_score", "home_display_name", "away_display_name"), form_row(aq, ao, "home_score", "away_score", "home_display_name", "away_display_name")]
        g["inj"] = [[dict(n=q["player"], s=q["status"], c=q["note"], d=q["date"]) for q in (inj or []) if q["team"] == n] for n in (x["home"], x["away"])]
        out = {q["player"] for q in inj or [] if (q["status"] or "").lower() in ("out", "doubtful")}
        games.append(price_bball(g, sim, m0 if mm is None else mm, t0 if tm is None else tm, sb, hv, av, players.legs(gid, x, out, sb["props"] if sb else {})))
    save_sim("nba", sim); return games


def market_line(o, prices, sim):
    """Expected margin and total behind a quoted price, preferring an outside book over SportyBet itself."""
    if o and o.get("total") and o.get("spread") is not None:           # ESPN quotes the spread from the home side
        c, t = (NormalDist().inv_cdf(F.devig([o[a], o[b]])[0]) if o.get(a) and o.get(b) else 0. for a, b in (("sph", "spa"), ("over", "under")))
        return -o["spread"] + LINE_SD[0] * c, o["total"] + LINE_SD[1] * t, o["book"] or "ESPN odds"
    if o and o.get("total") and o.get("home") and o.get("away"): return margin_from_ml(F.devig([o["home"], o["away"]])[0], sim, o["total"]), float(o["total"]), o["book"] or "ESPN odds"
    h, a = prices.get(("Winner (incl. OT)", "Home")), prices.get(("Winner (incl. OT)", "Away")); tot = sporty.main_total(prices)
    if h and a and tot: return margin_from_ml(F.devig([h, a])[0], sim, tot), tot, "SportyBet main lines"
    return None, None, None


def margin_from_ml(p, sim, tot):
    lo, hi = -35., 35.
    for _ in range(14):
        mid = (lo + hi) / 2; v = sim.run(mid, tot); q = (sum(v[k] for k in ("h1", "h2", "h3", "h4", "ho")) > sum(v[k] for k in ("a1", "a2", "a3", "a4", "ao"))).mean(); lo, hi = (mid, hi) if q < p else (lo, mid)
    return (lo + hi) / 2


class Players:
    N = dict(PTS="Points", REB="Rebounds", AST="Assists", **{"3PM": "3-Pointers"}, PRA="Points + Rebounds + Assists")
    def __init__(self, files):
        self.d = P.load(files); self.disp = jload("data/props_disp.json"); t = self.d.t.max(); q = self.d[(self.d.minutes > 0) & (self.d.t > t - pd.Timedelta(days=21))]; self.cur = q.groupby("athlete_id").tail(1)
    def add(self, live):
        """Project everyone in one pass by appending a placeholder row per player for each upcoming game."""
        rows = []
        for x in live:
            for tid, opp in ((int(x["hid"]), int(x["aid"])), (int(x["aid"]), int(x["hid"]))):
                c = self.cur[self.cur.team_id.astype(int) == tid].copy(); c["opponent_team_id"] = opp; c["team_id"] = tid; c["game_id"] = "up" + x["id"]; c["minutes"] = 1e-6; c[P.STATS] = 0.; rows.append(c)
        return rows
    def legs(self, gid, x, out, prices):
        rows = pd.concat(self.add([x])); rows["t"] = self.d.t.max() + pd.Timedelta(days=1); pid = set(rows.athlete_id)
        res = []; q = self.d[self.d.athlete_id.isin(pid) & (self.d.minutes > 0)]
        for r in rows.itertuples():
            if r.athlete_display_name in out: continue
            h = q[q.athlete_id == r.athlete_id].tail(60); n = len(h)
            if n < 10: continue
            ew = lambda a, hl: float((a * .5 ** (np.arange(n)[::-1] / hl)).sum() / (.5 ** (np.arange(n)[::-1] / hl)).sum()); mh = ew(h.minutes.values, P.HL_MIN)
            if mh < 22: continue
            for s, nm in self.N.items():
                o = self.oppf(s).get(int(r.opponent_team_id), 1.); lg = self.lg[s]; k = n / (n + 4); b, a = self.disp[s]; mu = (k * ew(h[s].values, P.HL_RATE) / ew(h.minutes.values, P.HL_RATE) + (1 - k) * lg) * mh * o * b
                if mu < .8: continue
                L = h[s].values[::-1][:10]; q_ = prices.get((sporty.pname(r.athlete_display_name), s), {}); lines = set(q_) if prices else {np.floor(mu) + .5, np.floor(mu * .88) + .5}
                for l in lines:
                    po = float(P.over(mu, a, l))
                    for pk, p, c in ((f"Over {l:g}", po, (L > l).sum()), (f"Under {l:g}", 1 - po, (L < l).sum())):
                        od, th, sbr = q_.get(l, {}).get(pk.split()[0], (None, None, None)); p = blend(p, th, "", "", "pl")
                        if keep(p, od): res.append(leg(gid, dict(group="Player props", market=f"{r.athlete_display_name} {nm}", pick=pk), p, odds=od, sb=sbr, ind="pl", pid=int(r.athlete_id), stat=s, side="h" if int(r.team_id) == int(x["hid"]) else "a", recent=[[int(c), len(L)], None]) | dict(rel=.003, exp=R(mu, 1)))
        return res
    def oppf(self, s):
        if not hasattr(self, "_o"): self._o, self.lg = {}, {}
        if s not in self._o:
            d = self.d[self.d.t > self.d.t.max() - pd.Timedelta(days=430)]; self.lg[s] = d[s].sum() / d.minutes.sum(); t = d.groupby(["opponent_team_id", "game_id", "t"])[s].sum().reset_index().sort_values("t"); v = t.groupby("opponent_team_id")[s].apply(lambda z: z.ewm(halflife=15).mean().iloc[-1]); self._o[s] = {int(i): float(np.clip(x / t[s].mean(), .85, 1.15)) for i, x in v.items()}
        return self._o[s]


def euro(d0, d1, offline):
    season = d0.year - (d0.month < 8); rows = None if offline else feeds.euroleague(season)
    if not rows: return []
    d = pd.DataFrame(rows); d["date"] = pd.to_datetime(d.t, utc=True); d = d.sort_values("date").reset_index(drop=True); z = d[d.played & (d.hs > 30) & (d.hl.map(sum) > 30)].copy()
    for q in range(4): z[f"h{q+1}"] = z.hl.str[q]; z[f"a{q+1}"] = z.al.str[q]
    z["ho"] = z.hs - z[["h1", "h2", "h3", "h4"]].sum(axis=1); z["ao"] = z.as_ - z[["a1", "a2", "a3", "a4"]].sum(axis=1); z = z[z.ho.between(0, 60) & z.ao.between(0, 60)]
    ids = pd.Categorical(pd.concat([z.home, z.away])); m = len(z); names = list(ids.categories); hi, ai = ids.codes[:m].astype(int), ids.codes[m:].astype(int); mg, tt = (z.hs - z.as_).values, (z.hs + z.as_).values; age = (z.date.max() - z.date).dt.days.values; k = age < 450
    rt = ratings(hi[k], ai[k], mg[k].clip(-28, 28), tt[k], np.exp(-age[k] / 120), len(names), 6., 8.); e = lambda i, j: (rt["hca"] + rt["r"][i] - rt["r"][j], rt["mu"] + rt["t"][i] + rt["t"][j]); em, et = e(hi[k], ai[k]); sim = bsim(z[VARS].values[k], em, et, 1.0, (9.6, 3.3)); games = []
    for x in d[~d.played & (d.date >= pd.Timestamp(d0)) & (d.date < pd.Timestamp(d1))].to_dict("records"):
        if x["home"] not in names or x["away"] not in names: continue
        x["t"] = x["date"].strftime("%Y-%m-%dT%H:%MZ"); gid = "e" + x["id"]; g = dict(id=gid, sport="basketball", comp="EuroLeague", country="Europe", t=x["t"], home=x["home"], away=x["away"], venue=None, b2b=[False, False], inj=[[], []]); sb = sporty.find("euro", x); link(g, sb); prices = sb["prices"] if sb else {}; g["check"] = check(x, sb)
        m0, t0 = e(names.index(x["home"]), names.index(x["away"])); mm, tm, src = market_line(None, prices, sim); g["ref"] = dict(src=src or "Own ratings only", own_margin=R(m0, 1), own_total=R(t0, 1)); g["kind"] = "sporty" if src else "own"
        cols = [(a, "a" + a[1:]) for a in ("h1", "h2", "h3", "h4", "ho")]; hv, hq, ho = view(z, x["home"], "h", cols, "home", "away"); av, aq, ao = view(z, x["away"], "a", cols, "home", "away"); g["form"] = [form_row(hq, ho, "hs", "as_", "home", "away"), form_row(aq, ao, "hs", "as_", "home", "away")]
        games.append(price_bball(g, sim, m0 if mm is None else mm, t0 if tm is None else tm, sb, hv, av))
    save_sim("euro", sim); return games


SIMS = {}
def save_sim(k, s): SIMS[k] = dict(sh=[R(x, 4) for x in s.sh], sa=[R(x, 4) for x in s.sa], chol=np.linalg.cholesky(np.cov(s.e.T)).round(4).tolist(), om=float(s.ot_mean), os=float(s.ot_sd), tie=s.tie)


# ------------------------------------------------------------------ shared
def check(x, sb, alt=None):
    """Kick-off time agreement between independent feeds."""
    t = pd.Timestamp(x["t"]).tz_convert("UTC") if pd.Timestamp(x["t"]).tzinfo else pd.Timestamp(x["t"], tz="UTC"); o = {}
    if sb: o["SportyBet"] = pd.Timestamp(sb["t"], unit="ms", tz="UTC")
    if alt is not None: o["Schedule file"] = alt
    return dict(n=1 + len(o), ok=all(abs((v - t).total_seconds()) <= 900 for v in o.values()), other={k: v.strftime("%Y-%m-%dT%H:%MZ") for k, v in o.items()})


def link(g, sb):
    if sb: g["sbid"], g["_ids"] = sb["id"], sb["ids"]


def finish(g):
    g.setdefault("sbid", None)
    for l in g["legs"]:
        l["fair"] = R(1 / l["p"], 2)
        r = l.pop("sb", None) or g.get("_ids", {}).get((l["market"], l["pick"]))
        if r and l.get("odds"): l["sb"] = r
        if l.get("odds"): l["ev"] = R(l["p"] * l["odds"] - 1, 4)
        else: l.pop("odds", None)
    g.pop("_ids", None); g["legs"].sort(key=lambda l: -l["p"]); return g


def world(g, n=3000):
    """Rough scorelines for one game, only used to see how two options move together."""
    r = g["ref"]
    if g["sport"] == "football": return F.half_grid(r["lh"], r["la"], rho=r["rho"], share=r["share"])
    z = np.random.default_rng(7).normal(0, 6.2, (8, n)); q = [(r["total"] + s * r["margin"]) / 8 for s in (1, -1)]
    v = {f"{t}{i + 1}": np.maximum(0, np.round(q[k] + z[4 * k + i])) for k, t in enumerate("ha") for i in range(4)}; v["ho"] = v["ao"] = np.zeros(n)
    return v, np.full(n, 1 / n)


def distinct(a, b, W):
    """True when two options are a real choice: not nearly the same bet, and not a pair that can hardly both win."""
    if a["group"] == b["group"] or a["market"] == b["market"] or (a.get("ind") and a.get("ind") == b.get("ind")): return False
    if not (a.get("win") and b.get("win")): return True
    v, w = W; w = w * ~np.any([holds(l["push"], v) for l in (a, b) if l.get("push")] or [np.zeros(len(w), bool)], axis=0); w = w / w.sum()     # refunds aside
    x, y = holds(a["win"], v), holds(b["win"], v); pa, pb, j = (float((m * w).sum()) for m in (x, y, x & y))
    return .6 * pa * pb <= j <= .85 * min(pa, pb)


def choose(games, prev=()):
    """Up to PER_GAME options for every game SportyBet has priced.
    Value: SportyBet's price beats a fair price taken from a different bookmaker, on a market worked out from that
    bookmaker's line. Lean: the best-priced options from the well-tested markets, no proven edge. Options in one game are
    from different markets and, where the prices allow, different odds. A game with fewer good choices shows fewer.
    `prev`: ids already shown, kept unless something is clearly better, so the board does not reshuffle every update."""
    out, used, band = [], Counter(), Counter(); b_ = lambda o: 0 if o < 1.8 else 1 if o < 2.15 else 2
    rr = lambda l: np.mean([a / b for a, b in (x for x in l["recent"] if x and x[1])] or [.5])
    for g in games:
        if sporty.EV and not any(l.get("odds") for l in g["legs"]): continue      # SportyBet has not priced it yet
        o = lambda l: l.get("odds") or l["fair"]; inw = [l for l in g["legs"] if LO <= o(l) <= HI and (l.get("odds") or not sporty.EV)]; got, W = [], world(g)
        val = [l for l in inw if g["kind"] == "market" and l["group"] in REF_SCOPE and not l.get("ind") and (l.get("rel") or 1) <= .015 and MIN_EDGE <= (l.get("ev") or 0) <= MAX_EDGE]
        for l in sorted(val, key=lambda l: -l["ev"] / (l["odds"] - 1)):
            if len(got) < 2 and all(distinct(l, x, W) for x, _ in got): got.append((l, "value"))
        ok_ = [l for l in inw if abs(l.get("ev") or 0) <= MAX_EDGE]     # a bigger gap means our number is off, not theirs
        main = [l for l in ok_ if (l.get("rel") or 1) <= .012 and l.get("ind") != "pl"]; prop = [l for l in ok_ if l.get("ind") == "pl"]
        key = lambda l: l.get("stat") or l["market"]
        for c in ([] if got else [main]) + [prop] + [main] * PER_GAME:
            if len(got) >= PER_GAME: break
            here = {b_(o(x)) for x, _ in got}
            s = lambda l: (l["ev"] if l.get("ev") is not None else 0) + .10 * l["p"] + .05 * rr(l) - (l.get("rel") or .02) - USE * used[key(l)] / max(25, sum(used.values())) - BAND * band[b_(o(l))] / max(1, sum(band.values())) - HERE * (b_(o(l)) in here) + .01 * (l["id"] in prev)
            l = next((l for l in sorted(c, key=s, reverse=True) if all(distinct(l, x, W) for x, _ in got)), None)
            if l: used[key(l)] += 1; band[b_(o(l))] += 1; got.append((l, "lean"))
        out += [dict(mk(g, l, tier), n=i + 1) for i, (l, tier) in enumerate(got)]
    return out


def mk(g, l, tier):
    o = l.get("odds"); k = max(0., (l["p"] * o - 1) / (o - 1)) / 4 if o and tier == "value" else 0.
    return dict(id=l["id"], game=g["id"], sport=g["sport"], comp=g["comp"], t=g["t"], home=g["home"], away=g["away"], market=l["market"], pick=l["pick"], p=l["p"], fair=l["fair"], odds=o, ev=l.get("ev"), tier=tier, stake=R(min(k, .02), 4), recent=l["recent"], kind=g["kind"], src=g["ref"]["src"], status="open", **{k: l[k] for k in ("win", "push", "pid", "stat", "ind") if k in l}, **({"fd": g["fd"]} if l.get("ind") in fstats.STATS else {}), **({"sb": l["sb"], "ev_id": g["sbid"]} if l.get("sb") and g.get("sbid") else {}))


def settle_stat(p, H):
    """Corners, cards, fouls and shots come from football-data.co.uk, usually within a day or two."""
    h, a = fstats.STATS[p["ind"]]; d, hn, an = p["fd"]; q = H[(H.Division == d) & (H.HomeTeam == hn) & (H.AwayTeam == an) & ((H.date - pd.Timestamp(p["t"][:10])).abs() <= pd.Timedelta(days=2))]
    if not len(q) or q[[h, a]].iloc[-1].isna().any(): return
    x, y = q[h].iloc[-1], q[a].iloc[-1]; v = x if p["market"].startswith("Home") else y if p["market"].startswith("Away") else x + y
    p["status"] = "won" if (v > float(p["pick"].split()[1])) == p["pick"].startswith("Over") else "lost"; p["result"] = f"{int(v)}"


def archive(picks, results, boxes, hist=None):
    """Freeze picks when first seen, refresh the last price before kick-off, settle finished ones."""
    old = jload(f"{OUT}/record.json", []); by = {p["id"]: p for p in old}; now = dt.datetime.now(UTC)
    for p in picks:
        if pd.Timestamp(p["t"]) <= pd.Timestamp(now): continue
        if p["id"] in by: by[p["id"]].update(last_p=p["p"], last_odds=p["odds"], **{k: p[k] for k in ("sb", "ev_id") if k in p})
        else: by[p["id"]] = dict(p, made=now.strftime("%Y-%m-%dT%H:%MZ"))
    if not getattr(archive, "offline", False):
        want = [by[p["id"]] for p in sorted(picks, key=lambda p: (p["tier"] != "value", p["t"])) if p["n"] == 1 and p["id"] in by and by[p["id"]].get("sb") and not by[p["id"]].get("code")]
        if want: sporty.codes(want)
    for p in picks:
        if by.get(p["id"], {}).get("code"): p["code"] = by[p["id"]]["code"]
    for p in by.values():
        if p["status"] != "open": continue
        late = pd.Timestamp(now) - pd.Timestamp(p["t"]) > pd.Timedelta(days=7)
        if p.get("ind") in fstats.STATS and hist is not None and p.get("fd"): settle_stat(p, hist)
        elif p.get("ind") == "pl":
            b = boxes.get((p["game"][1:], p["pid"]))
            if b is not None: x, l = b[p["stat"]], float(p["pick"].split()[1]); p["status"] = "void" if b["minutes"] == 0 else "won" if (x > l) == p["pick"].startswith("Over") else "lost"; p["result"] = f"{int(x)}"
        elif p.get("win") and p["game"] in results: p["status"] = settle(p, results[p["game"]]["v"]); p["result"] = results[p["game"]]["s"]
        if p["status"] == "open" and late: p.update(status="void", result="no result found")
    r = sorted(by.values(), key=lambda p: p["t"]); json.dump(r, open(f"{OUT}/record.json", "w"), separators=(",", ":"), ensure_ascii=False); return r


def results(offline, d0):
    """Final scores in the shared variables, for settling."""
    out, boxes = {}, {}
    try:
        season = d0.year + (d0.month >= 8); s = pd.read_parquet(f"data/raw/nba_sched_{season}.parquet"); s = s[s.status_type_name == "STATUS_FINAL"]
        for r in s.itertuples():
            h, a = lines(r.home_linescores), lines(r.away_linescores)
            if len(h) >= 4: out[f"b{r.game_id}"] = dict(v={**{f"h{i+1}": h[i] for i in range(4)}, **{f"a{i+1}": a[i] for i in range(4)}, "ho": sum(h[4:]), "ao": sum(a[4:])}, s=f"{int(sum(h))}-{int(sum(a))}")
        b = P.load([f"data/raw/nba_player_box_{season}.parquet"]); boxes = {(str(r["game_id"]), int(r["athlete_id"])): r for r in b[b.t > b.t.max() - pd.Timedelta(days=12)].to_dict("records")}
    except FileNotFoundError: pass
    if not offline:
        op = [p["t"] for p in jload(f"{OUT}/record.json", []) if p["status"] == "open" and p["sport"] == "football"]; past = min([pd.Timestamp(t).to_pydatetime() for t in op] or [d0])
        for x in (feeds.espn_football(max(past, d0 - dt.timedelta(days=8)), d0) or []) if past < d0 - dt.timedelta(hours=2) else []:
            if x["state"] == "post" and len(x["hl"]) >= 2 and x["status"] in ("STATUS_FULL_TIME", "STATUS_FINAL"): out["f" + x["id"]] = dict(v=dict(h1=x["hl"][0], h2=x["hl"][1], a1=x["al"][0], a2=x["al"][1]), s=f"{int(x['hs'])}-{int(x['as_'])}")
        for x in feeds.euroleague(d0.year - (d0.month < 8), back=0) or []:
            if x["played"]: out["e" + x["id"]] = dict(v={**{f"h{i+1}": x["hl"][i] for i in range(4)}, **{f"a{i+1}": x["al"][i] for i in range(4)}, "ho": x["hs"] - sum(x["hl"]), "ao": x["as_"] - sum(x["al"])}, s=f"{int(x['hs'])}-{int(x['as_'])}")
    return out, boxes


def main():
    a = argparse.ArgumentParser(); a.add_argument("--days", type=float, default=3); a.add_argument("--offline", action="store_true"); a = a.parse_args()
    os.makedirs(OUT, exist_ok=True); now = dt.datetime.now(UTC); d0, d1 = now, now + dt.timedelta(days=a.days); hist = pd.read_parquet("data/hist_football.parquet")
    if not a.offline:
        n0 = len(hist); n = feeds.football_data(now.year - (now.month < 7))
        if n is not None and len(n): hist = pd.concat([hist, n[[c for c in hist.columns if c in n]]]).drop_duplicates(["Division", "HomeTeam", "AwayTeam", "date"], keep="last")
        if len(hist) > n0: hist.to_parquet("data/hist_football.parquet", index=False)
    archive.offline = a.offline; games = sorted((g for g in football(d0, d1, a.offline, hist) + basketball(d0, d1, a.offline) if pd.Timestamp(g["t"]) > pd.Timestamp(now)), key=lambda g: g["t"]); picks = choose(games, {p["id"] for p in jload(f"{OUT}/record.json", []) if p["status"] == "open"}); rec = archive(picks, *results(a.offline, now), fstats.prep(hist))
    if not games and not a.offline: raise SystemExit("No fixtures from any feed; keeping the previous board. " + str(feeds.STATUS))
    ok = {}
    for s in feeds.STATUS:
        if s["name"] == "team match" or s["name"] not in ok: ok[s["name"] + (s["note"] if s["name"] == "team match" else "")] = s
    table = {}; ix = lambda d: table.setdefault(json.dumps(d, separators=(",", ":")), len(table))
    for g in games:                                       # share repeated bet definitions, so the page loads fast on a phone
        for l in g["legs"]:
            l.pop("id"); l.pop("pushp", None)
            for a_ in ("win", "push"):
                if a_ in l: l[a_] = ix(l[a_])
    json.dump(dict(dsl=[json.loads(k) for k in table], generated=now.strftime("%Y-%m-%dT%H:%MZ"), window=[LO, HI], feeds=list(ok.values()), sims=SIMS, picks=picks, games=games), open(f"{OUT}/board.json", "w"), separators=(",", ":"), ensure_ascii=False)
    lab = dict(football=jload("data/fb_backtest.json"), markets=jload("data/fb_markets.json"), stats=jload("data/fb_stats.json"), nba=jload("data/nba_backtest.json"), props=jload("data/props_backtest.json"), injury=jload("data/nba_injury.json"), euro=jload("data/euro_backtest.json")); json.dump(lab, open(f"{OUT}/lab.json", "w"), separators=(",", ":"))
    print(f"{len(games)} games, {sum(len(g['legs']) for g in games)} priced options, {len(picks)} picks ({sum(p['tier'] == 'value' for p in picks)} value), record {len(rec)}")
    for s in ok.values(): print(" ", "ok " if s["ok"] else "-- ", s["name"], s["rows"], s["note"])


if __name__ == "__main__": main()
