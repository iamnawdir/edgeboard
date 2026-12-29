"""Free data feeds. Each returns plain rows and never raises: a dead feed is reported on the site, not hidden."""
import io, json, os, re, time, datetime as dt, numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
S = requests.Session(); S.headers["User-Agent"] = "Mozilla/5.0 (edgeboard; personal, low-rate)"
UTC = dt.timezone.utc
STATUS = []
ESPN = "https://site.api.espn.com/apis/site/v2/sports"
FB = {"eng.1": ("E0", "Premier League", "England"), "esp.1": ("SP1", "La Liga", "Spain"), "ita.1": ("I1", "Serie A", "Italy"), "ger.1": ("D1", "Bundesliga", "Germany"), "fra.1": ("F1", "Ligue 1", "France"),
      "por.1": ("P1", "Primeira Liga", "Portugal"), "ned.1": ("N1", "Eredivisie", "Netherlands"), "bel.1": ("B1", "Pro League", "Belgium"), "tur.1": ("T1", "Süper Lig", "Türkiye"), "sco.1": ("SC0", "Premiership", "Scotland")}


def feed(name):
    def deco(f):
        def run(*a, **k):
            t = time.time()
            try:
                r = f(*a, **k); n = len(r) if hasattr(r, "__len__") else None
                STATUS.append(dict(name=name, ok=bool(n), rows=n, note="" if n else "no rows returned")); return r
            except Exception as e:
                m = str(e); STATUS.append(dict(name=name, ok=False, rows=0, note=("blocked by network" if "403" in m or "Tunnel" in m else type(e).__name__ + ": " + m[:80]))); return None
        return run
    return deco


def get(u, **k):
    for i in range(3):
        try:
            r = S.get(u, timeout=25, **k); r.raise_for_status(); return r
        except requests.RequestException as e:
            if i == 2 or "Tunnel" in str(e) or (e.response is not None and e.response.status_code in (401, 403, 404)): raise
            time.sleep(1.5 * (i + 1))


def dec(a):
    """American / fractional-ish odds to decimal."""
    try: a = float(str(a).replace("EVEN", "100").replace("+", ""))
    except ValueError: return None
    return None if a == 0 else round(1 + (a / 100 if a > 0 else 100 / -a), 3)


def espn_odds(c):
    for o in c.get("odds") or []:
        if not o: continue
        g = lambda *p: _dig(o, *p)
        out = dict(book=g("provider", "name"), total=o.get("overUnder"), spread=o.get("spread"), sph=dec(g("pointSpread", "home", "close", "odds") or 0), spa=dec(g("pointSpread", "away", "close", "odds") or 0),
                   home=dec(g("moneyline", "home", "close", "odds") or g("homeTeamOdds", "moneyLine") or 0), away=dec(g("moneyline", "away", "close", "odds") or g("awayTeamOdds", "moneyLine") or 0), draw=dec(g("moneyline", "draw", "close", "odds") or g("drawOdds", "moneyLine") or 0),
                   over=dec(g("total", "over", "close", "odds") or o.get("overOdds") or 0), under=dec(g("total", "under", "close", "odds") or o.get("underOdds") or 0))
        if out["home"] or out["total"]: return out
    return None


def _dig(o, *p):
    for k in p:
        o = o.get(k) if isinstance(o, dict) else None
    return o


def halves(c, t, hs, as_):
    """Football half scores rebuilt from goal times; empty unless they add up to the final score."""
    v = {k: [0., 0.] for k in t}; side = {x["team"]["id"]: k for k, x in t.items()}
    for d in c.get("details") or []:
        if not d.get("scoringPlay") or d.get("shootout"): continue
        m = re.match(r"(\d+)", _dig(d, "clock", "displayValue") or ""); k = side.get(_dig(d, "team", "id"))
        if m and k: v[k][int(m[1]) > 45] += d.get("scoreValue") or 1
    return v if sum(v["home"]) == hs and sum(v["away"]) == as_ else dict(home=[], away=[])


def espn_board(path, d0, d1):
    """One request per day: the feed refuses date ranges. Days follow US Eastern time, hence the extra one at the start."""
    days = [d0 + dt.timedelta(days=i) for i in range(-1, (d1 - d0).days + 2)]
    with ThreadPoolExecutor(4) as ex: ev = {e["id"]: e for j in ex.map(lambda d: get(f"{ESPN}/{path}/scoreboard", params=dict(dates=f"{d:%Y%m%d}", limit=400)).json(), days) for e in j.get("events", [])}
    out = []
    for e in ev.values():
        when = pd.Timestamp(e["date"])
        if not pd.Timestamp(d0) - pd.Timedelta(hours=4) <= when <= pd.Timestamp(d1): continue
        c = e["competitions"][0]; t = {x["homeAway"]: x for x in c["competitors"]}; hs, as_ = (float(t[k].get("score") or 0) for k in ("home", "away"))
        ls = halves(c, t, hs, as_) if "soccer" in path else {k: [float(q.get("value", 0)) for q in v.get("linescores") or []] for k, v in t.items()}
        out.append(dict(id=str(e["id"]), t=e["date"], home=t["home"]["team"]["displayName"], away=t["away"]["team"]["displayName"], hid=t["home"]["team"]["id"], aid=t["away"]["team"]["id"], state=e["status"]["type"]["state"], status=e["status"]["type"]["name"],
                        hs=hs, as_=as_, hl=ls["home"], al=ls["away"], odds=espn_odds(c), venue=_dig(c, "venue", "fullName")))
    return out


@feed("ESPN football fixtures & odds")
def espn_football(d0, d1):
    out = []
    for k in FB:
        for r in espn_board(f"soccer/{k}", d0, d1): out.append(dict(r, lg=k))
    return out


@feed("ESPN NBA fixtures & odds")
def espn_nba(d0, d1): return espn_board("basketball/nba", d0, d1)


@feed("ESPN NBA injury report")
def espn_injuries():
    out = []
    for t in get(f"{ESPN}/basketball/nba/injuries").json().get("injuries", []):
        for i in t.get("injuries", []):
            out.append(dict(team=t.get("displayName"), player=_dig(i, "athlete", "displayName"), status=i.get("status"), note=(i.get("shortComment") or "")[:160], date=(i.get("date") or "")[:10]))
    return out


HOOPR = "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba"


@feed("NBA box scores & schedule (sportsdataverse)")
def nba_files(season, folder="data/raw", refresh=True):
    os.makedirs(folder, exist_ok=True); out = []
    for y in range(season - 2, season + 1):
        for f, u in ((f"nba_sched_{y}", f"schedules/parquet/nba_schedule_{y}"), (f"nba_player_box_{y}", f"player_box/parquet/player_box_{y}")):
            p = f"{folder}/{f}.parquet"
            if not os.path.exists(p) or (y == season and refresh):
                b = get(f"{HOOPR}/{u}.parquet").content; open(p, "wb").write(b)
            out.append(p)
    return out


@feed("EuroLeague official results & fixtures")
def euroleague(season, back=3):
    out = []
    for y in range(season - back, season + 1):
        j = get(f"https://api-live.euroleague.net/v2/competitions/E/seasons/E{y}/games", headers={"Accept": "application/json"}).json()
        for g in j.get("data", []):
            h, a = g["local"], g["road"]; q = lambda s: [float((s.get("partials") or {}).get(f"partials{i}") or 0) for i in range(1, 5)]
            out.append(dict(id=f"E{y}-{g['gameCode']}", season=y, t=g.get("utcDate") or g["date"], home=h["club"]["name"], away=a["club"]["name"], played=bool(g.get("played")), hs=float(h.get("score") or 0), as_=float(a.get("score") or 0), hl=q(h), al=q(a), round=g.get("round"), neutral=bool(g.get("isNeutralVenue"))))
    return out


@feed("football-data.co.uk results & prices")
def football_data(season):
    s = f"{season % 100:02d}{(season + 1) % 100:02d}"; out = []
    for lg, *_ in FB.values():
        try: out.append(pd.read_csv(io.BytesIO(get(f"https://www.football-data.co.uk/mmz4281/{s}/{lg}.csv").content), encoding="utf-8-sig", on_bad_lines="skip"))
        except requests.HTTPError: pass
    d = pd.concat(out); d["date"] = pd.to_datetime(d.Date, dayfirst=True, format="mixed")
    m = dict(Div="Division", FTHG="FTHome", FTAG="FTAway", HTHG="HTHome", HTAG="HTAway", HS="HomeShots", AS="AwayShots", HST="HomeTarget", AST="AwayTarget", HF="HomeFouls", AF="AwayFouls", HC="HomeCorners", AC="AwayCorners", HY="HomeYellow", AY="AwayYellow", HR="HomeRed", AR="AwayRed", B365H="OddHome", B365D="OddDraw", B365A="OddAway", **{"B365>2.5": "Over25", "B365<2.5": "Under25"})
    return d.rename(columns=m).dropna(subset=["FTHome"])
