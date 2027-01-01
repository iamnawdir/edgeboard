"""SportyBet's public price list -> bets in the shared DSL. One request per competition, a few seconds apart."""
import re, time, unicodedata, pandas as pd
from .dsl import AND, OR, T
from .feeds import S, feed
from .names import sim

URL = "https://www.sportybet.com/api/ng/factsCenter/pcEvents"
LEAGUES = {"eng.1": 17, "esp.1": 8, "ita.1": 23, "ger.1": 35, "fra.1": 34, "por.1": 238, "ned.1": 37, "bel.1": 38, "tur.1": 52, "sco.1": 36}
EV = {}                                    # competition key -> parsed events
c = lambda t, op, l: [[[t, op, l]]]
num = r"[-+]?\d+(?:\.\d+)?"


def result(h, a): d = T(*h, minus=a); return {"Home": c(d, ">", 0), "Draw": c(d, "=", 0), "Away": c(d, "<", 0)}
def push(t, l): return c(t, "=", l) if float(l).is_integer() else None
def ok(l): return (float(l) * 2).is_integer()
def ou(t, s):
    m = re.search(rf"(over|under)\s*({num})", s, re.I)
    if not m or not ok(m[2]): return None
    l = float(m[2]); o = m[1].lower() == "over"; return f"{'Over' if o else 'Under'} {l:g}" if not l.is_integer() else f"{'Over' if o else 'Under'} {l:.0f}", c(t, ">" if o else "<", l), push(t, l)
def hc(h, a, s, home=None):
    """'Home (-5.5)': the named side plus its line must finish ahead."""
    m = re.search(rf"^(.*?)\s*\(({num})\)", s)
    if not m or not ok(m[2]): return None
    l = float(m[2]); side = "Home" if m[1].strip() in ("Home", home) else "Away"; d = T(*h, minus=a) if side == "Home" else T(*a, minus=h)
    return f"{side} {l:+g}", c(d, ">", -l), push(d, -l)


def make(sport):
    H, A = (("h1", "h2"), ("a1", "a2")) if sport == "football" else (("h1", "h2", "h3", "h4"), ("a1", "a2", "a3", "a4"))
    fh, fa = (H, A) if sport == "football" else ((*H, "ho"), (*A, "ao"))
    n = len(H) // 2; R = {}
    def res(i, g, name, h, a):
        r = result(h, a); R[i] = (g, name, lambda s, q, e: (s, r[s], None) if s in r else None)
    def dnb(i, g, name, h, a):
        r = result(h, a); R[i] = (g, name, lambda s, q, e: (s, r[s], r["Draw"]) if s in r else None)
    def dc(i, g, name, h, a):
        r = result(h, a)
        def f(s, q, e): x = s.split(" or "); return (s, OR(r[x[0]], r[x[1]]), None) if len(x) == 2 and all(k in r for k in x) else None
        R[i] = (g, name, f)
    def tot(i, g, name, t): R[i] = (g, name, lambda s, q, e: ou(t, s))
    def han(i, g, name, h, a): R[i] = (g, name, lambda s, q, e: hc(h, a, s, e["home"]))
    def yn(i, g, name, y, no): R[i] = (g, name, lambda s, q, e: ("Yes", y, None) if s == "Yes" else ("No", no, None) if s == "No" else None)
    def odd(i, g, name, t): R[i] = (g, name, lambda s, q, e: (s, c(t, s.lower(), 0), None) if s in ("Odd", "Even") else None)
    def halves(i, name):
        x, y = result(H[:n], A[:n]), result(H, A)
        R[i] = ("Halves", name, lambda s, q, e: (s, AND(x[s.split("/")[0]], y[s.split("/")[1]]), None) if s.count("/") == 1 else None)
    h1, a1, h2, a2 = H[:n], A[:n], H[n:], A[n:]; r1, r2 = result(h1, a1), result(h2, a2)
    lose = {"Home": OR(r1["Draw"], r1["Away"], r2["Draw"], r2["Away"]), "Away": OR(r1["Draw"], r1["Home"], r2["Draw"], r2["Home"])}
    res("60", "Halves", "1st Half - 1X2", h1, a1); res("83", "Halves", "2nd Half - 1X2", h2, a2); dnb("64", "Halves", "1st Half - Draw No Bet", h1, a1); dnb("86", "Halves", "2nd Half - Draw No Bet", h2, a2)
    han("66", "Halves", "1st Half - Handicap", h1, a1); han("88", "Halves", "2nd Half - Handicap", h2, a2); tot("68", "Halves", "1st Half - Over/Under", T(*h1, *a1)); tot("90", "Halves", "2nd Half - Over/Under", T(*h2, *a2))
    tot("69", "Halves", "1st Half - Home Team Over/Under", T(*h1)); tot("70", "Halves", "1st Half - Away Team Over/Under", T(*a1)); halves("47", "Half Time/Full Time")
    for i, k in (("48", "Home"), ("49", "Away")): yn(i, "Halves", f"{k} to Win Both Halves", AND(r1[k], r2[k]), lose[k])
    if sport == "football":
        r, t = result(H, A), T(*H, *A); th, ta = T(*H), T(*A); gg, ng = AND(c(th, ">", 0), c(ta, ">", 0)), OR(c(th, "=", 0), c(ta, "=", 0)); G = {"yes": ("GG", gg), "no": ("NG", ng)}
        res("1", "Result", "1X2", H, A); dc("10", "Result", "Double Chance", H, A); dnb("11", "Result", "Draw No Bet", H, A); han("16", "Handicap", "Asian Handicap", H, A); tot("18", "Goals", "Over/Under", t)
        tot("19", "Team goals", "Home Team Over/Under", th); tot("20", "Team goals", "Away Team Over/Under", ta); odd("26", "Goals", "Odd/Even", t)
        gn = lambda i, g, name, y, no: R.__setitem__(i, (g, name, lambda s, q, e: ("GG", y, None) if s == "Yes" else ("NG", no, None) if s == "No" else None))
        gn("29", "Goals", "GG/NG", gg, ng)
        for i, p, hh, aa in (("75", "1st Half", "h1", "a1"), ("95", "2nd Half", "h2", "a2")): gn(i, "Halves", f"{p} - GG/NG", AND(c(T(hh), ">", 0), c(T(aa), ">", 0)), OR(c(T(hh), "=", 0), c(T(aa), "=", 0)))
        dc("63", "Halves", "1st Half - Double Chance", h1, a1); dc("85", "Halves", "2nd Half - Double Chance", h2, a2); tot("91", "Halves", "2nd Half - Home Team Over/Under", T("h2")); tot("92", "Halves", "2nd Half - Away Team Over/Under", T("a2"))
        for i, k, o in (("31", "Home", ta), ("32", "Away", th)): yn(i, "Team goals", f"{k} Clean Sheet", c(o, "=", 0), c(o, ">", 0))
        for i, k, o in (("33", "Home", ta), ("34", "Away", th)): yn(i, "Team goals", f"{k} Win to Nil", AND(r[k], c(o, "=", 0)), OR(r["Draw"], r["Away" if k == "Home" else "Home"], c(o, ">", 0)))
        for i, k in (("50", "Home"), ("51", "Away")): x = [z for z in ("Home", "Draw", "Away") if z != k]; yn(i, "Halves", f"{k} to Win Either Half", OR(r1[k], r2[k]), AND(OR(r1[x[0]], r1[x[1]]), OR(r2[x[0]], r2[x[1]])))
        for i, k, p, q_ in (("56", "Home", "h1", "h2"), ("57", "Away", "a1", "a2")): yn(i, "Halves", f"{k} to Score in Both Halves", AND(c(T(p), ">", 0), c(T(q_), ">", 0)), OR(c(T(p), "=", 0), c(T(q_), "=", 0)))
        d12 = T("h1", "a1", minus=("h2", "a2")); hs = {"1st half": ("1st Half", c(d12, ">", 0)), "2nd half": ("2nd Half", c(d12, "<", 0)), "Equal": ("Equal", c(d12, "=", 0))}; R["52"] = ("Halves", "Highest Scoring Half", lambda s, q, e: (*hs[s], None) if s in hs else None)
        def two(s): x = [z.strip() for z in s.split("&")]; return x if len(x) == 2 else None
        D = {k: OR(*(r[z] for z in k.split("/"))) for k in ("Home/Draw", "Home/Away", "Draw/Away")}; nice = lambda k: k.replace("/", " or ")
        def combo(i, name, left):
            def f(s, q, e):
                x = two(s)
                if not x or x[0] not in left: return None
                if x[1].lower() in G: k, v = G[x[1].lower()]; return f"{nice(x[0])} & {k}", AND(left[x[0]], v), None
                o = ou(t, x[1]); return (f"{nice(x[0])} & {o[0]}", AND(left[x[0]], o[1]), None) if o and not o[2] else None
            R[i] = ("Combos", name, f)
        combo("35", "1X2 & GG/NG", r); combo("37", "1X2 & Over/Under", r); combo("546", "Double Chance & GG/NG", D); combo("547", "Double Chance & Over/Under", D)
        def og(s, q, e):
            x = two(s); o = x and ou(t, x[0]); k = x and G.get(x[1].lower()); return (f"{o[0]} & {k[0]}", AND(o[1], k[1]), None) if o and k and not o[2] else None
        R["36"] = ("Combos", "Over/Under & GG/NG", og)
        def mg(i, name, z):
            def f(s, q, e): m = re.fullmatch(r"(\d)-(\d)", s); return (s, AND(c(z, ">", int(m[1]) - .5), c(z, "<", int(m[2]) + .5)), None) if m else None
            R[i] = ("Goals" if name == "Multigoals" else "Team goals", name, f)
        mg("548", "Multigoals", t); mg("549", "Home Team Multigoals", th); mg("550", "Away Team Multigoals", ta)
        for i, name in (("166", "Corners - Over/Under"), ("900300", "Home Team Corners"), ("900301", "Away Team Corners"), ("139", "Cards - Over/Under"), ("900304", "Home Team Cards"), ("900305", "Away Team Cards"), ("900394", "Total Shots - Over/Under"), ("900393", "Shots on Target - Over/Under")):
            R[i] = ("stat", name, lambda s, q, e: (lambda o: (o[0], None, None) if o and not o[2] else None)(ou({"h1": 1}, s)))
        return R
    t, tr = T(*fh, *fa), T(*H, *A); W = result(fh, fa); W.pop("Draw")
    R["219"] = ("Main", "Winner (incl. OT)", lambda s, q, e: (s, W[s], None) if s in W else None); res("1", "Main", "1X2 (Regulation)", H, A); dnb("11", "Main", "Draw No Bet (Regulation)", H, A)
    han("223", "Handicap", "Handicap (incl. OT)", fh, fa); tot("225", "Totals", "Over/Under (incl. OT)", t); tot("18", "Totals", "Over/Under (Regulation)", tr); tot("227", "Team totals", "Home Team Over/Under (incl. OT)", T(*fh)); tot("228", "Team totals", "Away Team Over/Under (incl. OT)", T(*fa)); odd("229", "Main", "Odd/Even (incl. OT)", t)
    odd("74", "Halves", "1st Half - Odd/Even", T(*h1, *a1)); odd("94", "Halves", "2nd Half - Odd/Even", T(*h2, *a2))
    def marg(k, h, a, name):
        d = T(*h, minus=a)
        def f(s, q, e):
            m = re.fullmatch(r"(.+) by (\d+)\+", s)
            if m: side = "Home" if m[1] in ("Home", e["home"]) else "Away"; return f"{side} by {m[2]}+", c(d, ">", int(m[2]) - .5) if side == "Home" else c(d, "<", .5 - int(m[2])), None
            m = re.search(r"winning_margin:(\d+)\+", q.get("variant", "")); 
            return ("Other", AND(c(d, "<", int(m[1]) - .5), c(d, ">", .5 - int(m[1]))), None) if m and s.lower() == "other" else None
        return f
    m290 = marg("290", fh, fa, ""); R["290"] = ("Main", "Winning Margin (incl. OT)", lambda s, q, e: m290(s, q, e) if q.get("variant", "").endswith(":6+") else None)
    def wt(s, q, e): x = [z.strip() for z in s.split("&")]; o = len(x) == 2 and ou(t, x[1]); return (f"{x[0]} & {o[0]}", AND(W[x[0]], o[1]), None) if o and x[0] in W and not o[2] else None
    R["292"] = ("Combos", "Winner & Over/Under (incl. OT)", wt)
    def ht(s, q, e): x = s.split("&"); o, k = (ou(t, x[1]), hc(fh, fa, x[0].strip(), e["home"])) if len(x) == 2 else (None, None); return (f"{k[0]} & {o[0]}", AND(k[1], o[1]), None) if o and k and not o[2] and not k[2] else None
    R["1174"] = ("Combos", "Handicap & Total (incl. OT)", ht)
    yn("1197", "Halves", "Any Team to Win Both Halves", OR(AND(r1["Home"], r2["Home"]), AND(r1["Away"], r2["Away"])), AND(lose["Home"], lose["Away"]))
    for k, nm in enumerate(("1st", "2nd", "3rd", "4th")):
        h, a = (H[k],), (A[k],); z = f"@{k+1}"
        res("235" + z, "Quarters", f"{nm} Quarter - 1X2", h, a); dnb("302" + z, "Quarters", f"{nm} Quarter - Draw No Bet", h, a); han("303" + z, "Quarters", f"{nm} Quarter - Handicap", h, a); tot("236" + z, "Quarters", f"{nm} Quarter - Over/Under", T(*h, *a))
        odd("304" + z, "Quarters", f"{nm} Quarter - Odd/Even", T(*h, *a)); tot("756" + z, "Quarters", f"{nm} Quarter - Home Team Over/Under", T(*h)); tot("757" + z, "Quarters", f"{nm} Quarter - Away Team Over/Under", T(*a)); R["301" + z] = ("Quarters", f"{nm} Quarter - Winning Margin", marg("301", h, a, ""))
    return R


RULES = dict(football=make("football"), basketball=make("basketball")); PROPS = {"921": "PTS", "922": "AST", "923": "REB", "924": "3PM"}
IDS = {k: ",".join(sorted({i.split("@")[0] for i in v} | (set(PROPS) if k == "basketball" else set()), key=int)) for k, v in RULES.items()}


def pname(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower(); s = re.sub(r"[^a-z ]", "", s.replace("-", " ")); return " ".join(w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv"))


def own(o):
    """SportyBet's own probability for an outcome, refunds excluded."""
    p, v = float(o.get("probability") or 0), float(o.get("voidProbability") or 0); return p / (1 - v) if 0 < p < 1 and v < .9 else None


def ref(m, o):
    """What SportyBet needs to find this exact outcome again."""
    return f"{m['id']}~{m.get('specifier') or ''}~{o['id']}"


def parse(e, sport):
    out = dict(id=e["eventId"], t=e["estimateStartTime"], home=e["homeTeamName"], away=e["awayTeamName"], bets=[], prices={}, props={}, fair={}, ids={}); R = RULES[sport]
    for m in e.get("markets", []):
        if m.get("banned") or m.get("status") not in (0, 2): continue
        q = dict(x.split("=", 1) for x in (m.get("specifier") or "").split("|") if "=" in x); live = [o for o in m["outcomes"] if o.get("isActive") == 1 and float(o.get("odds") or 0) > 1]
        if m["id"] in PROPS and sport == "basketball":
            w = re.match(r"(.+?), (.+?) total ", m.get("desc") or "")
            if w and float(q["total"]) % 1: out["props"].setdefault((pname(f"{w[2]} {w[1]}"), PROPS[m["id"]]), {})[float(q["total"])] = {o["desc"].split()[0]: (float(o["odds"]), own(o), ref(m, o)) for o in live}
            continue
        r = R.get(m["id"]) or R.get(f"{m['id']}@{q.get('quarternr')}")
        if not r: continue
        for o in live:
            z = r[2](o["desc"].strip(), q, out)
            if not z: continue
            k, od = (r[1], z[0]), float(o["odds"])
            if k in out["prices"]: continue
            out["prices"][k] = od; out["fair"][k] = own(o); out["ids"][k] = ref(m, o)
            if r[0] != "stat": out["bets"].append(dict(group=r[0], market=r[1], pick=z[0], win=z[1], **({"push": z[2]} if z[2] else {})))
    return out


@feed("SportyBet odds")
def load(football=(), basketball=("nba", "euro")):
    """football: league keys that actually have fixtures in the window."""
    todo = [("football", k, LEAGUES[k]) for k in football] + [("basketball", k, dict(nba=132, euro=138)[k]) for k in basketball]; n = []
    for i, (sp, key, tid) in enumerate(todo):
        for wait in (0, 30, 60):
            time.sleep(wait or (2.5 if i else 0)); j = S.post(URL, json=[dict(sportId="sr:sport:1" if sp == "football" else "sr:sport:2", marketId=IDS[sp], tournamentId=[[f"sr:tournament:{tid}"]])], timeout=45).json()
            if "Rate limit" not in str(j.get("message")): break
        EV[key] = [parse(e, sp) for t in j.get("data") or [] for e in t.get("events") or []]; n += EV[key]     # a league with nothing on sale comes back without "events"
    return n


def find(key, x):
    """The SportyBet event for a fixture: best name match on both sides, within a day and a half of kick-off."""
    t = pd.Timestamp(x["t"]); t = (t if t.tzinfo else t.tz_localize("UTC")).timestamp() * 1000; b = None
    for e in EV.get(key, []):
        if abs(e["t"] - t) > 36 * 36e5: continue
        a, h = sim(e["away"], x["away"]), sim(e["home"], x["home"])
        if min(a, h) >= .45 and a + h >= 1.3 and (b is None or a + h > b[0]): b = (a + h, e)
    return b[1] if b else None


def main_total(prices, market="Over/Under (incl. OT)"):
    """The line where over and under are closest to even."""
    l = [(abs(o - prices[(market, "Under" + p[4:])]), float(p[5:])) for (m, p), o in prices.items() if m == market and p.startswith("Over") and (market, "Under" + p[4:]) in prices]
    return min(l)[1] if l else None


def selection(event, r): m, s, o = r.split("~"); return dict(eventId=event, marketId=m, specifier=s or None, outcomeId=o)


def book(selections):
    """A SportyBet booking code: no login, no stake, nothing is bet. None unless every selection comes back unchanged."""
    j = S.post("https://www.sportybet.com/api/ng/orders/share", json=dict(selections=selections), timeout=20).json(); d = j.get("data") or {}
    got = {(o["eventId"], m["id"], m.get("specifier") or "", z["id"]) for o in d.get("outcomes", []) for m in o["markets"] for z in m["outcomes"]}
    return d["shareCode"] if d.get("shareCode") and got == {(s["eventId"], s["marketId"], s["specifier"] or "", s["outcomeId"]) for s in selections} else None


@feed("SportyBet booking codes")
def codes(picks, seconds=90):
    """One code per new pick. Slow on purpose, and stops at the first refusal; the rest are tried on the next run."""
    n, end = [], time.time() + seconds
    for p in picks:
        if time.time() > end: break
        c = book([selection(p["ev_id"], p["sb"])])
        if c: p["code"] = c; n.append(c)
        time.sleep(1.2)
    return n
