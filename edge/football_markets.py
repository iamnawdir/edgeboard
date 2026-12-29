"""SportyBet football menu -> bets expressed in the shared DSL."""
from .dsl import AND, OR, T

H, A = ("h1", "h2"), ("a1", "a2")
c = lambda terms, op, line: [[[terms, op, line]]]
DIFF, TOT = T(*H, minus=A), T(*H, *A)
HOME, DRAW, AWAY = c(DIFF, ">", 0), c(DIFF, "=", 0), c(DIFF, "<", 0)
over = lambda t, l: c(t, ">", l)
under = lambda t, l: c(t, "<", l)
GG = AND(over(T(*H), 0), over(T(*A), 0))
NG = OR(under(T(*H), 1), under(T(*A), 1))
RES = {"Home": HOME, "Draw": DRAW, "Away": AWAY}
DC = {"Home or Draw": c(DIFF, ">", -1), "Home or Away": OR(HOME, AWAY), "Draw or Away": c(DIFF, "<", 1)}


def rng(t, lo, hi):
    return AND(c(t, ">", lo - .5), c(t, "<", hi + .5))


def catalog():
    out = []

    def add(group, market, pick, win, push=None):
        out.append(dict(group=group, market=market, pick=pick, win=win, **({"push": push} if push else {})))

    for k, v in RES.items():
        add("Result", "1X2", k, v)
    for k, v in DC.items():
        add("Result", "Double Chance", k, v)
    add("Result", "Draw No Bet", "Home", HOME, DRAW); add("Result", "Draw No Bet", "Away", AWAY, DRAW)
    for l in (-2.5, -1.5, -.5, .5, 1.5, 2.5):
        add("Handicap", "Asian Handicap", f"Home {l:+}", c(DIFF, ">", -l))
        add("Handicap", "Asian Handicap", f"Away {l:+}", c(DIFF, "<", l))
    for l in (.5, 1.5, 2.5, 3.5, 4.5, 5.5):
        add("Goals", "Over/Under", f"Over {l}", over(TOT, l)); add("Goals", "Over/Under", f"Under {l}", under(TOT, l))
    add("Goals", "GG/NG", "GG", GG); add("Goals", "GG/NG", "NG", NG)
    add("Goals", "Odd/Even", "Odd", c(TOT, "odd", 0)); add("Goals", "Odd/Even", "Even", c(TOT, "even", 0))
    for side, t in (("Home", T(*H)), ("Away", T(*A))):
        for l in (.5, 1.5, 2.5):
            add("Team goals", f"{side} Team Over/Under", f"Over {l}", over(t, l))
            add("Team goals", f"{side} Team Over/Under", f"Under {l}", under(t, l))
        for lo, hi in ((1, 2), (1, 3), (2, 3), (2, 4)):
            add("Team goals", f"{side} Team Multigoals", f"{lo}-{hi}", rng(t, lo, hi))
    for lo, hi in ((1, 2), (1, 3), (2, 3), (2, 4), (2, 5), (3, 5), (4, 6)):
        add("Goals", "Multigoals", f"{lo}-{hi}", rng(TOT, lo, hi))
    add("Team goals", "Win to Nil", "Home", AND(HOME, under(T(*A), 1))); add("Team goals", "Win to Nil", "Away", AND(AWAY, under(T(*H), 1)))
    for l in (1.5, 2.5, 3.5):
        for ou, f in (("Over", over), ("Under", under)):
            for k, v in RES.items():
                add("Combos", "1X2 & Over/Under", f"{k} & {ou} {l}", AND(v, f(TOT, l)))
            for k, v in DC.items():
                add("Combos", "Double Chance & Over/Under", f"{k} & {ou} {l}", AND(v, f(TOT, l)))
    for g, gv in (("GG", GG), ("NG", NG)):
        for k, v in RES.items():
            add("Combos", "1X2 & GG/NG", f"{k} & {g}", AND(v, gv))
        for k, v in DC.items():
            add("Combos", "Double Chance & GG/NG", f"{k} & {g}", AND(v, gv))
        add("Combos", "Over/Under & GG/NG", f"Over 2.5 & {g}", AND(over(TOT, 2.5), gv))
    for k in ("Home", "Away"):
        add("Combos", "1X2 or Over/Under", f"{k} or Over 2.5", OR(RES[k], over(TOT, 2.5)))
        add("Combos", "1X2 or GG", f"{k} or GG", OR(RES[k], GG))
    for hn, h, a in (("1st Half", "h1", "a1"), ("2nd Half", "h2", "a2")):
        d, t = T(h, minus=(a,)), T(h, a)
        add("Halves", f"{hn} - 1X2", "Home", c(d, ">", 0)); add("Halves", f"{hn} - 1X2", "Draw", c(d, "=", 0)); add("Halves", f"{hn} - 1X2", "Away", c(d, "<", 0))
        add("Halves", f"{hn} - Double Chance", "Home or Draw", c(d, ">", -1)); add("Halves", f"{hn} - Double Chance", "Draw or Away", c(d, "<", 1))
        add("Halves", f"{hn} - Double Chance", "Home or Away", OR(c(d, ">", 0), c(d, "<", 0)))
        for l in (.5, 1.5, 2.5):
            add("Halves", f"{hn} - Over/Under", f"Over {l}", over(t, l)); add("Halves", f"{hn} - Over/Under", f"Under {l}", under(t, l))
        for side, v in (("Home", h), ("Away", a)):
            add("Halves", f"{hn} - {side} Team Over/Under", "Over 0.5", over(T(v), .5)); add("Halves", f"{hn} - {side} Team Over/Under", "Under 0.5", under(T(v), .5))
        g = AND(over(T(h), 0), over(T(a), 0))
        add("Halves", f"{hn} - GG/NG", "GG", g); add("Halves", f"{hn} - GG/NG", "NG", OR(under(T(h), 1), under(T(a), 1)))
    d1 = T("h1", minus=("a1",)); d2 = T("h2", minus=("a2",))
    ht = {"Home": c(d1, ">", 0), "Draw": c(d1, "=", 0), "Away": c(d1, "<", 0)}
    for i, u in ht.items():
        for j, v in RES.items():
            add("Halves", "Half Time/Full Time", f"{i}/{j}", AND(u, v))
    hd = dict(h1=1, a1=1, h2=-1, a2=-1)
    add("Halves", "Highest Scoring Half", "1st Half", c(hd, ">", 0)); add("Halves", "Highest Scoring Half", "2nd Half", c(hd, "<", 0)); add("Halves", "Highest Scoring Half", "Equal", c(hd, "=", 0))
    for side, s, (x, y) in (("Home", ">", H), ("Away", "<", A)):
        add("Halves", f"{side} to Win Either Half", "Yes", OR(c(d1, s, 0), c(d2, s, 0)))
        add("Halves", f"{side} to Win Both Halves", "Yes", AND(c(d1, s, 0), c(d2, s, 0)))
        add("Halves", f"{side} to Score in Both Halves", "Yes", AND(over(T(x), 0), over(T(y), 0)))
    for i in range(4):
        for j in range(4):
            add("Correct score", "Correct Score", f"{i}:{j}", AND(c(T(*H), "=", i), c(T(*A), "=", j)))
    return out
