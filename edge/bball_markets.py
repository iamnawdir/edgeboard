"""SportyBet basketball menu -> bets in the shared DSL. Lines are generated around each game's own numbers."""
import numpy as np
from .dsl import AND, OR, T

HQ, AQ = ("h1", "h2", "h3", "h4"), ("a1", "a2", "a3", "a4")
c = lambda t, op, l: [[[t, op, l]]]


def catalog(mg, tot, step=None):
    out = []
    def add(group, market, pick, win, push=None):
        out.append(dict(group=group, market=market, pick=pick, win=win, **({"push": push} if push else {})))
    half = lambda x: np.floor(x) + .5
    Hf, Af = T(*HQ, "ho"), T(*AQ, "ao")
    D, S = T(*HQ, "ho", minus=(*AQ, "ao")), T(*HQ, "ho", *AQ, "ao")
    Dr, Sr = T(*HQ, minus=AQ), T(*HQ, *AQ)
    W = {"Home": c(D, ">", 0), "Away": c(D, "<", 0)}
    R3 = {"Home": c(Dr, ">", 0), "Draw": c(Dr, "=", 0), "Away": c(Dr, "<", 0)}
    for k, v in W.items(): add("Main", "Winner (incl. OT)", k, v)
    for k, v in R3.items(): add("Main", "1X2 (Regulation)", k, v)
    for k in ("Home", "Away"): add("Main", "Draw No Bet (Regulation)", k, R3[k], R3["Draw"])
    for d in range(-9, 10, 1 if step is None else step):
        l = half(mg + d)
        add("Handicap", "Handicap (incl. OT)", f"Home {-l:+}", c(D, ">", l)); add("Handicap", "Handicap (incl. OT)", f"Away {l:+}", c(D, "<", l))
    for d in range(-12, 13):
        l = half(tot + d)
        add("Totals", "Over/Under (incl. OT)", f"Over {l}", c(S, ">", l)); add("Totals", "Over/Under (incl. OT)", f"Under {l}", c(S, "<", l))
    for d in (-6, 0, 6):
        l = half(tot - .7 + d); add("Totals", "Over/Under (Regulation)", f"Over {l}", c(Sr, ">", l)); add("Totals", "Over/Under (Regulation)", f"Under {l}", c(Sr, "<", l))
    for side, t, e in (("Home", Hf, (tot + mg) / 2), ("Away", Af, (tot - mg) / 2)):
        for d in range(-6, 7, 2):
            l = half(e + d); add("Team totals", f"{side} Team Over/Under (incl. OT)", f"Over {l}", c(t, ">", l)); add("Team totals", f"{side} Team Over/Under (incl. OT)", f"Under {l}", c(t, "<", l))
    for d in (-10, -5, 0, 5, 10):
        l = half(tot + d)
        for k, v in W.items():
            add("Combos", "Winner & Over/Under (incl. OT)", f"{k} & Over {l}", AND(v, c(S, ">", l))); add("Combos", "Winner & Over/Under (incl. OT)", f"{k} & Under {l}", AND(v, c(S, "<", l)))
    for d in (-6, 0, 6):
        for e in (-8, 0, 8):
            l, t = half(mg + d), half(tot + e)
            for nm, v in ((f"Home {-l:+}", c(D, ">", l)), (f"Away {l:+}", c(D, "<", l))):
                add("Combos", "Handicap & Total (incl. OT)", f"{nm} & Over {t}", AND(v, c(S, ">", t))); add("Combos", "Handicap & Total (incl. OT)", f"{nm} & Under {t}", AND(v, c(S, "<", t)))
    add("Main", "Winning Margin (incl. OT)", "Home by 6+", c(D, ">", 5.5)); add("Main", "Winning Margin (incl. OT)", "Away by 6+", c(D, "<", -5.5)); add("Main", "Winning Margin (incl. OT)", "Other", AND(c(D, "<", 5.5), c(D, ">", -5.5)))
    add("Main", "Odd/Even (incl. OT)", "Odd", c(S, "odd", 0)); add("Main", "Odd/Even (incl. OT)", "Even", c(S, "even", 0))
    for nm, qs in (("1st Half", (0, 1)), ("2nd Half", (2, 3)), ("1st Quarter", (0,)), ("2nd Quarter", (1,)), ("3rd Quarter", (2,)), ("4th Quarter", (3,))):
        h, a = [HQ[i] for i in qs], [AQ[i] for i in qs]; f = len(qs) / 4; g = "Halves" if len(qs) == 2 else "Quarters"
        d_, s_ = T(*h, minus=a), T(*h, *a)
        r = {"Home": c(d_, ">", 0), "Draw": c(d_, "=", 0), "Away": c(d_, "<", 0)}
        for k, v in r.items(): add(g, f"{nm} - 1X2", k, v)
        for k in ("Home", "Away"): add(g, f"{nm} - Draw No Bet", k, r[k], r["Draw"])
        for k in range(-4, 5, 2) if len(qs) == 2 else range(-2, 3):
            l = half(mg * f + k); add(g, f"{nm} - Handicap", f"Home {-l:+}", c(d_, ">", l)); add(g, f"{nm} - Handicap", f"Away {l:+}", c(d_, "<", l))
            l = half(tot * f * .995 + k); add(g, f"{nm} - Over/Under", f"Over {l}", c(s_, ">", l)); add(g, f"{nm} - Over/Under", f"Under {l}", c(s_, "<", l))
        if nm in ("1st Half", "1st Quarter"):
            for side, t, e in (("Home", T(*h), (tot + mg) / 2), ("Away", T(*a), (tot - mg) / 2)):
                for k in (-2, 0, 2):
                    l = half(e * f + k); add(g, f"{nm} - {side} Team Over/Under", f"Over {l}", c(t, ">", l)); add(g, f"{nm} - {side} Team Over/Under", f"Under {l}", c(t, "<", l))
        if len(qs) == 1:
            add(g, f"{nm} - Winning Margin", "Home by 3+", c(d_, ">", 2.5)); add(g, f"{nm} - Winning Margin", "Away by 3+", c(d_, "<", -2.5))
    h1 = T("h1", "h2", minus=("a1", "a2")); h2 = T("h3", "h4", minus=("a3", "a4"))
    ht = {"Home": c(h1, ">", 0), "Draw": c(h1, "=", 0), "Away": c(h1, "<", 0)}
    for i, u in ht.items():
        for j, v in R3.items(): add("Halves", "Half Time/Full Time", f"{i}/{j}", AND(u, v))
    bh, ba = AND(c(h1, ">", 0), c(h2, ">", 0)), AND(c(h1, "<", 0), c(h2, "<", 0))
    add("Halves", "Win Both Halves", "Home", bh); add("Halves", "Win Both Halves", "Away", ba); add("Halves", "Any Team to Win Both Halves", "Yes", OR(bh, ba))
    qt = [T(HQ[i], AQ[i]) for i in range(4)]
    for d in (-3, 0, 3):
        l = half(tot / 4 + 7 + d); add("Quarters", "Highest Scoring Quarter - Over/Under", f"Over {l}", sum((c(t, ">", l) for t in qt), [])); add("Quarters", "Highest Scoring Quarter - Over/Under", f"Under {l}", [sum((c(t, "<", l)[0] for t in qt), [])])
        l = half(tot / 4 - 8 + d); add("Quarters", "Lowest Scoring Quarter - Over/Under", f"Over {l}", [sum((c(t, ">", l)[0] for t in qt), [])]); add("Quarters", "Lowest Scoring Quarter - Over/Under", f"Under {l}", sum((c(t, "<", l) for t in qt), []))
    seen, u = set(), []
    for x in out:
        k = (x["market"], x["pick"])
        if k not in seen: seen.add(k); u.append(x)
    return u
