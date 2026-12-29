"""python -m pytest -q   (needs node for the browser check)"""
import json, os, subprocess, sys, numpy as np, pandas as pd, pytest
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ".")
from edge import bball_markets as B, football as F, football_markets as FM, run, sporty
from edge.bball import VARS, Sim
from edge.dsl import AND, OR, T, holds, prob, settle
S = json.load(open("tests/sporty_sample.json")); c = lambda t, op, l: [[[t, op, l]]]
sumv = lambda v, s: sum(np.asarray(v[f"{s}{i}"]) for i in range(1, 5)) + np.asarray(v[f"{s}o"])


def simulator(): e = np.random.default_rng(3).normal(0, 7.2, (3000, 8)); return e


@pytest.mark.parametrize("key,sport,cat", [("nba", "basketball", lambda: B.catalog(-3.5, 230.5)), ("epl", "football", FM.catalog)])
def test_sportybet_bets_mean_what_the_model_thinks(key, sport, cat):
    e = sporty.parse(S[key], sport); C = {(x["market"], x["pick"]): x for x in cat()}; r = np.random.default_rng(1); assert len(e["bets"]) > 200
    v = {k: r.integers(20, 36, 3000) for k in VARS} if sport == "basketball" else {k: r.integers(0, 3, 3000) for k in ("h1", "h2", "a1", "a2")}
    if sport == "basketball": t = sum(v[f"h{i}"] - v[f"a{i}"] for i in range(1, 5)) == 0; v["ho"], v["ao"] = np.where(t, 9, 0), np.where(t, 6, 0)
    n = 0
    for b in e["bets"]:
        k = C.get((b["market"], b["pick"]))
        if k: n += 1; assert (holds(k["win"], v) == holds(b["win"], v)).all(), (b["market"], b["pick"])
    assert n > 100


def test_yes_and_no_are_opposites():
    for key, sport in (("nba", "basketball"), ("epl", "football")):
        r = np.random.default_rng(2); v = {k: r.integers(0, 4, 4000) for k in (*VARS, "ho", "ao")}; P = {}
        for b in sporty.parse(S[key], sport)["bets"]: P.setdefault(b["market"], {})[b["pick"]] = b
        for m, x in P.items():
            for a, z in (("Yes", "No"), ("GG", "NG"), ("Odd", "Even")):
                if a in x and z in x: assert (holds(x[a]["win"], v) ^ holds(x[z]["win"], v)).all(), m


def test_half_goal_lines_and_refunds():
    b = {(x["market"], x["pick"]): x for x in sporty.parse(S["epl"], "football")["bets"]}
    assert settle(b[("Over/Under", "Over 1")], dict(h1=1, a1=0, h2=0, a2=0)) == "push" and settle(b[("Over/Under", "Over 2.5")], dict(h1=1, a1=1, h2=1, a2=0)) == "won"
    assert settle(b[("Draw No Bet", "Home")], dict(h1=1, a1=1, h2=0, a2=0)) == "push" and settle(b[("Asian Handicap", "Away +0.5")], dict(h1=0, a1=0, h2=0, a2=0)) == "won"


def test_simulator_follows_the_spread():
    """The spread was once ignored by a shape bug; every handicap price depends on this."""
    q = np.full((4, 8), 28.) + simulator()[:4]; s = Sim([.25] * 4, [.25] * 4, np.eye(8) * 50, 11., 3.4, 6000)
    for m in (-12, 0, 9): v = s.run(m, 225); assert abs((sumv(v, "h") - sumv(v, "a")).mean() - m) < 1.2 and abs((sumv(v, "h") + sumv(v, "a")).mean() - 225) < 2.5


def test_simulator_is_as_wide_as_real_results():
    """Too wide a simulator makes big favourite wins look like value."""
    n = 3000; e = simulator()[:n]; Q = 28.2 + e; s = run.bsim(Q, np.zeros(n), np.full(n, 226.), run.LINE_SD, (11.3, 3.5)); v = s.run(0, 226)
    assert abs((sumv(v, "h") - sumv(v, "a")).std() - run.LINE_SD[0]) < .6 and abs((sumv(v, "h") + sumv(v, "a")).std() - run.LINE_SD[1]) < .8


def test_value_needs_an_outside_price():
    l = lambda **k: dict(dict(id="x", group="Totals", market="Over/Under (incl. OT)", pick="Over 1.5", p=.6, fair=1.67, odds=1.8, ev=.08, rel=.003, recent=[[5, 10], [5, 10]], win=0), **k)
    g = lambda kind, legs: dict(id="g", sport="basketball", comp="NBA", t="2030-01-01T00:00Z", home="A", away="B", kind=kind, ref=dict(src="x"), legs=legs); tier = lambda *a: [p["tier"] for p in run.choose([g(*a)])]
    assert tier("market", [l()]) == ["value"] and "value" not in tier("sporty", [l()]) + tier("market", [l(group="Halves")]) + tier("market", [l(ind="pl", stat="PTS")]) + tier("market", [l(ev=.3)])
    assert run.blend(.8, .5, "Halves", "market") == pytest.approx(.575) and run.blend(.8, .5, "Totals", "market") == .8


def test_corner_and_card_picks_settle():
    H = pd.DataFrame([dict(Division="E0", HomeTeam="A", AwayTeam="B", date=pd.Timestamp("2026-12-27"), HomeCorners=7, AwayCorners=3)]); p = dict(ind="corners", fd=["E0", "A", "B"], t="2026-12-27T15:00Z", market="Home Team Corners", pick="Over 6.5", status="open")
    run.settle_stat(p, H); assert p["status"] == "won" and p["result"] == "7"


def test_browser_prices_match_python():
    """The slip in the browser must agree with the model on same-game combinations."""
    r = dict(lh=1.6, la=1.1, rho=-.06, share=.4424); V, w = F.half_grid(r["lh"], r["la"], r["rho"], r["share"]); C = {(x["market"], x["pick"]): x for x in FM.catalog()}; pairs = [(("1X2", "Home"), ("Over/Under", "Over 2.5")), (("GG/NG", "GG"), ("Over/Under", "Over 2.5")), (("1st Half - 1X2", "Home"), ("1X2", "Home")), (("Draw No Bet", "Home"), ("Over/Under", "Under 3.5"))]
    legs, want = [], []
    for a, b in pairs:
        L = [dict(C[k], p=float(prob(C[k], V, w)[0])) for k in (a, b)]; dead = np.any([holds(x["push"], V) for x in L if x.get("push")] or [np.zeros(len(w), bool)], axis=0); want.append(float(w[holds(L[0]["win"], V) & holds(L[1]["win"], V) & ~dead].sum() / w[~dead].sum())); legs.append(L)
    js = "const E=require('./site/engine.js');const [r,L]=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(L.map(l=>E.joint({id:'x',sport:'football',ref:r},l,{}).p)))"
    got = json.loads(subprocess.run(["node", "-e", js], input=json.dumps([r, legs]), capture_output=True, text=True, check=True).stdout); assert np.allclose(got, want, atol=.012), (got, want)
    assert want[0] > legs[0][0]["p"] * legs[0][1]["p"] + .02      # home win and over 2.5 help each other
