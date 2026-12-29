"""One small language for every bet, used to price, combine AND settle it.

A leg's `win` (and optional `push`) is a list of alternatives; each alternative is
a list of conditions that must all hold:  [[cond, cond], [cond]]  = (A and B) or C.
A condition is [terms, op, line] where terms is {variable: coefficient} and op is
one of > < = odd even. The website evaluates exactly the same structure in JS, so a
same-game combination is priced on the joint distribution, not by multiplying odds.
"""
from functools import reduce
import numpy as np


def _cond(c, v):
    terms, op, line = c
    x = sum(k * v[n] for n, k in terms.items())
    if op == ">":
        return x > line
    if op == "<":
        return x < line
    if op == "=":
        return x == line
    if op == "odd":
        return np.asarray(x) % 2 == 1
    if op == "even":
        return np.asarray(x) % 2 == 0
    raise ValueError(op)


def holds(dnf, v):
    out = False
    for conj in dnf:
        ok = True
        for c in conj:
            ok = ok & _cond(c, v)
        out = out | ok
    return out


def prob(leg, v, w):
    """Probability of winning given the stake is not refunded, and P(push)."""
    win = float((holds(leg["win"], v) * w).sum())
    push = float((holds(leg["push"], v) * w).sum()) if leg.get("push") else 0.0
    return win / max(1 - push, 1e-9), push


def settle(leg, v):
    if leg.get("push") and bool(holds(leg["push"], v)):
        return "push"
    return "won" if bool(holds(leg["win"], v)) else "lost"


def _and(a, b):
    return [x + y for x in a for y in b]


def _or(a, b):
    return a + b


def T(*names, minus=()):
    d = {n: 1 for n in names}
    d.update({n: -1 for n in minus})
    return d


def AND(*x): return reduce(_and, x)
def OR(*x): return reduce(_or, x)
