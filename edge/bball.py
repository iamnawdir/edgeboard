"""Basketball engine: every game is simulated quarter by quarter from an expected margin and total."""
import numpy as np

VARS = [f"h{q}" for q in range(1, 5)] + [f"a{q}" for q in range(1, 5)]


def ratings(hi, ai, margin, total, w, n, ridge_m=4.0, ridge_t=6.0, neutral=None):
    """Weighted ridge regressions: margin = hca + r_h - r_a ; total = mu + t_h + t_a."""
    m = len(hi); r = np.arange(m); hm = np.ones(m) if neutral is None else 1 - neutral
    X = np.zeros((m, n + 1)); X[:, 0] = hm; X[r, 1 + hi] += 1; X[r, 1 + ai] -= 1
    b = np.linalg.solve((X * w[:, None]).T @ X + np.diag(np.r_[1e-6, np.full(n, ridge_m)]), X.T @ (w * margin))
    Z = np.zeros((m, n + 1)); Z[:, 0] = 1; Z[r, 1 + hi] += 1; Z[r, 1 + ai] += 1
    t = np.linalg.solve((Z * w[:, None]).T @ Z + np.diag(np.r_[1e-6, np.full(n, ridge_t)]), Z.T @ (w * total))
    return dict(hca=b[0], r=b[1:], mu=t[0], t=t[1:])


class Sim:
    """Quarter scores ~ correlated normals around share * expected points, fitted to past residuals.
    A tie after regulation is resolved by simulated overtime."""
    def __init__(self, share_h, share_a, cov, ot_mean, ot_sd, n=20000, seed=7, tie=.17):
        self.sh, self.sa, self.ot_mean, self.ot_sd = map(np.asarray, (share_h, share_a, ot_mean, ot_sd))
        rng = np.random.default_rng(seed); z = rng.standard_normal((n // 2, 8)); z = np.r_[z, -z]
        self.e = z @ np.linalg.cholesky(np.asarray(cov)).T
        self.tie, self.u = tie, rng.random(len(z))
        self.oz = rng.standard_normal((len(z), 4, 2))

    def run(self, margin, total):
        """margin/total: expected values incl. overtime. Returns dict of simulated scores."""
        reg = total - self.ot_mean * 2 * .055
        ph, pa = (reg + margin) / 2, (reg - margin) / 2
        x = np.rint(np.r_[self.sh * ph, self.sa * pa][None] + self.e).clip(0)
        # late-game play for the tie: some 1-2 point deficits become overtime
        gap = x[:, :4].sum(1) - x[:, 4:].sum(1); tie = (np.abs(gap) <= 2) & (self.u < self.tie)
        x[:, 7] += np.where(tie & (gap > 0), gap, 0); x[:, 3] += np.where(tie & (gap < 0), -gap, 0)
        H, A = x[:, :4].sum(1), x[:, 4:].sum(1)
        ho, ao = np.zeros(len(x)), np.zeros(len(x))
        for k in range(4):
            t = (H + ho) == (A + ao)
            if not t.any(): break
            o = np.rint(self.ot_mean + np.r_[margin, -margin] * .06 + self.oz[:, k] * self.ot_sd).clip(0)
            ho[t] += o[t, 0]; ao[t] += o[t, 1]
        t = (H + ho) == (A + ao); ho[t] += 1
        v = {n: x[:, i] for i, n in enumerate(VARS)}; v["ho"], v["ao"] = ho, ao
        return v


def fit_sim(Q, margin, total, ot=None, n=20000):
    """Q: games x 8 quarter points; margin/total: expected values. -> Sim"""
    ph, pa = (total + margin) / 2, (total - margin) / 2
    sh = Q[:, :4].sum(0) / Q[:, :4].sum(); sa = Q[:, 4:].sum(0) / Q[:, 4:].sum()
    k = Q.sum() / (total.sum())   # regulation share of points
    R = np.c_[Q[:, :4] - k * ph[:, None] * sh, Q[:, 4:] - k * pa[:, None] * sa]
    R -= R.mean(0)
    o = (11., 3.4) if ot is None else ot
    return Sim(sh, sa, np.cov(R.T), o[0], o[1], n)
