"""NGSE-Corr comparator (Liu et al., IEEE TMI 45(9), 2026): linear no-gold-standard model with correlated errors.

Model: y_p = u a_p + v + e_p, e_p ~ N(0, Sigma) with full K x K covariance (correlated across methods), and a_p from a
four-parameter beta on [l, g]. Fitted by maximum likelihood with the a_p integral done by Gauss-Legendre quadrature
(100 nodes; the paper names no rule). Complete cases only (all K methods present), as in the paper.
Identification: the paper keeps scale and shift identified only through box constraints that bracket the true
parameters. Without truth we anchor one method instead (u = 1, v = 0 for the anchor), the same convention as our
model, so both report bias on the anchor's scale. Sigma is parameterised by its Cholesky factor (positive definite by
construction); alpha, beta = 1 + softplus; l < g by a softplus gap. Multi-start L-BFGS-B, best likelihood kept.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln

NODES, WEIGHTS = np.polynomial.legendre.leggauss(100)
T = 0.5 * (NODES + 1)          # nodes on [0, 1]
WT = 0.5 * WEIGHTS


def _sp(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


class NGSECorr:
    def __init__(self, starts=4, seed=0, diagonal=False):
        """diagonal=True: independent errors (the classic regression-without-truth form, Hoppin 2002)."""
        self.starts, self.seed, self.diagonal = starts, seed, diagonal

    def _unpack(self, th, K, anchor):
        i = 0
        u, v = np.ones(K), np.zeros(K)
        for k in range(K):
            if k != anchor:
                u[k], v[k] = th[i], th[i + 1]
                i += 2
        Lc = np.zeros((K, K))
        for r in range(K):
            for c in range(r + 1):
                if r == c:
                    Lc[r, c] = np.exp(th[i])
                    i += 1
                elif not self.diagonal:
                    Lc[r, c] = th[i]
                    i += 1
        al, be = 1 + _sp(th[i]), 1 + _sp(th[i + 1])
        lo = th[i + 2]
        hi = lo + _sp(th[i + 3]) + 1e-3
        return u, v, Lc, al, be, lo, hi

    def _nll(self, th, Y, anchor):
        K = Y.shape[1]
        u, v, Lc, al, be, lo, hi = self._unpack(th, K, anchor)
        a = lo + (hi - lo) * T                                       # (Q,)
        mu = a[:, None] * u[None] + v[None]                          # (Q, K)
        R = Y[:, None, :] - mu[None]                                 # (P, Q, K)
        z = np.linalg.solve(Lc, R.reshape(-1, K).T).T.reshape(R.shape)
        logdet = 2 * np.log(np.diag(Lc)).sum()
        lg = -0.5 * (z ** 2).sum(-1) - 0.5 * logdet - 0.5 * K * np.log(2 * np.pi)   # (P, Q)
        lp = (al - 1) * np.log(T + 1e-12) + (be - 1) * np.log(1 - T + 1e-12) - betaln(al, be)  # beta on t; Jacobian cancels
        M = lg + lp[None] + np.log(WT)[None]
        m = M.max(1, keepdims=True)
        return -float((m[:, 0] + np.log(np.exp(M - m).sum(1))).sum())

    def fit(self, Y, anchor=0):
        """Y: (P, K) complete-case readings; anchor: column whose slope is 1 and intercept 0."""
        Y = np.asarray(Y, float)
        P, K = Y.shape
        rng = np.random.default_rng(self.seed)
        ya = Y[:, anchor]
        best = None
        for s in range(self.starts):
            th = []
            for k in range(K):
                if k != anchor:
                    th += [1 + 0.1 * rng.normal(), 0.2 * rng.normal()]
            sd = np.std(Y - ya[:, None], 0).mean() / np.sqrt(2) + 0.1
            for r in range(K):
                for c in range(r + 1):
                    if r == c:
                        th.append(np.log(sd))
                    elif not self.diagonal:
                        th.append(0.0)
            th += [0.5 + rng.normal(), 0.5 + rng.normal(), np.quantile(ya, 0.01) - 0.5, np.log(np.ptp(ya) + 1.0)]
            try:       # a start whose line search overflows the Cholesky diagonal is discarded
                r_ = minimize(self._nll, np.array(th), args=(Y, anchor), method="L-BFGS-B")
            except np.linalg.LinAlgError:
                continue
            if best is None or r_.fun < best.fun:
                best = r_
        if best is None:
            raise np.linalg.LinAlgError("all starts failed")
        self.u, self.v, self.Lc, self.alpha, self.beta, self.lo, self.hi = self._unpack(best.x, K, anchor)
        self.Sigma = self.Lc @ self.Lc.T
        self.nll = best.fun
        self.nsr = np.sqrt(np.diag(self.Sigma)) / self.u
        return self

    def bias_line(self, k, x):
        """Bias of method k on the anchor's scale: E[y_k | a] - a = (u_k - 1) a + v_k."""
        return (self.u[k] - 1) * x + self.v[k]
