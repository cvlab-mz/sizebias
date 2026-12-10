"""Detection-aware nonparametric measurement-error model for size readings (vessel width, nodule diameter).

At each sampling point the readings are y_k for the instruments k (readers and the segmenter), present when k matched
the point. With W the latent size, on the anchor's scale:
    y_k | W ~ N(W + a_k(W), s_k(W)^2)   if k matched           (a_k: smooth bias curve, s_k: smooth noise curve;
                                                                 a_anchor = 0 by definition)
    P(k matched | W) = pi_k(W) = logistic(c0 + c1 log W)       (detection)
    W ~ f, nonparametric on a grid
Fitted by EM on the grid: the E step gives each point's posterior over W, and the M step updates f (smoothed
histogram of posteriors), a_k (weighted least squares on a cubic B-spline basis), s_k (weighted moments, then a
log-linear fit in log W) and pi_k (weighted logistic regression).
Errors are taken as independent across instruments given W. Points of one vessel are correlated; the point estimates
are pseudo-likelihood, and intervals come from an image bootstrap outside this module.

Classes:
  MEM   the base EM with an always-present reference reading (reference-owned sampling);
  MEM1  every instrument may be missing at a point (neutral sampling, e.g. the majority mask), Gaussian errors;
  MEM2  as MEM1 with Student-t errors (nu degrees of freedom): nu = 4 is the robust model, nu = 30 the near-Gaussian
        model of the article.
"""
import numpy as np
from scipy.interpolate import BSpline

LOG2PI = np.log(2 * np.pi)


def bspline_basis(x, lo, hi, df=6, k=3):
    inner = np.linspace(lo, hi, df - k + 1)
    t = np.r_[[lo] * k, inner, [hi] * k]
    n = len(t) - k - 1
    return np.stack([BSpline(t, np.eye(n)[i], k, extrapolate=True)(x) for i in range(n)], 1)


class MEM:
    def __init__(self, grid=None, df=6, smooth=1.0, pen=0.0):
        """pen > 0: P-spline (Eilers and Marx 1996) second-difference penalty on the bias-curve coefficients, scaled by
        the mean weight per coefficient, so the curve turns linear where the latent widths are sparse."""
        self.g = np.arange(0.5, 25.01, 0.25) if grid is None else grid
        self.df, self.smooth, self.pen = df, smooth, pen

    def _penalty(self, Wj):
        n = self.Bg.shape[1]
        if not self.pen:
            return 1e-6 * np.eye(n)
        D = np.diff(np.eye(n), 2, axis=0)
        return self.pen * Wj.sum() / n * (D.T @ D) + 1e-6 * np.eye(n)

    def _logpdf(self, y, mu, s):
        return -0.5 * (LOG2PI + 2 * np.log(s) + ((y - mu) / s) ** 2)

    def fit(self, yR, Y, O, iters=150, tol=1e-6, verbose=False):
        """yR: (N,) reference readings. Y: dict k -> (N,) readings (nan if missing). O: dict k -> (N,) bool matched."""
        g = self.g
        J = len(g)
        lo, hi = g[0], np.quantile(yR, 0.995) + 2
        self.Bg = bspline_basis(np.clip(g, lo, hi), lo, hi, self.df)
        lg = np.log(g)
        ks = list(Y)
        f = np.exp(-0.5 * ((g[None] - yR[:, None]) / 1.0) ** 2).mean(0)
        f /= f.sum()
        a = {k: np.zeros(J) for k in ks}
        s = {k: np.full(J, max(np.nanstd(Y[k] - yR) / np.sqrt(2), 0.3)) for k in ks}
        sR = np.full(J, max(np.nanstd(Y[ks[0]] - yR) / np.sqrt(2), 0.3))
        pi = {k: np.full(J, max(O[k].mean(), 1e-3)) for k in ks}
        ll_old = -np.inf
        for it in range(iters):
            # E step
            L = np.log(f + 1e-300)[None] + self._logpdf(yR[:, None], g[None], sR[None])
            for k in ks:
                o = O[k][:, None]
                yk = np.where(O[k], Y[k], 0.0)[:, None]
                L = L + np.where(o, np.log(pi[k] + 1e-12)[None] + self._logpdf(yk, (g + a[k])[None], s[k][None]),
                                 np.log(1 - pi[k] + 1e-12)[None])
            m = L.max(1, keepdims=True)
            P = np.exp(L - m)
            Z = P.sum(1, keepdims=True)
            ll = float((m[:, 0] + np.log(Z[:, 0])).sum())
            P /= Z
            # M step
            f = P.mean(0)
            if self.smooth:
                from scipy.ndimage import gaussian_filter1d
                f = gaussian_filter1d(f, self.smooth)
            f /= f.sum()
            sR = self._fit_sd(P, yR[:, None] - g[None], np.ones(len(yR), bool), lg)
            for k in ks:
                ok = O[k]
                Pk = P[ok]
                res0 = Y[k][ok][:, None] - g[None]                 # y_k - W, to be explained by a_k(W)
                wgt = Pk / s[k][None] ** 2
                Wj = wgt.sum(0)                                    # weight per grid point
                Rj = (wgt * res0).sum(0)
                A = self.Bg.T @ (self.Bg * Wj[:, None]) + 1e-6 * np.eye(self.Bg.shape[1])
                beta = np.linalg.solve(A, self.Bg.T @ Rj)
                a[k] = self.Bg @ beta
                s[k] = self._fit_sd(Pk, res0 - a[k][None], np.ones(ok.sum(), bool), lg)
                n_hit = P[ok].sum(0)
                n = P.sum(0)
                pi[k] = self._fit_logit(n_hit, n, lg)
            if verbose and it % 10 == 0:
                print(f"    it {it:3d} loglik {ll:.1f}")
            if abs(ll - ll_old) < tol * abs(ll):
                break
            ll_old = ll
        self.f, self.a, self.s, self.sR, self.pi, self.loglik, self.iters = f, a, s, sR, pi, ll, it + 1
        return self

    def _fit_sd(self, P, res, ok, lg):
        num = (P * res ** 2).sum(0)
        den = P.sum(0)
        v = num / np.maximum(den, 1e-9)
        w = den
        X = np.c_[np.ones_like(lg), lg]
        okj = den > 1e-3
        coef = np.linalg.lstsq(X[okj] * np.sqrt(w[okj, None]), np.log(np.maximum(v[okj], 1e-4)) * np.sqrt(w[okj]),
                               rcond=None)[0]
        return np.sqrt(np.exp(X @ coef))

    def _fit_logit(self, n_hit, n, lg, steps=20):
        X = np.c_[np.ones_like(lg), lg]
        b = np.zeros(2)
        for _ in range(steps):
            p = 1 / (1 + np.exp(-X @ b))
            gr = X.T @ (n_hit - n * p)
            Hm = (X * (n * p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2)
            b = b + np.linalg.solve(Hm, gr)
        return 1 / (1 + np.exp(-X @ b))

    def posterior_W(self, yR, Y, O):
        """Posterior mean and SD of W at each pixel (for intervals and calibration)."""
        g = self.g
        L = np.log(self.f + 1e-300)[None] + self._logpdf(yR[:, None], g[None], self.sR[None])
        for k in self.a:
            o = O[k][:, None]
            yk = np.where(O[k], Y[k], 0.0)[:, None]
            L = L + np.where(o, np.log(self.pi[k] + 1e-12)[None] + self._logpdf(yk, (g + self.a[k])[None], self.s[k][None]),
                             np.log(1 - self.pi[k] + 1e-12)[None])
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        mu = P @ g
        return mu, np.sqrt(np.maximum(P @ g ** 2 - mu ** 2, 0)), P


class MEM1(MEM):
    """Every instrument may be missing at a sampling point (neutral sampling, e.g. a consensus skeleton).
    y_k | W ~ N(W + a_k(W), s_k(W)^2) if k matched, P(matched | W) = pi_k(W), with a_anchor = 0."""

    def fit(self, Y, O, anchor, iters=200, tol=1e-6):
        """Under neutral sampling, points exist only where enough instruments detected (for example at least 2 of 3).
        That selection is not modelled: with it, only the ratios of the detection probabilities are identified (a
        common shrinking of all pi_k leaves the conditional likelihood unchanged), and the fit degenerates. The
        pi_k fitted here are therefore detection probabilities within the sampled points. On simulated data the
        bias curves a_k are recovered without the selection term (RMSE 0.027 and 0.023 px). Absolute detection curves
        come from reference-owned sampling instead."""
        g = self.g
        J = len(g)
        ks = list(Y)
        ya = Y[anchor][O[anchor]]
        lo, hi = g[0], np.quantile(ya, 0.995) + 2
        self.Bg = bspline_basis(np.clip(g, lo, hi), lo, hi, self.df)
        lg = np.log(g)
        f = np.exp(-0.5 * ((g[None] - ya[:, None]) / 1.0) ** 2).mean(0)
        f /= f.sum()
        sd0 = max(np.nanstd(Y[ks[1]] - Y[ks[0]]) / np.sqrt(2), 0.3)
        a = {k: np.zeros(J) for k in ks}
        s = {k: np.full(J, sd0) for k in ks}
        pi = {k: np.full(J, max(O[k].mean(), 1e-3)) for k in ks}
        ll_old = -np.inf
        from scipy.ndimage import gaussian_filter1d
        for it in range(iters):
            L = np.log(f + 1e-300)[None] + np.zeros((len(O[anchor]), 1))
            for k in ks:
                o = O[k][:, None]
                yk = np.where(O[k], Y[k], 0.0)[:, None]
                L = L + np.where(o, np.log(pi[k] + 1e-12)[None] + self._logpdf(yk, (g + a[k])[None], s[k][None]),
                                 np.log(1 - pi[k] + 1e-12)[None])
            m = L.max(1, keepdims=True)
            P = np.exp(L - m)
            Z = P.sum(1, keepdims=True)
            ll = float((m[:, 0] + np.log(Z[:, 0])).sum())
            P /= Z
            f = P.mean(0)
            if self.smooth:
                f = gaussian_filter1d(f, self.smooth)
            f /= f.sum()
            for k in ks:
                ok = O[k]
                Pk = P[ok]
                res0 = Y[k][ok][:, None] - g[None]
                if k != anchor:
                    wgt = Pk / s[k][None] ** 2
                    Wj, Rj = wgt.sum(0), (wgt * res0).sum(0)
                    A_ = self.Bg.T @ (self.Bg * Wj[:, None]) + self._penalty(Wj)
                    a[k] = self.Bg @ np.linalg.solve(A_, self.Bg.T @ Rj)
                s[k] = self._fit_sd(Pk, res0 - a[k][None], None, lg)
            for k in ks:
                pi[k] = self._fit_logit(P[O[k]].sum(0), P.sum(0), lg)
            if abs(ll - ll_old) < tol * abs(ll):
                break
            ll_old = ll
        self.f, self.a, self.s, self.pi, self.loglik, self.iters, self.anchor = f, a, s, pi, ll, it + 1, anchor
        return self


class MEM2(MEM1):
    """As MEM1, with Student-t errors (nu degrees of freedom) for robustness to outlying vessels.
    EM for the t: each reading gets a latent precision weight u = (nu + 1) / (nu + r^2 / s^2) per grid point, used in
    the weighted updates of a_k and s_k (the standard scale-mixture EM)."""

    def __init__(self, nu=4.0, **kw):
        super().__init__(**kw)
        self.nu = nu

    def _logpdf(self, y, mu, s):
        from scipy.special import gammaln
        nu = self.nu
        z2 = ((y - mu) / s) ** 2
        return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - np.log(s)
                - (nu + 1) / 2 * np.log1p(z2 / nu))

    def fit(self, Y, O, anchor, iters=300, tol=1e-6):
        from scipy.ndimage import gaussian_filter1d
        g = self.g
        J = len(g)
        ks = list(Y)
        ya = Y[anchor][O[anchor]]
        lo, hi = g[0], np.quantile(ya, 0.995) + 2
        self.Bg = bspline_basis(np.clip(g, lo, hi), lo, hi, self.df)
        lg = np.log(g)
        f = np.exp(-0.5 * ((g[None] - ya[:, None]) / 1.0) ** 2).mean(0)
        f /= f.sum()
        sd0 = max(np.nanstd(Y[ks[1]] - Y[ks[0]]) / np.sqrt(2), 0.3)
        a = {k: np.zeros(J) for k in ks}
        s = {k: np.full(J, sd0) for k in ks}
        pi = {k: np.full(J, max(O[k].mean(), 1e-3)) for k in ks}
        nu = self.nu
        ll_old = -np.inf
        for it in range(iters):
            L = np.log(f + 1e-300)[None] + np.zeros((len(O[anchor]), 1))
            for k in ks:
                o = O[k][:, None]
                yk = np.where(O[k], Y[k], 0.0)[:, None]
                L = L + np.where(o, np.log(pi[k] + 1e-12)[None] + self._logpdf(yk, (g + a[k])[None], s[k][None]),
                                 np.log(1 - pi[k] + 1e-12)[None])
            m = L.max(1, keepdims=True)
            P = np.exp(L - m)
            Z = P.sum(1, keepdims=True)
            ll = float((m[:, 0] + np.log(Z[:, 0])).sum())
            P /= Z
            f = gaussian_filter1d(P.mean(0), self.smooth) if self.smooth else P.mean(0)
            f /= f.sum()
            for k in ks:
                ok = O[k]
                Pk = P[ok]
                res0 = Y[k][ok][:, None] - g[None]
                r = res0 - a[k][None]
                U = (nu + 1) / (nu + (r / s[k][None]) ** 2)          # t precision weights
                if k != anchor:
                    wgt = Pk * U / s[k][None] ** 2
                    Wj, Rj = wgt.sum(0), (wgt * res0).sum(0)
                    A_ = self.Bg.T @ (self.Bg * Wj[:, None]) + self._penalty(Wj)
                    a[k] = self.Bg @ np.linalg.solve(A_, self.Bg.T @ Rj)
                    r = res0 - a[k][None]
                s[k] = self._fit_sd(Pk * U, r, None, lg)
                pi[k] = self._fit_logit(P[ok].sum(0), P.sum(0), lg)
            if abs(ll - ll_old) < tol * abs(ll):
                break
            ll_old = ll
        self.f, self.a, self.s, self.pi, self.loglik, self.iters, self.anchor = f, a, s, pi, ll, it + 1, anchor
        return self
