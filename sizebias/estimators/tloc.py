"""Student-t location and scale by maximum likelihood (the robust location functional of the phantom truth curves).

tloc(y, nu=4.0, tol=1e-10, maxit=500) -> (loc, scale): EM for the t location-scale model with fixed nu,
w = (nu + 1) / (nu + z^2), loc = sum(w y) / sum(w), scale^2 = sum(w r^2) / n, started at the median and 1.4826 MAD.
Input: a 1-D array of readings (non-finite values dropped). No ranges assumed.
Self-test: python sizebias/estimators/tloc.py (known location on simulated t4 data within 3 SE, equality with the mean
to 1e-6 at nu = 1e7, shift equivariance to 1e-10).
"""
import numpy as np


def tloc(y, nu=4.0, tol=1e-10, maxit=500):
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return np.nan, np.nan
    loc = float(np.median(y))
    s = float(1.4826 * np.median(np.abs(y - loc)))
    if not s > 0:
        s = float(y.std()) or 1.0
    for _ in range(maxit):
        r = y - loc
        w = (nu + 1.0) / (nu + (r / s) ** 2)
        new = float((w * y).sum() / w.sum())
        s_new = float(np.sqrt((w * (y - new) ** 2).sum() / len(y)))
        if not s_new > 0:
            return new, 0.0
        done = abs(new - loc) < tol and abs(s_new - s) < tol
        loc, s = new, s_new
        if done:
            break
    return loc, s


def _selftest():
    rng = np.random.default_rng(0)
    n, mu, sc = 200_000, 3.7, 0.8
    y = mu + sc * rng.standard_t(4, n)
    loc, s = tloc(y)
    se = sc * np.sqrt(1.2 / n)                    # asymptotic SE of the t4 location MLE: s * sqrt((nu + 3)/(nu + 1) / n)
    ok1 = abs(loc - mu) < 3 * se and abs(s - sc) < 0.01
    print(f"CHECK {'OK' if ok1 else 'FAIL'}: t4 data, location {loc:.5f} (true {mu}, 3 SE {3 * se:.5f}), scale {s:.4f} (true {sc})")
    z = rng.gamma(2.0, 1.0, 5000)
    ok2 = abs(tloc(z, nu=1e7)[0] - z.mean()) < 1e-6
    print(f"CHECK {'OK' if ok2 else 'FAIL'}: nu = 1e7 equals the mean (diff {abs(tloc(z, nu=1e7)[0] - z.mean()):.2e})")
    a, b = tloc(z), tloc(z + 5.25)
    ok3 = abs(b[0] - a[0] - 5.25) < 1e-10 and abs(b[1] - a[1]) < 1e-10
    print(f"CHECK {'OK' if ok3 else 'FAIL'}: shift equivariance (diff {abs(b[0] - a[0] - 5.25):.2e})")
    return ok1 and ok2 and ok3


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
