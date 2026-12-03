"""Vectorized optimal quadrature weights for  int_0^1 e^{2 pi i nu x} phi(x) dx  in W_2^{(m,m-1)}(0,1), m=1,2,3.

Implements Theorems 5-8 of the manuscript (closed forms).  Arguments:
    nu : array of real frequencies (nu != 0, nu*h not an integer)
    N  : number of intervals (N+1 nodes x_beta = beta/N)
Returns complex array of shape (len(nu), N+1).
"""
import numpy as np


def _lambdas(m, h):
    s, c = np.sinh(h), np.cosh(h)
    if m == 2:
        mu = np.array([2 * (h * c - s) / (h - s)])
    elif m == 3:
        A = h**3 + 6 * h - 6 * s
        B = -2 * (h**3 + 6 * h) * c + 24 * s + 4 * h**3 - 12 * h
        C = 8 * ((3 * h - h**3) * c - 3 * s)
        disc = np.sqrt(B * B - 4 * A * C)
        mu = np.array([(-B + disc) / (2 * A), (-B - disc) / (2 * A)])
    else:
        return np.array([])
    return (mu + np.sqrt(mu * mu - 4)) / 2


def _K(m, kap, h):
    th = kap * h
    omc = 2 * np.sin(th / 2) ** 2              # 1 - cos(theta), accurate
    cmc = 2 * np.sinh(h / 2) ** 2 + omc         # cosh h - cos(theta)
    D = np.sinh(h) / cmc
    if m >= 2:
        D = D - h / omc
    if m >= 3:
        D = D + h**3 * (3 - omc) / (6 * omc**2)   # (2+cos) = 3 - (1-cos)
    return 2 * (-1) ** (m - 1) / (kap ** (2 * m - 2) * (1 + kap**2) * D)


def weights(m, nu, N):
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    h = 1.0 / N
    kap = 2 * np.pi * nu
    z = 1j * kap
    w = np.exp(z * h)
    E = np.exp(h)
    ez = np.exp(z)
    K = _K(m, kap, h)
    beta = np.arange(N + 1)
    C = K[:, None] * np.exp(1j * np.outer(kap * h, beta))
    if m == 1:
        Dn = (1 + kap**2) * np.sinh(h)
        C[:, 0] = (np.cosh(h) + z * np.sinh(h) - w) / Dn
        C[:, N] = ez * (np.cosh(h) - z * np.sinh(h) - 1 / w) / Dn
        return C
    L = _lambdas(m, h)
    LN = L**N
    nk = m - 1
    # C0 = c0 + sum(a*A0 + b*B0)
    c0 = K * w / (w - E) + 1 / (1 - z)
    A0 = L / (L - E)
    B0 = LN / (1 - L * E)
    cN = K * (E * (ez - w) + w * (1 - ez)) / ((w - 1) * (w - E)) + ((z - 1) * ez + 1) / (z * (z - 1))
    AN = (LN * (E - L) + L * (1 - E)) / ((1 - L) * (E - L))
    BN = (LN * L * (E - 1) + L * (1 - L * E)) / ((1 - L) * (L * E - 1))
    n = len(nu)
    M = np.zeros((n, 2 * nk, 2 * nk), complex)
    r = np.zeros((n, 2 * nk), complex)
    # (P_odd): a*lam(1-E)/((lam-1)(lam-E)) + b*LN*lam(1-E)/((1-lam)(1-lam E)) = 1/(z(1-z)) + K w(E-1)/((w-E)(w-1))
    M[:, 0, :nk] = L * (1 - E) / ((L - 1) * (L - E))
    M[:, 0, nk:] = LN * L * (1 - E) / ((1 - L) * (1 - L * E))
    r[:, 0] = 1 / (z * (1 - z)) + K * w * (E - 1) / ((w - E) * (w - 1))
    # (E): exactness for e^{-x}
    M[:, 1, :nk] = (LN * L - L) / ((L - 1) * (E - L))
    M[:, 1, nk:] = (LN * L - L) / ((L - 1) * (L * E - 1))
    r[:, 1] = (ez - 1) / (z * (z - 1) * (1 - E)) + K * ((ez - w) / ((w - 1) * (1 - E)) + (w - ez * E) / ((w - E) * (1 - E)))
    if m == 3:
        # (P_2)
        M[:, 2, :nk] = L / (L - 1) ** 2
        M[:, 2, nk:] = LN * L / (1 - L) ** 2
        r[:, 2] = -1 / (h * kap**2) - K * w / (w - 1) ** 2
        # (M_1)
        M[:, 3, :nk] = h * (L - LN * L) / (1 - L) ** 2 + L * (1 - E) / ((1 - L) * (E - L))
        M[:, 3, nk:] = h * (LN * L - L) / (1 - L) ** 2 + LN * L * (E - 1) / ((1 - L) * (L * E - 1))
        r[:, 3] = -((z - 1) * ez + 1) / (z**2 * (z - 1)) - K * (h * w * (1 - ez) / (1 - w) ** 2 - ez / (1 - w)
                                                                 + (E * (ez - w) + w * (1 - ez)) / ((w - 1) * (w - E)))
    x = np.linalg.solve(M, r[..., None])[..., 0]
    a, b = x[:, :nk], x[:, nk:]
    C = C + a @ (L[:, None] ** beta[None, :]) + b @ (L[:, None] ** (N - beta)[None, :])
    C[:, 0] = c0 + a @ A0 + b @ B0
    C[:, N] = cN + a @ AN + b @ BN
    return C


def weights_ab(m, nu, a, b, N):
    """Weights for int_a^b e^{2 pi i nu x} phi(x) dx with nodes a + (b-a) beta / N."""
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    L = b - a
    return (L * np.exp(2j * np.pi * nu * a))[:, None] * weights(m, nu * L, N)


# ---------------------------------------------------------------------------
# Numerically robust version: the few scalars (K, lambda_k, a_k, b_k, C_0, C_N)
# are computed in 40-digit arithmetic (mpmath), the N+1 weights are then
# assembled in double precision.  The closed forms contain cancellations that
# lose many digits in double precision for m>=2 (small h, large kappa).
import mpmath as _mp
_LCACHE = {}


def _lams_mp(m, h):
    key = (m, str(h))
    if key not in _LCACHE:
        s, c = _mp.sinh(h), _mp.cosh(h)
        if m == 2:
            mu = [2 * (h * c - s) / (h - s)]
        else:
            A = h**3 + 6 * h - 6 * s
            B = -2 * (h**3 + 6 * h) * c + 24 * s + 4 * h**3 - 12 * h
            C = 8 * ((3 * h - h**3) * c - 3 * s)
            d = _mp.sqrt(B * B - 4 * A * C)
            mu = [(-B + d) / (2 * A), (-B - d) / (2 * A)]
        _LCACHE[key] = [(x + _mp.sqrt(x * x - 4)) / 2 for x in mu]
    return _LCACHE[key]


def _scalars_mp(m, nu, N):
    h = _mp.mpf(1) / N
    kap = 2 * _mp.pi * _mp.mpf(nu)
    z = _mp.mpc(0, 1) * kap
    w = _mp.exp(z * h); E = _mp.exp(h); ez = _mp.exp(z)
    th = kap * h
    omc = 2 * _mp.sin(th / 2) ** 2
    cmc = 2 * _mp.sinh(h / 2) ** 2 + omc
    D = _mp.sinh(h) / cmc
    if m >= 2: D -= h / omc
    if m >= 3: D += h**3 * (3 - omc) / (6 * omc**2)
    K = 2 * (-1) ** (m - 1) / (kap ** (2 * m - 2) * (1 + kap**2) * D)
    if m == 1:
        Dn = (1 + kap**2) * _mp.sinh(h)
        return K, [], [], [], (_mp.cosh(h) + z * _mp.sinh(h) - w) / Dn, ez * (_mp.cosh(h) - z * _mp.sinh(h) - 1 / w) / Dn
    L = _lams_mp(m, h); nk = m - 1; LN = [l**N for l in L]
    rows, rhs = [], []
    rows.append([l * (1 - E) / ((l - 1) * (l - E)) for l in L] + [ln * l * (1 - E) / ((1 - l) * (1 - l * E)) for l, ln in zip(L, LN)])
    rhs.append(1 / (z * (1 - z)) + K * w * (E - 1) / ((w - E) * (w - 1)))
    rows.append([(ln * l - l) / ((l - 1) * (E - l)) for l, ln in zip(L, LN)] + [(ln * l - l) / ((l - 1) * (l * E - 1)) for l, ln in zip(L, LN)])
    rhs.append((ez - 1) / (z * (z - 1) * (1 - E)) + K * ((ez - w) / ((w - 1) * (1 - E)) + (w - ez * E) / ((w - E) * (1 - E))))
    if m == 3:
        rows.append([l / (l - 1) ** 2 for l in L] + [ln * l / (1 - l) ** 2 for l, ln in zip(L, LN)])
        rhs.append(-1 / (h * kap**2) - K * w / (w - 1) ** 2)
        rows.append([h * (l - ln * l) / (1 - l) ** 2 + l * (1 - E) / ((1 - l) * (E - l)) for l, ln in zip(L, LN)]
                    + [h * (ln * l - l) / (1 - l) ** 2 + ln * l * (E - 1) / ((1 - l) * (l * E - 1)) for l, ln in zip(L, LN)])
        rhs.append(-((z - 1) * ez + 1) / (z**2 * (z - 1)) - K * (h * w * (1 - ez) / (1 - w) ** 2 - ez / (1 - w)
                                                                + (E * (ez - w) + w * (1 - ez)) / ((w - 1) * (w - E))))
    x = _mp.lu_solve(_mp.matrix(rows), _mp.matrix(rhs))
    a = [x[k] for k in range(nk)]; b = [x[nk + k] for k in range(nk)]
    C0 = K * w / (w - E) + 1 / (1 - z) + sum(a[k] * L[k] / (L[k] - E) + b[k] * LN[k] / (1 - L[k] * E) for k in range(nk))
    CN = (K * (E * (ez - w) + w * (1 - ez)) / ((w - 1) * (w - E)) + ((z - 1) * ez + 1) / (z * (z - 1))
          + sum(a[k] * (LN[k] * (E - L[k]) + L[k] * (1 - E)) / ((1 - L[k]) * (E - L[k]))
                + b[k] * (LN[k] * L[k] * (E - 1) + L[k] * (1 - L[k] * E)) / ((1 - L[k]) * (L[k] * E - 1)) for k in range(nk)))
    return K, L, a, b, C0, CN


def weights_robust(m, nu, N, dps=40):
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    beta = np.arange(N + 1)
    out = np.empty((len(nu), N + 1), complex)
    with _mp.workdps(dps):
        for i, v in enumerate(nu):
            K, L, a, b, C0, CN = _scalars_mp(m, v, N)
            row = float(K) * np.exp(2j * np.pi * v / N * beta)
            for k in range(len(L)):
                lk = float(L[k])
                row = row + complex(a[k]) * lk**beta + complex(b[k]) * lk ** (N - beta)
            row[0] = complex(C0); row[N] = complex(CN)
            out[i] = row
    return out


def weights_ab_robust(m, nu, a, b, N):
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    L = b - a
    return (L * np.exp(2j * np.pi * nu * a))[:, None] * weights_robust(m, nu * L, N)
