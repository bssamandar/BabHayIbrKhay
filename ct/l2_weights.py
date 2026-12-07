"""Optimal quadrature for Fourier integrals in the Sobolev space L2^(m): by Schoenberg's theorem the optimal
formula integrates the natural interpolating spline of degree 2m-1 (derivatives m..2m-2 vanish at the ends)
exactly against e^{2 pi i nu x}.  weights_l2_ab(m, nu, a, b, N)[k] gives C with
int_a^b e^{2 pi i nu_k x} f(x) dx ~ sum_b C_b f(a + b (b-a)/N)   (same convention as oqf_weights.weights_ab)."""
import numpy as np
from math import factorial
from scipy.interpolate import make_interp_spline, PPoly


def _basis_ppoly(m, N):
    """Local power coefficients of the cardinal natural spline basis on t = 0..N (unit spacing):
    c[p, i, q] multiplies (t - i)^(deg - p) on [i, i+1] for the basis function of node q."""
    deg = 2 * m - 1; t = np.arange(N + 1.0)
    if m == 1:
        bc = None
    else:
        cond = [(d, np.zeros(N + 1)) for d in range(m, 2 * m - 1)]
        bc = (cond, cond)
    S = make_interp_spline(t, np.eye(N + 1), k=deg, bc_type=bc)
    x0 = t[:-1]                                # left ends; BSpline uses the right-hand piece at knots
    return np.stack([S(x0, nu=deg - p) / factorial(deg - p) for p in range(deg + 1)])   # (deg+1, N, N+1)


def _unit_moments(theta, J):
    """g_j(theta) = int_0^1 e^{i theta t} t^j dt, j=0..J, vectorized and stable."""
    theta = np.asarray(theta, float); g = np.zeros((J + 1,) + theta.shape, complex)
    small = np.abs(theta) < 2.0
    if small.any():  # power series
        th = theta[small]; term = np.ones_like(th, complex)
        acc = np.zeros((J + 1, th.size), complex)
        for n in range(40):
            for j in range(J + 1):
                acc[j] += term / (j + n + 1)
            term = term * 1j * th / (n + 1)
        g[:, small] = acc
    big = ~small
    if big.any():
        th = theta[big]; E = np.exp(1j * th); prev = (E - 1) / (1j * th); g[0, big] = prev
        for j in range(1, J + 1):
            prev = (E - j * prev) / (1j * th); g[j, big] = prev
    return g


_cache = {}


def weights_l2_ab(m, nu, a, b, N):
    nu = np.atleast_1d(np.asarray(nu, float)); deg = 2 * m - 1
    if (m, N) not in _cache:
        _cache[(m, N)] = _basis_ppoly(m, N)
    c = _cache[(m, N)]                                   # (deg+1, N, N+1)
    h = (b - a) / N; k = 2 * np.pi * nu
    g = _unit_moments(k * h, deg)                        # (deg+1, F)
    # int over [x_i, x_i+h] of e^{ikx} ((x-x_i)/h)^j dx = h e^{ik x_i} g_j(kh)
    xi = a + h * np.arange(N)
    ph = h * np.exp(1j * np.outer(k, xi))                # (F, N)
    pw = np.arange(deg, -1, -1)                          # power of row p in c
    G = g[pw]                                            # (deg+1, F)
    return np.einsum('pf,fi,piq->fq', G, ph, c)


def l2_filter_matrix(m, s, Nw):
    """Same construction as fanbeam.oqf_filter_matrix but with the L2^(m) optimal weights."""
    M = len(s); ds = s[1] - s[0]; W = 1 / (2 * ds); a, b = s[0], s[-1]
    F = np.zeros((M, M), complex)
    for sign in (+1, -1):
        lo, hi = (0.0, W) if sign > 0 else (-W, 0.0)
        nodes = lo + (hi - lo) * np.arange(Nw + 1) / Nw
        Wf = weights_l2_ab(m, -nodes, a, b, M - 1)       # forward transform at each frequency node
        Wi = weights_l2_ab(m, s, lo, hi, Nw)             # inverse transform at each detector position
        F += Wi @ (np.abs(nodes)[:, None] * Wf)
    return F.real


if __name__ == '__main__':
    # sanity: exact integral of smooth f against e^{2 pi i nu x} on [0,1]
    from scipy.integrate import quad
    f = lambda x: np.cos(3 * x) + x * np.exp(x / 2)
    for m in (1, 2, 3):
        for N in (16, 32, 64):
            errs = []
            for nu in (0.0, 0.5, 3.0, 10.3):
                C = weights_l2_ab(m, nu, 0.0, 1.0, N)[0]
                ex = quad(lambda x: f(x) * np.cos(2 * np.pi * nu * x), 0, 1, limit=200, epsabs=1e-14)[0] + \
                     1j * quad(lambda x: f(x) * np.sin(2 * np.pi * nu * x), 0, 1, limit=200, epsabs=1e-14)[0]
                errs.append(abs(C @ f(np.linspace(0, 1, N + 1)) - ex))
            print(m, N, ['%.2e' % e for e in errs])
        # exactness for x^{m-1}
        C = weights_l2_ab(m, 3.0, 0.0, 1.0, 32)[0]; x = np.linspace(0, 1, 33)
        ex = quad(lambda t: t ** (m - 1) * np.cos(6 * np.pi * t), 0, 1)[0] + 1j * quad(lambda t: t ** (m - 1) * np.sin(6 * np.pi * t), 0, 1)[0]
        print('  exact x^(m-1):', abs(C @ x ** (m - 1) - ex))
