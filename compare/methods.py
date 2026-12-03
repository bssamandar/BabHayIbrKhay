"""Quadrature rules for I = int_0^1 e^{i k x} f(x) dx on the uniform grid x_b = b/N (k = 2 pi omega).
All rules are written as weight vectors so that I ~ sum_b C_b f(x_b)."""
import sys, os
import numpy as np, mpmath as mp
from scipy.interpolate import CubicSpline
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ct'))
from oqf_weights import weights_robust

mp.mp.dps = 40


def _moments(k, a, b, deg):
    """int_a^b e^{ikx} (x-a)^j dx, j=0..deg, exactly (mpmath, recursion by parts, stable via series for small k(b-a))."""
    k = mp.mpf(k); L = mp.mpf(b) - mp.mpf(a); ea = mp.expjpi(2 * k * mp.mpf(a) / (2 * mp.pi))
    if abs(k * L) < 0.5:   # power series
        out = []
        for j in range(deg + 1):
            s = mp.mpf(0); t = mp.mpc(1)
            for n in range(60):
                s += t * L ** (j + n + 1) / ((j + n + 1))
                t *= 1j * k / (n + 1)
            out.append(ea * s)
        return out
    E = mp.expj(k * L); out = []; prev = None
    for j in range(deg + 1):
        # M_j = [ (x-a)^j e^{ik(x-a)}/(ik) ]_0^L - j/(ik) M_{j-1}
        Mj = (L ** j * E - (1 if j == 0 else 0)) / (1j * k) - (j / (1j * k) * prev if j else 0)
        out.append(Mj); prev = Mj
    return [ea * m for m in out]


def trapezoid(om, N):
    x = np.arange(N + 1) / N; C = np.exp(2j * np.pi * om * x) / N; C[[0, -1]] /= 2; return C


def simpson(om, N):
    x = np.arange(N + 1) / N; w = np.ones(N + 1); w[1:-1:2] = 4; w[2:-1:2] = 2
    return np.exp(2j * np.pi * om * x) * w / (3 * N)


def filon_poly(om, N, p):
    """Filon-type rule: piecewise polynomial interpolation of degree p on consecutive blocks of p intervals,
    multiplied by e^{ikx} and integrated exactly. p=1: Filon-trapezoidal, p=2: classical Filon (Simpson)."""
    assert N % p == 0
    k = 2 * mp.pi * mp.mpf(om); h = mp.mpf(1) / N; C = [mp.mpc(0)] * (N + 1)
    for blk in range(N // p):
        i0 = blk * p; M = _moments(k, i0 * h, (i0 + p) * h, p)
        # Lagrange basis on nodes t=0,h,..,ph expressed in monomials of t
        V = mp.matrix([[ (j * h) ** q for q in range(p + 1)] for j in range(p + 1)])
        Vi = V ** -1
        for j in range(p + 1):
            C[i0 + j] += sum(Vi[q, j] * M[q] for q in range(p + 1))
    return np.array([complex(c) for c in C])


def filon_spline(om, N):
    """Filon-type rule with the not-a-knot cubic spline interpolant (exact integration of e^{ikx} * spline)."""
    k = 2 * mp.pi * mp.mpf(om); x = np.arange(N + 1) / N
    S = CubicSpline(x, np.eye(N + 1), bc_type='not-a-knot')      # coefficients c[4, N, N+1] (powers 3..0)
    c = S.c; C = np.zeros(N + 1, complex)
    for i in range(N):
        M = _moments(k, x[i], x[i + 1], 3); Mv = np.array([complex(M[3]), complex(M[2]), complex(M[1]), complex(M[0])])
        C += Mv @ c[:, i, :]
    return C


def oqf(om, N, m):
    return weights_robust(m, [om], N)[0]


METHODS = {'Trapezoid': trapezoid, 'Simpson': simpson,
           'Filon-trap.': lambda o, N: filon_poly(o, N, 1), 'Filon-Simpson': lambda o, N: filon_poly(o, N, 2),
           'Filon-spline': filon_spline,
           'OQF m=1': lambda o, N: oqf(o, N, 1), 'OQF m=2': lambda o, N: oqf(o, N, 2), 'OQF m=3': lambda o, N: oqf(o, N, 3)}
