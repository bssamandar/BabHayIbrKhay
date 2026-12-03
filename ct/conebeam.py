"""Cone-beam (circular orbit) FDK with OQF row filtering vs FFT Ram-Lak.
Source at D*(-sin b, cos b, 0); flat virtual detector through the isocentre, u along (cos b, sin b, 0), v along z.
Exact analytic projections of an ellipsoid phantom (no inverse crime)."""
import numpy as np
from scipy.ndimage import map_coordinates

# (A, a, b, c, x0, y0, z0, phi_deg) -- 3D Shepp-Logan type (Kak & Slaney), modified contrasts
SL3D = [(1, .69, .92, .81, 0, 0, 0, 0), (-.8, .6624, .874, .78, 0, -.0184, 0, 0),
        (-.2, .11, .31, .22, .22, 0, 0, -18), (-.2, .16, .41, .28, -.22, 0, 0, 18),
        (.1, .21, .25, .41, 0, .35, -.15, 0), (.1, .046, .046, .05, 0, .1, .25, 0),
        (.1, .046, .046, .05, 0, -.1, .25, 0), (.1, .046, .023, .05, -.08, -.605, 0, 0),
        (.1, .023, .023, .02, 0, -.606, 0, 0), (.1, .023, .046, .02, .06, -.605, 0, 0)]


def rasterize3(ell, n, sub=2):
    g = (np.arange(n * sub) + 0.5) / (n * sub) * 2 - 1
    vol = np.zeros((n, n, n))
    Xs, Ys = np.meshgrid(g, -g)                      # [row=y from top, col=x]
    for iz in range(n):
        acc = np.zeros((n * sub, n * sub))
        for zz in g[iz * sub:(iz + 1) * sub]:
            for A, a, b, c, x0, y0, z0, ph in ell:
                p = np.deg2rad(ph); co, si = np.cos(p), np.sin(p)
                xr = (Xs - x0) * co + (Ys - y0) * si; yr = -(Xs - x0) * si + (Ys - y0) * co
                acc += A * ((xr / a) ** 2 + (yr / b) ** 2 + ((zz - z0) / c) ** 2 <= 1)
        vol[iz] = (acc / sub).reshape(n, sub, n, sub).mean(axis=(1, 3))
    return vol                                       # vol[z index (bottom->top), row y, col x]


def line_integrals3(ell, S, U):
    out = np.zeros(S.shape[:-1])
    for A, a, b, c, x0, y0, z0, ph in ell:
        p = np.deg2rad(ph); co, si = np.cos(p), np.sin(p)
        qx = ((S[..., 0] - x0) * co + (S[..., 1] - y0) * si) / a
        qy = (-(S[..., 0] - x0) * si + (S[..., 1] - y0) * co) / b
        qz = (S[..., 2] - z0) / c
        vx = (U[..., 0] * co + U[..., 1] * si) / a; vy = (-U[..., 0] * si + U[..., 1] * co) / b; vz = U[..., 2] / c
        A2 = vx * vx + vy * vy + vz * vz; B2 = qx * vx + qy * vy + qz * vz; C2 = qx * qx + qy * qy + qz * qz - 1
        disc = B2 * B2 - A2 * C2
        out += A * np.where(disc > 0, 2 * np.sqrt(np.maximum(disc, 0)) / A2, 0.0)
    return out


def cone_projections(ell, D, M, V, smax):
    ds = 2 * smax / M; s = -smax + (np.arange(M) + 0.5) * ds
    beta = np.arange(V) * 2 * np.pi / V
    Ug, Vg = np.meshgrid(s, s)                       # [v index, u index]
    P = np.zeros((V, M, M))
    for k, b in enumerate(beta):
        et = np.array([np.cos(b), np.sin(b), 0]); er = np.array([-np.sin(b), np.cos(b), 0])
        S = np.broadcast_to(D * er, (M, M, 3))
        Q = Ug[..., None] * et + Vg[..., None] * np.array([0, 0, 1.0])
        Ur = Q - S; Ur /= np.linalg.norm(Ur, axis=-1, keepdims=True)
        P[k] = line_integrals3(ell, S, Ur)
    return P, s, beta


def fdk(P, s, beta, D, n, rowfilt):
    """rowfilt maps (..., M) -> (..., M) along u."""
    V, M, _ = P.shape; ds = s[1] - s[0]
    Ug, Vg = np.meshgrid(s, s)
    Pw = P * (D / np.sqrt(D**2 + Ug**2 + Vg**2))[None]
    Q = 0.5 * rowfilt(Pw.reshape(-1, M)).reshape(V, M, M)
    g = (np.arange(n) + 0.5) / n * 2 - 1
    Z, Y, X = np.meshgrid(g, -g, g, indexing='ij')
    vol = np.zeros((n, n, n))
    for k, b in enumerate(beta):
        t = X * np.cos(b) + Y * np.sin(b); r = -X * np.sin(b) + Y * np.cos(b)
        U = (D - r) / D
        iu = (t / U - s[0]) / ds; iv = (Z / U - s[0]) / ds
        vol += map_coordinates(Q[k], [iv.ravel(), iu.ravel()], order=1, mode='constant', cval=0).reshape(n, n, n) / U**2
    return vol * (2 * np.pi / V)
