"""Fan-beam FBP with optimal quadrature filtering vs FFT Ram-Lak.

Geometry: source on a circle of radius D, virtual flat detector through the isocentre (equispaced, M bins),
full 2*pi scan with V views. Projections are computed analytically from ellipse phantoms (no inverse crime).
"""
import numpy as np, time, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from oqf_weights import weights_ab_robust

# ---------------- phantoms: (value, a, b, x0, y0, phi_deg) -------------------
SHEPP = [(1, .69, .92, 0, 0, 0), (-.8, .6624, .874, 0, -.0184, 0), (-.2, .11, .31, .22, 0, -18),
         (-.2, .16, .41, -.22, 0, 18), (.1, .21, .25, 0, .35, 0), (.1, .046, .046, 0, .1, 0),
         (.1, .046, .046, 0, -.1, 0), (.1, .046, .023, -.08, -.605, 0), (.1, .023, .023, 0, -.606, 0),
         (.1, .023, .046, .06, -.605, 0)]
_r = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
_v = [1.0, 0.2, 0.8, 0.4, 0.6, 1.0, 0.6, 1.0]
CIRCLES = [(_v[0], _r[0], _r[0], 0, 0, 0)] + [(_v[i] - _v[i - 1], _r[i], _r[i], 0, 0, 0) for i in range(1, len(_r))]
PHANTOMS = {'shepp_logan': SHEPP, 'concentric_circles': CIRCLES}


def rasterize(ell, n, sub=4):
    """Pixel averages (sub x sub supersampling) on [-1,1]^2, image[row=y from top, col=x]."""
    g = (np.arange(n * sub) + 0.5) / (n * sub) * 2 - 1
    X, Y = np.meshgrid(g, -g)
    img = np.zeros_like(X)
    for A, a, b, x0, y0, ph in ell:
        p = np.deg2rad(ph); c, s = np.cos(p), np.sin(p)
        xr = (X - x0) * c + (Y - y0) * s; yr = -(X - x0) * s + (Y - y0) * c
        img += A * ((xr / a) ** 2 + (yr / b) ** 2 <= 1)
    return img.reshape(n, sub, n, sub).mean(axis=(1, 3))


def line_integrals(ell, S, U):
    """Exact line integrals along rays S + t U (U unit), arrays of shape (..., 2)."""
    out = np.zeros(S.shape[:-1])
    for A, a, b, x0, y0, ph in ell:
        p = np.deg2rad(ph); c, s = np.cos(p), np.sin(p)
        qx = ((S[..., 0] - x0) * c + (S[..., 1] - y0) * s) / a
        qy = (-(S[..., 0] - x0) * s + (S[..., 1] - y0) * c) / b
        vx = (U[..., 0] * c + U[..., 1] * s) / a
        vy = (-U[..., 0] * s + U[..., 1] * c) / b
        A2 = vx * vx + vy * vy; B2 = qx * vx + qy * vy; C2 = qx * qx + qy * qy - 1
        disc = B2 * B2 - A2 * C2
        out += A * np.where(disc > 0, 2 * np.sqrt(np.maximum(disc, 0)) / A2, 0.0)
    return out


def fan_projections(ell, D, M, V, smax):
    ds = 2 * smax / M
    s = -smax + (np.arange(M) + 0.5) * ds
    beta = np.arange(V) * 2 * np.pi / V
    et = np.stack([np.cos(beta), np.sin(beta)], -1)[:, None, :]
    er = np.stack([-np.sin(beta), np.cos(beta)], -1)[:, None, :]
    S = np.broadcast_to(D * er, (V, M, 2))
    P = s[None, :, None] * et
    U = P - S; U = U / np.linalg.norm(U, axis=-1, keepdims=True)
    return line_integrals(ell, S, U), s, beta


# ---------------- filters ------------------------------------------------------
def ramlak_fft(Rw, ds):
    M = Rw.shape[-1]
    n = np.arange(-(M - 1), M)
    hk = np.zeros(len(n)); hk[n == 0] = 1 / (4 * ds**2)
    odd = (n % 2) != 0; hk[odd] = -1 / (np.pi**2 * n[odd] ** 2 * ds**2)
    P = int(2 ** np.ceil(np.log2(3 * M)))
    out = np.fft.irfft(np.fft.rfft(Rw, P, axis=-1) * np.fft.rfft(hk, P)[None, :], P, axis=-1)
    return ds * out[:, M - 1:2 * M - 1]


def oqf_filter_matrix(m, s, Nw):
    """Real M x M matrix F with (F R)(s_j) = int_{-W}^{W} |w| Rhat(w) e^{2 pi i w s_j} dw,
    Rhat(w) = int_{s_0}^{s_{M-1}} R(s) e^{-2 pi i w s} ds, both integrals by optimal quadrature."""
    M = len(s); ds = s[1] - s[0]; W = 1 / (2 * ds)
    a, b = s[0], s[-1]
    F = np.zeros((M, M), complex)
    for sign in (+1, -1):
        om = sign * np.arange(Nw + 1) * W / Nw            # nodes of [0,W] or [-W,0]
        Wf = np.zeros((Nw + 1, M), complex)
        Wf[1:] = weights_ab_robust(m, -om[1:], a, b, M - 1)  # forward transform (row 0 multiplied by |0|)
        lo, hi = (0.0, W) if sign > 0 else (-W, 0.0)
        Wi = weights_ab_robust(m, s, lo, hi, Nw)            # inverse: nodes lo + (hi-lo) k / Nw
        nodes = lo + (hi - lo) * np.arange(Nw + 1) / Nw
        F += Wi @ (np.abs(nodes)[:, None] * Wf[::-1] if sign < 0 else np.abs(nodes)[:, None] * Wf)
    return F.real


def oqf_filter_matrix_checked(m, s, Nw):
    return oqf_filter_matrix(m, s, Nw)


# ---------------- reconstruction ----------------------------------------------
def fbp_fan(R, s, beta, D, n, filt):
    ds = s[1] - s[0]
    Rw = R * (D / np.sqrt(D**2 + s**2))[None, :]
    Q = 0.5 * filt(Rw)
    g = (np.arange(n) + 0.5) / n * 2 - 1
    X, Y = np.meshgrid(g, -g)
    img = np.zeros((n, n))
    for k, bt in enumerate(beta):
        t = X * np.cos(bt) + Y * np.sin(bt)
        r = -X * np.sin(bt) + Y * np.cos(bt)
        Uf = (D - r) / D
        sp = t / Uf
        img += np.interp(sp, s, Q[k], left=0, right=0) / Uf**2
    return img * (2 * np.pi / len(beta))


def oqf_filter_padded(m, s, pad=64):
    """OQF ramp filter applied to projections extended by `pad` zeros on each side of the detector
    (moves the boundary corrections of the optimal formula away from the data); returns a callable."""
    M = len(s); ds = s[1] - s[0]
    sp = np.concatenate([s[0] - ds * np.arange(pad, 0, -1), s, s[-1] + ds * np.arange(1, pad + 1)])
    Fp = oqf_filter_matrix(m, sp, len(sp))
    def filt(R):
        Rp = np.pad(R, [(0, 0)] * (R.ndim - 1) + [(pad, pad)])
        return (Rp @ Fp.T)[..., pad:pad + M]
    return filt
