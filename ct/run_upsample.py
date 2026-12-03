"""OQF inverse transform can be evaluated at ANY detector position (weights are continuous in x).
Compare: filtered projection on native grid + linear interp in backprojection, vs. filtered projection
evaluated directly on a 4x finer grid (OQF), vs. FFT + band-limited (zero-padded) upsampling to the same grid."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from skimage.metrics import structural_similarity as ssim
from scipy.signal import resample
from fanbeam import *
from oqf_weights import weights_ab_robust

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
D, M, V, smax, n, UP = 3.0, 256, 360, 1.2, 256, 4
g = (np.arange(n) + 0.5) / n * 2 - 1
X, Y = np.meshgrid(g, -g); fov = X**2 + Y**2 <= 1
s = -smax + (np.arange(M) + 0.5) * (2 * smax / M); ds = s[1] - s[0]
sf = s[0] + np.arange((M - 1) * UP + 1) * ds / UP          # fine grid inside [s0, s_{M-1}]

def oqf_matrix_out(m, s, s_out, Nw):
    M = len(s); ds = s[1] - s[0]; W = 1 / (2 * ds); a, b = s[0], s[-1]
    F = np.zeros((len(s_out), M), complex)
    for sign in (+1, -1):
        om = sign * np.arange(Nw + 1) * W / Nw
        Wf = np.zeros((Nw + 1, M), complex); Wf[1:] = weights_ab_robust(m, -om[1:], a, b, M - 1)
        lo, hi = (0.0, W) if sign > 0 else (-W, 0.0)
        Wi = weights_ab_robust(m, s_out, lo, hi, Nw)
        nodes = lo + (hi - lo) * np.arange(Nw + 1) / Nw
        F += Wi @ (np.abs(nodes)[:, None] * (Wf[::-1] if sign < 0 else Wf))
    return F.real

def fbp(R, sq, Qfun):
    Rw = R * (D / np.sqrt(D**2 + s**2))[None, :]
    Q = 0.5 * Qfun(Rw); img = np.zeros((n, n))
    for k, bt in enumerate(beta):
        t = X * np.cos(bt) + Y * np.sin(bt); r = -X * np.sin(bt) + Y * np.cos(bt)
        U = (D - r) / D; img += np.interp(t / U, sq, Q[k], left=0, right=0) / U**2
    return img * (2 * np.pi / V)

def fft_up(Rw):
    Q = ramlak_fft(Rw, ds); P = 2 * M
    Qp = np.pad(Q, ((0, 0), (0, P - M)))
    return resample(Qp, P * UP, axis=1)[:, :len(sf)]

t0 = time.time(); Fn = {m: oqf_matrix_out(m, s, s, M) for m in (2, 3)}
Ff = {m: oqf_matrix_out(m, s, sf, M) for m in (2, 3)}; print('build', time.time() - t0, flush=True)
methods = {'FFT + linear': (s, lambda R: ramlak_fft(R, ds)),
           'FFT + sinc-up x4': (sf, fft_up)}
for m in (2, 3):
    methods[f'OQF m={m} native'] = (s, (lambda F: lambda R: R @ F.T)(Fn[m]))
    methods[f'OQF m={m} direct x4'] = (sf, (lambda F: lambda R: R @ F.T)(Ff[m]))

rng = np.random.default_rng(11); T = 10; res = {}
for pname, ell in PHANTOMS.items():
    ref = rasterize(ell, n); R0, _, beta = fan_projections(ell, D, M, V, smax); sc = 4.0 / R0.max()
    for I0 in (None, 2e4):
        key = f'{pname} | ' + ('noise-free' if I0 is None else f'I0={I0:.0e}'); vals = {k: [] for k in methods}
        for t in range(1 if I0 is None else T):
            R = R0 if I0 is None else -np.log(np.maximum(rng.poisson(I0 * np.exp(-R0 * sc)), 1) / I0) / sc
            for k, (sq, fn) in methods.items():
                img = fbp(R, sq, fn); e = (img - ref)[fov]
                vals[k].append((20 * np.log10(1 / np.sqrt(np.mean(e**2))), np.abs(e).max(),
                                ssim(np.where(fov, img, 0), np.where(fov, ref, 0), data_range=1.0)))
        res[key] = {k: dict(zip(['PSNR', 'Emax', 'SSIM'], np.mean(v, 0).tolist())) |
                    dict(zip(['PSNR_std', 'Emax_std', 'SSIM_std'], (np.std(v, 0, ddof=1) if len(v) > 1 else np.zeros(3)).tolist()))
                    for k, v in vals.items()}
        for k in methods: print(key, k, {a: round(b, 4) for a, b in res[key][k].items()}, flush=True)
json.dump(dict(UP=UP, trials=T, results=res), open(os.path.join(OUT, 'fanbeam_upsample.json'), 'w'), indent=1)
