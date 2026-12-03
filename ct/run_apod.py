"""(1) Effective frequency response of the OQF filter matrices vs ideal ramp |w|.
(2) Fair baselines: FFT ramp with standard apodization windows (Shepp-Logan, cosine, Hann) under noise."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from skimage.metrics import structural_similarity as ssim
from fanbeam import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
D, M, V, smax, n, T = 3.0, 256, 360, 1.2, 256, 10
g = (np.arange(n) + 0.5) / n * 2 - 1
X, Y = np.meshgrid(g, -g); fov = X**2 + Y**2 <= 1
s = -smax + (np.arange(M) + 0.5) * (2 * smax / M); ds = s[1] - s[0]; W = 1 / (2 * ds)

def ramp_win(Rw, win):
    P = int(2 ** np.ceil(np.log2(3 * M))); k = np.arange(-(M - 1), M)
    hk = np.zeros(len(k)); hk[k == 0] = 1 / (4 * ds**2); o = k % 2 != 0; hk[o] = -1 / (np.pi**2 * k[o]**2 * ds**2)
    H = np.fft.rfft(hk, P); f = np.fft.rfftfreq(P, ds)
    out = np.fft.irfft(np.fft.rfft(Rw, P, axis=-1) * (H * win(f / W))[None], P, axis=-1)
    return ds * out[:, M - 1:2 * M - 1]

wins = {'FFT Ram-Lak': lambda x: np.ones_like(x), 'FFT Shepp-Logan': lambda x: np.sinc(x / 2),
        'FFT cosine': lambda x: np.cos(np.pi * x / 2), 'FFT Hann': lambda x: 0.5 * (1 + np.cos(np.pi * x))}
filters = {k: (lambda w: lambda R: ramp_win(R, w))(w) for k, w in wins.items()}
resp = {}
for m in (2, 3):
    F = oqf_filter_matrix(m, s, M); filters[f'OQF m={m}'] = (lambda F: lambda R: R @ F.T)(F)
    row = F[M // 2]                               # impulse response at centre (spatial kernel * ds)
    P = 4096; Hf = np.abs(np.fft.rfft(np.roll(np.pad(row, (0, P - M)), -(M // 2)))) ; f = np.fft.rfftfreq(P, ds)
    sel = f <= W; resp[f'OQF m={m}'] = dict(f=(f[sel] / W).tolist(), H=(Hf[sel] / W).tolist())
json.dump(resp, open(os.path.join(OUT, 'oqf_freq_response.json'), 'w'))
for k, v in resp.items():
    x = np.array(v['f']); H = np.array(v['H']); idx = [np.argmin(abs(x - q)) for q in (.25, .5, .75, .9, 1.0)]
    print(k, 'H/|w| at f/W=.25,.5,.75,.9,1:', [round(H[i] / max(x[i], 1e-9), 3) for i in idx],
          ' SL window:', [round(float(np.sinc(x[i] / 2)), 3) for i in idx], flush=True)

rng = np.random.default_rng(3); res = {}
for pname, ell in PHANTOMS.items():
    ref = rasterize(ell, n); R0, _, beta = fan_projections(ell, D, M, V, smax); sc = 4.0 / R0.max()
    for I0 in (None, 1e5, 2e4):
        key = f'{pname} | ' + ('noise-free' if I0 is None else f'I0={I0:.0e}'); vals = {k: [] for k in filters}
        for t in range(1 if I0 is None else T):
            R = R0 if I0 is None else -np.log(np.maximum(rng.poisson(I0 * np.exp(-R0 * sc)), 1) / I0) / sc
            for k, fn in filters.items():
                img = fbp_fan(R, s, beta, D, n, fn); e = (img - ref)[fov]
                vals[k].append((20 * np.log10(1 / np.sqrt(np.mean(e**2))), np.abs(e).max(),
                                ssim(np.where(fov, img, 0), np.where(fov, ref, 0), data_range=1.0)))
        res[key] = {k: dict(PSNR=float(np.mean(v, 0)[0]), Emax=float(np.mean(v, 0)[1]), SSIM=float(np.mean(v, 0)[2]),
                            PSNR_std=float(np.std(v, 0, ddof=1)[0]) if len(v) > 1 else 0.0,
                            SSIM_std=float(np.std(v, 0, ddof=1)[2]) if len(v) > 1 else 0.0) for k, v in vals.items()}
        for k in filters: print(key, k, {a: round(b, 4) for a, b in res[key][k].items()}, flush=True)
json.dump(dict(trials=T, results=res), open(os.path.join(OUT, 'fanbeam_apodization.json'), 'w'), indent=1)
