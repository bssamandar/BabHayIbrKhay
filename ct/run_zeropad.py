"""Effect of zero-padding the projections along the detector before OQF filtering (fan beam)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from skimage.metrics import structural_similarity as ssim
from fanbeam import *
D, M, V, smax, n, T = 3.0, 256, 360, 1.2, 256, 10
g = (np.arange(n) + 0.5) / n * 2 - 1
X, Y = np.meshgrid(g, -g); fov = X**2 + Y**2 <= 1
s = -smax + (np.arange(M) + 0.5) * (2 * smax / M); ds = s[1] - s[0]
filters = {'FFT Ram-Lak': lambda R: ramlak_fft(R, ds)}
for m in (2, 3):
    filters[f'OQF m={m}'] = (lambda F: (lambda R: R @ F.T))(oqf_filter_matrix(m, s, M))
    for P in (64, 128, 256):            # zeros added on each side
        sp = np.concatenate([s[0] - ds * np.arange(P, 0, -1), s, s[-1] + ds * np.arange(1, P + 1)])
        Fp = oqf_filter_matrix(m, sp, len(sp))
        filters[f'OQF m={m} pad {P}+{P}'] = (lambda F, P: (lambda R: (np.pad(R, ((0, 0), (P, P))) @ F.T)[:, P:P + M]))(Fp, P)
def met(img, ref):
    e = (img - ref)[fov]; return 20 * np.log10(1 / np.sqrt(np.mean(e**2))), ssim(np.where(fov, img, 0), np.where(fov, ref, 0), data_range=1.0)
rng = np.random.default_rng(7); res = {}
for pname, ell in PHANTOMS.items():
    ref = rasterize(ell, n); R0, _, beta = fan_projections(ell, D, M, V, smax); sc = 4.0 / R0.max()
    print(pname, 'edge values of projections: max |R| in outer 5 cells =', float(np.abs(R0[:, :5]).max()), float(np.abs(R0[:, -5:]).max()), flush=True)
    for I0 in (None, 2e4):
        vals = {f: [] for f in filters}
        for t in range(1 if I0 is None else T):
            R = R0 if I0 is None else -np.log(np.maximum(rng.poisson(I0 * np.exp(-R0 * sc)), 1) / I0) / sc
            for f, fn in filters.items(): vals[f].append(met(fbp_fan(R, s, beta, D, n, fn), ref))
        key = f'{pname} | {"noise-free" if I0 is None else "I0=2e4"}'; res[key] = {}
        for f in filters:
            a = np.array(vals[f]); res[key][f] = dict(PSNR=a[:, 0].mean(), SSIM=a[:, 1].mean())
            print(key, f, round(a[:, 0].mean(), 4), round(a[:, 1].mean(), 4), flush=True)
json.dump(res, open('results/fanbeam_zeropad.json', 'w'), indent=1)
