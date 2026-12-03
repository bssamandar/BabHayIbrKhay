import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from skimage.metrics import structural_similarity as ssim
from conebeam import *
from fanbeam import ramlak_fft, oqf_filter_matrix

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
D, M, V, smax, n = 3.0, 192, 240, 1.2, 128
t = time.time(); ref = rasterize3(SL3D, n); P0, s, beta = cone_projections(SL3D, D, M, V, smax)
print('phantom+proj', time.time() - t, flush=True); ds = s[1] - s[0]; sc = 4.0 / P0.max()
filters = {'FFT Ram-Lak': lambda R: ramlak_fft(R, ds)}
for m in (2, 3):
    F = oqf_filter_matrix(m, s, M); filters[f'OQF m={m}'] = (lambda F: lambda R: R @ F.T)(F)
g = (np.arange(n) + 0.5) / n * 2 - 1
Z, Y, X = np.meshgrid(g, -g, g, indexing='ij'); fov = (X**2 + Y**2 <= 1) & (np.abs(Z) <= 0.9)
zi = {'z=0': n // 2, 'z=0.25': int(np.argmin(np.abs(g - 0.25))), 'z=-0.6': int(np.argmin(np.abs(g + 0.6)))}
rng = np.random.default_rng(5); res = {}; store = {'ref': ref}
for I0 in (None, 2e4):
    P = P0 if I0 is None else -np.log(np.maximum(rng.poisson(I0 * np.exp(-P0 * sc)), 1) / I0) / sc
    key = 'noise-free' if I0 is None else f'I0={I0:.0e}'; res[key] = {}
    for f, fn in filters.items():
        t = time.time(); vol = fdk(P, s, beta, D, n, fn); dt = time.time() - t
        e = (vol - ref)[fov]; d = dict(time_s=dt, PSNR_vol=float(20 * np.log10(1 / np.sqrt(np.mean(e**2)))), Emax_vol=float(np.abs(e).max()))
        for zn, k in zi.items():
            fz = fov[k]; ez = (vol[k] - ref[k])[fz]
            d[f'PSNR {zn}'] = float(20 * np.log10(1 / np.sqrt(np.mean(ez**2))))
            d[f'SSIM {zn}'] = float(ssim(np.where(fz, vol[k], 0), np.where(fz, ref[k], 0), data_range=1.0))
        res[key][f] = d; store[f'{key}__{f}'.replace(' ', '_')] = vol[list(zi.values())]
        print(key, f, {a: round(b, 4) for a, b in d.items()}, flush=True)
json.dump(dict(setup=dict(D=D, M=M, V=V, smax=smax, n=n, slices=zi), results=res),
          open(os.path.join(OUT, 'conebeam_metrics.json'), 'w'), indent=1)
store['ref'] = ref[list(zi.values())]
np.savez_compressed(os.path.join(OUT, 'conebeam_slices.npz'), **store)
