import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from skimage.metrics import structural_similarity as ssim
from fanbeam import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUT, exist_ok=True)
D, M, V, smax, n = 3.0, 256, 360, 1.2, 256
NOISE = [None, 1e5, 2e4]           # incident photons per ray (None = noise free)
rng = np.random.default_rng(2026)

g = (np.arange(n) + 0.5) / n * 2 - 1
X, Y = np.meshgrid(g, -g)
fov = X**2 + Y**2 <= 1.0

s = -smax + (np.arange(M) + 0.5) * (2 * smax / M); ds = s[1] - s[0]
filters = {'FFT Ram-Lak': lambda R: ramlak_fft(R, ds)}
build_t = {}
for m in (1, 2, 3):
    t = time.time(); F = oqf_filter_matrix(m, s, M); build_t[m] = time.time() - t
    filters[f'OQF m={m}'] = (lambda F: (lambda R: R @ F.T))(F)
print('filter build times', build_t, flush=True)

def metrics(img, ref):
    e = (img - ref)[fov]
    rmse = float(np.sqrt(np.mean(e**2)))
    return dict(Emax=float(np.abs(e).max()), RMSE=rmse, PSNR=float(20 * np.log10(1.0 / rmse)),
                SSIM=float(ssim(np.where(fov, img, 0), np.where(fov, ref, 0), data_range=1.0)))

results = {}
store = {}
for pname, ell in PHANTOMS.items():
    ref = rasterize(ell, n)
    R0, s_, beta = fan_projections(ell, D, M, V, smax)
    scale = 4.0 / R0.max()
    for I0 in NOISE:
        if I0 is None:
            R = R0
        else:
            cnt = rng.poisson(I0 * np.exp(-R0 * scale))
            R = -np.log(np.maximum(cnt, 1) / I0) / scale
        key = f'{pname} | ' + ('noise-free' if I0 is None else f'I0={I0:.0e}')
        results[key] = {}
        for fname, f in filters.items():
            t = time.time(); img = fbp_fan(R, s, beta, D, n, f); dt = time.time() - t
            met = metrics(img, ref); met['time_s'] = dt
            results[key][fname] = met
            store[(pname, I0, fname)] = img
            print(key, fname, {k: round(v, 5) for k, v in met.items()}, flush=True)
    store[(pname, 'ref')] = ref

json.dump(dict(setup=dict(D=D, M=M, V=V, smax=smax, n=n, noise=[str(x) for x in NOISE], filter_build_s=build_t),
               results=results), open(os.path.join(OUT, 'fanbeam_metrics.json'), 'w'), indent=1)
np.savez_compressed(os.path.join(OUT, 'fanbeam_images.npz'),
                    **{f'{k[0]}__{k[1]}__{k[2] if len(k) > 2 else ""}'.replace(' ', '_'): v for k, v in store.items()})
