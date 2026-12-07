"""Fan-beam FBP with the L2^(m) optimal-quadrature filter vs the W2^(m,m-1) filter and FFT Ram-Lak:
noise-free metrics and 20 Poisson trials per dose (same seed/protocol as run_noise_trials.py)."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from skimage.metrics import structural_similarity as ssim
from fanbeam import *
from l2_weights import l2_filter_matrix

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
D, M, V, smax, n, T = 3.0, 256, 360, 1.2, 256, 20
g = (np.arange(n) + 0.5) / n * 2 - 1
X, Y = np.meshgrid(g, -g); fov = X**2 + Y**2 <= 1
s = -smax + (np.arange(M) + 0.5) * (2 * smax / M); ds = s[1] - s[0]
filters = {'FFT Ram-Lak': lambda R: ramlak_fft(R, ds)}
mats = {}
for m in (2, 3):
    t = time.time(); mats[f'W2 m={m}'] = oqf_filter_matrix(m, s, M); print('W2', m, time.time() - t, flush=True)
    t = time.time(); mats[f'L2 m={m}'] = l2_filter_matrix(m, s, M); print('L2', m, time.time() - t, flush=True)
for k, F in mats.items():
    filters[k] = (lambda F: (lambda R: R @ F.T))(F)
# frequency response at Nyquist / half band (row through centre)
resp = {}
for k, F in mats.items():
    row = F[M // 2]; H = np.abs(np.fft.rfft(np.roll(row, -M // 2), 4 * M)) / ds
    f = np.fft.rfftfreq(4 * M, ds) / (1 / (2 * ds)); r = H / np.maximum(f, 1e-9) / (1 / ds) * (1 / (1))
    resp[k] = dict(f=f.tolist(), H=H.tolist())
def met(img, ref):
    e = (img - ref)[fov]; return 20 * np.log10(1 / np.sqrt(np.mean(e**2))), ssim(np.where(fov, img, 0), np.where(fov, ref, 0), data_range=1.0)
rng = np.random.default_rng(7); res = {}
for pname, ell in PHANTOMS.items():
    ref = rasterize(ell, n); R0, _, beta = fan_projections(ell, D, M, V, smax); sc = 4.0 / R0.max()
    key = f'{pname} | noise-free'; res[key] = {}
    for f, fn in filters.items():
        p, q = met(fbp_fan(R0, s, beta, D, n, fn), ref); res[key][f] = dict(PSNR=p, SSIM=q); print(key, f, round(p, 3), round(q, 4), flush=True)
    for I0 in (1e5, 2e4):
        vals = {f: {'PSNR': [], 'SSIM': []} for f in filters}
        for t in range(T):
            R = -np.log(np.maximum(rng.poisson(I0 * np.exp(-R0 * sc)), 1) / I0) / sc
            for f, fn in filters.items():
                p, q = met(fbp_fan(R, s, beta, D, n, fn), ref); vals[f]['PSNR'].append(p); vals[f]['SSIM'].append(q)
        key = f'{pname} | I0={I0:.0e}'; res[key] = {}
        for f in filters:
            p = np.array(vals[f]['PSNR']); q = np.array(vals[f]['SSIM'])
            out = dict(PSNR_mean=p.mean(), PSNR_std=p.std(ddof=1), SSIM_mean=q.mean(), SSIM_std=q.std(ddof=1))
            for base in ('FFT Ram-Lak', 'W2 m=2', 'W2 m=3'):
                dp = p - np.array(vals[base]['PSNR']); dq = q - np.array(vals[base]['SSIM'])
                out[f'dPSNR_vs_{base}'] = dp.mean(); out[f'dSSIM_vs_{base}'] = dq.mean(); out[f'PSNRwins_vs_{base}'] = int((dp > 0).sum())
            res[key][f] = out; print(key, f, {k: round(float(v), 4) for k, v in out.items()}, flush=True)
json.dump(dict(trials=T, results=res), open(os.path.join(OUT, 'fanbeam_l2_trials.json'), 'w'), indent=1, default=float)
np.savez(os.path.join(OUT, 'filter_mats_l2_w2.npz'), **{k.replace(' ', '_').replace('=', ''): v for k, v in mats.items()})
print('done', flush=True)
