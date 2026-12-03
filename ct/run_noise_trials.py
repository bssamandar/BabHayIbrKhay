"""Repeat noisy fan-beam reconstructions over many Poisson realizations: mean +- std of PSNR/SSIM,
and paired differences OQF - FFT."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from skimage.metrics import structural_similarity as ssim
from fanbeam import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
D, M, V, smax, n, T = 3.0, 256, 360, 1.2, 256, 20
g = (np.arange(n) + 0.5) / n * 2 - 1
X, Y = np.meshgrid(g, -g); fov = X**2 + Y**2 <= 1
s = -smax + (np.arange(M) + 0.5) * (2 * smax / M); ds = s[1] - s[0]
filters = {'FFT Ram-Lak': lambda R: ramlak_fft(R, ds)}
for m in (2, 3):
    F = oqf_filter_matrix(m, s, M); filters[f'OQF m={m}'] = (lambda F: (lambda R: R @ F.T))(F)
rng = np.random.default_rng(7)
res = {}
for pname, ell in PHANTOMS.items():
    ref = rasterize(ell, n); R0, _, beta = fan_projections(ell, D, M, V, smax); sc = 4.0 / R0.max()
    for I0 in (1e5, 2e4):
        vals = {f: {'PSNR': [], 'SSIM': []} for f in filters}
        for t in range(T):
            R = -np.log(np.maximum(rng.poisson(I0 * np.exp(-R0 * sc)), 1) / I0) / sc
            for f, fn in filters.items():
                img = fbp_fan(R, s, beta, D, n, fn); e = (img - ref)[fov]
                vals[f]['PSNR'].append(20 * np.log10(1 / np.sqrt(np.mean(e**2))))
                vals[f]['SSIM'].append(ssim(np.where(fov, img, 0), np.where(fov, ref, 0), data_range=1.0))
        key = f'{pname} | I0={I0:.0e}'; res[key] = {}
        for f in filters:
            p = np.array(vals[f]['PSNR']); q = np.array(vals[f]['SSIM'])
            dp = p - np.array(vals['FFT Ram-Lak']['PSNR']); dq = q - np.array(vals['FFT Ram-Lak']['SSIM'])
            res[key][f] = dict(PSNR_mean=p.mean(), PSNR_std=p.std(ddof=1), SSIM_mean=q.mean(), SSIM_std=q.std(ddof=1),
                               dPSNR_mean=dp.mean(), dPSNR_std=dp.std(ddof=1), dSSIM_mean=dq.mean(), dSSIM_std=dq.std(ddof=1),
                               PSNR_wins=int((dp > 0).sum()), SSIM_wins=int((dq > 0).sum()))
            print(key, f, {k: round(float(v), 4) for k, v in res[key][f].items()}, flush=True)
json.dump(dict(trials=T, results=res), open(os.path.join(OUT, 'fanbeam_noise_trials.json'), 'w'), indent=1, default=float)
