"""Fig. 3: FDK slices with PSNR / SSIM / Emax under every reconstruction, plus |error| maps."""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
d = np.load('results/conebeam_slices.npz'); ref = d['ref']; n = ref.shape[1]
g = (np.arange(n) + 0.5) / n * 2 - 1; X, Y = np.meshgrid(g, -g); fov = X**2 + Y**2 <= 1
names = [('FFT Ram-Lak', 'I0=2e+04__FFT_Ram-Lak'), ('OQF m=2', 'I0=2e+04__OQF_m=2'), ('OQF m=3', 'I0=2e+04__OQF_m=3')]
rows = [(0, 'z = 0'), (1, 'z = 0.25')]
fig, ax = plt.subplots(4, 4, figsize=(10, 11.2), dpi=170)
for r, (zi, zl) in enumerate(rows):
    a = ax[2 * r, 0]; a.imshow(ref[zi], cmap='gray', vmin=0, vmax=0.5); a.set_title(f'Phantom, {zl}', fontsize=10)
    ax[2 * r + 1, 0].axis('off')
    ax[2 * r + 1, 0].text(0.5, 0.5, f'|error| maps\n{zl}\n(scale 0 to 0.1)', ha='center', va='center', fontsize=9)
    vals = []
    for c, (lab, key) in enumerate(names, start=1):
        im = d[key][zi]; e = (im - ref[zi])[fov]
        psnr = 20 * np.log10(1 / np.sqrt(np.mean(e**2))); s = ssim(np.where(fov, im, 0), np.where(fov, ref[zi], 0), data_range=1.0)
        vals.append((psnr, s))
        a = ax[2 * r, c]; a.imshow(im, cmap='gray', vmin=0, vmax=0.5); a.set_title(f'{lab}, {zl}', fontsize=10)
        a.set_xlabel(f'PSNR {psnr:.2f} dB\nSSIM {s:.3f}   RMSE {np.sqrt(np.mean(e**2)):.4f}', fontsize=9)
        b = ax[2 * r + 1, c]; b.imshow(np.abs(im - ref[zi]) * fov, cmap='magma', vmin=0, vmax=0.1)
        b.set_xlabel(f'mean |error| {np.mean(np.abs(e)):.4f}', fontsize=9)
    best = int(np.argmax([v[0] for v in vals])) + 1
    ax[2 * r, best].xaxis.label.set_fontweight('bold')
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
fig.suptitle('Cone-beam FDK, 3D Shepp-Logan, Poisson noise $I_0=2\\cdot10^4$ (192x192 detector, 240 views)', fontsize=11)
fig.tight_layout(h_pad=1.6); fig.savefig('results/conebeam_slices_metrics.png'); print('ok')
