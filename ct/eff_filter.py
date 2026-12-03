"""Effective frequency response of the OQF filter: |nu| * K_{omega,m}/h (lattice form), vs measured row response."""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
M = 256; N = M - 1; h = 1 / N
def Kh(m, x):                      # x = nu/Omega in (0,1];  kappa h = pi x
    kh = np.pi * x; kap = kh / h; j = np.arange(-4000, 4001)
    phi = lambda k: 1 / (k ** (2 * m - 2) * (1 + k ** 2))
    kj = kap[:, None] + 2 * np.pi * j[None, :] / h
    return phi(kap) / phi(kj).sum(1)
x = np.linspace(0.005, 1, 400); out = {}
for m in (1, 2, 3): out[m] = Kh(m, x); print(m, 'at Nyquist', Kh(m, np.array([1.0]))[0], 'at 0.5', Kh(m, np.array([0.5]))[0])
print('sinc^2 Nyquist', 4 / np.pi**2, ' 48/pi^4', 48 / np.pi**4, ' 480/pi^6', 480 / np.pi**6)
r = json.load(open('results/oqf_freq_response.json'))
fig, a = plt.subplots(figsize=(6, 3.6), dpi=200)
a.plot(x, np.ones_like(x), color='#257de0', lw=2, label='Ram-Lak (ideal ramp)')
a.plot(x, np.sinc(x / 2), color='#888888', lw=1.5, ls='--', label='Shepp-Logan window')
a.plot(x, np.sinc(x / 2) ** 2, color='#888888', lw=1.5, ls=':', label=r'sinc$^2$ (linear spline, [KHB26])')
for m, c in [(2, '#00b894'), (3, '#f2a600')]:
    f = np.array(r[f'OQF m={m}']['f']); H = np.array(r[f'OQF m={m}']['H']); s = f > 0.01
    a.plot(f[s], H[s] / f[s], color=c, lw=3, alpha=.35)
    a.plot(x, out[m], color=c, lw=1.4, label=f'OQF m={m}: $K_{{\\omega,{m}}}/h$ (thick: measured)')
a.set_xlabel(r'$\omega/\Omega$ ($\Omega$ = Nyquist frequency)'); a.set_ylabel(r'$H(\omega)/|\omega|$')
a.set_ylim(0, 1.08); a.set_xlim(0, 1); a.legend(fontsize=7, frameon=False, loc='lower left')
a.spines[['top', 'right']].set_visible(False); a.grid(alpha=.25)
fig.tight_layout(); fig.savefig('results/oqf_freq_response.png'); print('ok')
