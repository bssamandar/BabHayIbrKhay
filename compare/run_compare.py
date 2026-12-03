import json, numpy as np, mpmath as mp
from methods import METHODS
mp.mp.dps = 30
TESTS = {
 'f1': ('cos(3x)+x e^{x/2}', lambda x: np.cos(3*x)+x*np.exp(x/2), lambda t: mp.cos(3*t)+t*mp.exp(t/2), []),
 'f2': ('1/(1+25x^2)', lambda x: 1/(1+25*x**2), lambda t: 1/(1+25*t**2), []),
 'f3': ('|x-0.4|^{5/2}', lambda x: np.abs(x-0.4)**2.5, lambda t: abs(t-mp.mpf('0.4'))**mp.mpf(2.5), [0.4]),
 'f4': ('sqrt((0.4^2-(x-0.5)^2)_+)', lambda x: np.sqrt(np.maximum(0.16-(x-0.5)**2,0)),
        lambda t: mp.sqrt(max(mp.mpf('0.16')-(t-mp.mpf('0.5'))**2,0)), [0.1, 0.9]),
}
OMS = [1.3, 10.3, 50.7]; NS = [16, 32, 64, 128]
res = {}
for fk, (lab, f, fm, br) in TESTS.items():
    for om in OMS:
        pts = sorted(set([0, 1] + br + list(np.linspace(0, 1, int(8 + 4 * om))[1:-1])))
        ex = complex(mp.quad(lambda t: mp.expj(2 * mp.pi * om * t) * fm(t), [mp.mpf(p) for p in pts]))
        for N in NS:
            x = np.arange(N + 1) / N; fx = f(x)
            for mk, M in METHODS.items():
                res.setdefault(fk, {}).setdefault(str(om), {}).setdefault(mk, {})[N] = float(abs(M(om, N) @ fx - ex))
        print(fk, om, {mk: '%.2e' % res[fk][str(om)][mk][32] for mk in METHODS}, flush=True)
json.dump(dict(tests={k: v[0] for k, v in TESTS.items()}, omegas=OMS, Ns=NS, err=res), open('compare_results.json', 'w'), indent=1)
