# Optimal quadrature formulas for Fourier integrals in $W_2^{(m,m-1)}$ and CT reconstruction

Code accompanying the article

> S. Babaev, A. Hayotov, S. Ibragimov, U. Khayriev,
> *Optimal quadrature formulas for Fourier integrals in the Hilbert space $W_2^{(m,m-1)}$: explicit coefficients, error bounds and application to fan-beam and cone-beam CT* (submitted).

The quadrature formula is

$$\int_0^1 e^{2\pi i\omega x}\varphi(x)\,dx\approx\sum_{\beta=0}^N C_\beta\,\varphi(h\beta),\qquad h=1/N,$$

with weights that are optimal in the sense of Sard in $W_2^{(m,m-1)}(0,1)$, $m=1,2,3$.

## Contents

| Folder | What it does | Paper |
|---|---|---|
| `verification/` | Direct 40–90-digit solution of the optimality system and comparison with the closed-form weights (`gt.py`, `closed.py`, `final.py`, `numcheck.py`); exact norm of the error functional and its asymptotics (`normcf2.py`, `rich.py`, `asym2.py`, `asym3.py`, `rem2.py`, `rem3.py`) | Sections 4–7 |
| `compare/` | Comparison with trapezoidal, Simpson, Filon-trapezoidal, Filon–Simpson and cubic-spline Filon rules on four test functions | Section 8, Fig. 1, Table 3 |
| `ct/oqf_weights.py` | Weights for $m=1,2,3$: closed form; robust version with the few scalars in 40-digit arithmetic and the $N+1$ weights in double precision (relative error $\le 1.3\cdot10^{-13}$) | – |
| `ct/fanbeam.py`, `ct/run_*.py` | Fan-beam FBP with the OQF filter matrix vs FFT Ram–Lak: single runs, 20 Poisson noise realisations, apodized FFT baselines, fine-grid evaluation | Section 9 |
| `ct/eff_filter.py` | Effective frequency response $|\omega|K_{\omega,m}/h$ vs the response measured from the filter matrices | Fig. 2 |
| `ct/conebeam.py`, `ct/run_conebeam.py`, `ct/fig_cone_metrics.py` | Cone-beam FDK with row-wise OQF filtering (3D Shepp–Logan, 128³); figure with PSNR/SSIM/RMSE under each slice | Table 5, Fig. 3 |

`ct/results/` and `compare/` contain the JSON outputs and figures used in the paper. Large image archives (`*.npz`) are not stored; rerun the scripts to produce them.

## Usage

```bash
pip install -r requirements.txt
cd compare && python run_compare.py && python fig_compare.py
cd ../ct && python run_fanbeam.py && python run_noise_trials.py && python run_apod.py
python run_conebeam.py && python eff_filter.py
cd ../verification && python final.py && python numcheck.py
```

Run each script from its own folder. Runtimes on a laptop: verification and comparison take a few minutes, `run_noise_trials.py` about 10 minutes, `run_conebeam.py` about 3 minutes.

## License

MIT, see `LICENSE`.
