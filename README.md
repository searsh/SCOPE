# SCOPE

Python implementation of **SCOPE: Spectral Concentration by Distributionally Robust Joint Covariance–Precision Estimation** by Renjie Chen, Viet Anh Nguyen and Huifu Xu. See the [preprint](https://arxiv.org/abs/2511.14146).

The repository provides the four SCOPE estimators, the six experiments in Section 5 and the A/B experiment in the appendix of the revised manuscript. Each experiment runs from observations or a specified Gaussian model. Generated tables and figures are written to an ignored directory.

## Reproduce the experiments

Sections 5.1–5.4 and the A/B experiment generate their own data. To run these experiments, use Python 3.12–3.14 and execute the following commands from the repository root.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py 5.1 5.2 5.3 5.4
python run.py ab
~~~

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. The first run compiles the numerical kernels with Numba. No MATLAB, LaTeX installation or commercial optimization solver is required to run the experiments.

To use the package versions tested on Python 3.12, install with `python -m pip install -r requirements.txt -c constraints.txt`. Pass one or more section numbers or `ab` to run selected experiments. The command `python run.py ab` reproduces the appendix table for ten training experiments and 400 replications per sample size. The synthetic experiments use up to four workers by default. Use `--jobs 1` to run serially.

~~~sh
python run.py 5.2 5.3 --jobs 8
python -m unittest discover -s tests -v
~~~

The repository excludes the application datasets. Follow the [data instructions](data/README.md) to prepare the five images for Section 5.5 and the monthly returns for Section 5.6. Each application can run independently. By default the scripts read `data/`. Use `--data` for a different location.

~~~sh
python run.py 5.5
python run.py 5.6
~~~

Once both datasets are in place, `python run.py` reproduces all seven experiments. Use `--output` to specify a different output directory.

| Section | Script | Paper | Generated files in `outputs/` |
|---|---|---|---|
| 5.1 | [Radius validation](experiments/radius.py) | Figure 2 | Four log–log PDFs, fitted radii and regression coefficients |
| 5.2 | [Estimation error](experiments/estimation.py) | Table 4 | `table4.csv`, `table4.tex` |
| 5.3 | [Ill-conditioned populations](experiments/conditioning.py) | Figure 3 and Table 5 | `example1_kappa_pow2_compact.pdf`, `table5.csv`, `table5.tex` |
| 5.4 | [Radius sensitivity](experiments/sensitivity.py) | Figure 4 | `risk_rho_p30.pdf`, risk curves and intersection intervals |
| 5.5 | [Hyperspectral anomaly detection](experiments/hyperspectral.py) | Figure 5 and Table 6 | Scene and mask PDF, `table6.csv`, `table6.tex` |
| 5.6 | [Minimum variance portfolios](experiments/portfolio.py) | Table 7 | `table7.csv`, `table7.tex` |
| Appendix | [A/B tests](experiments/ab.py) | Table EC.1 | `table_ab.csv`, `table_ab.tex` |

The CSV files retain numerical precision. The LaTeX fragments contain tabular environments with the best entry in each comparison in bold. Comparisons use the unrounded means. Table 4 uses a dash where the joint risk is undefined. For wide tables, use `\resizebox{\linewidth}{!}{\input{outputs/table4.tex}}` with the graphicx package. See [input data](data/README.md) for the application datasets and [reproduction notes](PROTOCOL.md) for the experimental design, random streams and calibration rules.

## Estimate a covariance–precision pair

~~~python
import numpy as np
from scope import estimate, gaussian_target, plugin_radii

rng = np.random.default_rng(7)
x = rng.standard_normal((100, 20))  # independent rows, known zero mean
n = len(x)
nominal = x.T @ x / n
b = np.linalg.eigvalsh(nominal)
r = gaussian_target(b, n)
rho = plugin_radii(b, n, target=r)["W"]
cov, precision = estimate(nominal, rho=rho, tau=1 / r**2, method="W")
~~~

The shrinkage target is $I/\sqrt{\tau}$. The argument `rho` has the divergence units of Table 2, including squared Wasserstein distance for W. The returned matrices share an orthonormal eigenbasis.

| Key | Divergence | Nominal matrix |
|---|---|---|
| W | Wasserstein | Positive semidefinite for positive radius |
| KL | Kullback–Leibler | Positive definite |
| SS | Symmetrized Stein | Positive definite |
| WF | Weighted Frobenius | Positive definite |

The plug-in constants in Corollary 2 require a positive definite, nonspherical spectrum. To use W-SCOPE on a singular matrix, supply a positive radius directly or use [five-fold calibration](scope/validation.py) as in Section 5.2.

## Implementation and references

- [SCOPE](scope/estimators.py) solves the scalar optimality equations in the nominal eigenbasis. The implementation normalizes by the target scale, brackets the multiplier by doubling, and uses bisection. At saturation it returns the target.
- [LW-L, LW-NL and LW-Q](scope/benchmarks.py) follow [Ledoit and Wolf (2004)](https://doi.org/10.1016/S0047-259X(03)00096-4), [Ledoit and Wolf (2020)](https://doi.org/10.1214/19-AOS1921) including the null-space formula, and [quadratic inverse shrinkage](https://github.com/oledoit/covShrinkage/blob/main/QIS.m).
- [WISE and W-DRCOE](scope/validation.py) are implemented in covariance eigenvalue units. See the reference implementations of [Nguyen, Kuhn and Mohajerin Esfahani](https://github.com/nvietanh/wise) and [Yue, Rychener, Kuhn and Nguyen](https://github.com/yvesrychener/covariance_DRO).
