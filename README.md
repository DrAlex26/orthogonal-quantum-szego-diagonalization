# Orthogonal quantum Szegő diagonalization (OQSD)

Code and data for the paper

> A. Perrin, J. Messud, S. Burdin and M. Saubanère,
> *Orthogonal quantum Krylov diagonalization with time evolution and its relation to quantum phase estimation*
> [arXiv:2612.37649](https://arxiv.org/abs/2612.37649) (2026); source in [`paper/`](paper/).

The paper introduces orthogonal quantum Szegő diagonalization (OQSD): an orthogonal quantum Krylov (Lanczos)
recursion with controlled time evolution `U = exp(-i τ H̃)` as its only quantum operation. The Krylov vectors |q_n⟩ = Q_n(U)|Φ₀⟩ are the Arnoldi vectors of `U`. They
obey the two-term Szegő recursion, which is fixed by one complex expectation value per step,
m_n = ⟨q_n|U|q_n⟩. The code simulates OQSD, compares it with OQKD (Lanczos on H̃ with a block encoding),
and compares it with real-time QKD (thresholded Krylov diagonalization from the moments ⟨Φ₀|U^k|Φ₀⟩ of the same
propagator). In the code and in the caches, OQSD is called the Szegő or unitary Lanczos recursion, and real-time QKD
the moment method; the figures use the names of the paper.

All results are noiseless classical simulations, except the statistical-noise study of Fig. 11.

---

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests          # identities and bounds of the paper on a random measure (< 1 s)
./make_figures.sh               # all figures and Table I from the caches (5 to 10 min)
```

Python ≥ 3.10. Run every script from the repository root: the modules import each other by name.

```python
import numpy as np
from models import build_model
from unitary_lanczos import make_U_operator, run_unitary_lanczos, ritz_ground_energies, Lambda_unitary

P = build_model("j1j2")                                 # J1-J2 4x6, Néel state (equivalent spectral measure)
tau = 0.9 * np.pi                                       # filling fraction eta = 0.9
a = run_unitary_lanczos(make_U_operator(P.Ht, tau), P.v0, 60)["a"][0]   # Verblunsky coefficients a_n
E = ritz_ground_energies(a, tau, P.a, P.c)              # Ritz estimate E_n of the ground-state energy
Lam = Lambda_unitary(a, "l1")                           # normalization Lambda_n = sum_k |c_nk|
print(abs(E[-1] - P.E_exact), Lam[-1])
```

---

## Reproducing the paper

Each figure script reads its caches in `results_*/`. It writes `<name>.pdf` (article size) and `<name>.png` next to
itself, and prints the numbers it uses. The model is given as an argument: `hubbard` (default) or `j1j2`. Times are
measured from the provided caches on one core.

| Paper | Script | Output | Time |
|---|---|---|---|
| Fig. 1 | `paper/schematics/fig_circle.tex` (TikZ) | `fig_circle.pdf` | — |
| Fig. 2 | `hybrid_qpe.py` (both models; `hybrid_qpe.py [model]` prints the detailed tables) | `hybrid_gain`; optimal n and gain printed | 15 s |
| Fig. 3 | `main_unitary_lanczos.py [model]` | `unitary_lanczos[_j1j2]` | 80 s / 15 s |
| Fig. 4, Table I | `fig_moments_noiseless.py` | `moments_threshold` (and `moments_shots`, the same comparison at η = 0.9); Table I printed | 2 s |
| Fig. 5 | `UL_ETA=0.99 fig5_eta.py [model] rec\|double\|ext`, then `UL_ETA=0.99 fig5_eta.py figure` | `moments_shots_eta099` | rec, double: minutes; ext (flint): about 15 min (Hubbard) and 3 min (J1–J2) per weight, cached in `results_eta0.99/` |
| Fig. 6 | `paper/schematics/fig_gqsp.tex` (TikZ) | `fig_gqsp.pdf` | — |
| Fig. 7 | `main_condition_numbers.py [model]` | `condition_numbers[_j1j2]` | 2 s |
| Fig. 10 | `gamma_vs_eta.py` | `gamma_vs_eta` | 3 min |
| Fig. 11 | `main_noise.py [model]` | `noise[_j1j2]` | 2 s |
| Fig. 12 | `lambda_vs_w0.py` | `lambda_vs_w0` | 2 s |
| Figs. 8, 9 (Appendices D, E) | `window_and_eta.py` (both models) | `window_estimation`, `readout_eta099` (and `convergence_eta`, not in the paper); phase 2 with the window of Sec. V (estimated window kept in the cache); phase-1 cost printed | minutes, then cached in `results_window/` |

`./make_figures.sh` runs all of them and writes the logs to `logs/`. `./make_figures.sh --copy` also copies the PDFs
into `paper/`. Starting from the provided caches, the regenerated figures are those of the paper, up to
rounding noise on the converged part of the curves of Fig. 3.
Font sizes and method names of all figures are set in `article_plot_tools.py` (`article_rc`, `FS_LEGEND`, `FS_NOTE`,
`OQSD`, `RTQKD`).

### Numbers quoted in the text without a figure

| Script | What it checks |
|---|---|
| `claims_check.py` | (1) sampling cost of the estimator of a_n, Eq. (9), and of an alternative from ⟨Φ₀|U|q_n⟩ (not in the paper); (2) cost of OQKD with a loose (Pauli 1-norm) window; (3) OQKD against thresholded Chebyshev moments; (4) number of steps relative to OQKD; (5) choice of the safety factor f = 100 in Eq. (27); (6) failure of a stability-based stopping rule at small weight |
| `text_numbers.py` | steps where E_n falls below E₀ before convergence; ℓ¹ norm versus maximum on the circle; attained accuracy at fixed noise as a function of w₀; noise-corrected cost of OQKD and the Szegő recursion at η = 0.9 |
| `ritz_preparation.py [model]` | "Preparing the ground state": fidelity F, Λ_r² and G = F/(w₀Λ_r²) of the Ritz vector (recursion, moments with or without threshold, restarted recursion) |
| `analysis_eta_window.py [model]` | "Spectral window": start from the Pauli window, estimate the edges in about twenty steps, restart |
| `noise_paraortho.py [model]` | unitary (paraorthogonal) truncation under noise (10–30 min) |
| `depth_ext_check.py [model]` | column δ = 10⁻¹⁴ of Table I checked in extended precision |
| `demo_gqsp_unitary_lanczos.py` | Appendix A: full GQSP circuit for a Krylov vector of OQSD (Hubbard N = 8) |

---

## Repository layout

The repository is flat: library modules and scripts sit side by side.

**Core library**

| Module | Content |
|---|---|
| `unitary_lanczos.py` | Szegő recursion: `make_U_operator`, `run_unitary_lanczos` (closed loop, optional noise on m_n), `hessenberg_from_verblunsky` (Eq. 8), `ritz_ground_energies` (Eq. 11), `pinned_unitary_nodes` / `pinned_ground_energies` (unitary truncation with one node fixed at z = −1, Appendix E), `verblunsky_polynomials`, `Lambda_unitary` |
| `lanczos_true.py` | exact Hermitian Lanczos (reference = ideal OQKD): `true_lanczos`, `tridiag_ground_energies` |
| `lanczos_costs.py` | OQKD normalizations `Lambda_oqkd`, cost model `shots_vs_accuracy` (Eq. 12), power-law fits |
| `noisy_lanczos.py` | OQKD in closed loop with Gaussian noise on ⟨H̃⟩ and ⟨H̃²⟩ |
| `moments_threshold_core.py` | moments of `U`, matrices S and M, thresholded generalized eigenproblem (double precision) |
| `moments_extended.py` | the same in extended precision (python-flint) |
| `gqsp_tools.py` | GQSP on `U`: complementary polynomial, angles, circuit, maximum on the circle |
| `chebyshev.py`, `fourier_tools.py` | rescaling H̃ = (H − c)/Ω, Chebyshev algebra, application of a Chebyshev series to a state (used for `U` itself) |

**Models and protocol**

| Module | Content |
|---|---|
| `models.py` | `build_model("hubbard" \| "j1j2")`, model from the command line, depths and file suffixes per model |
| `large_models.py` | Hubbard 14 sites and J1–J2 4×6: ground state, w₀ and spectral edges in the full space, Gauss quadrature of the rest of the measure (see below) |
| `hubbard_setup.py`, `hamiltonians_hubbard.py`, `j1j2_setup.py` | Hamiltonians in the full Hilbert space (also used for small sizes, `UL_SIZE=small`) |
| `protocol.py`, `spectral_surrogate.py` | η = 0.9, initial states Φ₀(w₀) = √w₀ \|E₀⟩ + √(1−w₀) \|R⟩ and their spectral measures |
| `article_plot_tools.py` | figure style (RevTeX column width) and markers of reference weights |

**Data-producing scripts** (long; their outputs are the provided caches)

| Script | Produces | Time without cache |
|---|---|---|
| `large_models.py` | `results_large/`: equivalent spectral measures | 40 min (Hubbard), 20 min (J1–J2) |
| `main_unitary_lanczos.py`, `main_noise.py` | `results_unitary/`, `results_noise/` | minutes |
| `w0_asymptotics.py`, `overlap_scaling.py` | recursions at variable weight (`results_w0asym/*_rec_*`, `results_overlap/`) | tens of minutes |
| `depth_matched.py`, `fig_noiseless_fixed_delta.py` | thresholded moments in double precision at all dimensions (`results_w0asym/`) | tens of minutes |
| `fixed_delta_ext.py [model]` | thresholded moments in extended precision, δ = 10⁻¹⁰ … 10⁻²⁰ | 3 h (J1–J2), 6 h (Hubbard) |
| `floor_vs_w0.py [model] --compute`, `floor_moments_dfacs.py [model]` | noisy simulations at fixed σ (`results_floor/`) | several hours |

`fig_noiseless_fixed_delta.py`, `w0_asymptotics.py` and `depth_matched.py` are also imported as modules by
`fig_moments_noiseless.py`, `claims_check.py` and `depth_ext_check.py`. Deleting a cache file forces its
recomputation.

**Other folders**

- `paper/`: LaTeX source, bibliography and figures of the paper (`pdflatex`, `bibtex unitary_lanczos_PRA`, `pdflatex` ×2).
- `tests/`: fast checks of Eqs. (7)–(9), (13)–(21) and of the unitary truncation of Appendix E on a random spectral measure.
- `results_*/`: caches (`.npz`, 15 MB in total).

---

## Models

Both benchmarks start from the Néel state:

- `hubbard`: 1D Hubbard chain, N = 14 sites, open boundaries, t = 1, U = 4, half filling, S_z = 0 (dimension 1.2 × 10⁷);
- `j1j2`: J1–J2 Heisenberg model on a periodic 4×6 lattice, J1 = 1, J2 = 0.5, S_z = 0 (dimension 2.7 × 10⁶).

Every method studied depends on H and Φ₀ only through the spectral measure of Φ₀. `large_models.py` computes the
ground state, its weight w₀ and the spectral edges in the full space. It represents the rest of the measure by a
Gauss quadrature with 1200 nodes, from 1200 Lanczos steps on the component |R⟩ of the Néel state orthogonal to the
ground state. The simulations then run on a diagonal Hamiltonian with 1201 levels, which reproduces the first 2400
Chebyshev moments to 10⁻¹². `UL_SIZE=small` switches to full-space simulations of smaller systems (Hubbard N = 10,
J1–J2 4×4).

The window is centered on the spectrum and 0.5 % wider than it (`SAFETY = 1.005` in `large_models.py`).

---

## Conventions

| Paper | Code |
|---|---|
| H̃ = (H − c)/Ω, spectrum in [−1, 1] | `P.Ht`; Ω is `P.a`, c is `P.c` |
| U = exp(−iτH̃), τ = ηπ | `make_U_operator(P.Ht, tau)` (exact Chebyshev series) |
| ρ_n q_{n+1} = U q_n − ā_n q_n^\*, ρ_n q_{n+1}^\* = q_n^\* − a_n U q_n | `run_unitary_lanczos` |
| m_n = ⟨q_n\|U\|q_n⟩ = −ā_n a_{n−1}, a_{−1} = −1 | `run_unitary_lanczos(...)["m"]`, `["a"]` |
| E_n = c − (Ω/τ) max_j arg z_j⁽ⁿ⁾ over the Ritz values | `ritz_ground_energies` |
| Λ_n = Σ_k \|c_nk\| (success probability 1/Λ_n²) | `Lambda_unitary(a, "l1")` |
| OQKD: α_n = ⟨H̃⟩_n, β²_{n+1} = ⟨H̃²⟩_n − α_n² − β_n² | `true_lanczos` (`betas[0] = 0`) |
| N_shots = σ⁻² Σ_{n<D_ε} Λ_n², σ = ετ/Ω (OQSD), ε/Ω (OQKD) | `shots_vs_accuracy` |

Energies are in units of the hopping t (Hubbard) or of J1 (J1–J2).

---

## Notes

- Environment variables: `UL_SIZE` (`large`, default, or `small`); `OPENBLAS_NUM_THREADS=1` is recommended when
  several scripts run in parallel.
- License: the code and the cached data (`results_*/`) are distributed under the [BSD 3-Clause License](LICENSE).
  The manuscript and its figures (`paper/`) are not covered by this license; all rights reserved by the authors.
- How to cite: see [`CITATION.cff`](CITATION.cff), or use

  ```bibtex
  @misc{Perrin2026OQSD,
    author        = {Perrin, Alexandre and Messud, J{\'e}r{\'e}mie and Burdin, S{\'e}bastien and Sauban{\`e}re, Matthieu},
    title         = {Orthogonal quantum {Krylov} diagonalization with time evolution and its relation to quantum phase estimation},
    year          = {2026},
    eprint        = {2612.37649},
    archivePrefix = {arXiv},
    primaryClass  = {quant-ph}
  }
  ```
