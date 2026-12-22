# -*- coding: utf-8 -*-
"""
hubbard_setup.py

Common setup of the figure scripts, built on the basic modules:
  hamiltonians_hubbard.generate_fock_states / H_mat     -> H (open chain, half filling)
  chebyshev.make_rescaled_operator                      -> Ht = (H - c)/a, tight window
  fourier_tools.build_rescaled_sparse_hamiltonian       -> Ht as a sparse matrix (for expm_multiply)
  lanczos_true.true_lanczos / tridiag_ground_energies   -> exact Lanczos = ideal OQKD energies

build_problem(...) returns a SimpleNamespace with:
  H, v0, Ht_op, Ht, a, c, emin, emax, E_exact,
  true_res, E_true        (only if with_lanczos=True)
  c_id, lam               qubitization window (H - c_id)/lam, the realistic OQKD normalization
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse.linalg import eigsh

from fourier_tools import build_rescaled_sparse_hamiltonian

SCRIPT_DIR = Path(__file__).resolve().parent


def _import_local_module(module_name: str, fallback_filenames: list[str]):
    try:
        return __import__(module_name)
    except ModuleNotFoundError:
        pass
    for filename in fallback_filenames:
        path = SCRIPT_DIR / filename
        if path.exists():
            spec = importlib.util.spec_from_file_location(module_name, str(path))
            module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(module)
            return module
    raise ModuleNotFoundError(f"Could not import {module_name}; tried {fallback_filenames} in {SCRIPT_DIR}")


chebyshev_mod = _import_local_module("chebyshev", ["chebyshev.py", "chebyshev(2).py", "chebyshev(1).py"])
lanczos_true_mod = _import_local_module("lanczos_true", ["lanczos_true.py", "lanczos_true(2).py", "lanczos_true(1).py"])
hubbard_mod = _import_local_module("hamiltonians_hubbard", ["hamiltonians_hubbard.py"])


def pauli_window(N: int, t: float, U: float, eps: float) -> tuple[float, float]:
    """
    Qubitization window (Jordan-Wigner, open chain): identity term c_id and 1-norm lambda.
      hopping   : (t/2)(XX+YY) per bond and per spin          -> 2 |t| (N-1)
      U n_up n_dn = U/4 (1 - Z_up - Z_dn + Z_up Z_dn)          -> N |U|/4 (ZZ terms)
      eps n       = eps/2 (1 - Z)                               -> Z terms: |U/4 + eps/2| per spin and per site
    To be replaced if another Pauli decomposition is used.
    """
    lam = 2 * abs(t) * (N - 1) + N * abs(U) / 4 + 2 * N * abs(U / 4 + eps / 2)
    return N * U / 4 + N * eps, lam


def _alternating_state(N: int) -> int:
    up = sum(1 << i for i in range(0, N, 2))
    dn = sum(1 << i for i in range(1, N, 2))
    return up + (dn << N)


def build_problem(N_sites: int = 10, U: float = 4.0, t_hop: float = 1.0, eps: float | None = None,
                  initial_state: str = "alternating", seed: int = 88, n_lanczos: int = 70,
                  with_lanczos: bool = True, verbose: bool = True) -> SimpleNamespace:
    eps = -U / 2.0 if eps is None else eps
    N_up = N_down = N_sites // 2
    if verbose:
        print(f"Hubbard : N={N_sites}, U={U:g}, t={t_hop:g}, eps={eps:g}, initial state {initial_state}")
    config = hubbard_mod.generate_fock_states(N_sites, N_up, N_down)
    H = hubbard_mod.H_mat(config=config, t=t_hop, eps=eps, U=U, N=N_sites).tocsr().astype(np.complex128)

    v0 = np.zeros(len(config), dtype=np.complex128)
    if initial_state == "alternating":
        v0[{s: i for i, s in enumerate(config)}[_alternating_state(N_sites)]] = 1.0
    elif initial_state == "random":
        rng = np.random.default_rng(seed)
        v0 = rng.normal(size=len(config)) + 1j * rng.normal(size=len(config))
        v0 /= np.linalg.norm(v0)
    else:
        raise ValueError("initial_state must be 'alternating' or 'random'.")

    Ht_op, a, c, emin, emax = chebyshev_mod.make_rescaled_operator(H)
    Ht = build_rescaled_sparse_hamiltonian(H, a=a, c=c)
    E_exact = float(eigsh(H, k=1, which="SA", return_eigenvectors=False)[0])
    c_id, lam = pauli_window(N_sites, t_hop, U, eps)

    P = SimpleNamespace(N_sites=N_sites, U=U, t_hop=t_hop, eps=eps, initial_state=initial_state,
                        H=H, v0=v0, Ht_op=Ht_op, Ht=Ht, a=a, c=c, emin=emin, emax=emax, E_exact=E_exact,
                        c_id=c_id, lam=lam, n_lanczos=n_lanczos,
                        prefix=f"N{N_sites}_U{U:g}_{initial_state}")

    if with_lanczos:
        P.true_res = lanczos_true_mod.true_lanczos(Ht_op, v0, n_lanczos)
        P.E_true = np.asarray(lanczos_true_mod.tridiag_ground_energies(
            P.true_res["alphas"], P.true_res["betas"], a, c), dtype=float)

    if verbose:
        print(f"  dim={H.shape[0]}, E0={E_exact:+.10f}, tight window a={a:.4f}, c={c:+.4f} ; "
              f"qubitization lambda={lam:g}, c_id={c_id:+g}")
    return P
