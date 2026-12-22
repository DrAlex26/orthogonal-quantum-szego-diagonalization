# -*- coding: utf-8 -*-
"""
models.py: choice of the benchmark for all scripts.

    from models import build_model, model_from_argv
    MODEL_NAME = model_from_argv()          # "hubbard" (default) or "j1j2": python main_xxx.py j1j2
    P = build_model(MODEL_NAME, n_lanczos=70)

  hubbard : Hubbard chain, U = 4, t = 1, half filling, Neel state
  j1j2    : periodic J1-J2 Heisenberg model, J1 = 1, J2 = 0.5, S_z = 0, Neel state
Sizes (environment variable UL_SIZE):
  UL_SIZE=large (default): Hubbard N = 14 (or 12 if the cache of 14 is missing), J1-J2 4x6, through the equivalent
                           spectral measure of large_models.py (H diagonal on ~1200 nodes, results_large/)
  UL_SIZE=small          : Hubbard N = 10 and J1-J2 4x4 in the full space (hubbard_setup.py, j1j2_setup.py)
Figures and caches carry the suffix of the model (prefix of the problem; FIGURE_SUFFIX for the figures).
"""
from __future__ import annotations

import os
import sys

from hubbard_setup import build_problem
from j1j2_setup import build_j1j2_problem

MODELS = {
    "hubbard": dict(N_sites=10, U=4.0, t_hop=1.0, initial_state="alternating"),
    "j1j2": dict(L=4, J1=1.0, J2=0.5, pbc=True, initial_state="neel"),
}
FIGURE_SUFFIX = {"hubbard": "", "j1j2": "_j1j2"}
# depth of the unitary Lanczos recursion (caches results_unitary/..._n{UNITARY_DEPTH}.npz): J1-J2 converges around
# n ~ 35; beyond, the effective Krylov space is exhausted and ghost Ritz values appear
UNITARY_DEPTH = {"hubbard": 140, "j1j2": 50}
if os.environ.get("UL_SIZE", "large") == "large":           # large sizes (Hubbard 14, J1-J2 4x6)
    UNITARY_DEPTH = {"hubbard": 260, "j1j2": 160}


def model_from_argv(default: str = "hubbard") -> str:
    name = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in MODELS else default
    return name


LARGE = {"hubbard": ("N14_U4_alternating", "N12_U4_alternating"), "j1j2": ("J1J2_L4x6_J20.5_pbc_neel",)}
SIZE = os.environ.get("UL_SIZE", "large")


def build_model(name: str = "hubbard", **kw):
    if SIZE == "large":
        import large_models as lm
        for prefix in LARGE[name]:
            if (lm.RESULTS / f"{prefix}.npz").exists():
                return lm.surrogate_problem(prefix, with_lanczos=kw.get("with_lanczos", True),
                                            n_lanczos=kw.get("n_lanczos", 70), verbose=kw.get("verbose", True))
        raise FileNotFoundError(f"no equivalent measure for {name} in {lm.RESULTS}: run large_models")
    params = {**MODELS[name], **kw}
    return build_problem(**params) if name == "hubbard" else build_j1j2_problem(**params)
