# -*- coding: utf-8 -*-
"""
j1j2_setup.py

J1-J2 Heisenberg model (spin 1/2) on an L x L square lattice, benchmark of OQKD (arXiv:2607.09476):
    H = J1 sum_<ij> S_i.S_j + J2 sum_<<ij>> S_i.S_j ,   J1 = 1, J2 = 0.5, L = 4 (16 qubits).
Choices not specified in that paper: periodic boundary conditions, sector S_z = 0 (dimension 12870 for L = 4),
Neel initial state (classical mean-field approximation).

build_j1j2_problem returns the same namespace as hubbard_setup.build_problem (H, v0, Ht, a, c, E_exact,
true_res, E_true, lam, c_id, prefix), so that all scripts work unchanged.
Pauli window: S_i.S_j = (XX + YY + ZZ)/4, hence lambda = sum_bonds 3|J|/4 and c_id = 0.
"""
from __future__ import annotations

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

import chebyshev as chebyshev_mod
import lanczos_true as lanczos_true_mod
from fourier_tools import build_rescaled_sparse_hamiltonian


def square_bonds(L: int, J1: float, J2: float, pbc: bool = True):
    """Bonds (i, j, J) between first and second neighbors of the L x L square lattice, site = x + L y."""
    bonds = set()
    def add(i, j, J):
        if i != j:
            bonds.add((min(i, j), max(i, j), J))
    for y in range(L):
        for x in range(L):
            i = x + L * y
            for dx, dy, J in ((1, 0, J1), (0, 1, J1), (1, 1, J2), (1, -1, J2)):
                xx, yy = x + dx, y + dy
                if pbc:
                    xx, yy = xx % L, yy % L
                elif not (0 <= xx < L and 0 <= yy < L):
                    continue
                add(i, xx + L * yy, J)
    return sorted(bonds)


def heisenberg_sz0(n_spins: int, bonds):
    """Heisenberg Hamiltonian in the sector S_z = 0 (bits equal to 1 = spin up), sparse matrix."""
    states = [sum(1 << k for k in c) for c in combinations(range(n_spins), n_spins // 2)]
    index = {s: i for i, s in enumerate(states)}
    rows, cols, vals = [], [], []
    diag = np.zeros(len(states))
    for k, s in enumerate(states):
        for (i, j, J) in bonds:
            bi, bj = (s >> i) & 1, (s >> j) & 1
            diag[k] += J / 4.0 if bi == bj else -J / 4.0
            if bi != bj:
                rows.append(index[s ^ (1 << i) ^ (1 << j)]); cols.append(k); vals.append(J / 2.0)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(len(states),) * 2) + sp.diags(diag)
    return H.tocsr().astype(np.complex128), states, index


def build_j1j2_problem(L: int = 4, J1: float = 1.0, J2: float = 0.5, pbc: bool = True,
                       initial_state: str = "neel", n_lanczos: int = 70, with_lanczos: bool = True,
                       verbose: bool = True, **_ignored) -> SimpleNamespace:
    n_spins = L * L
    bonds = square_bonds(L, J1, J2, pbc)
    if verbose:
        print(f"J1-J2 : {L}x{L} {'PBC' if pbc else 'OBC'}, J1={J1:g}, J2={J2:g}, {len(bonds)} liens, "
              f"initial state {initial_state}")
    H, states, index = heisenberg_sz0(n_spins, bonds)
    v0 = np.zeros(len(states), dtype=np.complex128)
    if initial_state == "neel":
        neel = sum(1 << (x + L * y) for y in range(L) for x in range(L) if (x + y) % 2 == 0)
        v0[index[neel]] = 1.0
    else:
        raise ValueError("initial_state must be 'neel'.")

    Ht_op, a, c, emin, emax = chebyshev_mod.make_rescaled_operator(H)
    Ht = build_rescaled_sparse_hamiltonian(H, a=a, c=c)
    E_exact = float(eigsh(H, k=1, which="SA", return_eigenvectors=False)[0])
    lam = sum(3.0 * abs(J) / 4.0 for (_, _, J) in bonds)

    P = SimpleNamespace(model="j1j2", L=L, J1=J1, J2=J2, pbc=pbc, initial_state=initial_state,
                        H=H, v0=v0, Ht_op=Ht_op, Ht=Ht, a=a, c=c, emin=emin, emax=emax, E_exact=E_exact,
                        c_id=0.0, lam=lam, n_lanczos=n_lanczos,
                        prefix=f"J1J2_L{L}_J2{J2:g}_{'pbc' if pbc else 'obc'}_{initial_state}")
    if with_lanczos:
        P.true_res = lanczos_true_mod.true_lanczos(Ht_op, v0, n_lanczos)
        P.E_true = np.asarray(lanczos_true_mod.tridiag_ground_energies(
            P.true_res["alphas"], P.true_res["betas"], a, c), dtype=float)
    if verbose:
        print(f"  dim={H.shape[0]}, E0={E_exact:+.10f}, tight window a={a:.4f}, c={c:+.4f} ; "
              f"Pauli lambda={lam:g}, c_id=0")
    return P
