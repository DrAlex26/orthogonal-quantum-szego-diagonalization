# -*- coding: utf-8 -*-
"""
large_models.py: large models (Hubbard 12-14 sites, rectangular J1-J2) and their equivalent spectral measure.

Constructors (real arithmetic):
  hubbard_operator(N, U, t)   open chain, half filling, S_z = 0; H acts on X[a, b] (a: up configuration, b: down
                              configuration) as  T X + X T^T + (U D + eps N) * X, with T the hopping of one species
                              (same convention as hamiltonians_hubbard.H_mat: weight +t, no fermionic sign for
                              neighboring sites of an open chain, order up then down).
  j1j2_operator(Lx, Ly, ...)  J1-J2 Heisenberg model on a periodic Lx x Ly lattice, sector S_z = 0, real sparse.

Equivalent spectral measure (build_surrogate): ground state g and first excited state (eigsh), edges of the spectrum,
weight of the Neel state w = |<g|Neel>|^2, rest state R = (Neel - <g|Neel> g)/||.||, then Gauss quadrature of the
measure of R by K Lanczos steps (g projected out at each step, local reorthogonalization only; the quadrature stays
valid in finite precision, see the validation with the Chebyshev moments). The measure of the Neel state is
w delta(x0) + (1-w) mu_R.

Cache: results_large/{prefix}.npz; surrogate_problem(name) turns it into an object P compatible with all scripts
(H, Ht, Ht_op, v0, a, c, E_exact, ...), where H is diagonal on the nodes of the quadrature.
"""
from __future__ import annotations

import time
from itertools import combinations
from math import comb
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh_tridiagonal
from scipy.sparse.linalg import LinearOperator, eigsh

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS = SCRIPT_DIR / "results_large"
SAFETY = 1.005                                   # same margin as chebyshev.make_rescaled_operator


# =============================================================================
# Hubbard: Kronecker product
# =============================================================================
def _configs(N, n):
    return np.array(sorted(sum(1 << k for k in c) for c in combinations(range(N), n)), dtype=np.int64)


def _hop_matrix(conf, N, t):
    idx = {int(s): i for i, s in enumerate(conf)}
    rows, cols = [], []
    for i, s in enumerate(conf):
        s = int(s)
        for b in range(N - 1):
            if ((s >> b) & 1) != ((s >> (b + 1)) & 1):
                rows.append(idx[s ^ (1 << b) ^ (1 << (b + 1))]); cols.append(i)
    return sp.csr_matrix((np.full(len(rows), t), (rows, cols)), shape=(conf.size,) * 2)


def hubbard_operator(N=14, U=4.0, t=1.0, eps=None):
    eps = -U / 2.0 if eps is None else eps
    conf = _configs(N, N // 2)
    m = conf.size
    T = _hop_matrix(conf, N, t)
    pop = np.vectorize(lambda v: bin(int(v)).count("1"))
    D = pop(conf[:, None] & conf[None, :]).astype(np.float64)
    diag = U * D + eps * N
    TT = T.T.tocsr()

    def mv(x):
        X = np.asarray(x).reshape(m, m)
        Y = T @ X + (TT @ X.T).T + diag * X
        return Y.reshape(-1)
    op = LinearOperator((m * m, m * m), matvec=mv, rmatvec=mv, dtype=np.float64)
    neel_up = sum(1 << i for i in range(0, N, 2)); neel_dn = sum(1 << i for i in range(1, N, 2))
    v0 = np.zeros(m * m); v0[np.searchsorted(conf, neel_up) * m + np.searchsorted(conf, neel_dn)] = 1.0
    lam = 2 * abs(t) * (N - 1) + N * abs(U) / 4 + 2 * N * abs(U / 4 + eps / 2)   # pauli_window of hubbard_setup
    c_id = N * U / 4 + N * eps
    return op, v0, dict(model="hubbard", N_sites=N, U=U, t_hop=t, eps=eps, dim=m * m, lam=lam, c_id=c_id,
                        prefix=f"N{N}_U{U:g}_alternating")


# =============================================================================
# rectangular J1-J2
# =============================================================================
def rect_bonds(Lx, Ly, J1, J2):
    bonds = set()
    for y in range(Ly):
        for x in range(Lx):
            i = x + Lx * y
            for dx, dy, J in ((1, 0, J1), (0, 1, J1), (1, 1, J2), (1, -1, J2)):
                j = (x + dx) % Lx + Lx * ((y + dy) % Ly)
                if i != j:
                    bonds.add((min(i, j), max(i, j), J))
    return sorted(bonds)


def j1j2_operator(Lx=4, Ly=6, J1=1.0, J2=0.5):
    n = Lx * Ly
    bonds = rect_bonds(Lx, Ly, J1, J2)
    states = np.array(sorted(sum(1 << k for k in c) for c in combinations(range(n), n // 2)), dtype=np.int64)
    dim = states.size
    diag = np.zeros(dim)
    rows, cols, vals = [], [], []
    for (i, j, J) in bonds:
        bi, bj = (states >> i) & 1, (states >> j) & 1
        same = bi == bj
        diag += np.where(same, J / 4.0, -J / 4.0)
        k = np.flatnonzero(~same)
        rows.append(np.searchsorted(states, states[k] ^ ((1 << i) | (1 << j))).astype(np.int32))
        cols.append(k.astype(np.int32)); vals.append(np.full(k.size, J / 2.0))
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim)) + sp.diags(diag)
    H = H.tocsr()
    neel = sum(1 << (x + Lx * y) for y in range(Ly) for x in range(Lx) if (x + y) % 2 == 0)
    v0 = np.zeros(dim); v0[np.searchsorted(states, neel)] = 1.0
    lam = sum(3.0 * abs(J) / 4.0 for (_, _, J) in bonds)
    tag = f"L{Lx}" if Lx == Ly else f"L{Lx}x{Ly}"
    return H, v0, dict(model="j1j2", Lx=Lx, Ly=Ly, J1=J1, J2=J2, dim=dim, lam=lam, c_id=0.0, n_bonds=len(bonds),
                       prefix=f"J1J2_{tag}_J2{J2:g}_pbc_neel")


# =============================================================================
# Equivalent spectral measure
# =============================================================================
def lanczos_gauss(Hop, v, K, g=None, a=1.0, c=0.0):
    """Gauss quadrature of the measure of v for Ht = (H - c)/a: K Lanczos steps (g projected out at each step)."""
    alpha, beta = [], []
    q_prev = np.zeros_like(v); q = v / np.linalg.norm(v); b = 0.0
    for j in range(K):
        w = (Hop @ q - c * q) / a
        al = float(q @ w)
        w = w - al * q - b * q_prev
        w -= q * (q @ w); w -= q_prev * (q_prev @ w)             # local reorthogonalization
        if g is not None:
            w -= g * (g @ w)
        alpha.append(al)
        b = float(np.linalg.norm(w))
        if b < 1e-12 or j == K - 1:
            break
        beta.append(b)
        q_prev, q = q, w / b
    theta, Z = eigh_tridiagonal(np.array(alpha), np.array(beta[: len(alpha) - 1]))
    return theta, Z[0] ** 2, np.array(alpha), np.array(beta)


def chebyshev_moments(Hop, v, M, a, c):
    """mu_m = <v|T_m(Ht)|v>, m < M, by the Chebyshev recursion (M/2 products)."""
    mu = np.zeros(M)
    t0 = v.copy(); t1 = (Hop @ v - c * v) / a
    mu[0] = v @ t0; mu[1] = v @ t1
    m = 1                                                   # t0 = T_{m-1} v, t1 = T_m v
    while 2 * m < M:
        mu[2 * m] = 2 * (t1 @ t1) - mu[0]
        t2 = 2 * (Hop @ t1 - c * t1) / a - t0               # T_{m+1} v
        if 2 * m + 1 < M:
            mu[2 * m + 1] = 2 * (t1 @ t2) - mu[1]
        t0, t1 = t1, t2
        m += 1
    return mu


def build_surrogate(name, Hop, v0, info, K=1200, n_cheb=0, verbose=True):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{info['prefix']}.npz"
    t0 = time.time()
    vals, vecs = eigsh(Hop, k=2, which="SA", tol=0)
    o = np.argsort(vals); E0, E1 = float(vals[o[0]]), float(vals[o[1]]); g = vecs[:, o[0]]
    g /= np.linalg.norm(g)
    Emax = float(eigsh(Hop, k=1, which="LA", tol=0, return_eigenvectors=False)[0])
    emin, emax = E0, Emax
    c = 0.5 * (emax + emin); a = SAFETY * 0.5 * (emax - emin)
    ov = float(g @ v0); w = ov ** 2
    R = v0 - ov * g; R /= np.linalg.norm(R)
    res = float(np.linalg.norm(Hop @ g - E0 * g))
    if verbose:
        print(f"  {name}: dim = {info['dim']}, E0 = {E0:.10f}, E1 - E0 = {E1 - E0:.6f}, Emax = {Emax:.6f}, "
              f"a = {a:.4f}, c = {c:.4f}, w_neel = {w:.6e}, |Hg - E0 g| = {res:.1e} ({time.time() - t0:.0f} s)",
              flush=True)
    theta, wts, al, be = lanczos_gauss(Hop, R, K, g=g, a=a, c=c)
    x0 = (E0 - c) / a
    out = dict(theta=theta, weights=wts, alpha=al, beta=be, x0=x0, E0=E0, E1=E1, emin=emin, emax=emax, a=a, c=c,
               w_neel=w, resid=res, K=theta.size, **{k: v for k, v in info.items() if not isinstance(v, str)})
    if n_cheb:
        mu = chebyshev_moments(Hop, R, n_cheb, a, c)
        Tm = np.cos(np.outer(np.arange(n_cheb), np.arccos(np.clip(theta, -1, 1))))
        out["cheb_mu"] = mu
        out["cheb_err"] = np.abs(Tm @ wts - mu)
        if verbose:
            print(f"    Chebyshev m < {n_cheb} : max |mu_quad - mu_exact| = {out['cheb_err'].max():.2e}", flush=True)
    np.savez(path, **out, prefix=info["prefix"], model=info["model"])
    if verbose:
        print(f"    K = {theta.size} nodes, sum w = {wts.sum():.15f} ; cache {path.name} ({time.time() - t0:.0f} s)",
              flush=True)
    return path


def surrogate_problem(prefix, with_lanczos=False, n_lanczos=70, verbose=False):
    """Object P compatible with the scripts: H diagonal on [E0, nodes], v0 = amplitudes of the Neel state."""
    import lanczos_true as lt
    d = np.load(RESULTS / f"{prefix}.npz")
    a, c, w = float(d["a"]), float(d["c"]), float(d["w_neel"])
    x = np.concatenate([[float(d["x0"])], d["theta"]])
    E = c + a * x
    amp = np.sqrt(np.concatenate([[w], (1 - w) * d["weights"]])).astype(np.complex128)
    H = sp.diags(E.astype(np.complex128)).tocsr()
    Ht = sp.diags(x.astype(np.complex128)).tocsr()
    Ht_op = LinearOperator(Ht.shape, matvec=lambda v: Ht @ v, dtype=np.complex128)
    model = str(d["model"])
    P = SimpleNamespace(model=model, H=H, Ht=Ht, Ht_op=Ht_op, v0=amp, a=a, c=c, emin=float(d["emin"]),
                        emax=float(d["emax"]), E_exact=float(d["E0"]), E1=float(d["E1"]), w_neel=w,
                        lam=float(d["lam"]), c_id=float(d["c_id"]), dim=int(d["dim"]), n_lanczos=n_lanczos,
                        prefix=str(d["prefix"]), surrogate=True, K=int(d["K"]))
    for k in ("N_sites", "U", "t_hop", "eps", "Lx", "Ly", "J1", "J2", "n_bonds"):
        if k in d.files:
            setattr(P, k, float(d[k]) if k not in ("N_sites", "Lx", "Ly", "n_bonds") else int(d[k]))
    if model == "j1j2":
        P.L, P.pbc, P.initial_state = P.Lx, True, "neel"
    else:
        P.initial_state = "alternating"
    if with_lanczos:
        P.true_res = lt.true_lanczos(Ht_op, amp, n_lanczos)
        P.E_true = np.asarray(lt.tridiag_ground_energies(P.true_res["alphas"], P.true_res["betas"], a, c), dtype=float)
    if verbose:
        print(f"  {P.prefix} (equivalent, K = {P.K}) : dim = {P.dim}, E0 = {P.E_exact:.10f}, a = {a:.4f}, "
              f"c = {c:+.4f}, w_neel = {w:.4e}")
    return P
