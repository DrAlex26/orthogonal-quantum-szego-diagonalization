"""
Fast checks (a few seconds) of the identities and bounds used in the paper, on a random spectral measure.

Run from the repository root:  python -m pytest tests
"""
import numpy as np
import pytest
import scipy.sparse as sp

from unitary_lanczos import (hessenberg_from_verblunsky, make_U_operator, ritz_ground_energies,
                             run_unitary_lanczos, verblunsky_polynomials)

ETA = 0.9
TAU = ETA * np.pi
N_LEVELS = 40
N_STEPS = 25


@pytest.fixture(scope="module")
def measure():
    """Random spectral measure on [-1, 1] with a small ground-state weight w0 at x = -1."""
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(-1.0, 1.0, N_LEVELS))
    x[0], x[-1] = -1.0, 1.0
    w = rng.random(N_LEVELS)
    w[0] = 1e-3
    w /= w.sum()
    z = np.exp(-1j * TAU * x)
    run = run_unitary_lanczos(make_U_operator(sp.diags(x), TAU), np.sqrt(w), N_STEPS, verbose=False)
    a = run["a"][0]
    return dict(x=x, w=w, z=z, v0=np.sqrt(w).astype(complex), a=a, m=run["m"][0], polys=verblunsky_polynomials(a))


def apply_poly(c, z, v):
    """p(U)|v> in the eigenbasis of U, p(z) = sum_k c_k z^k."""
    return np.polyval(np.asarray(c)[::-1], z) * v


def test_verblunsky_inside_disk(measure):
    assert np.all(np.abs(measure["a"]) < 1)


def test_orthonormal_krylov_vectors(measure):
    """|q_n> = phi_n(U)|Phi0> are orthonormal (Szego recursion, Eq. 7)."""
    Q = np.array([apply_poly(c, measure["z"], measure["v0"]) for c in measure["polys"]]).T
    assert np.allclose(Q.conj().T @ Q, np.eye(Q.shape[1]), atol=1e-10)


def test_hessenberg_from_verblunsky(measure):
    """Arnoldi matrix h_jn = <q_j|U|q_n> from the Verblunsky coefficients alone (Eq. 8)."""
    Q = np.array([apply_poly(c, measure["z"], measure["v0"]) for c in measure["polys"]]).T
    h = Q.conj().T @ (measure["z"][:, None] * Q)
    assert np.allclose(h, hessenberg_from_verblunsky(measure["a"]), atol=1e-10)


def test_diagonal_and_linear_estimators(measure):
    """m_n = -conj(a_n) a_{n-1} (Eq. 9) and conj(a_n) prod_{m<n} rho_m = <Phi0|U|q_n> (not in the paper)."""
    a, z, v0 = measure["a"], measure["z"], measure["v0"]
    am1 = np.r_[-1.0, a[:-1]]
    assert np.allclose(measure["m"], -np.conj(a) * am1, atol=1e-12)
    rho = np.sqrt(1 - np.abs(a) ** 2)
    lhs = np.conj(a) * np.r_[1.0, np.cumprod(rho)[:-1]]
    rhs = [np.vdot(v0, z * apply_poly(c, z, v0)) for c in measure["polys"]]
    assert np.allclose(lhs, rhs, atol=1e-12)


def test_ritz_values_are_zeros_and_inside_disk(measure):
    """Ritz values of the n x n truncation are the zeros of phi_n and lie strictly inside the unit disk."""
    a, polys = measure["a"], measure["polys"]
    n = 10
    ev = np.sort_complex(np.linalg.eigvals(hessenberg_from_verblunsky(a[:n])))
    # phi_n from the recursion one step further
    phi_n = verblunsky_polynomials(a[: n + 1])[n]
    roots = np.sort_complex(np.roots(phi_n[::-1]))
    assert np.allclose(ev, roots, atol=1e-8)
    assert np.max(np.abs(ev)) < 1


def test_ritz_energy_converges(measure):
    """With a 40-level measure the readout E = -max(arg z)/tau converges to the ground state x = -1."""
    big = run_unitary_lanczos(make_U_operator(sp.diags(measure["x"]), TAU), measure["v0"], N_LEVELS, verbose=False)
    E = ritz_ground_energies(big["a"][0], TAU, 1.0, 0.0)
    assert abs(E[-1] - measure["x"][0]) < 1e-8


def test_condition_number_bounds(measure):
    """max_k Lambda_k^2/(n+1) <= kappa(S_n) <= (n+1) sum_k Lambda_k^2 for the time-evolved basis (Eq. 13)."""
    z, v0, polys = measure["z"], measure["v0"], measure["polys"]
    for n in (5, 10, 15):
        B = np.array([z ** k * v0 for k in range(n + 1)]).T
        kappa = np.linalg.cond(B.conj().T @ B)
        lam2 = np.array([np.sum(np.abs(c)) ** 2 for c in polys[: n + 1]])
        assert lam2.max() / (n + 1) <= kappa <= (n + 1) * lam2.sum()


def test_christoffel_bound(measure):
    """sum_{k<D} |phi_k(z0)|^2 <= 1/w0 (Eq. 20)."""
    z0, w0 = measure["z"][0], measure["w"][0]
    s = sum(abs(np.polyval(c[::-1], z0)) ** 2 for c in measure["polys"])
    assert s <= 1 / w0


def test_fidelity_bound(measure):
    """F / Lambda_r^2 <= w0 for the Ritz vector of the ground state, Lambda_r = max on the circle (Eq. 21)."""
    a, z, v0, w0 = measure["a"], measure["z"], measure["v0"], measure["w"][0]
    n = 12
    vals, vecs = np.linalg.eig(hessenberg_from_verblunsky(a[:n]))
    y = vecs[:, np.argmax(np.angle(vals))]
    r = sum(yj * np.r_[c, np.zeros(n - c.size)] for yj, c in zip(y, measure["polys"][:n]))
    state = apply_poly(r, z, v0)
    r = r / np.linalg.norm(state)
    F = w0 * abs(np.polyval(r[::-1], z[0])) ** 2
    circle = np.exp(2j * np.pi * np.arange(20000) / 20000)
    lam = np.max(np.abs(np.polyval(r[::-1], circle)))
    assert F / lam ** 2 <= w0 * (1 + 1e-6)


def test_unitary_truncation(measure):
    """Appendix E: the (n+1)x(n+1) truncation has orthonormal columns except the last, of norm |a_n|; with
    conj(beta) = -phi_n(-1)/phi_n^*(-1) in place of conj(a_n), it is unitary and has an eigenvalue at -1."""
    from unitary_lanczos import pinned_unitary_nodes
    a, polys = measure["a"], measure["polys"]
    for n in (3, 10, 20):
        h = hessenberg_from_verblunsky(a[:n + 1])
        g = h.conj().T @ h
        assert np.allclose(g[:n, :n], np.eye(n), atol=1e-12)
        assert np.allclose(g[:n, n], 0.0, atol=1e-12)
        assert np.isclose(np.sqrt(g[n, n].real), abs(a[n]), atol=1e-12)
        ph = np.asarray(polys[n])
        phs = np.conj(ph[::-1])
        beta_bar = -np.polyval(ph[::-1], -1.0) / np.polyval(phs[::-1], -1.0)
        assert np.isclose(abs(beta_bar), 1.0, atol=1e-10)
        hb = h.copy()
        hb[:, n] *= beta_bar / np.conj(a[n])
        assert np.allclose(hb.conj().T @ hb, np.eye(n + 1), atol=1e-10)
        assert np.min(np.abs(np.linalg.eigvals(hb) + 1.0)) < 1e-10
        _, beta = pinned_unitary_nodes(a, n + 1)          # code indexing: n+1 x n+1, last coefficient a[n]
        assert np.isclose(np.conj(beta), beta_bar, atol=1e-10)


def test_cross_estimator(measure):
    """conj(a_n) = <q_n^*|U|q_n>, with q_n^* the state of the reversed polynomial (Sec. II)."""
    a, z, v0 = measure["a"], measure["z"], measure["v0"]
    for n in (0, 3, 10, 20):
        ph = np.asarray(measure["polys"][n])
        q, qs = apply_poly(ph, z, v0), apply_poly(np.conj(ph[::-1]), z, v0)
        assert np.isclose(np.vdot(qs, z * q), np.conj(a[n]), atol=1e-10)


def test_qpe_relations(measure):
    """Sec. III: cyclic shift in the orthonormal limit (Eq. 15), Gram form of the QPE probabilities (Eqs. 16 and 17),
    Szego quadrature of the unitary truncation (Eq. 18), QPE probabilities from its nodes and weights (Eq. 19),
    and bound on the fidelity of the QPE output states."""
    a, z, w = measure["a"], measure["z"], measure["w"]
    M = 12
    k = np.arange(M)
    theta = 2 * np.pi * k / M
    f = np.exp(1j * np.outer(k, theta)) / np.sqrt(M)                     # f[k, j]
    # orthonormal limit: a_n = 0, last coefficient 1 -> cyclic shift, eigenpairs (e^{-i theta_j}, f_j)
    shift = hessenberg_from_verblunsky(np.r_[np.zeros(M - 1), 1.0])
    assert np.allclose(shift @ f, f * np.exp(-1j * theta)[None, :], atol=1e-12)
    # QPE probabilities: direct, and (1/M) f_j^dag S f_j with S_kl = mu_{l-k}
    amp = np.exp(1j * np.outer(theta, k)) @ (z[None, :] ** k[:, None]) / M   # amp[j, level]
    p = np.sum(w[None, :] * np.abs(amp) ** 2, axis=1)
    mu = lambda q: np.sum(w * z ** q)
    S = np.array([[mu(l - kk) for l in range(M)] for kk in range(M)])
    assert np.isclose(p.sum(), 1.0, atol=1e-12)
    assert np.allclose(p, np.real(np.einsum("kj,kl,lj->j", f.conj(), S, f)) / M, atol=1e-12)
    # Szego quadrature from the unitary truncation of order M, for two last coefficients of unit modulus
    for beta in (a[M - 1] / abs(a[M - 1]), np.exp(0.7j)):
        hU = hessenberg_from_verblunsky(np.r_[a[:M - 1], beta])
        assert np.allclose(hU.conj().T @ hU, np.eye(M), atol=1e-10)
        lam, V = np.linalg.eig(hU)
        V = V / np.linalg.norm(V, axis=0)
        omega, vt = np.abs(V[0]) ** 2, -np.angle(lam)
        for q in range(-(M - 1), M):
            assert np.isclose(mu(q), np.sum(omega * np.exp(-1j * q * vt)), atol=1e-9)
        kern = np.abs(np.exp(1j * (theta[:, None, None] - vt[None, :, None]) * k[None, None, :]).sum(axis=2) / M) ** 2
        assert np.allclose(p, kern @ omega, atol=1e-9)
    # fidelity of the QPE output states: F_j <= w0 sum_{k<M} |phi_k(z0)|^2 <= 1
    F_opt = w[0] * sum(abs(np.polyval(np.asarray(c)[::-1], z[0])) ** 2 for c in measure["polys"][:M])
    F_qpe = w[0] * np.abs(amp[:, 0]) ** 2 / p
    assert F_opt <= 1 + 1e-10 and np.all(F_qpe <= F_opt + 1e-10)
