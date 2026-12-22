# -*- coding: utf-8 -*-
"""
Demo: prepares the unitary Lanczos vector |q_n> = phi_n(U)|Phi0> with a GQSP circuit on U (n calls to controlled U,
one ancilla), simulated on Hubbard N = 8, and checks
  - that the post-selected state is phi_n(U)|Phi0> / Lambda_n,  Lambda_n = sum_k |c_nk|  (1-norm);
  - that the success probability is ||q_n||^2 / Lambda_n^2 = 1 / Lambda_n^2;
  - that <q_n|U|q_n> measured on the prepared state gives back -conj(a_n) a_{n-1}  (Eq. (9) of the paper).
"""
import numpy as np

from gqsp_tools import apply_gqsp_circuit, complementary_polynomial, gqsp_angles
from hubbard_setup import build_problem
from unitary_lanczos import make_U_operator, run_unitary_lanczos, verblunsky_polynomials

N_SITES, ETA, N_STEP = 8, 0.9, 25

P = build_problem(N_sites=N_SITES, with_lanczos=False, verbose=False)
tau = ETA * np.pi
apply_U = make_U_operator(P.Ht, tau)
v0 = P.v0.astype(complex) / np.linalg.norm(P.v0)

a = run_unitary_lanczos(apply_U, v0, N_STEP + 1, verbose=False)["a"][0]
c = verblunsky_polynomials(a)[N_STEP]                      # phi_n(z) = sum_k c_k z^k, degree n
Lam = np.sum(np.abs(c))
p = c / Lam
q = complementary_polynomial(p)
thetas, phis, lam = gqsp_angles(p, q)

out = apply_gqsp_circuit(thetas, phis, lam, apply_U, v0)  # ancilla component |0>, not normalized
target = np.zeros_like(v0)                                 # phi_n(U)|Phi0> by Horner's rule
for ck in c[::-1]:
    target = apply_U(target) + ck * v0
qn = out / np.linalg.norm(out)
m = np.vdot(qn, apply_U(qn))

print(f"Hubbard N={N_SITES}, eta={ETA}, n={N_STEP}: degree {c.size - 1}, Lambda_n = {Lam:.3e}")
print(f"||q_n|| (must be 1)                     : {np.linalg.norm(target):.12f}")
print(f"||psi_post - phi_n(U)Phi0 / Lambda_n||  : {np.linalg.norm(out - target / Lam):.1e}")
print(f"success probability / (1/Lambda_n^2)    : {np.linalg.norm(out)**2 * Lam**2:.10f}")
print(f"<q_n|U|q_n> + conj(a_n) a_(n-1)         : {abs(m + np.conj(a[N_STEP]) * a[N_STEP - 1]):.1e}")
