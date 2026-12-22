#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
text_numbers.py: numbers quoted in the paper without a figure.

  1. Steps where the readout E_n falls below E0 before convergence (Sec. II), for each eta (caches results_unitary/).
  2. LCU normalization (sum of the moduli) against the bound of the maximum on the circle (GQSP).
  3. Accuracy attained at fixed noise as a function of w0 (noisy simulations of floor_vs_w0.py, results_floor/):
     ratio to the noise in energy units and drift with w0, for the Szego recursion and OQKD.
  4. Cost in shots at eta = 0.9, OQKD against the Szego recursion (Sec. V A, "Statistical noise"): noiseless model,
     then corrected by the measured plateau (sigma divided by the ratio accuracy / noise of each method).

Usage: python text_numbers.py
"""
from __future__ import annotations

import glob
import os

os.environ.setdefault("UL_SIZE", "large")

import numpy as np

from models import build_model
from protocol import TAU
from lanczos_costs import Lambda_oqkd, shots_vs_accuracy
from unitary_lanczos import Lambda_unitary, ritz_ground_energies

D_EPS = {"hubbard": {0.5: 58, 0.75: 71, 0.9: 95, 0.95: 115}, "j1j2": {0.5: 34, 0.75: 39, 0.9: 47, 0.95: 53}}   # D_eps a eps = 1e-6 (Sec. V A)


def best(e):
    """median over the realizations of the minimum over the depth."""
    with np.errstate(all="ignore"):
        return float(np.nanmedian(np.nanmin(np.where(np.isfinite(e), e, np.nan), axis=-1)))


if __name__ == "__main__":
    for name in ("hubbard", "j1j2"):
        P = build_model(name, n_lanczos=150 if name == "hubbard" else 100, with_lanczos=True, verbose=False)
        print("=====", name)
        C = {}
        for eta in (0.25, 0.5, 0.75, 0.9, 0.95):
            f = sorted(glob.glob(f"results_unitary/{P.prefix}_unitary_eta{eta:g}_n*.npz"))[-1]
            a = np.load(f)["a"]
            a = a[np.isfinite(a)]
            E = ritz_ground_energies(a, eta * np.pi, P.a, P.c) - P.E_exact
            conv = int(np.argmax(np.abs(E) < 1e-9)) if np.any(np.abs(E) < 1e-9) else E.size
            msg = f"  eta = {eta} : steps with E_n < E0 before convergence : {list(np.flatnonzero(E[:conv] < -1e-9) + 1)}"
            if eta in D_EPS[name]:
                D = D_EPS[name][eta]
                l1, sup = Lambda_unitary(a[:D], "l1"), Lambda_unitary(a[:D], "sup")
                r = l1[5:] / sup[5:]
                msg += (f" | l1 / sup bound over n = 5..{D} : [{r.min():.2f}, {r.max():.2f}] ; "
                        f"shots ratio {np.sum(l1 ** 2) / np.sum(sup ** 2):.2f}")
            print(msg)
        unit = P.a / TAU
        for f in sorted(glob.glob(f"results_floor/{P.prefix}_dfac30*.npz")):
            d = np.load(f)
            done, sig = d["done"], d["sigmas"]
            for m, u in (("unitary", unit), ("oqkd", P.a)):
                g = np.array([[best(d[m][i, k]) for k in range(sig.size)] for i in np.flatnonzero(done)]) / (sig * u)
                sl = np.polyfit(np.log10(d["w0"][done]), np.log10(np.median(g, axis=1)), 1)[0]
                print(f"  {os.path.basename(f)} : {m} accuracy / noise for w0 in [{d['w0'][done].min():.0e}, "
                      f"{d['w0'][done].max():.1f}] ({done.sum()} weights, {d[m].shape[2]} seeds) : median {np.median(g):.2f}, "
                      f"range [{g.min():.2f}, {g.max():.2f}], drift w0^{sl:+.3f}")
                C[m] = float(np.median(g))
        # 4. noise-corrected cost at eta = 0.9
        eps = np.logspace(-3, -9, 7)
        No, _ = shots_vs_accuracy(P.E_true, P.E_exact, Lambda_oqkd(P.true_res["alphas"], P.true_res["betas"], "l1"),
                                  lambda e: e / P.a, eps)
        a = np.load(sorted(glob.glob(f"results_unitary/{P.prefix}_unitary_eta0.9_n*.npz"))[-1])["a"]
        a = a[np.isfinite(a)]
        Eu = ritz_ground_energies(a, 0.9 * np.pi, P.a, P.c)
        Nu, _ = shots_vs_accuracy(Eu, P.E_exact, Lambda_unitary(a, "l1"), lambda e: e * 0.9 * np.pi / P.a, eps)
        for e, o, u in zip(eps, No, Nu):
            print(f"  eta = 0.9, eps = {e:.0e} : log10 N noiseless OQKD {np.log10(o):.1f}, Szego {np.log10(u):.1f} | "
                  f"noise-corrected OQKD {np.log10(o * C['oqkd'] ** 2):.1f}, Szego {np.log10(u * C['unitary'] ** 2):.1f}")
