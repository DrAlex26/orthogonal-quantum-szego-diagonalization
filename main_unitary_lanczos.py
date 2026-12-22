#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unitary Lanczos (Arnoldi on U = exp(-i tau Ht)) in closed loop, compared with OQKD.

The polynomials phi_n(U) = sum_{k=0}^n c_nk U^k are naturally in propagators, of degree n (GQSP on U: n calls to
controlled U, total time n tau). A single measurement per step: m_n = <q_n|U|q_n> (Hadamard test), which gives the
Verblunsky coefficient a_n = -conj(m_n)/conj(a_{n-1}) (unitary_lanczos.py).

  (a) |E_n - E0|, E_n read from the Ritz value of largest argument: E = c - a arg(z)/tau;
  (b) Lambda_n = max_{|z|=1} |phi_n(z)| (GQSP on U, Bernstein bound); OQKD: GQSP on the walk W;
  (c) N_shots(eps) = sum_{n<D_eps} Lambda_n^2 / sigma(eps)^2 and fit eps^-gamma.
      sigma(eps) = eps tau / (C a)  (precision on <U>),  sigma(eps) = eps / (C_O a) (OQKD); C = 1 without noise,
      or measured constant if NOISE_TEST (Gaussian noise sigma on m_n, floor eps = C a sigma / tau).

Time for N = 10 (N_UNITARY = 140): ~15 s per eta; optional noise test ~3-4 min per eta (cached).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from article_plot_tools import EPS_MACH, FS_LEGEND, OQSD, article_rc, clip_to_floor, panel_tag, positive_or_nan
from models import FIGURE_SUFFIX, UNITARY_DEPTH, build_model, model_from_argv
from lanczos_costs import Lambda_oqkd, fit_power_law, shots_vs_accuracy
from unitary_lanczos import (Lambda_unitary, make_U_operator, ritz_ground_energies, run_unitary_arnoldi_reference,
                             run_unitary_lanczos)

SCRIPT_DIR = Path(__file__).resolve().parent

# =============================================================================
# Parameters
# =============================================================================
MODEL_NAME = model_from_argv()     # "hubbard" (default) or "j1j2": python main_unitary_lanczos.py j1j2
# depths per model: J1-J2 converges around n ~ 35; beyond, the effective Krylov space is exhausted and the
# recursion produces ghost Ritz values (modulus ~ 1, right next to the ground state): stop at 50
N_LANCZOS = {"hubbard": 70, "j1j2": 50}[MODEL_NAME]   # depth of the OQKD reference (exact Lanczos)
if __import__("models").SIZE == "large":
    N_LANCZOS = {"hubbard": 130, "j1j2": 90}[MODEL_NAME]
ETA_LIST = [0.25, 0.5, 0.75, 0.9, 0.95]
N_UNITARY = UNITARY_DEPTH[MODEL_NAME]   # depth of the unitary Lanczos recursion; Hubbard: eta = 0.95 converges
                                   # around n ~ 120 at N = 10; to be increased for eta closer to 1
PARAORTHOGONAL = False             # True: Ritz values on the circle (last column made unitary)
NORM = "l1"                        # "l1" (sum |c_nk|, default) or "sup" (max on the circle, GQSP), for both methods

# Precision on the moments as a function of eps: sigma(eps) = eps tau / (C a) (unitary), eps / (C_O a) (OQKD).
# Without noise (default): C = 1 for both methods (an error sigma on the moment gives a sigma / tau or a sigma
# on the energy). NOISE_TEST = True measures C_eta with a Gaussian noise test (longer).
NOISE_TEST = False
NOISE_SIGMAS = [1e-8, 1e-6, 1e-4]
NOISE_SEEDS = 6
NOISE_C_DEFAULT = 1.0
NOISE_C_OQKD = 1.0                 # 0.045 to use the constant measured for OQKD

EPS_TARGETS = np.logspace(-1, -12, 221)
FIT_RANGE = (1e-3, 1e-10)

results_dir = SCRIPT_DIR / "results_unitary"
use_cache = True
show_plots = True
LAMBDA_CUT_AT_OQKD = True      # panel (b): vertical axis cut at the maximum of Lambda_n of OQKD
save_figures = True
figure_prefix = "unitary_lanczos"   # + suffix of the model (FIGURE_SUFFIX)
FIGSIZE = (7.0, 2.75)
PREVIEW_SCALE = 2.0
COLORMAP = "viridis"
COLOR_RANGE = (0.05, 0.85)
FLOOR_FACTOR = 10.0

# =============================================================================
# Calculations
# =============================================================================
P = build_model(MODEL_NAME, n_lanczos=N_LANCZOS, with_lanczos=True)
n_max, E0 = N_UNITARY, P.E_exact
ERROR_FLOOR = FLOOR_FACTOR * EPS_MACH * abs(E0)

oqkd = dict(label="OQKD", energies=P.E_true,
            Lambda=Lambda_oqkd(P.true_res["alphas"], P.true_res["betas"], NORM),
            sigma_of_eps=lambda e: e / (NOISE_C_OQKD * P.a))


def cached(name, compute):
    path = results_dir / f"{P.prefix}_{name}.npz"
    if use_cache and path.exists():
        return dict(np.load(path))
    out = compute()
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **out)
    return out


runs = []
for eta in ETA_LIST:
    tau = eta * np.pi
    U = make_U_operator(P.Ht, tau)
    d = cached(f"unitary_eta{eta:g}_n{n_max}",
               lambda: dict(a=run_unitary_lanczos(U, P.v0, n_max, verbose=False)["a"][0],
                            a_ref=run_unitary_arnoldi_reference(U, P.v0, n_max)))
    a = d["a"][np.isfinite(d["a"])]
    E = ritz_ground_energies(a, tau, P.a, P.c, paraorthogonal=PARAORTHOGONAL)
    E_ref = ritz_ground_energies(d["a_ref"], tau, P.a, P.c, paraorthogonal=PARAORTHOGONAL)
    Lam = Lambda_unitary(a, NORM)

    C = NOISE_C_DEFAULT
    if NOISE_TEST:
        def noise():
            res = run_unitary_lanczos(U, P.v0, n_max, sigmas=NOISE_SIGMAS, n_seeds=NOISE_SEEDS, verbose=False)
            fin = []
            for r in range(res["a"].shape[0]):
                ar = res["a"][r][np.isfinite(res["a"][r])]
                fin.append(abs(ritz_ground_energies(ar, tau, P.a, P.c, PARAORTHOGONAL, only_last=True)[0] - E0))
            return dict(final=np.array(fin), sig=res["sigma_of_run"])
        nd = cached(f"unitary_noise_eta{eta:g}_n{n_max}_S{NOISE_SEEDS}", noise)
        C = float(np.median(nd["final"] / (P.a * nd["sig"] / tau)))
    runs.append(dict(eta=eta, tau=tau, energies=E, E_ref=E_ref, Lambda=Lam, C=C,
                     sigma_of_eps=lambda e, t=tau, C=C: e * t / (C * P.a)))

print(f"\n{'method':12s} | {'C noise':>7s} | err n=30, 50, 70, 100, 140              | Lambda n=30, 50       | deviation from exact Arnoldi")
lam_at = lambda L, k: f"{L[k]:9.2e}" if k < len(L) else "    -    "
e3 = lambda E: " ".join(f"{abs(E[k-1]-E0):8.1e}" if k <= len(E) else "    -   " for k in (30, 50, 70, 100, 140))
print(f"{'OQKD':12s} | {NOISE_C_OQKD:7.3f} | {e3(oqkd['energies'])} | "
      f"{lam_at(oqkd['Lambda'], 30)} {lam_at(oqkd['Lambda'], 50)} |")
for r in runs:
    print(f"eta={r['eta']:<8g} | {r['C']:7.3f} | {e3(r['energies'])} | {lam_at(r['Lambda'], 30)} {lam_at(r['Lambda'], 50)} | "
          f"{np.max(np.abs(r['energies'] - r['E_ref'][:len(r['energies'])])):.1e}")

methods = [oqkd] + runs
for m in methods:
    m["shots"], m["D"] = shots_vs_accuracy(m["energies"], E0, m["Lambda"], m["sigma_of_eps"], EPS_TARGETS)
    m["fit"] = fit_power_law(EPS_TARGETS, m["shots"], FIT_RANGE)
print("\nN_shots (log10) at eps = 1e-3, 1e-6, 1e-9 and fitted exponent:")
for m in methods:
    lab = m.get("label") or f"eta={m['eta']:g}"
    cells = []
    for e in (1e-3, 1e-6, 1e-9):
        i = int(np.argmin(np.abs(np.log10(EPS_TARGETS) - np.log10(e))))
        cells.append(f"{np.log10(m['shots'][i]):6.1f} (D={m['D'][i]:.0f})" if np.isfinite(m["shots"][i]) else "   -   ")
    print(f"  {lab:12s} : " + "  ".join(cells) + f"   gamma = {m['fit']['gamma']:.2f}")


# =============================================================================
# Figure
# =============================================================================
# end of the n axis of panels (a, b): just after the convergence of eta = 0.95
X_PLOT = {"hubbard": 200, "j1j2": 100}[MODEL_NAME] if __import__("models").SIZE == "large" else n_max + 1


def make_figure(scale: float = 1.0):
    s = float(scale)
    with plt.rc_context(article_rc(s)):
        fig, (ax_e, ax_l, ax_s) = plt.subplots(1, 3, figsize=(FIGSIZE[0] * s, FIGSIZE[1] * s), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.04 * s, wspace=0.06)
        cols = plt.get_cmap(COLORMAP)(np.linspace(*COLOR_RANGE, len(runs)))
        n = np.arange(1, n_max + 1)
        kw_o = dict(color="k", ls="--", lw=1.1 * s, zorder=5)
        ax_e.plot(np.arange(1, oqkd["energies"].size + 1), clip_to_floor(oqkd["energies"] - E0, ERROR_FLOOR),
                  label="OQKD", **kw_o)
        ax_l.plot(np.arange(1, oqkd["Lambda"].size + 1), oqkd["Lambda"], **kw_o)
        for r, col in zip(runs, cols):
            ax_e.plot(np.arange(1, r["energies"].size + 1), clip_to_floor(r["energies"] - E0, ERROR_FLOOR),
                      color=col, lw=1.1 * s,
                      label=(rf"{OQSD}: " if r is runs[0] else "") + rf"$\eta={r['eta']:g}$")
            ax_l.plot(np.arange(1, r["Lambda"].size + 1), positive_or_nan(r["Lambda"]), color=col, lw=1.1 * s)
        for i, (m, col) in enumerate(zip(methods, ["k"] + list(cols))):
            g = m["fit"]["gamma"]
            ax_s.plot(EPS_TARGETS, m["shots"], color=col, ls="--" if i == 0 else "-", lw=1.1 * s,
                      drawstyle="steps-post", label=rf"$\gamma={g:.1f}$" if np.isfinite(g) else None)
        ax_e.axhline(ERROR_FLOOR, color="0.55", ls=":", lw=0.8 * s)
        for ax in (ax_e, ax_l):
            ax.set_yscale("log")
            ax.set_xlim(0, X_PLOT)
            ax.set_xlabel(r"number of iterations $n$")
        ax_e.set_ylim(ERROR_FLOOR / 5, 30)
        ax_e.set_ylabel(r"$|E_n-E_0|$")
        # one legend for the three panels, above them: OQKD (dashed) and OQSD for each eta (same colours in (c))
        fig.legend(*ax_e.get_legend_handles_labels(), loc="outside upper center", ncol=len(runs) + 1,
                   fontsize=FS_LEGEND * s, columnspacing=1.4, handlelength=1.8)
        ax_l.set_ylabel(r"$\Lambda_n=\max_{|z|=1}|\phi_n(z)|$" if NORM == "sup" else r"normalization $\Lambda_n$")
        ax_s.set_xscale("log")
        ax_s.set_yscale("log")
        ax_s.set_xlim(EPS_TARGETS.max(), EPS_TARGETS.min())
        allN = np.concatenate([m["shots"] for m in methods])
        hi = np.nanmax(allN)
        ax_s.set_ylim(1.0, hi * (1e45 if __import__("models").SIZE == "large" else 1e8))   # room for the legend
        step = max(10, int(np.ceil(np.log10(hi) / 5 / 10)) * 10)
        ax_s.yaxis.set_major_locator(mticker.FixedLocator(10.0 ** np.arange(0, np.log10(hi) + 9, step)))
        ax_s.yaxis.set_minor_locator(mticker.NullLocator())
        ax_s.xaxis.set_major_locator(mticker.FixedLocator(10.0 ** np.arange(-12, 0, 3)))
        ax_s.xaxis.set_minor_locator(mticker.NullLocator())
        ax_s.set_xlabel(r"target accuracy $\varepsilon$")
        ax_s.set_ylabel(r"$N_{\rm shots}$")
        ax_s.legend(loc="upper left", fontsize=FS_LEGEND * s, ncol=2, columnspacing=1.0, handlelength=1.4,
                    labelspacing=0.3)
        ax_e.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=8))
        if LAMBDA_CUT_AT_OQKD:          # axis cut at the maximum of OQKD: the large Lambda (small eta) leave the frame
            lam_hi = np.nanmax(oqkd["Lambda"][: n_max])
        else:
            lam_hi = max(np.nanmax(r["Lambda"]) for r in runs + [oqkd])
        lstep = max(2, int(np.ceil(np.log10(lam_hi) / 5)))
        ax_l.set_ylim(0.3, lam_hi * 30)
        ax_l.yaxis.set_major_locator(mticker.FixedLocator(10.0 ** np.arange(0, np.log10(lam_hi) + 2, lstep)))
        for ax in (ax_e, ax_l):
            ax.yaxis.set_minor_locator(mticker.NullLocator())
        panel_tag(ax_e, "(a)", s)
        panel_tag(ax_l, "(b)", s)
        panel_tag(ax_s, "(c)", s)
    return fig


if save_figures:
    f = make_figure(1.0)
    f.savefig(SCRIPT_DIR / f"{figure_prefix}{FIGURE_SUFFIX[MODEL_NAME]}.pdf", bbox_inches="tight")
    f.savefig(SCRIPT_DIR / f"{figure_prefix}{FIGURE_SUFFIX[MODEL_NAME]}.png", dpi=300, bbox_inches="tight")
    plt.close(f)
    print(f"\nFigure saved: {figure_prefix}{FIGURE_SUFFIX[MODEL_NAME]}.pdf / .png")
if show_plots:
    make_figure(PREVIEW_SCALE)
    plt.show()
