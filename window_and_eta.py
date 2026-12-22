#!/usr/bin/env python3
"""
window_and_eta.py : spectral window estimated without prior knowledge, then the recursion at eta = 0.95 and 0.99
(paper: Appendices "Estimating the spectral window" and "Filling fraction close to one").

Phase 1  : unitary recursion with the Pauli window (half-width = Pauli 1-norm lambda, centre = identity coefficient)
           and nominal eta = 0.95, which is safe without any knowledge of the spectrum. After n steps the Ritz values
           of largest and smallest argument give inner estimates of E0 and Emax. Window with margin: each edge moved
           outwards by K = 3 times its change over the last 3 steps.
Phase 2  : unitary recursion at nominal eta = 0.95 and 0.99, with the window of the rest of the paper (centred on the
           spectrum, 0.5 % wider; keys *_exact_*, used in Appendix E) and with the window of phase 1 taken at the first
           step n1 from which its excess width stays below 1 % (keys without suffix). Two readouts: Ritz values of the
           truncated Hessenberg matrix (Eq. 11 of the paper) and paraorthogonal truncation with one node fixed at z = -1.

Everything is noiseless; the true edges only serve to measure errors.
Cache : results_window/<prefix>.npz ;  figures : window_estimation.pdf, convergence_eta.pdf, readout_eta099.pdf
Usage : python window_and_eta.py            (both models, about 2 min without cache)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from article_plot_tools import FS_LEGEND, article_rc, figure_axes, panel_tag
from lanczos_costs import shots_vs_accuracy
from models import build_model
from unitary_lanczos import (Lambda_unitary, hessenberg_from_verblunsky, make_U_operator, pinned_ground_energies,
                             ritz_ground_energies, run_unitary_lanczos)

SAFETY = 1.005           # the window of build_model is 0.5 % wider than the spectrum
N_PHASE1 = 40
ETA1 = 0.95
K_MARGIN = 3
ETAS = (0.95, 0.99)
N_MAIN = {"hubbard": 320, "j1j2": 120}
N_PLOT = {"hubbard": 275, "j1j2": 120}
EPS = 1e-6
PHASE2 = "_exact"       # window of phase 2 in the report and figures: "_exact" (paper) or "" (estimated)
EDGE_PRECISION = 0.01    # phase-1 cost: edges resolved to 1 % of the half-width
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results_window"
TITLES = {"hubbard": "Hubbard chain", "j1j2": r"$J_1$–$J_2$ model"}
COL_MODEL = {"hubbard": "#1f5aa6", "j1j2": "#c0392b"}
COL_ETA = {0.95: "#2a7f62", 0.99: "#8e44ad"}


def edges_from_ritz(a, tau, a_w, c_w):
    """Inner estimates (E0^(n), Emax^(n)) from the Ritz values of largest and smallest argument, n = 1..len(a)."""
    lo, hi = [], []
    for n in range(1, len(a) + 1):
        th = np.angle(np.linalg.eigvals(hessenberg_from_verblunsky(a[:n])))
        lo.append(c_w - a_w * th.max() / tau)
        hi.append(c_w - a_w * th.min() / tau)
    return np.array(lo), np.array(hi)


def margin_window(lo, hi, k=K_MARGIN):
    L, H = np.full(lo.size, np.nan), np.full(hi.size, np.nan)
    for i in range(4, lo.size):
        L[i] = lo[i] - k * (lo[i - 3] - lo[i])
        H[i] = hi[i] + k * (hi[i] - hi[i - 3])
    return L, H


def propagator(P, tau, a_w, c_w):
    """U' = exp(-i tau (H - c_w)/a_w) on the equivalent measure (H~ = (H - c)/a of build_model)."""
    U = make_U_operator(P.Ht, tau * P.a / a_w)
    ph = np.exp(-1j * tau * (P.c - c_w) / a_w)
    return lambda V: ph * U(V)


def first_depth(E, E0, eps=EPS):
    err = np.abs(np.asarray(E) - E0)
    ok = err <= eps
    return next((n + 1 for n in range(err.size - 2) if ok[n:n + 3].all()), None)


def compute(name):
    P = build_model(name, verbose=False)
    path = RESULTS / f"{P.prefix}.npz"
    if path.exists():
        d = dict(np.load(path))
        if f"a_exact_{ETAS[-1]}" not in d:                      # older cache: add the runs with the exact window
            d.update(phase2(P, name, P.a, P.c, "_exact"))
            np.savez(path, **d)
        return P, d
    a0 = P.a / SAFETY
    Emin, Emax = P.c - a0, P.c + a0
    a1, c1, tau1 = P.lam, P.c_id, ETA1 * np.pi
    A1 = run_unitary_lanczos(propagator(P, tau1, a1, c1), P.v0, N_PHASE1, verbose=False)["a"][0]
    lo, hi = edges_from_ritz(A1, tau1, a1, c1)
    L, H = margin_window(lo, hi)
    covers = (L <= Emin + 1e-12) & (H >= Emax - 1e-12)
    excess = (H - L) / (2 * a0) - 1
    n1 = next(i + 1 for i in range(4, lo.size) if (covers & (excess <= 1 / 0.99 - 1))[i:].all())
    aw, cw = (H[n1 - 1] - L[n1 - 1]) / 2, (H[n1 - 1] + L[n1 - 1]) / 2
    out = dict(E0=P.E_exact, Emin=Emin, Emax=Emax, a0=a0, lam=a1, c_id=c1, lo=lo, hi=hi, L=L, H=H, a_phase1=A1,
               n1=n1, a_w=aw, c_w=cw)
    out.update(phase2(P, name, aw, cw, ""))
    out.update(phase2(P, name, P.a, P.c, "_exact"))
    RESULTS.mkdir(exist_ok=True)
    np.savez(path, **out)
    return P, out


def phase2(P, name, aw, cw, suffix):
    """Recursions at eta = 0.95 and 0.99 with the window (aw, cw); both readouts."""
    out = {f"aw{suffix}": aw, f"cw{suffix}": cw}
    for eta in ETAS:
        tau = eta * np.pi
        a = run_unitary_lanczos(propagator(P, tau, aw, cw), P.v0, N_MAIN[name], verbose=False)["a"][0]
        a = a[np.isfinite(a)]
        out[f"a{suffix}_{eta}"] = a
        out[f"E_plain{suffix}_{eta}"] = ritz_ground_energies(a, tau, aw, cw)
        out[f"E_pinned{suffix}_{eta}"] = pinned_ground_energies(a, tau, aw, cw)
    return out


def report(name, d):
    E0, a0 = float(d["E0"]), float(d["a0"])
    lo, hi, L, H = d["lo"], d["hi"], d["L"], d["H"]
    W = 2 * a0
    deficit = 1 - (hi - lo) / W
    n = np.arange(1, lo.size + 1)
    print(f"\n{name}: Pauli window [{float(d['c_id']) - float(d['lam']):.1f}, {float(d['c_id']) + float(d['lam']):.1f}], "
          f"true [{float(d['Emin']):.3f}, {float(d['Emax']):.3f}]")
    print(f"  estimates always inside: {bool(np.all(lo >= float(d['Emin']) - 1e-9) and np.all(hi <= float(d['Emax']) + 1e-9))}, "
          f"monotone: {bool(np.all(np.diff(lo) <= 1e-12) and np.all(np.diff(hi) >= -1e-12))}")
    for eta in (0.9, 0.95, 0.99):
        k = np.flatnonzero(deficit <= 1 - eta)
        print(f"  width deficit <= 1 - eta = {1 - eta:.2f} from n = {n[k[0]] if k.size else '-'}")
    covers = (L[4:] <= float(d["Emin"]) + 1e-12).all() and (H[4:] >= float(d["Emax"]) - 1e-12).all()
    n1 = int(d["n1"])
    tau1 = ETA1 * np.pi
    sig1 = EDGE_PRECISION * a0 * tau1 / float(d["lam"])
    N1 = np.sum(Lambda_unitary(d["a_phase1"][:n1], "l1") ** 2) / sig1 ** 2
    print(f"  window with margin covers the spectrum for n >= 5: {covers}; excess <= 1 % from n1 = {n1} "
          f"(a_w/a0 = {float(d['a_w']) / a0:.4f}); phase-1 shots (edges to 1 %): 10^{np.log10(N1):.1f}")
    for eta in ETAS:
        tau = eta * np.pi
        Lam = Lambda_unitary(d[f"a{PHASE2}_{eta}"], "l1")
        cells = []
        for k in ("plain", "pinned"):
            E = d[f"E_{k}{PHASE2}_{eta}"]
            Ef = np.where(np.isfinite(E), E, E0 + 1.0)
            N, D = shots_vs_accuracy(Ef, E0, Lam, lambda e: e * tau / float(d["aw" + PHASE2]), [EPS])
            below = (E - E0) < -1e-10
            rises = int(np.sum(np.diff(E[np.isfinite(E)]) > 1e-12))
            cells.append(f"{k}: D={D[0]}, log10 N={np.log10(N[0]):.1f}, below E0 {below.sum()} "
                         f"(min {np.nanmin(np.r_[0.0, (E - E0)[below]]):+.1e}), increases {rises}")
        print(f"  eta = {eta}: " + " | ".join(cells))


def figures(data, scale=1.0):
    s = float(scale)
    figs = {}
    with plt.rc_context(article_rc(s)):
        # (1) relative error of the estimated width
        fig, axes = figure_axes("double", s, sharex=False)
        for ax, (name, d), tag in zip(axes, data.items(), "ab"):
            lo, hi = d["lo"], d["hi"]
            n = np.arange(1, lo.size + 1)
            ax.semilogy(n, 1 - (hi - lo) / (2 * float(d["a0"])), color=COL_MODEL[name], lw=1.2 * s)
            for eta in (0.95, 0.99):
                ax.axhline(1 - eta, color="0.45", lw=0.7 * s, ls="--")
                up = eta == 0.95                         # label above the upper line, below the lower one
                ax.annotate(rf"$1-\eta$, $\eta={eta}$", xy=(lo.size - 0.5, 1 - eta), xytext=(0, (1.5 if up else -2.0) * s),
                            textcoords="offset points", ha="right", va="bottom" if up else "top", fontsize=9 * s,
                            color="0.25")
            ax.set_xlim(1, lo.size)
            ax.set_ylim(1e-5 if name == "hubbard" else 1e-10, 2)
            ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=7))
            ax.yaxis.set_minor_locator(mticker.NullLocator())
            ax.text(0.04, 0.06, TITLES[name], transform=ax.transAxes, ha="left", va="bottom")
            ax.set_xlabel(r"iterations $n$ with the Pauli window")
            if tag == "a":
                ax.set_ylabel(r"relative width error $(W-W_n)/W$")
            panel_tag(ax, f"({tag})", s)
        figs["window_estimation"] = fig

        # (2) convergence at eta = 0.95 and 0.99, readout of Eq. (11)
        # (3) eta = 0.99, readout of Eq. (11) and paraorthogonal truncation with a node at -1
        for key, curves in (("convergence_eta", [(eta, "plain") for eta in ETAS]),
                            ("readout_eta099", [(0.99, "plain"), (0.99, "pinned")])):
            fig, axes = figure_axes("double", s, sharex=False)
            for ax, (name, d), tag in zip(axes, data.items(), "ab"):
                E0 = float(d["E0"])
                for eta, k in curves:
                    E = d[f"E_{k}{PHASE2}_{eta}"][: N_PLOT[name]]
                    n = np.arange(1, E.size + 1)
                    err = np.maximum(np.abs(E - E0), 1e-16)
                    col = COL_ETA[eta] if key == "convergence_eta" else COL_MODEL[name]
                    ls = "--" if k == "pinned" else "-"
                    lab = (rf"$\eta={eta}$" if key == "convergence_eta" else
                           (r"Ritz values of $h$" if k == "plain" else r"node fixed at $z=-1$"))
                    ax.semilogy(n, err, color=col, ls=ls, lw=1.1 * s, label=lab)
                    neg = (E - E0) < -1e-10
                    ax.semilogy(n[neg], err[neg], ls="none", marker="o", ms=3.2 * s, mfc="none", mec=col, mew=0.7 * s)
                if np.any([(d[f"E_{k}{PHASE2}_{eta}"] - E0 < -1e-10).any() for eta, k in curves]):
                    ax.plot([], [], ls="none", marker="o", ms=3.2 * s, mfc="none", mec="0.3", label=r"$E_n<E_0$")
                ax.set_xlim(0, N_PLOT[name])
                ax.set_ylim(1e-15, 50)
                ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=10))
                ax.yaxis.set_minor_locator(mticker.NullLocator())
                ttl = TITLES[name] + (r", $\eta=0.99$" if key == "readout_eta099" else "")
                ax.set_xlabel(r"number of iterations $n$")
                if tag == "a":
                    ax.set_ylabel(r"$|E_n-E_0|$")
                loc = "lower left" if key == "readout_eta099" else "upper right"
                ax.legend(loc=loc, fontsize=FS_LEGEND * s, title=ttl, title_fontsize=9 * s, alignment="left")
                panel_tag(ax, f"({tag})", s)
            figs[key] = fig
    return figs


if __name__ == "__main__":
    data = {}
    for name in ("hubbard", "j1j2"):
        P, d = compute(name)
        data[name] = d
        report(name, d)
    for key, fig in figures(data).items():
        fig.savefig(HERE / f"{key}.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"figure: {key}.pdf")
