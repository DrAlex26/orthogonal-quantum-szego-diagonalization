#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig_moments_noiseless.py: noiseless comparison of the Szego recursion and of thresholded Krylov diagonalization from
the moments of U (same oracle, eta = 0.9, same initial states Phi0(w0)).

  moments_threshold.pdf : |E - E0| against w0 at fixed threshold delta (exact moments), and recursion without threshold.
  moments_shots.pdf     : number of shots needed to reach eps against w0, cost model of Eq. (12).

Data (all noiseless):
  - moments: err[w0, delta, D] on the common grid D = {160, 220, 280, 340} (Hubbard) / {120, 160, 200, 250}
    (J1-J2); double precision for delta = 1e-4, 1e-6, 1e-8 (fig_noiseless_fixed_delta.double_table), extended
    precision (python-flint, fixed_delta_ext.py) for delta = 1e-10 ... 1e-20; w0 = 0.5, 1e-1, ..., 1e-20;
  - Szego: exact E_n and Lambda_n (caches of w0_asymptotics / overlap_scaling), 42 values of w0.

Cost model:
  Szego  : N = sum_{n < D_eps} Lambda_n^2 / sigma^2, sigma = eps tau / a, D_eps first depth with error < eps;
  moments: N = D / sigma^2, sigma = min(eps tau / a, delta*/F_THRESH), delta* largest threshold that reaches eps on
           the grid of D (log interpolation of the error between two neighboring thresholds), D first dimension of
           the grid with error < eps at the grid threshold just below delta*.

Usage: python fig_moments_noiseless.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("UL_SIZE", "large")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogLocator, NullLocator

import fig_noiseless_fixed_delta as fn
from article_plot_tools import FS_NOTE, OQSD, RTQKD, article_rc, mark_reference_weights, panel_tag

SCRIPT_DIR = Path(__file__).resolve().parent
F_THRESH = 100.0                     # delta = F_THRESH sigma (at f = 30, spurious eigenvalues at large dimensions: claims_check.py)
EPS_LIST = (1e-6, 1e-10)
DELTAS_SHOWN = (1e-4, 1e-8, 1e-12, 1e-16, 1e-20)      # thresholds drawn in moments_threshold (every other one)
LAB = {"hubbard": "Hubbard chain", "j1j2": r"$J_1$–$J_2$ model"}
CROSS_LABEL = RTQKD + r": $\delta<10^{-20}$ needed beyond"
SHOW_CROSSES = True                  # mark the last weight reached by the smallest threshold
RED, GRN = "C3", "C2"
BB = dict(boxstyle="square,pad=0.05", fc="white", ec="none")


def darker(col, f=0.62):
    """Darker shade of a colour, for text labels of light curves."""
    r, g, b = matplotlib.colors.to_rgb(col)
    return (f * r, f * g, f * b)


# ------------------------------------------------------------------ data
def moments_table(name):
    """(w0, decreasing deltas, D, err[w0, delta, D]): double (1e-4..1e-8) + extended precision (1e-10..1e-20)."""
    wd, dd, Dg, ed = fn.double_table(name)
    lo = np.load(f"{fn.RES}/{fn.PREFIX[name]}_fixed_delta_ext.npz")
    hi = np.load(f"{fn.RES}/{fn.PREFIX[name]}_fixed_delta_ext_high.npz")
    we = np.r_[hi["w0"], lo["w0"]]
    ee = np.r_[hi["err"], lo["err"]]
    assert np.allclose(we, wd) and np.array_equal(lo["D"], Dg)
    keep = [list(dd).index(d) for d in fn.DELTAS_DOUBLE]
    return wd, np.r_[dd[keep], lo["deltas"]], Dg, np.concatenate([ed[:, keep], ee], axis=1)


def szego_cost(sm, i, eps):
    """(shots, D_eps) of Eq. (12) for the state of index i of sm.W."""
    r = sm.rec[i]
    err = np.abs(np.asarray(r["Eu"], float) - sm.P.E_exact)
    ok = np.flatnonzero(err < eps)
    if ok.size == 0:
        return np.nan, np.nan
    D = int(ok[0]) + 1                                   # first depth with error < eps
    sigma = eps / sm.unit                                # eps tau / a
    return float(np.sum(np.asarray(r["Lu"], float)[:D] ** 2) / sigma ** 2), D


def moments_cost(w_i, deltas, Dg, err, eps, unit, f=F_THRESH):
    """(shots, D, delta*) for one table err[delta, D]; nan if no threshold of the table reaches eps."""
    best = np.nanmin(err, axis=-1)
    ok = np.flatnonzero(best < eps)
    if ok.size == 0:
        return np.nan, np.nan, np.nan
    k = int(ok[0])                                       # largest threshold of the grid that reaches eps
    dstar = deltas[k]
    if k > 0 and best[k - 1] > eps:                      # log interpolation between delta_k and delta_{k-1}
        dstar = 10 ** np.interp(np.log10(eps), np.log10([best[k], best[k - 1]]), np.log10([deltas[k], deltas[k - 1]]))
    D = int(Dg[np.flatnonzero(err[k] < eps)[0]])
    sigma = min(eps / unit, dstar / f)
    return D / sigma ** 2, D, dstar


# ------------------------------------------------------------------ figures
def figure_threshold(curves, models):
    with plt.rc_context(article_rc(1.0)):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.15), layout="constrained")
        cmap = matplotlib.colormaps["viridis"]
        for ax, (name, c), tag in zip(axes, curves.items(), ("(a)", "(b)")):
            ax.axhline(c["floor"], color="0.6", lw=0.7, ls="--")
            shown = [m for m in c["moments"] if any(abs(np.log10(m[0] / x)) < 0.1 for x in DELTAS_SHOWN)]
            nd = len(shown)
            cur = []
            for k, (d, w, e, _) in enumerate(shown):
                col = cmap(0.92 * k / (nd - 1))
                ax.plot(w, e, "-s", color=col, ms=2.6, lw=1.0)
                cur.append((d, w, e, col))
            for k, (d, w, e, col) in enumerate(cur):
                le, lw_ = np.log10(e), np.log10(w)
                ok = (le < -1.0) & (le > np.log10(c["floor"]) + 0.5)
                if ok.sum() < 2:
                    continue
                yl = np.clip(-2.5 - 2.0 * k, le[ok].min() + 0.4, le[ok].max() - 0.4)
                o = np.argsort(le[ok])
                xl = 10 ** np.interp(yl, le[ok][o], lw_[ok][o])
                lab = rf"$10^{{{int(np.log10(d))}}}$"
                ax.text(xl * 4, 10 ** yl, (r"$\delta=$" + lab) if k == 0 else lab, fontsize=FS_NOTE, color=darker(col),
                        ha="right", va="center", bbox=BB, zorder=4)
            ax.plot(*c["szego"], "-^", color=RED, ms=3.0, lw=1.1, zorder=5)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 3e-21); ax.set_ylim(3e-16, 3)
            ax.xaxis.set_major_locator(FixedLocator(10.0 ** -np.arange(0, 21, 4))); ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_locator(LogLocator(base=1e3, numticks=10)); ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xlabel(r"ground-state weight $w_0$"); ax.set_ylabel(r"$|E-E_0|$")
            ax.text(0.97, 0.13, LAB[name], transform=ax.transAxes, ha="right", va="bottom")
            mark_reference_weights(ax, models[name].P)
            panel_tag(ax, tag, 1.0)
        h = [Line2D([], [], color=RED, marker="^", ms=3.5, label=f"{OQSD} (no threshold)"),
             Line2D([], [], color=cmap(0.45), marker="s", ms=3.5, label=RTQKD + r", threshold $\delta$ (labels)"),
             Line2D([], [], color="0.6", ls="--", label="double-precision floor")]
        fig.legend(handles=h, loc="outside lower center", ncol=3)
        for ext in ("pdf", "png"):
            fig.savefig(SCRIPT_DIR / f"moments_threshold.{ext}", dpi=300)
        plt.close(fig)


def power_law_fits(sm, w, deltas, Dg, err, eps):
    """Fits N ~ w0^-p. Szego: weights w0 <= 1e-3. Moments: points limited by the threshold (w0 <= 1e-3 and
    delta*/f < eps tau/a). Returns {method: (p, log10 intercept, fitted weights)}."""
    NS = np.array([szego_cost(sm, i, eps)[0] for i in range(sm.W.size)])
    NM = np.array([moments_cost(w[i], deltas, Dg, err[i], eps, sm.unit) for i in range(w.size)])
    out = {}
    mS = sm.W <= 1e-3
    sl, b = np.polyfit(np.log10(sm.W[mS]), np.log10(NS[mS]), 1)
    out["szego"] = (-sl, b, sm.W[mS])
    mM = np.isfinite(NM[:, 0]) & (w <= 1e-3) & (NM[:, 2] / F_THRESH < eps / sm.unit)
    if mM.sum() > 2:
        sl, b = np.polyfit(np.log10(w[mM]), np.log10(NM[mM, 0]), 1)
        out["moments"] = (-sl, b, w[mM])
    return out


def figure_shots(models, tables):
    with plt.rc_context(article_rc(1.0)):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), layout="constrained")
        for ax, (name, sm), tag in zip(axes, models.items(), ("(a)", "(b)")):
            w, deltas, Dg, err = tables[name]
            fits = {}
            for eps in EPS_LIST:
                mfc = None if eps == EPS_LIST[0] else "white"
                et = rf"$10^{{{int(np.log10(eps))}}}$"
                NS = np.array([szego_cost(sm, i, eps)[0] for i in range(sm.W.size)])
                NM = np.array([moments_cost(w[i], deltas, Dg, err[i], eps, sm.unit)[0] for i in range(w.size)])
                ax.plot(sm.W, NS, "-^", color=RED, ms=3.0, mfc=mfc or RED, lw=1.0)
                ax.plot(w, NM, "-s", color=GRN, ms=3.2, mfc=mfc or GRN, lw=1.0)
                ax.text(sm.W[-1] * 0.4, NS[-1], et, fontsize=FS_NOTE, va="center", ha="left", color=RED)
                ax.text(w[0] * 2.5, NM[0], et, fontsize=FS_NOTE, va="center", ha="right", color=darker(GRN, 0.8))
                last = np.flatnonzero(np.isfinite(NM))[-1]
                if SHOW_CROSSES and last < w.size - 1:
                    ax.plot(w[last] * 0.15, NM[last], "x", color=GRN, ms=5, mew=1.0)
                fits[eps] = power_law_fits(sm, w, deltas, Dg, err, eps)
                for pf, b, wf in fits[eps].values():                 # power-law fits
                    ax.plot(wf, 10 ** b * wf ** (-pf), "--", color="k", lw=0.7, zorder=7)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(3e2, 1e-24)
            ax.set_ylim(1e-4, 1e76 if name == "hubbard" else 1e68)
            ax.xaxis.set_major_locator(FixedLocator(10.0 ** -np.arange(0, 21, 4))); ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_locator(LogLocator(base=1e10, numticks=10)); ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xlabel(r"ground-state weight $w_0$"); ax.set_ylabel("number of shots")
            ax.text(0.04, 0.95, LAB[name], transform=ax.transAxes, ha="left", va="top")
            ax.text(0.04, 0.85, r"curve labels: $\varepsilon$", transform=ax.transAxes, ha="left", va="top",
                    fontsize=FS_NOTE, color="0.3")
            # fitted exponents (eps = 1e-6, 1e-10) and slope w0^-2 of the bound of Kirby et al.
            et = ", ".join(rf"$10^{{{int(np.log10(e))}}}$" for e in EPS_LIST)
            rows = [(rf"fits $N\propto w_0^{{-p}}$ ($\varepsilon=$ {et})", "0.25")]
            for key, lab, col in (("szego", OQSD, RED), ("moments", RTQKD, darker(GRN, 0.8))):
                vals = ", ".join(f"{fits[e][key][0]:.2f}" for e in EPS_LIST if key in fits[e])
                rows.append((rf"{lab}: $p=$ {vals}", col))
            for k, (txt, col) in enumerate(rows):
                ax.text(0.97, 0.04 + 0.078 * (len(rows) - 1 - k), txt, transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=FS_NOTE, color=col)
            xg = np.array([1e-3, 1e-7])
            ax.plot(xg, 3e10 * (xg / xg[0]) ** -2.0, ":", color="0.4", lw=1.0)
            ax.text(xg[1] * 0.4, 3e10 * (xg[1] / xg[0]) ** -2.0, r"$w_0^{-2}$", fontsize=FS_NOTE, color="0.3", ha="left",
                    va="center")
            mark_reference_weights(ax, sm.P)
            panel_tag(ax, tag, 1.0)
        h = [Line2D([], [], color=RED, marker="^", ms=3.5, label=OQSD),
             Line2D([], [], color=GRN, marker="s", ms=3.5, label=RTQKD),
             Line2D([], [], color=GRN, marker="x", ls="none", ms=5, label=CROSS_LABEL),
             Line2D([], [], color="k", ls="--", lw=0.7, label="power-law fits")]
        if not SHOW_CROSSES:
            h = [x for x in h if x.get_label() != CROSS_LABEL]
        fig.legend(handles=h, loc="outside lower center", ncol=4, columnspacing=1.2, handlelength=1.8)
        for ext in ("pdf", "png"):
            fig.savefig(SCRIPT_DIR / f"moments_shots.{ext}", dpi=300)
        plt.close(fig)


# ------------------------------------------------------------------ numbers quoted in the paper
def report(models, tables, curves):
    for name, sm in models.items():
        w, deltas, Dg, err = tables[name]
        gap = sm.P.E1 - sm.P.E_exact
        print(f"===== {name} : a/tau = {sm.unit:.3f}, w_neel = {sm.P.w_neel:.4f}, E1 - E0 = {gap:.4f}, D grid {list(Dg)}")
        best = np.nanmin(err, axis=-1)
        for k, d in enumerate(deltas):
            ok = (best[:, k] > 1e-11) & (best[:, k] < 1e-3)
            ex = best[:, k] > 0.5 * gap
            c = best[ok, k] * w[ok] / d
            sl = np.polyfit(np.log10(w[ok]), np.log10(best[ok, k]), 1)[0] if ok.sum() > 2 else np.nan
            print(f"  delta = {d:.0e} : err w0/delta in [{c.min():.1e}, {c.max():.1e}], slope {sl:.2f} ; "
                  f"excited level for w0 <= {w[ex].max():.0e}" if ex.any() else f"  delta = {d:.0e} : c in [{c.min():.1e}, {c.max():.1e}]")
        ws, es = curves[name]["szego"]
        print(f"  Szego : max error over all w0 = {es.max():.1e} (floor {curves[name]['floor']:.1e})")
        for eps in EPS_LIST:
            NS = np.array([szego_cost(sm, i, eps) for i in range(sm.W.size)])
            NM = np.array([moments_cost(w[i], deltas, Dg, err[i], eps, sm.unit) for i in range(w.size)])
            lS = np.interp(np.log10(w[::-1]), np.log10(sm.W[::-1]), np.log10(NS[::-1, 0]))[::-1]
            okM = np.isfinite(NM[:, 0])
            ft = power_law_fits(sm, w, deltas, Dg, err, eps)
            fitS, fitM = -ft["szego"][0], (-ft["moments"][0] if "moments" in ft else np.nan)
            print(f"  eps = {eps:.0e} : Szego N ~ w0^{fitS:.2f} (w0 <= 1e-3), moments N ~ w0^{fitM:.2f} (threshold-limited) ; "
                  f"moments reach eps down to w0 = {w[okM].min():.0e}")
            print("     w0 : log10 N_Szego (D) | log10 N_moments (D, delta*) | log10 ratio")
            for i in range(w.size):
                if okM[i] and (i < 2 or i % 2 == 0 or i == np.flatnonzero(okM)[-1]):
                    j = sm.nearest(w[i], sm.W)
                    print(f"     {w[i]:.0e} : {lS[i]:5.1f} (D={NS[j, 1]:.0f}) | {np.log10(NM[i, 0]):5.1f} (D={NM[i, 1]:.0f}, "
                          f"delta*={NM[i, 2]:.0e}) | {lS[i] - np.log10(NM[i, 0]):5.1f}")


def report_depths(models, eps=1e-6, weights=(6e-3, 7e-5, 1e-8, 1.5e-12), shown=(1e-6, 1e-10, 1e-14)):
    """Table I: noiseless depth needed to reach eps, Szego and moments at fixed delta (double precision).
    At delta = 1e-14 the threshold is close to machine precision: the double-precision value is checked with the
    extended-precision evaluations of depth_ext_check.py (cache <prefix>_depth_ext.npz): the entry is declared not
    reached if the error exceeds eps at D0, D0+1 or D0+2, or 2 eps at a larger dimension (D0: depth read in double
    precision)."""
    import os
    print(f"===== Table I : depth to reach eps = {eps:.0e} (noiseless)")
    for name, sm in models.items():
        f = f"{fn.RES}/{fn.PREFIX[name]}_depth_ext.npz"
        ext = dict(np.load(f)) if os.path.exists(f) else {}
        for w0 in weights:
            i, j = sm.nearest(w0, sm.W), sm.nearest(w0, sm.dd["w0"])
            DM = dict(zip(sm.deltas, sm.depth_moments(eps, j)))
            d14 = min(DM, key=lambda d: abs(np.log10(d) + 14))
            if DM[d14]:                                             # same criterion as depth_ext_check.py
                e = {int(k.split("D")[1]): v[2] for k, v in ext.items() if k.startswith(f"w{j}_D")}
                if any(v >= (eps if D <= DM[d14] + 2 else 2 * eps) for D, v in e.items() if D >= DM[d14]):
                    DM[d14] = None
            print(f"  {name} w0 = {sm.dd['w0'][j]:.1e} (Szego at {sm.W[i]:.1e}) : Szego {sm.depth_szego(eps, i)} | moments "
                  + ", ".join(f"delta={d:.0e}: {DM[d] if DM[d] else '---'}" for d in shown))


def report_amplification(models, tables, eps=1e-6):
    """Total calls to U: Szego with post-selection, with exact amplitude amplification (step n: ~ (pi/2) Lambda_n n
    calls per accepted sample, circuits of ~ (pi/2) Lambda_n n calls), and moments."""
    print(f"===== total calls to U at eps = {eps:.0e} (log10) : Szego post-selection | amplified (deepest circuit) | moments")
    for name, sm in models.items():
        w, deltas, Dg, err = tables[name]
        for i in range(0, w.size, 2):
            NM, DM, _ = moments_cost(w[i], deltas, Dg, err[i], eps, sm.unit)
            j = sm.nearest(w[i], sm.W)
            D = sm.depth_szego(eps, j)
            L = np.asarray(sm.rec[j]["Lu"], float)[:D]
            n = np.arange(D) + 1.0
            s = eps / sm.unit
            ps, aa, depth = np.sum(n * L ** 2) / s ** 2, np.pi / 2 * np.sum(n * L) / s ** 2, np.pi / 2 * D * L[-1]
            cm = NM * (DM + 1) / 2 if np.isfinite(NM) else np.nan
            print(f"  {name} w0 = {w[i]:.0e} : {np.log10(ps):5.1f} | {np.log10(aa):5.1f} ({np.log10(depth):4.1f}) | {np.log10(cm):5.1f}")


if __name__ == "__main__":
    models = {n: fn.NoiselessData(n) for n in ("hubbard", "j1j2")}
    tables = {n: moments_table(n) for n in models}
    curves = {n: fn.curves(n) for n in models}
    figure_threshold(curves, models)
    figure_shots(models, tables)
    report(models, tables, curves)
    report_depths(models)
    report_amplification(models, tables)
