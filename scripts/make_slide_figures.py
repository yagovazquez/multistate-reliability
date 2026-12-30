"""Figures used only in the slides (slides/figures/)."""

from math import factorial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_style import BLUE, ORANGE, STYLES, save, use_style

from multistate_reliability import reliability
from multistate_reliability import repair as rep
from multistate_reliability.pipeline import models

FIGURES = Path(__file__).resolve().parent.parent / "slides" / "figures"


def erlang(t, m, lam):
    """Erlang density of order m and rate lam."""
    return lam**m * t ** (m - 1) * np.exp(-lam * t) / factorial(m - 1)


def ph_shapes():
    """Left: shapes within the PH class. Right: Erlang densities with mean 1 and
    increasing order, which concentrate around t = 1 (a deterministic time)."""
    t = np.linspace(1e-4, 3.5, 700)
    shapes = [
        ("Exponential", np.exp(-t)),
        ("Erlang (4 phases)", erlang(t, 4, 4.0)),
        ("Hyperexponential", 0.7 * 3 * np.exp(-3 * t) + 0.3 * 0.5 * np.exp(-0.5 * t)),
        ("Bimodal mixture", 0.35 * erlang(t, 3, 7.5) + 0.65 * erlang(t, 14, 7.0)),
    ]
    with plt.rc_context({"font.size": 12, "lines.linewidth": 1.9}):
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
        for (label, f), style in zip(shapes, STYLES):
            axes[0].plot(t, f, label=label, **style)
        axes[0].set_xlim(0, 3.5)
        axes[0].set_ylim(0, 2.2)
        axes[0].set_xlabel("$t$")
        axes[0].set_ylabel("$f(t)$")
        axes[0].set_title("Variety of shapes", fontsize=12)
        axes[0].legend(fontsize=10)

        for m, style in zip([1, 3, 10, 40], STYLES):
            axes[1].plot(t, erlang(t, m, float(m)), label=f"$m={m}$", **style)
        axes[1].axvline(1.0, color="0.4", lw=0.8, ls=(0, (2, 2)))
        axes[1].set_xlim(0, 2.5)
        axes[1].set_ylim(0, 2.8)
        axes[1].set_xlabel("$t$")
        axes[1].set_title("Erlang, mean 1, m phases", fontsize=12)
        axes[1].legend(fontsize=10)
        fig.tight_layout()
        save(fig, FIGURES / "ph_shapes.pdf")


def map_arrivals(seed=7):
    """Arrivals of a Poisson process and of an interrupted Poisson process (IPP),
    a MAP of order 2, with the same mean arrival rate."""
    rng = np.random.default_rng(seed)
    horizon = 30.0
    lam_on, gamma, omega = 4.0, 0.35, 0.35  # rate while on, on -> off, off -> on
    mean_rate = lam_on * omega / (gamma + omega)  # = theta D1 e

    n = rng.poisson(mean_rate * horizon)
    poisson = np.sort(rng.uniform(0, horizon, n))

    ipp, on_periods, t, on = [], [], 0.0, True
    while t < horizon:
        duration = rng.exponential(1 / (gamma if on else omega))
        end = min(t + duration, horizon)
        if on:
            on_periods.append((t, end))
            k = rng.poisson(lam_on * (end - t))
            ipp.extend(rng.uniform(t, end, k))
        t, on = end, not on

    with plt.rc_context({"font.size": 12}):
        fig, ax = plt.subplots(figsize=(6.4, 1.6))
        for a, b in on_periods:
            ax.axvspan(a, b, ymin=0.08, ymax=0.42, color=ORANGE, alpha=0.12, lw=0)
        ax.vlines(poisson, 0.62, 0.88, color=BLUE, lw=1.1)
        ax.vlines(np.sort(ipp), 0.12, 0.38, color=ORANGE, lw=1.1)
        ax.set_yticks([0.25, 0.75])
        ax.set_yticklabels(["MAP (IPP)", "Poisson"])
        ax.set_ylim(0, 1)
        ax.set_xlim(0, horizon)
        ax.set_xlabel("$t$")
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        fig.tight_layout()
        save(fig, FIGURES / "map_arrivals.pdf")


def results():
    """Reliability without and with repairs, with block 1-2 as a reference."""
    m = models()
    original, extended = (rep.analyse(rep.SYSTEMS[s]) for s in ("original", "extended"))
    block_12 = rep.analyse(((1, 2),))
    left = [
        ("Original", m["Original system"]),
        ("Extended", m["Extended system"]),
        ("Block 1-2", m["Parallel block 1-2"]),
        ("Block 3-4", m["Parallel block 3-4"]),
    ]
    right = [
        ("Original", (original.alpha, original.T)),
        ("Extended", (extended.alpha, extended.T)),
        ("Block 1-2", (block_12.alpha, block_12.T)),
    ]
    with plt.rc_context({"font.size": 11.5, "lines.linewidth": 1.9}):
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
        panels = ((left, 0.6, "Without repair"), (right, 2.5, "With repair"))
        for ax, (series, t_max, title) in zip(axes, panels):
            times = np.linspace(0, t_max, 251)
            for (label, (alpha, T)), style in zip(series, STYLES):
                ax.plot(times, reliability(alpha, T, times), label=label, **style)
            ax.set_title(title, fontsize=11.5)
            ax.set_xlim(0, t_max)
            ax.set_ylim(0, 1)
            ax.set_xlabel("t (years)")
            ax.legend(fontsize=9.5)
        axes[0].set_ylabel("R(t)")
        axes[1].set_xticks(np.arange(0, 2.51, 0.5))
        # The extended system and block 1-2 almost overlap (MTTF 0.8144 vs 0.8179)
        x = 0.75
        axes[1].annotate(
            "Extended ≈ Block 1-2",
            xy=(x, float(reliability(block_12.alpha, block_12.T, x))),
            xytext=(1.05, 0.52),
            fontsize=9,
            color="0.25",
            arrowprops=dict(arrowstyle="->", color="0.35", lw=0.8),
        )
        fig.tight_layout()
        save(fig, FIGURES / "results.pdf")


def main():
    use_style()
    ph_shapes()
    map_arrivals()
    results()
    print(f"Figures written to {FIGURES}")


if __name__ == "__main__":
    main()
