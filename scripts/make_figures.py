"""Figures of Chapter 4 (thesis/figures/) and of the README (docs/images/)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_style import BLUE, ORANGE, STYLES, save, use_style

from multistate_reliability import density, reliability
from multistate_reliability import repair as rep
from multistate_reliability.pipeline import models

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "thesis" / "figures"
IMAGES = ROOT / "docs" / "images"

T_MAX = 0.8
TIMES = np.linspace(0.0, T_MAX, 401)


def curves(ax, series, function, ylabel):
    """Plot R(t) or f(t) for several phase-type representations."""
    for (label, (alpha, T)), style in zip(series, STYLES):
        ax.plot(TIMES, function(alpha, T, TIMES), label=label, **style)
    ax.set_xlabel("$t$ (years)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, T_MAX)
    ax.legend()


def block_reliability(m):
    """Reliability of the parallel blocks and of their units."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    left = ("Pipe 1", "Pipe 2", "Parallel block 1-2")
    right = ("Pipes 3 and 4", "Parallel block 3-4")
    for ax, names, ylabel in zip(axes, (left, right), ("$R(t)$", "")):
        curves(ax, [(name, m[name]) for name in names], reliability, ylabel)
        ax.set_title(names[-1], fontsize=10)
    axes[0].set_ylim(0, 1)
    fig.tight_layout()
    save(fig, FIGURES / "block_reliability.pdf")


def system_reliability_density(m):
    """Reliability and density of the original and extended systems."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    names = ("Original system", "Extended system", "Parallel block 1-2", "Parallel block 3-4")
    series = [(name, m[name]) for name in names]
    curves(axes[0], series, reliability, "$R(t)$")
    axes[0].set_ylim(0, 1)
    curves(axes[1], series[:2], density, "$f(t)$")
    axes[1].set_ylim(bottom=0)
    fig.tight_layout()
    save(fig, FIGURES / "system_reliability_density.pdf")


def availability_with_repair(systems):
    """Availability and mean performance with repairs."""
    times = np.linspace(0.0, 0.08, 321)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    for (name, s), style in zip(systems.items(), STYLES):
        measures = rep.transient_measures(s.performance, s.generator, times)
        for ax, values, limit in zip(axes, measures, (s.availability, s.mean_performance)):
            ax.plot(times, values, label=f"{name} system", **style)
            ax.axhline(limit, color=style["color"], lw=0.7, ls=":")
    axes[0].set_ylabel("$A(t)$")
    axes[1].set_ylabel("$E[G(t)]$")
    for ax in axes:
        ax.set_xlabel("$t$ (years)")
        ax.set_xlim(0, times[-1])
        ax.legend()
    fig.tight_layout()
    save(fig, FIGURES / "availability_with_repair.pdf")


def reliability_with_repair(m, systems, path, **kwargs):
    """Reliability with and without repairs."""
    times = np.linspace(0.0, 1.5, 301)
    series = [
        ("Original, no repair", *m["Original system"], dict(color=BLUE, ls=":")),
        ("Extended, no repair", *m["Extended system"], dict(color=ORANGE, ls=":")),
        ("Original, with repair", systems["Original"].alpha, systems["Original"].T,
         dict(color=BLUE, ls="-")),
        ("Extended, with repair", systems["Extended"].alpha, systems["Extended"].T,
         dict(color=ORANGE, ls="--")),
    ]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for label, alpha, T, style in series:
        ax.plot(times, reliability(alpha, T, times), label=label, **style)
    ax.set_xlabel("$t$ (years)")
    ax.set_ylabel("$R(t)$")
    ax.set_xlim(0, times[-1])
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    save(fig, path, **kwargs)


def main():
    use_style()
    m = models()
    systems = {
        "Original": rep.analyse(rep.SYSTEMS["original"]),
        "Extended": rep.analyse(rep.SYSTEMS["extended"]),
    }
    block_reliability(m)
    system_reliability_density(m)
    availability_with_repair(systems)
    reliability_with_repair(m, systems, FIGURES / "reliability_with_repair.pdf")
    reliability_with_repair(m, systems, IMAGES / "reliability.png", dpi=220)
    print(f"Figures written to {FIGURES} and {IMAGES}")


if __name__ == "__main__":
    main()
