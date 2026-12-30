"""Write the tables of Chapter 4 as LaTeX files in thesis/tables/.

Also prints the figures quoted in the text that do not appear in any table.
"""

from pathlib import Path

import numpy as np

from multistate_reliability import mean
from multistate_reliability import repair as rep
from multistate_reliability.pipeline import TIMES, models, summary

TABLES = Path(__file__).resolve().parent.parent / "thesis" / "tables"


def tabular(columns, header, body):
    """Booktabs tabular; None in the body stands for a horizontal rule."""
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *header, r"\midrule"]
    lines += [r"\midrule" if row is None else " & ".join(row) + r" \\" for row in body]
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def num(x):
    """Level or performance without trailing zeros (4, 1.8, 3.5)."""
    return f"{x:g}"


def units_and_blocks(m):
    """Measures of the units and of the parallel blocks."""
    header = [
        r"Variable & Order & Mean & Std.\ dev. & " + " & ".join(f"$R({t})$" for t in TIMES) + r" \\"
    ]
    body = []
    for name in ("Pipe 1", "Pipe 2", "Parallel block 1-2", None, "Pipes 3 and 4",
                 "Parallel block 3-4"):
        if name is None:
            body.append(None)
            continue
        s = summary(*m[name])
        values = [s["mean"], s["std"], *s["R"]]
        body.append([name.replace("-", "--"), str(s["order"]), *(f"{x:.4f}" for x in values)])
    return tabular("l" + "r" * (3 + len(TIMES)), header, body)


def systems_without_repair(m):
    """Comparison of the original and extended systems without repairs."""
    systems = [summary(*m["Original system"]), summary(*m["Extended system"])]
    body = [
        ["Order of the representation", *(str(s["order"]) for s in systems)],
        [r"$\mathrm{MTTF}$ (years)", *(f"{s['mean']:.4f}" for s in systems)],
        ["Standard deviation (years)", *(f"{s['std']:.4f}" for s in systems)],
        ["Coefficient of variation", *(f"{s['std'] / s['mean']:.3f}" for s in systems)],
    ]
    for i, t in enumerate(TIMES):
        body.append([f"$R({t})$", *(f"{s['R'][i]:.4f}" for s in systems)])
    return tabular("lrr", [r"Measure & Original system & Extended system \\"], body)


def state_performance(extended):
    """Performance of the 36 states: row (G1, G2), column (G3, G4).

    Read by rows, it is the vector g in Kronecker order.
    """
    n1, n2, n3, n4 = (rep.LEVELS[j] for j in (1, 2, 3, 4))
    rows = [(a, b) for a in n1 for b in n2]
    cols = [(a, b) for a in n3 for b in n4]
    g = extended.performance.reshape(len(rows), len(cols))
    header = [
        r"\multicolumn{2}{r|}{$(G_3,G_4)$} & "
        + " & ".join(rf"{{\scriptsize $({num(a)},{num(b)})$}}" for a, b in cols) + r" \\",
        r"\multicolumn{2}{r|}{$G_3+G_4$} & " + " & ".join(num(a + b) for a, b in cols) + r" \\",
        r"\midrule",
        rf"$(G_1,G_2)$ & $G_1+G_2$ & \multicolumn{{{len(cols)}}}{{c}}{{$G$}} \\",
    ]
    body = [
        [f"$({num(a)},{num(b)})$", num(a + b), *(r"\textbf{0}" if x == 0 else num(x) for x in row)]
        for (a, b), row in zip(rows, g)
    ]
    return tabular("cc|" + "c" * len(cols), header, body)


def performance_distribution(original, extended, times=(0.01,)):
    """Distribution of G(t) at some times and in the limit."""
    values = np.unique(extended.performance)
    header = ["System & Time & " + " & ".join(f"$P\\{{G={num(v)}\\}}$" for v in values) + r" \\"]
    body = []
    for name, system in (("Original", original), ("Extended", extended)):
        if body:
            body.append(None)
        distributions = [(f"$t={t}$", rep.state_distribution(system.generator, t)) for t in times]
        distributions.append((r"$t\to\infty$", system.stationary))
        for label, p in distributions:
            body.append([name, label, *(f"{p[system.performance == v].sum():.4f}" for v in values)])
    return tabular("ll" + "r" * len(values), header, body)


def systems_with_repair(original, extended, m):
    """Measures of the original and extended systems with repairs."""
    systems = (original, extended)
    without = [mean(*m["Original system"]), mean(*m["Extended system"])]
    body = [
        ["Number of states", *(str(len(s.generator)) for s in systems)],
        ["Acceptable states", *(str(len(s.acceptable)) for s in systems)],
        [r"Stationary availability $A_{\infty}$", *(f"{s.availability:.4f}" for s in systems)],
        [r"Stationary mean performance $G_{\infty}$",
         *(f"{s.mean_performance:.4f}" for s in systems)],
        [r"$\mathrm{MTTF}$ with repair (years)", *(f"{s.mttf:.4f}" for s in systems)],
        [r"$\mathrm{MTTF}$ without repair (years)", *(f"{x:.4f}" for x in without)],
    ]
    return tabular("lrr", [r"Measure & Original system & Extended system \\"], body)


def print_quoted_figures(original, extended, m):
    """Numbers quoted in the text that do not appear in the tables."""
    without = [mean(*m["Original system"]), mean(*m["Extended system"])]
    block_12, block_34 = rep.analyse(((1, 2),)), rep.analyse(((3, 4),))
    pi = extended.stationary.reshape(4, 9)  # rows (G1, G2), columns (G3, G4)
    eigenvalues = np.sort(np.linalg.eigvals(extended.generator).real)
    print(f"MTTF gain from pipe 4, without repairs: {100 * (without[1] / without[0] - 1):.1f} %")
    print(f"MTTF gain from pipe 4, with repairs: {100 * (extended.mttf / original.mttf - 1):.1f} %")
    print(f"Repairs multiply the MTTF of the extended system by {extended.mttf / without[1]:.1f}")
    print(f"MTTF of the blocks with repairs: 1-2 = {block_12.mttf:.4f}, 3-4 = {block_34.mttf:.1f}")
    print(f"Stationary probability of a failed block: 1-2 = {pi[-1].sum():.6f}, "
          f"3-4 = {pi[:, -1].sum():.6f}")
    print(f"Non-zero eigenvalue of Q closest to zero: {eigenvalues[-2]:.4f}")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    m = models()
    original, extended = (rep.analyse(rep.SYSTEMS[s]) for s in ("original", "extended"))
    tables = {
        "units_and_blocks": units_and_blocks(m),
        "systems_without_repair": systems_without_repair(m),
        "state_performance": state_performance(extended),
        "performance_distribution": performance_distribution(original, extended),
        "systems_with_repair": systems_with_repair(original, extended, m),
    }
    for name, content in tables.items():
        (TABLES / f"{name}.tex").write_text(content, encoding="utf-8")
    print(f"{len(tables)} tables written to {TABLES}")
    print_quoted_figures(original, extended, m)


if __name__ == "__main__":
    main()
