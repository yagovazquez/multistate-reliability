# Multi-State Models in Reliability

[![Tests](https://github.com/yagovazquez/multistate-reliability/actions/workflows/tests.yml/badge.svg)](https://github.com/yagovazquez/multistate-reliability/actions/workflows/tests.yml)
[![PDF](https://github.com/yagovazquez/multistate-reliability/actions/workflows/pdf.yml/badge.svg)](https://github.com/yagovazquez/multistate-reliability/actions/workflows/pdf.yml)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-blue.svg)](LICENSE-CC-BY-4.0)

Bachelor's thesis in Mathematics (University of Granada, December 2026, grade 9.5/10), with the Python code that produces all its results.

**[Read the thesis (PDF)](thesis/thesis.pdf)** · **[See the slides (PDF)](slides/slides.pdf)**

## Overview

Many real systems do not simply work or fail: they degrade through intermediate performance levels. The usual way to evaluate such a *multi-state system* is to enumerate every combination of states and fill in the generator of a Markov chain entry by entry. This grows quickly and hides the structure of the system.

This thesis builds the same models from small matrices, one per component:

- **Without repairs**, the lifetime of the system is a phase-type variable, obtained from those of its components with Kronecker products and sums (maximum for parallel blocks, minimum for series).
- **With repairs**, the generator of the whole system is the Kronecker sum of the generators of its components, and the time to first failure is again phase-type.

The method is applied to a fluid transmission system from Lisnianski, Frenkel and Ding (2010), extended here with a fourth pipe:

```mermaid
flowchart LR
    C((C)) --- P1["Pipe 1<br/>levels 0, 1.5"] --- D((D))
    C --- P2["Pipe 2<br/>levels 0, 2"] --- D
    D --- P3["Pipe 3<br/>levels 0, 1.8, 4"] --- E((E))
    D --- P4["Pipe 4 (added)<br/>levels 0, 1.8, 4"] --- E
```

## Results

| Measure | Original (3 pipes) | Extended (4 pipes) | Gain |
|---|---:|---:|---:|
| Mean time to failure without repairs (years) | 0.1278 | 0.1527 | +19.5% |
| Mean time to failure with repairs (years) | 0.5673 | 0.8144 | +43.6% |
| Stationary availability | 0.9879 | 0.9927 | |

<p align="center">
  <img src="docs/images/reliability.png" width="560" alt="Reliability of the original and extended systems, with and without repairs">
</p>

The fourth pipe helps less than expected because the system is limited by the block of pipes 1 and 2, whose mean time to failure is 0.1840 years without repairs and 0.8179 with them. The representation shows this directly, since the lifetime of the system is a minimum over its two blocks. The most efficient way to improve reliability further is therefore to reinforce this first block, the weakest link, rather than the second.

For example, with repairs, adding a copy of pipe 1 to the first block would raise the mean time to failure of the extended system from 0.81 to 7.54 years, while adding a copy of pipe 3 to the second block would leave it at 0.82. (This comparison was made after the thesis, with the same code.)

## Quick start

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/yagovazquez/multistate-reliability.git
cd multistate-reliability
uv run pytest                        # run the tests
uv run python scripts/reproduce.py   # regenerate every table and figure
```

With pip, run `pip install -e ".[figures]"` and then `python scripts/reproduce.py`.

The library can also be used on its own:

```python
import numpy as np
from multistate_reliability import mean, ph_max, ph_min, reliability

# Two phase-type lifetimes (alpha, T): an exponential and a two-stage degradation
X = np.array([1.0]), np.array([[-7.0]])
Y = np.array([1.0, 0.0]), np.array([[-10.0, 10.0], [0.0, -7.0]])

parallel = ph_max(*X, *Y)        # fails when both have failed
system = ph_min(*parallel, *Y)   # in series with another unit like Y

print(mean(*system))              # 0.1691
print(reliability(*system, 0.1))  # 0.7154
```

## Repository structure

```
src/multistate_reliability/
    phase_type.py    phase-type distributions and their closure properties
    pipeline.py      the pipeline system without repairs
    repair.py        the pipeline system with repairs
scripts/             generate the tables and figures
tests/               closed-form checks and every number published in the thesis
thesis/              LaTeX source and PDF of the thesis
slides/              LaTeX source and PDF of the defence slides
```

The tests compare the code with closed-form results, check the Kronecker generator against one built state by state, and verify the numbers printed in the thesis. To compile the documents, run `latexmk -pdf thesis` in `thesis/` or `latexmk -pdf slides` in `slides/`.

## Contents of the thesis

1. **Continuous-time Markov chains**: Kolmogorov equations, generators and limiting distributions.
2. **Phase-type distributions and Markovian arrival processes**: closure properties, representations and fitting with the EM algorithm.
3. **Multi-state systems**: structure functions, demand, reliability measures and their Markovian evaluation.
4. **Application**: the extended pipeline system, without and with repairs.

### Connection with machine learning

Chapter 2 covers ideas that also appear in probabilistic machine learning. A phase-type distribution is a latent-variable model: only the absorption time is observed, not the phases visited. It is fitted with the EM algorithm using forward and backward vectors, as in the Baum–Welch algorithm for hidden Markov models. Markovian arrival processes are likewise driven by a hidden Markov chain. The thesis presents this fitting theory, but the code does not implement it.

## About this version

The thesis was written and defended in Spanish as *Modelos multi-estados en el campo de la Fiabilidad*, supervised by Juan Eloy Ruiz Castro (Head of the Department of Statistics and Operations Research, University of Granada). This repository contains an English translation. The translation and the reorganisation of the code into this repository were done with the help of an AI assistant.

## Licence and citation

The code is released under the [MIT License](LICENSE). The thesis and the slides (`thesis/` and `slides/`) and the images in `docs/` are released under [CC BY 4.0](LICENSE-CC-BY-4.0). To cite this work, use the "Cite this repository" button on GitHub or [`CITATION.cff`](CITATION.cff).
