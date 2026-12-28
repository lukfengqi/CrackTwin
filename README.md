# CrackTwin

[![Python](https://img.shields.io/badge/Python-3.12-316899)](pyproject.toml)
[![Scorer](https://img.shields.io/badge/scorer-standard%20library-087f75)](cracktwin/scoring.py)
[![Planner](https://img.shields.io/badge/planner-C%2B%2B17-40536b)](cracktwin/native)
[![Results](https://img.shields.io/badge/results-10%20tables-985127)](docs/results/README.md)

Research code for **When repeated detections reverse the ranking of review queues for automated crack inspection**
Fengqi Lu · Guidaojiaotong Polytechnic Institute

[Quick start](#quick-start) · [Score a queue](docs/SCORING.md) · [Rebuild a queue](docs/PLANNING.md) · [Reproduce the analysis](docs/REPRODUCTION.md) · [Results](docs/results/README.md) · [Data sources](docs/DATA.md)

A second trace along an already reviewed crack can raise conventional F1 even when it covers no new reference length. CrackTwin scores each prefix of an ordered review queue and uses maximum flow to give each unit of annotated centerline at most one credit.

<p align="center">
  <img width="100%" src="assets/review.png" alt="One more masonry trace raises conventional F1 by 0.52 percentage points and lowers single-credit F1 by 3.69. At full allowance the two scores disagree about the preferred queue in 42 of 42 batches, compared with 9 at comparable expenditure.">
</p>

The example compares the restricted planner with Marginal on Crack900. The underlying [action](docs/results/numbers/example.json) and [batch scores](docs/results/numbers/competition_batches.csv) are included.

## Quick start

Use Python 3.12. The first two commands after cloning need only the Python standard library.

```bash
git clone https://github.com/lukfengqi/CrackTwin.git
cd CrackTwin
python -B tools/verify_results.py
python -B tools/score_queue.py demo_data/toy_queue.json --prefixes
```

The first check verifies file hashes and reconstructs the comparisons from recorded scores. The second scores two queues against the same 20-pixel reference.

| Queue | Submitted length | Conventional F1 (O) | Single-credit F1 (U) |
|---|---:|---:|---:|
| Short | 8 | 0.5714 | 0.5714 |
| Two identical 10-pixel traces | 20 | 0.6667 | 0.5000 |

## Run the experiments

Create a virtual environment with `python -m venv .venv`. On Windows, activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell. On Linux or macOS, use `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python -B tests/test_queue.py
python -B tests/test_flow.py
```

**Replay all 123 batches on CPU.** This mode uses the stored sample-level assignments. It recalculates the segment-level scores, comparisons and plots. Choose a new output directory for each run.

```bash
python -B tools/reproduce.py --out outputs/replay
python -B tools/check_run.py outputs/replay
```

**With a C++17 compiler**, you can also generate a queue from 16,739 candidate proposals in one 12-photo batch and recompute the sample-level assignments at three matching radii.

```bash
python -B tools/plan_queue.py
python -B tools/reproduce.py --points --proof --out outputs/full
python -B tools/check_run.py outputs/full
```

The [reproduction guide](docs/REPRODUCTION.md) covers one-command scripts, validation, expected outputs and figure generation. All calculations run offline once dependencies are installed.

## What changes the ranking?

The replay includes **1,437 photographs from 13 collections**, organized into six groups. Sixteen greedy rules yield 120 unordered rule pairs per group. A reversal requires the two score margins to have strictly opposite signs.

| Question | Finding | Source |
|---|---:|---|
| How often do O and U reverse a pair at full allowance? | 175 / 720 | [Pair comparisons](docs/results/tables/Table_07.csv) |
| How many of these reversals does the aggregate length cap recover? | 165 / 175 | [Cap and spatial matching](docs/results/numbers/rules_summary.csv) |
| How many pairs reverse at the earlier common stop? | 194 / 720 | [Stopping conditions](docs/results/numbers/rules_persistence.csv) |
| How many later Marginal actions in masonry raise O and lower U? | 1,409 / 2,788 | [Action increments](docs/results/numbers/increment_totals.csv) |

The same queues are rescored in each comparison. A rule appears in multiple pairs. The counts describe the recorded workload. All six groups informed development, and costs are simulated review units. The [results guide](docs/results/README.md) includes the façade case and the effect of interruption on planner rankings.

## Repository layout

```text
cracktwin/      Polyline scorer, flow solver, native planner and replay modules
configs/        Restricted planner settings
demo_data/      Analytical example and one batch of numerical prediction fields
data/           Hashed replay inputs, contact graphs, fixed queues and study records
docs/           Protocol, source credits, data dictionary and analysis plans
  results/      Ten manuscript tables and machine-readable measurements
scripts/        Bash and PowerShell entry points
tests/          Analytic cases, cut enumeration and expected planner output
tools/          Scoring, planning, replay, comparison and plotting commands
```

## Scope and citation

The release starts from prepared polylines, cached prediction fields or archived contacts. It supports the numerical analyses and a worked planning example. Regenerating predictions from raw images requires the upstream segmentation networks, preprocessing and candidate generator. The [data guide](docs/DATA.md) describes the available inputs, provenance and reuse conditions.

If you use this work, cite the [software record](CITATION.cff) and the [original collections](docs/sources.csv) relevant to your analysis.

```bibtex
@software{lu_cracktwin,
  author  = {Lu, Fengqi},
  title   = {{CrackTwin}: Scoring interrupted crack review queues},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/lukfengqi/CrackTwin}
}
```
