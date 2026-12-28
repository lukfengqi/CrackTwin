# Reproducing the numerical analysis

[Home](../README.md) · [Data](DATA.md) · [Results](results/README.md) · [Input hashes](../data/INPUT_SHA256.txt)

## Choose a starting point

Run commands from the directory containing `README.md`. Use an unmodified checkout or an extracted GitHub source archive. Keep Python assertions enabled. Default outputs are written to `outputs/`. The commands do not fetch images, contact a server or require CUDA.

| Goal | Command | Requirements |
|---|---|---|
| Check the release and reconstruct ranking counts | `python -B tools/verify_results.py` | Python standard library |
| Calculate scores on an ordered batch | `python -B tools/score_queue.py demo_data/toy_queue.json --prefixes` | Python standard library |
| Check analytic cases and small flow networks | `python -B tests/test_queue.py` and `python -B tests/test_flow.py` | Python and NumPy |
| Select and order proposals on one saved batch | `python -B tools/plan_queue.py` | NumPy and C++17 |
| Replay with stored point assignments, skip plots | `python -B tools/reproduce.py --no-figures --out outputs/numeric` | NumPy |
| Regenerate numerical outputs and plots | `python -B tools/reproduce.py --out outputs/plots` | NumPy, Matplotlib, Pillow |
| Also rebuild point assignments and small previews | `python -B tools/reproduce.py --points --proof --out outputs/full` | Python packages and C++17 |
| Compare a completed run to the reported values | `python -B tools/check_run.py outputs/full` | The chosen run directory and NumPy |
| Draw the graphical abstract | `python -B tools/graphical.py` | ReportLab and the fonts below |

Change the path passed to `check_run.py` to match the chosen replay. `--out` requires a fresh directory. Without it, a unique run is created under `outputs/`.

## Environment

The reference run used CPython 3.12 on 64-bit Windows. Use [requirements.txt](../requirements.txt) to install the versions used for that run. A C++17 compiler is needed only for planning and the optional point-level recomputation. With MSVC, install the C++ build tools and a Windows SDK. The helper tries the configured developer environment and standard Visual Studio locations. On Unix systems use GCC or Clang. The graphical abstract uses Arial and Times New Roman on Windows or Liberation Sans and Liberation Serif on Linux.

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux or macOS, in place of the Windows command
source .venv/bin/activate
```

After activating the appropriate environment, run `python -m pip install -r requirements.txt`. An editable install with `python -m pip install -e .` is optional and provides the `cracktwin-score` entry point. The full data replay runs from this source tree.

### Run the checks together

On Windows PowerShell, run `.\scripts\reproduce.ps1 -Points -Proof`. On Unix, run `sh scripts/reproduce.sh --points --proof`. Both scripts verify the release, run the two scoring tests, replay the study into a new directory and compare the outputs. Omit both flags to reuse the point assignment cache. The separate planner example is independent of these scripts.

## Validation

The repository manifest covers distributed files apart from `SHA256SUMS.txt` itself. The replay stages 41 immutable inputs and the original analysis plans in a disposable working directory. The historical plans are retrospective design records. Their internal identifiers and earlier figure labels are preserved for hash checks. Use [the table guide](results/README.md) to locate the manuscript results.

| Check | Expected result |
|---|---|
| Study size | 1,437 photographs, 123 batches, 6 groups |
| Ensemble graph replay | 5,166 traces, 10,455 full and truncated comparisons |
| Policy pairs | 175 reversals at full allowance and 194 at the earlier common stop, out of 720 each |
| Aggregate cap | 165 of the 175 full-allowance reversals, plus 4 cap-only reversals |
| Fixed comparison in Crack900 | 42 of 42 batches at full allowance, 9 of 42 at the earlier stop |
| Marginal action 80 in image 785 | O rises 0.52 percentage points and U falls 3.69 |
| Output comparison | 29 regenerated tables and 6 archived input records |

`tools/check_run.py` first compares bytes after decompression. It then allows small numerical differences in floating-point fields across environments (absolute tolerance `1e-8`, relative tolerance `1e-10`). The six input records must match exactly. The aggregate replay residual must be below `1e-7`. The check reports whether the run rebuilt point assignments.

## Run directory

- `run.log` captures the module sequence, checks and any failure.
- `results/verified_run.json` records the Python version, input digest, options and local elapsed times.
- `results/replay.json` records the trace counts, flow tests and largest discrepancy.
- `results/` and `comparator/` contain recomputed measurements. The [results index](results/README.md) maps them to the ten tables.
- `figures/` contains eight analytical plots in PDF, PNG and SVG, with additional small PNGs for `--proof`. The plot identifiers follow the archived analysis. The graphical abstract is generated separately in `outputs/CrackTwin_Graphical_Abstract.pdf`.

If a hash fails, compare the affected file with a fresh download of the same release. Avoid spreadsheet re-saves and automatic line-ending conversion. Keep failed run directories separate from later runs. If the native build fails, the cached numerical mode remains available and labels the point assignments as cached.

## Numerical stages

- [test_queue.py](../tests/test_queue.py) exercises the small open polyline evaluator.
- [audit.py](../cracktwin/replication/audit.py) checks archived ledgers and regenerates 300 comparison records in memory. These include the original comparisons and the one-step and earlier-charge families. The 10,000 resamples reuse common batch weights and reselect each applicable best rule. A separate analysis computes the exploratory half-width using 50,000 paired draws. Results include verification.json and the score and prefix tables.
- [replay.py](../cracktwin/replication/replay.py) solves segment-level flow from the graphs, checks random cuts and replays every ensemble path. The checks cover 5,166 traces and 10,455 paired records at terminal and truncated cutoffs. replay.json summarizes the residuals.
- [intervals.py](../cracktwin/replication/intervals.py) integrates over the union of actual cost boundaries and reports integer and earlier-stop trajectories. budget_points.csv stores absolute scores in percent and differences in percentage points. The value shared in the price column means the pair-specific earlier stop.
- [increments.py](../cracktwin/replication/increments.py) traces actions where O rises and U falls. [example.py](../cracktwin/replication/example.py) selects and verifies the illustration from the recorded coordinates. The eligible actions are a retrospective subset of late submissions in a single group.
- [bounds.py](../cracktwin/replication/bounds.py) computes the mixing certificate and records the maximizing choices for each batch in bound_witness.csv. These choices use outcomes and are unsuitable for deployment.
- [point_evaluation.py](../cracktwin/replication/point_evaluation.py) and [isolated.py](../cracktwin/replication/isolated.py) run with --points. [sensitivity.py](../cracktwin/replication/sensitivity.py) checks the sample-level score data. Any mismatch exceeding the numerical checks halts the run. [competition.py](../cracktwin/replication/competition.py) and [seed_checks.py](../cracktwin/replication/seed_checks.py) then use the verified cached assignments and compute segment-level credits and the associated decompositions. In particular, competition_photos.csv.gz contains the cut witness rows and the two capacities for each selected set.
- [rules.py](../cracktwin/replication/rules.py) compares every pair of calibrated rules with both planners excluded. The files report signs, counts, continuous differences and membership checks. A comparison can share actions, images or rules with other comparisons.
- [charge.py](../cracktwin/replication/charge.py) changes the effort proxy while retaining the committed routes. charge_summary.csv contains all 120 combinations of group, planner, chosen comparator endpoint and accounting rule.
- [plots.py](../cracktwin/replication/plots.py) writes the eight analysis plots as PDF, SVG and 360 dpi PNG. Exact appearance can vary with the font installed.
