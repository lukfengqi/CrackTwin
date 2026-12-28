# Files and units

Raw numeric tables use UTF-8 and a header row. Files ending in .csv.gz are gzip-compressed CSVs. Each case in roles.csv has a numeric image index. Pair it with the source and batch identifiers for batch-level aggregation. The same batch number can occur in more than one group.

| File or family under [results/numbers](results/numbers) | Interpretation |
|---|---|
| roles.csv | Photograph, collection, assigned batch, calibration role, fold and whether the parent identifier could be checked. A held fold refers only to downstream calibration. |
| by_method.csv | Group means for 16 greedy rules and two planners. O, M and U are percentages. Lengths and charges are per photograph. |
| rules_pairs.csv.gz, rules_summary.csv | Differences for pairs of greedy rules, first minus second. Filter graph=segment, seed=ensemble and stop=full for the main 720 comparisons. |
| competition_batches.csv | Per-batch planner minus fixed rule, by group, timing and graph. Differences in O, local, shared and U use percentage points. Weight batches by n to recover photograph means. |
| competition_best.csv, competition_summary.csv, score_bridge.csv, all_controls.csv | Matched comparators and changes across the score definitions. Re-selecting the strongest rule answers a different question from rescoring the same queues. |
| same_pairs.csv, budget_summary.csv, budget_points.csv.gz, replayed_budgets.csv, curves_equal_groups.csv | Endpoints, common earlier stopping points, integer budgets and paths. Costs are simulated units. |
| example.json | The two adjacent states for Fig. 7. The scores array uses percentages. Increment dO and dU are fractions. |
| increment_totals.csv | Action counts and total lengths before and after the smaller charge. Compute the phase ratios from sums. An opposed action raises O and lowers U. |
| rules_trim.csv, rules_persistence.csv | Comparisons for trimming and persistence of reversals. |
| R52_Paired.csv, R52_Ranking.csv, seed_summary.csv, uniform.csv, step_paired.csv, price_paired.csv | Recorded planner comparisons, uncertainty intervals, individual runs and one-step controls. A pp or delta field denotes a difference in percentage points where the metric is F1. |
| point_summary.csv, reference_exterior.csv, bounds.csv | Sample-level tolerance checks, submitted length outside annotated support, and bounds. |
| charge_summary.csv | Sensitivity to the cost assigned to each review action. |
| comparator_detail.csv, comparator_summary.csv, omitted_group.csv | Which rule was selected, the weighting of groups and sensitivity to omitting a group. |
| timing_sums.npz, timing_detail.csv, timing_summary.csv, timing_deletions.csv.gz | Arrays of batch totals, endpoint and prefix comparisons, and the effect of leaving out each batch. Read the NPZ with allow_pickle=False. |

## Quantities

D is annotated centerline length. L is total submitted length including repeats. H is submitted length within tolerance of an annotation. G counts reference length touched by a submission. J (also stored as B) is the sum of credits with a private reference per segment. T is the shared maximum-flow assignment. Y sums reference contact across segments, including repeats. J − T is the loss from sharing. Y − G counts repeated contact. These have different meanings.

The arrays and aggregate tables preserve the data used for the numerical checks. [Table 1](results/tables/Table_01.csv) through [Table 10](results/tables/Table_10.csv) preserve displayed rounding. Use the files under [results/numbers](results/numbers) for computation. The toy queues in [demo_data/toy_queue.json](../demo_data/toy_queue.json) illustrate the formulas. example.json describes a recorded photograph in the development replay.

## Input formats

The group codes dev, pagg, masonry, bfdd, hrcds and mm1000 correspond to Mixed, PAGG, Crack900, BFDD, HRCDS and XuMM1000. Image keys are 1-based within the archive. Batch keys are 0-based and source-specific. The fitted runs use 46031, 46037 and 46049. The ensemble combines predictions before planning and has setting −1. A seed is a repeat on the same workload. All three fits reuse the same photographs.

O is conventional F1. M limits both directions to their smaller total. U assigns joint length at the segment level. V performs point-level assignment. D, L, H, G, Y and T use pixels. B in competition.py and the competition and seed tables is J in the paper, the sum of individually attainable lengths. The loss due to shared capacity is J − T. It differs from excess contact Y − G. The conventional score computed from J and G is called local in the tables. The score computed from T and G is shared. For a pair, the shift when sharing is imposed equals shared minus local. The recorded competition_loss has the opposite sign. A prefix ends when the next action is unaffordable. Nothing is removed from the issued order.

- `data/roles.csv` gives the evaluation sample, source component, batch membership, fit role and availability of a family key. The full original fitting roster stays in the internal project archive.
- `data/photographs.csv` contains within-image scores as fractions, pixels, charges, risks and action counts for the two principal planners and the 16 ordinary rules. The empty queue receives zero quality.
- `data/contact_graphs.json.gz` holds records with source, batch, pages and paths. A page is [image, D, full bank count, rows, columns]. A row is [exclusion group, window, length, risk, hit, exterior]. A column is [reference mass, incident row indices]. Columns with identical incident rows are merged. Reference mass untouched by the recorded proposals is included in D. A path step is [index of page, index of row, motion distance]. Local indices start at zero. The row bank consists of proposals used in archived paths. The bank count describes the larger original pool.
- `data/seed_graphs.json.gz` has the same page and contact conventions and the committed paths for the three individual runs. A run index prefixes each method name.
- `data/point_*.xz` has one stream per evaluation group. Each record uses an eight-byte little-endian length followed by a NumPy archive for one batch. For each photograph, wt and ref are the submitted and reference sample lengths. parts and degree describe per-proposal sample counts and per-sample link counts. shift delta-encodes the destination indices. rad is the first integer radius admitting each link. The files contain the links used in the sensitivity analysis, without the original photographs. See [point_evaluation.py](../cracktwin/replication/point_evaluation.py) and [pointflow.cpp](../cracktwin/replication/pointflow.cpp).
- `data/point_scores.csv.gz` and `data/isolated.npz` cache the point results and individual credit assignments. The optional spatial rebuild verifies these independently. B_point is the sum of the point-level credits obtained by evaluating each selected proposal alone. The two-pixel geometry example is in `data/example_geometry.json`. Its coordinates are translated. See [source credit](DATA.md#source-credit).
- `data/price/ledger.npz` contains sums with dimensions [batch, run, planner, comparison, side, cutoff, outcome] of size 123 × 4 × 5 × 17 × 2 × 2 × 6. The run dimension contains the ensemble then the three individual fits. Planner order is R51C, FieldsOnly51, A, B and C. The comparison is one-step followed by 16 rules. The side is planner then comparator. The cutoffs are terminal and the earlier terminal charge of the pair. Outcomes are conventional and single-credit score sums in ratio units, charge, exterior length, sum of G/D and predicted risk.
- `data/step/scores.npz` contains sums with dimensions [batch, run, planner, planner or one-step, budget 0..30, O or U]. `data/replication/C/batches.npz` contains arrays for the larger family in the simultaneous mean comparison. The archive uses C as a historical source label. Use the names in each array.
- `data/R52_Paired.csv` contains 60 comparisons against the winning ordinary rule for each configuration, group and score. Differences are percentage points. `data/R52_Ranking.csv` contains fixed-policy contrasts. data/tables/accounting gives model and timing records. The remaining historical comparisons are archived reference tables.
