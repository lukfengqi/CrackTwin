# Generate and evaluate a review queue

[Home](../README.md) · [Selection](../cracktwin/native/selection.cpp) · [Ordering](../cracktwin/native/order.cpp) · [Python interface](../cracktwin/planning.py) · [Configuration](../configs/restricted.json)

Run from the repository root after installing NumPy and a C++17 compiler.

```bash
python -B tools/plan_queue.py --out route.json
```

The command rebuilds the restricted planner's queue on Crack900 batch 24. Use a new output name or omit `--out` for a dry run. Compilation takes place inside a temporary directory. The example can run on a CPU without a training environment.

## Inputs and separation

[This batch](../demo_data/masonry_24.npz) contains 16,739 proposals for 12 photographs. Each key begins with a local photograph number, `p00_` through `p11_`. Use `numpy.load(path, allow_pickle=False)`. The prediction archive and expected route are separate. The solver receives the prediction fields and configuration only. The checking process opens the expected result and the evaluation graph after the solver exits.

| Array | Role |
|---|---|
| `row`, `col` | CSR row offsets and column indices linking proposals to predicted support elements |
| `mass` | Predicted mass for each support element |
| `group`, `slot` | Within-photo exclusion group and window index. Group IDs are compacted while preserving equality. |
| `L`, `xy` | Working-pixel lengths and local center coordinates |
| `hit`, `harm`, `risk`, `tail` | Predicted contact, adverse contribution, risk and tail penalty used in valuation |
| `stats` | Normalizer, reliability, scale, dispersion and credibility in that order |

The code computes the length charge from `L` and initializes the two additional photograph cues to zero. The array `mass` describes estimated support. Ground-truth contact is reserved for evaluation.

## Two decisions

1. **Selection.** The solver updates predicted remaining mass as proposals enter the queue. It searches over combinations subject to the review allowance, per-photo limits and group exclusions. The chosen route is checked using continuous charges after search.
2. **Presentation.** The ordering procedure scores the value accumulated over prefixes. It searches for a better order of the same actions while retaining feasibility and the original terminal cost ceiling. The fixed-set search uses exact charge calculations. It provides no global optimality certificate.

`initial` stores the proposed route before ordering. `order` stores the presentation order. Both use zero-based `[photo, proposal]` pairs. `cost` is the final simulated charge for the whole batch.

## Expected check

The run selects 30 actions and spends **113.22824846** units out of 360 available. Its first four actions are `[3, 1401]`, `[10, 184]`, `[1, 2026]` and `[4, 1685]`. The program compares the full selection and order with the [recorded route](../tests/expected/masonry_24.json), then matches the slots, lengths, risk values and transitions to the compact evaluation graph.

| Batch 24, full allowance | O (%) | U (%) | Charge for 12 photographs |
|---|---:|---:|---:|
| Restricted planner | 54.4791 | 50.9673 | 113.2282 |
| Marginal | 55.4504 | 31.9443 | 357.8097 |

The Marginal order comes from the stored queue. The comparison illustrates one batch. [Table 4](results/tables/Table_04.csv) contains the group-level means for all 493 Crack900 photographs. The full 123-batch analysis uses archived queues, including the other planners and all 16 rules. See [data provenance](DATA.md) for the source of the numerical fields.
