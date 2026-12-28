# How much does the comparator account for under interruption?

This follow-through was specified after inspecting the terminal descriptive summaries in comparator_summary.csv and prior findings about prefix performance. It is an exploratory analysis of existing queue records with no fitting or new evaluation data. It cannot replace the original strict checks or support a claim about real users.

Use both planners (FieldsOnly51 and R51C), both original metrics, all six groups, 123 batches, the ensemble and all three runs. Use the same three selection rules described in comparison_plan.md. For each timing target, choose ordinary rules using that target. The targets are

- the original terminal comparison at 30 units per image
- the equal mean score over the 30 positive integer allowances, with a common fixed competitor across the range
- the comparison at each pair's smaller realized terminal charge, where the ordinary rule minimizing the planner's margin is the strongest competitor. This accounts for changes to both prefixes and the fact that the limits depend on both methods.

Additionally follow the rule selected for the terminal target without changing it at any earlier target. Report means over six groups, positive group counts, worst group and group-specific differences. For each training run use its own group scores for selection. For a batch deletion remove the entire batch and reselect on the remaining data using the same criterion. Recompute group weights as in the manuscript. For each endpoint and target report the minimum group-average difference over the three fitted runs, and the minimum over the 123 ensemble leave-one-batch-out calculations. Keep single-run and per-group failures, the comparator selected and counts of changes.

The previously computed simultaneous half-width, conditional on the observed workloads, can be reused for terminal equal-group comparisons against all within-group winners or the best single rule because both are minima over subsets of the same contrasts. No interval is assigned to selecting a rule on the other five, or to any new timing target. Treat all new summaries as descriptive sensitivity checks. Positive means and passing the original within-group stability screen are different outcomes. No comparator was prospectively assigned and these are not out-of-sample validation estimates.
