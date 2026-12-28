# Reading the results

[Home](../../README.md) · [Machine-readable measurements](numbers) · [Field definitions](../DATA_DICTIONARY.md) · [Table captions](tables/captions.csv)

Each table preserves the displayed rounding. Use the [numerical archive](numbers) when computing differences. The program `python -B tools/verify_results.py` checks the headline comparisons directly from the archive.

## Where to find each analysis

| Table | Question | Inputs and calculations |
|---|---|---|
| [1](tables/Table_01.csv) | Which photographs entered each group? | [Collections](../sources.csv) and [roles](numbers/roles.csv) |
| [2](tables/Table_02.csv) | What did planning from cached fields cost? | [Recorded latency](../../data/tables/accounting/latency.csv) and [batch accounting](../../data/tables/accounting/all_batches.csv) |
| [3](tables/Table_03.csv) | How does the restricted planner compare with the leading rule for each score? | [Group scores](numbers/by_method.csv), [paired intervals](numbers/R52_Paired.csv) and [ranking](numbers/R52_Ranking.csv) |
| [4](tables/Table_04.csv) | How much length was submitted, reached and allocated in masonry? | [Per-method means](numbers/by_method.csv) and [photo records](../../data/photographs.csv) |
| [5](tables/Table_05.csv) | What happens when the same two queues are rescored? | [Score changes](numbers/score_bridge.csv) and [batch comparisons](numbers/competition_batches.csv) |
| [6](tables/Table_06.csv) | Does the stopping condition explain the reversal? | [Charge perturbations](numbers/charge_summary.csv) and [increments](numbers/increment_totals.csv) |
| [7](tables/Table_07.csv) | Do pairs of greedy rules reverse without either planner? | [Pair counts](numbers/rules_summary.csv), [paired differences](numbers/rules_pairs.csv.gz) and [persistence](numbers/rules_persistence.csv) |
| [8](tables/Table_08.csv) | What happens when a stopping rule trims the masonry queue? | [Before and after trimming](numbers/rules_trim.csv) |
| [9](tables/Table_09.csv) | What changes with one-step selection? | [One-step records](numbers/step_paired.csv) and [budget summaries](numbers/budget_summary.csv) |
| [10](tables/Table_10.csv) | How much does the choice of comparator matter? | [Comparator details](numbers/comparator_detail.csv), [prefix comparisons](numbers/timing_detail.csv) and [omitted groups](numbers/omitted_group.csv) |

## How to interpret a reversal

For each group, score the same two queues under O and U. Subtract in the same direction. A reversal occurs when the product of the two differences is strictly negative. Ties are kept separate. Rules occur in many comparisons, so the 720 differences are dependent.

| Evaluation group | Photographs | Batches | Full allowance | Earlier stop |
|---|---:|---:|---:|---:|
| Mixed | 390 | 33 | 21 | 17 |
| PAGG | 97 | 9 | 29 | 27 |
| Crack900 | 493 | 42 | 59 | 57 |
| BFDD | 95 | 8 | 3 | 7 |
| HRCDS | 178 | 15 | 29 | 47 |
| XuMM1000 | 184 | 16 | 34 | 39 |
| **Total** | **1,437** | **123** | **175** | **194** |

There are 120 pairs per group at each stop. Of the full-allowance reversals, 126 also occur at the earlier stop. A simpler aggregate cap captures 165 of the 175 full-allowance reversals and introduces four additional reversals. It captures all 51 cases in which both opposing margins are at least one percentage point.

## Three distinct comparisons

- **Fixed pair.** In Crack900, the restricted planner and Marginal change places under O and U in 42 of 42 batches at full allowance and 9 of 42 at the earlier stop. In BFDD, the planner and NormArc show no reversal in the eight full-allowance batches. The BFDD group has three rule-pair reversals in the table above, which concerns a different comparison.
- **Reselecting the leader.** The leading Crack900 rule under U is StoppedGlobalPoint. The planner scores 4.01 percentage points higher on U while receiving 5.92 fewer assigned pixels per photograph. U accounts for the length submitted. A higher U alone does not establish that the queue recovered more crack length.
- **Interruption.** Against a leader chosen within each group, the planner's six-group mean margin under U is +1.28 percentage points at the endpoint and −0.71 over the 30 prefixes. Table 10 also gives the shared and leave-one-group-out choices.

All timings in the planning table describe computation on the original machine. Review charges are simulated. The wall times recorded by a fresh run depend on the reader's machine.
