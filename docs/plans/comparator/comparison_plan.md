# Comparator and group sensitivity, internal review

2026-12-20. This descriptive audit was specified after the main development results and the six group tables had been inspected. It is an accounting check on recorded fixed queues. There is no policy training, no change of the chosen method, no new task and no change of any strict pass flag. It gives no external validation or probability of winning.

Input is by_method.csv for the recorded terminal allowance, with two planner configurations (FieldsOnly51 and R51C), six groups and sixteen ordinary calibrated rules. Check the per-group results against R52_Paired.csv. The unit of analysis remains a photograph score, averaged within its original evaluation group. Both endpoints O and U and all six groups are retained. Use no ground-truth outcome from the target group to pick its comparator in the other-five calculation. This restriction concerns the choice of comparator only. Models and the retrospective decision to conduct this audit have prior exposure.

For each score and planner, compare three ways to choose the ordinary rule.
1. The highest-scoring ordinary rule in each target group, as in the paper.
2. A single rule with the highest unweighted average over all six group scores for that endpoint.
3. For each target group, the rule with the highest unweighted average of the other five group scores on that endpoint. Break any exact tie by the lexicographically first name.

Report every target, selected name and margin. Summarize margins over groups and photographs, the worst group, and the number of positive group means. At a fixed target the first margin is a lower bound for the other two. It is not guaranteed that the second and third have the same ordering on every target.

Independently of the comparison above, retain the original within-target winner for each endpoint and omit each development group in turn. Report all six omitted-group means, including BFDD and masonry. Keep the original group decisions and do not refit models. The omitted group is removed from the summary only. No confidence claims or new decision thresholds apply.
