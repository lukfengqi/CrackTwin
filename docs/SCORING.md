# Scoring a queue

[Home](../README.md) · [Input example](../demo_data/toy_queue.json) · [Scorer](../cracktwin/scoring.py) · [Flow solver](../cracktwin/flow.py)

The input is a set of photographs with reference polylines and one or more ordered queues. The scorer does not need a model or GPU.

```bash
python -B tools/score_queue.py demo_data/toy_queue.json --radius 2 --allowance 30 --prefixes
```

The same interface is available in Python from the checkout.

```python
import json
from pathlib import Path
from cracktwin import evaluate

batch = json.loads(Path("demo_data/toy_queue.json").read_text(encoding="utf-8"))
for name in batch["queues"]:
    run = evaluate(batch, name, cap=30.0, radius=2.0, prefixes=True)
    print(name, run["accepted"], run["mean"]["O"], run["mean"]["U"])
```

## Input contract

| Field | Meaning |
|---|---|
| `references` | Map from photograph IDs to lists of reference polylines. Every photograph needs positive reference length. |
| `queues` | Map from queue names to ordered lists of complete proposals. |
| `window` | Integer 0 through 3. Comparisons stay within one photograph and window. |
| `points` | At least two finite `[x,y]` vertices in working pixels. No zero-length edges. A reference edge appears only once in a window. |
| `photo` | Photograph ID from `references`. |
| `id` | Integer or string identifying the action. Unique within a queue. |
| `group` | Mutually exclusive alternatives within a photograph share a group. At most one may appear. |
| `center` | `[x,y]` used for the within-window transition charge. |
| `risk` | Estimated nonnegative action risk in model units. The total per photograph cannot exceed 100. |

Only `window` and `points` are required on a reference polyline. All five proposal fields from `photo` through `risk` together with `window` and `points` describe a proposal. Use a common coordinate system, scale and support for both sides. Keep competing methods on the same references.

## From contact to credit

Each edge is split into equal intervals of length at most 0.5 working pixels. Its midpoints carry the interval lengths. The reference implementation accepts a contact when the midpoint distance is strictly below `radius - 1e-7`. The default radius is 2 working pixels.

Let **D** denote the reference length and **L** the submitted length, including repetitions. **H** counts submitted length close to a reference. **G** counts the union of reference length reached by submissions.

1. Connect the source to each submitted segment with capacity equal to its matched length.
2. Connect a segment to all reference samples it touches. Give each sample a sink capacity equal to its length. Samples with identical neighbor sets can share a column.
3. Compute the maximum flow **T**. This shares a fixed amount of reference length among competing segments. A segment also cannot claim more than its own contact capacity.

| Output | Definition | What it measures |
|---|---|---|
| O | `2 H G / (H D + G L)` | Conventional F1 with precision H/L and recall G/D |
| M | `2 min(H,G) / (D + L)` | Aggregate cap ignoring where each contact occurred |
| U | `2 T / (D + L)` | Spatially assigned single-credit F1 |

A zero-contact queue scores zero. The scorer returns fractions. Group tables express F1 as percentages, and differences as percentage points. Each photograph contributes equally to its group, including photographs without a selected segment. See the [dictionary](DATA_DICTIONARY.md) for the intermediate scores and contact sums.

## Interruption and cost

An action of length `l` costs `1 + l / 20 + min(0.5, 2.5 / max(1, l))`. The first action incurs no transition cost. A change in photograph or window adds 0.70. A move by distance `d` within a window adds `0.25 min(1, d / 224)`. Each photograph has a ceiling of 60 units. The batch can pool 30 units per photograph. All units are simulated.

An allowance selects the longest complete prefix it can afford. The scorer validates the entire submitted queue against the terminal limits. A stored trace includes the empty state and every accepted prefix. Use the action count to resume a fixed queue in order. The earlier common stop in the paper uses the smaller terminal charge in each paired batch, so the two accepted prefixes may spend slightly different amounts.

## Hand check

The analytical example has 20 pixels of reference. The short queue matches 8 of 8 submitted pixels. Its O and U both equal 4/7. The second queue follows the same 10 pixels twice. Here H = L = 20, G = T = 10, O = 2/3 and U = 1/2. The two metrics prefer different queues.
