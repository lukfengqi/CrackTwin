# Data provenance and scope

[Home](../README.md) · [Bibliography and source links](sources.csv) · [Photograph roles](../data/roles.csv) · [Numerical dictionary](DATA_DICTIONARY.md)

## Units and roles

The study replays 123 review batches of photographs. Each batch shares an allowance. The numerical image ID indexes a working photograph. The working set has 1,437 photographs from 13 collections across six groups. Some collections lack a verified physical parent ID. Use `parent_key_checked` in [roles.csv](../data/roles.csv) when examining dependence. Photograph counts do not measure the number of distinct structures.

The six groups all informed development. A held fold describes downstream calibration only. In Crack900, 359 photographs were cross-fitted and 134 were outside fitting. The study estimates how scoring and interruption affect these recorded queues. Its labels do not establish an independent prospective validation cohort.

| Key | Group | Included photographs |
|---|---|---:|
| `dev` | Mixed, eight collections | 390 |
| `pagg` | PAGG, concrete surfaces | 97 |
| `masonry` | Crack900 v2, masonry | 493 |
| `bfdd` | BFDD, visible façade images with class 1 | 95 |
| `hrcds` | HRCDS, class 1 checked against polygons | 178 |
| `mm1000` | XuMM1000, visible images | 184 |

See [Table 1](results/tables/Table_01.csv) for individual counts and [sources.csv](sources.csv) for citation and acquisition links. Image selection, annotation coverage and label definitions vary across collections. Predictions outside the annotated support contribute to the reference-exterior length. That quantity includes regions of unknown status. A confirmed false-positive count requires independently verified background.

## Three starting points

1. **Polylines.** [The small JSON example](../demo_data/toy_queue.json) uses constructed line coordinates. The [scorer](SCORING.md) also accepts prepared user queues.
2. **Prediction fields.** [One batch of cached numerical predictions](../demo_data/masonry_24.npz) allows [selection and ordering](PLANNING.md) to be rerun from the proposed actions. Dense pixel inputs and target masks are excluded. The expected route is stored separately.
3. **Study-wide measurements.** The [41 hashed inputs](../data/INPUT_SHA256.txt) include the ensemble and seed-specific contact records, fixed routes, numerical ledgers, action geometry for an example, sample-level adjacency with length weights and reference outputs. The full replay can rebuild the sample assignments. It uses the recorded proposal set and review orders. Rebuilding proposals from raw images also needs the upstream models, training inputs and preprocessing code.

The units are working pixels and simulated charges. The release includes numerical machine timings. It contains no participant-level records or human timing measurements. The software does not infer labor time from simulated charges.

## Source credit

The Crack900 example geometry, the corresponding numerical proposal example and derived views of these data use **Crack900 v2**, by C. Zhang, H. Huang and Y. Lu, [Mendeley Data, version 2](https://doi.org/10.17632/kz84t85z66.2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Processing included centering on a working canvas, extracting skeleton edges, sampling lengths, translating example coordinates to a local origin and deriving numerical prediction fields. The source authors have not endorsed this analysis.

The other collections and their authors are listed in [sources.csv](sources.csv). Obtain original images and annotations from the providers and observe their reuse conditions. The source terms apply to their respective materials. The repository assigns no blanket license to third-party datasets or weights.

OpenAI ChatGPT and Codex assisted with preparing code and documentation.
