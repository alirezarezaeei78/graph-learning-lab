# Directional removal on a frozen GCN

Executed research/analysis on the known, modified 30,000-node ogbn-arxiv task.
This adds a declared directional-arc intervention and a degree-normalization
ablation around the existing GCN/MLP checkpoints. It does not add a new app,
refit provider models or reproduce a directed-GCN training method.

Read the illustrated [article](article.md), [frozen protocol](PROTOCOL.md),
[freeze receipt](protocol-frozen.json), [all results](results.json),
[full-precision aggregate CSV](aggregate-metrics.csv), [summary](summary.json),
[checks](checks.json) and [source/licence ledger](sources.json).

## Reproduce locally

Python 3.12, existing CPU, no paid key. From the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python graph_lab.py download data/arxiv.zip
# Reproduce the original six fits if their local artifacts are unavailable:
python graph_lab.py run --archive data/arxiv.zip --output local-runs/baseline --protocol experiments/2026-10-28/protocol.json
python directional_stress.py --archive data/arxiv.zip --baseline local-runs/baseline --output local-runs/directional --protocol experiments/2026-11-20/PROTOCOL.md
python render_directional_figures.py
```

The runner verifies protocol bytes, provider/checkpoint hashes, selected IDs,
mask/year/edge equality, training-only standardization and six checkpoint replays.
Use a new output directory. Do not overwrite another experiment. The protocol
receipt is byte-sensitive; retain the committed LF text. The original baseline
has a 30-minute six-fit budget; this new study performs no provider fits and has
a 20-minute inference budget after archive decoding. Actual elapsed times are
audit metadata, not a matched speed claim.

Outputs include `results.json`, `aggregate-metrics.csv` and 42 compressed
per-condition/seed arrays under `private/`. Keep provider IDs, logits, predictions
and model weights local. Public evidence contains aggregates/hashes and original
figures only. The rendering command uses the committed public aggregates;
to render an independent reproduction, review/copy its aggregates into a separate
checkout's experiment directory first.

## Exact operator contract

Rows receive messages from columns. Given citation `(u,v)` (u cites v),
`A[u,v]=1` sends cited v to citing u; `A[v,u]=1` reverses that message direction.
Duplicate/nonself arcs are canonicalized; reciprocal citations remain in both
directional conditions. The clean graph has 768,838 nonself message arcs, while
each directional and exact-count random condition has 385,857. Three random
draws use seeds 101/202/303 and the same arcs across model seeds 13/29/47.

Primary: `D_clean^(-1/2)(A+I)D_clean^(-1/2)`, with clean degrees frozen.
Secondary: recompute receiver-row degrees for each A+I, then use the same
diagonal form on both sides. With asymmetric A the resulting operator is not
necessarily symmetric or row-stochastic. It is a stress of undirected-trained
weights, not a directed-GCN estimator claim. All nodes and exactly one self-loop
remain. The feature-only MLP has no edge input and its saved predictions remain
unchanged under all graph conditions.

## Actual outcomes

Means on the same 12,869 test nodes. Random rows pool all nine training-seed/graph-
draw combinations; other rows use three model seeds. Complete minima/maxima,
per-seed records and validation results are retained.

| GCN condition | Frozen-degree accuracy | Frozen-degree macro-F1 | Recomputed-degree accuracy | Recomputed-degree macro-F1 |
|---|---:|---:|---:|---:|
| Clean symmetric |72.90%|30.11%|72.90%|30.11%|
| Cited → citing |72.31%|27.25%|68.48%|25.68%|
| Citing → cited |61.67%|13.79%|53.98%|17.17%|
| Matched-count random |72.44%|25.16%|71.75%|26.86%|
| Self loops only |58.70%|10.56%|51.30%|16.21%|

MLP means: accuracy 63.23%, macro-F1 over 40 classes 15.33%. Training-majority
reference: 51.35%/1.70%. A large class has 6,608/12,869 test nodes. Fewer edges or one
higher metric do not establish a stronger general model. In particular, the
normalization change decreased reverse-condition accuracy while increasing its
macro-F1. Cited-to-citing had a small positive mean accuracy change in the
original-degree 3–10 group under frozen degrees, alongside losses in other groups.
All negative/mixed outcomes are preserved; no best mask/seed/condition was chosen.

## Checks and limits

All 21 relevant tests passed, including eight new directional-operator checks.
Independent dense/message arithmetic, reciprocal/duplicate/isolate handling,
fixed-count draws, sparse two-layer parity and error-transition identities are
covered. Every real metric matches an integer confusion-matrix oracle. Exported
CSV/JSON metrics round-trip exactly. Six baseline checkpoints replay, full clean
operator values/predictions match, source artifacts stay unchanged, and 42
condition arrays are saved privately. A held-out-label permutation check changed
targets used for scoring while leaving model logits exactly unchanged; its scores
are marked a leakage check, not a research condition.

Fixed original undirected-degree bins contain 514 / 3885 / 8470 test nodes.
Seed ranges are descriptive, not confidence intervals. Same exposed October
task, BFS cap and induced-neighbor losses, later features/edges visible
transductively, supplied-feature pretraining exposure, no independent validation,
full-OGB score, production outage distribution, causal outcome or latency claim.
The complete article explains the narrower interpretation and practical checks.

Data and method credits: OGB ogbn-arxiv version 1, ODC-BY per provider; Microsoft
Academic Graph (Wang et al., 2020), supplied skip-gram features (Mikolov et al., 2013).
Kipf/Welling, ICLR 2017, arXiv 1609.02907v4 is the established undirected GCN
reference; paper-reported results are not local results. Original code/figures
are MIT; existing human and third-party notices remain in force.
