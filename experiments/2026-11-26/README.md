# When isolated nodes change a graph comparison

Executed local failure analysis: existing trained GCN/MLP weights and original
masks stay fixed while label-independent node sets lose all non-self connections.
No new fitting, independent holdout, production outage claim or algorithmic novelty.

Read the [frozen protocol](PROTOCOL.md), [freeze receipt](protocol-frozen.json),
[all results](results.json), [full-precision CSV](aggregate-metrics.csv),
[summary](summary.json), [independent checks](checks.json), [source/licence ledger](sources.json)
and [novelty/exposure record](novelty.json). These are executed results, not forecasts.

## Reproduce

Python 3.12, CPU, no paid keys. From the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python graph_lab.py download data/arxiv.zip
# Only if the original local checkpoints are absent, reproduce the six baseline fits:
python graph_lab.py run --archive data/arxiv.zip --output local-runs/baseline --protocol experiments/2026-10-28/protocol.json
python isolation_stress.py --archive data/arxiv.zip --baseline local-runs/baseline --output local-runs/isolation --protocol experiments/2026-11-26/PROTOCOL.md
python audit_isolation.py --run-dir local-runs/isolation --baseline local-runs/baseline --destination local-runs/isolation-audited
python render_isolation.py --report local-runs/isolation-audited/results.json --output local-runs/isolation-audited/media
```

Use fresh output directories. Keep committed LF protocol bytes. The new audit
uses the six original models, performs zero new fits and has a 20-minute inference
budget after decode. Recreating original baseline fits has its own 30-minute
six-fit budget. Recorded elapsed time is audit metadata, not a matched speed claim.
Exact environment and hashes are in results; another environment/refit can differ.
Private outputs include 39 prediction/ID arrays (36 GCN conditions,3 MLP references).
Do not upload provider records, graph arrays, checkpoints or predictions.

## Intervention and supports

The task is a modified 30,000-node BFS-induced ogbn-arxiv subgraph, not the full
benchmark. Original masks: 10,072 train, 7,059 validation, 12,869 test; temporal years
<=2017/2018/>=2019. Standardization uses training rows only. All 30,000 nodes and
one self-loop each remain. Actual undirected citation pairs: 384,419.

Each altered condition selects 600 nodes (2%) from all nodes using topology alone:
lowest/highest original non-self degree with local-ID tie order, or seeded uniform
sampling without replacement(101/202/303). Delete edges with either endpoint in
the set. Equal node counts give unequal removed-edge budgets: 578 pairs (low),
215,126 (high), 14,533/12,827/13,655 (random). These are not causal degree-effect
comparisons. Selection uses no labels, predictions, errors or split membership.

Primary: recompute both endpoint degrees in D_new^-1/2(A_cut+I)D_new^-1/2.
Sensitivity: retain clean D on both sides. Original weights remain frozen.
An isolated node's recomputed diagonal is 1; with frozen degree it is 1/(d_clean+1).
A GCN with only self messages is not the separately trained MLP.

The low/high/random selected sets contain 128/22/260/269/251 test nodes.
High-degree removal additionally isolates 913 unselected nodes, 419 of them test nodes.
Report selected, unselected, collateral-isolated and unselected-nonisolated
cohorts, plus all; these overlap as documented, not independent samples.
Fixed original-degree test bins 0-2/3-10/11+ have 514/3,885/8,470 nodes.
All 240 support/class-count records and all 492 zero-size metric strata are retained.
Null rates mean empty strata; they are not zero accuracy. Macro-F1 always uses
all 40 classes with absent-class F1=0, so compare matched cohorts and class supports.

## Actual whole-test results

Means across fitted seeds 13/29/47 on the same 12,869 test nodes. Every condition
and negative/mixed outcome is retained; no best mask is selected.

|Condition|Recomputed accuracy|Recomputed macro-F1|Recomputed changed predictions|Frozen accuracy|Frozen macro-F1|Frozen changed predictions|
|---|---:|---:|---:|---:|---:|---:|
|clean|72.90%|30.11%|0.00%|72.90%|30.11%|0.00%|
|low_degree|72.73%|29.01%|0.61%|72.74%|29.01%|0.61%|
|high_degree|72.22%|31.29%|17.94%|73.72%|31.52%|15.57%|
|random_101|72.37%|29.19%|1.74%|72.60%|29.54%|1.50%|
|random_202|72.24%|29.47%|1.93%|72.52%|29.78%|1.60%|
|random_303|72.12%|29.18%|1.90%|72.40%|29.53%|1.61%|

MLP: 63.23% accuracy, 15.33% macro-F1 and zero changed predictions throughout.
Train-majority reference: 51.35% accuracy. The largest test class has 6,608 nodes.
Three random sets are three fixed perturbations, not three independent datasets;
plot ranges are descriptive minima/maxima, never confidence intervals.

## The matched collateral cohort

On the same 419 collaterally isolated test nodes after high-degree selection:
GCN accuracy 52.98% before versus 44.71% after; MLP 52.03% unchanged. Accuracy
therefore favors the MLP after the cut in this cohort, while whole-test GCN
accuracy still exceeds the MLP. Macro-F1 gives another view: GCN 6.78% before,
10.88% after; MLP 8.96%. Do not turn an accuracy reversal into a general winner.
GCN changed 50.84% of predictions in this cohort and 17.94% across all test nodes.
With frozen clean normalization, whole-test high-degree-cut GCN accuracy instead
rises to 73.72%. Normalization and metric are part of the intervention definition.

![Actual frozen-model isolation outcomes](media/isolation-overview.png)
![Paired original-degree accuracy changes](media/isolation-degree-effects.png)

## Checks, scope and credit

Six checkpoints replay with max logit error 0; original masks, ID order, source
artifacts and train-only statistics remain unchanged. Nine new small-graph/metric
checks bring the suite to 30 passing checks. Independent dense normalization,
incident-edge oracle, symmetry/degree accounting, exact node budgets and empty/
invalid cases are covered. A separate saved-prediction audit verifies all 2,880
metric rows and 240 supports, adds matched-clean cohort metrics and checks exact
CSV/JSON round-trip. All 39 private arrays are hash checked. Permuting held-out
labels changes scoring only; one high-degree operator and logits stay exactly
unchanged. This API check does not establish freedom from every leakage mode.

The capped task has been exposed repeatedly since 28 October, including 20 November.
BFS sampling/induced-neighbor loss, class imbalance, later transductive edges/
features, supplied-feature pretraining exposure and small subgroup supports
limit interpretation. There is no independent validation, full-OGB score,
real outage-distribution, retraining-benefit, scientific-novelty or causal claim.

Established method: Kipf/Welling, ICLR 2017, arXiv 1609.02907v4, equations 2/9.
Data: Open Graph Benchmark ogbn-arxiv, ODC-BY; MAG (Wang et al., 2020) and supplied
skip-gram features (Mikolov et al., 2013). Original code/PNG/SVG are MIT; existing
human and third-party notices are preserved. No paper result is our local metric.
