**26 November:** [Targeted node isolation and collateral subgroup effects](experiments/2026-11-26/README.md) adds a frozen GCN/MLP failure audit, matched-clean cohorts, independent prediction/CSV verification and original static plots. Exploratory known capped task; no new fit or independent holdout.

# Graph Learning Lab

**20 November research:** [Directional removal and normalization sensitivity](experiments/2026-11-20/README.md) adds a predeclared frozen-model comparison on actual citation arcs, matched-count random controls, independent checks and three original figures. Read the [illustrated article](experiments/2026-11-20/article.md) and complete mixed outcomes. No provider models were refitted.

A reproducible CPU comparison of a feature-only MLP and a two-layer graph convolutional network, with an inference-only missing-edge stress test and a local aggregate-result explorer. It uses actual citation edges and the official time masks, restricted to a declared label-independent 30,000-node subgraph.

## Executed 28 October 2026 experiment

The [frozen protocol](experiments/2026-10-28/protocol.json) preceded every real-data fit. The 22 October attempt stopped before real-data fitting because the provider was inaccessible; that earlier protocol/source record is retained.

The capped task contains 10,072 training, 7,059 validation and 12,869 test nodes, with 384,419 unique undirected citation pairs. This changes the task: **these scores are not full ogbn-arxiv benchmark results**. All selected features and graph edges are visible transductively, including later-node edges. It does not simulate online historical availability. Only training labels enter gradient updates; validation accuracy selects checkpoints; test scores were computed after all six fits were selected.

| Model / target pairs kept | Mean test accuracy | Mean macro-F1 (40 classes) |
|---|---:|---:|
| Training-majority reference | 51.35% | 1.70% |
| Feature-only MLP (unchanged across masks) | 63.23% | 15.33% |
| Frozen GCN, 100% | 72.90% | 30.11% |
| Frozen GCN, 75% | 72.50% | 28.68% |
| Frozen GCN, 50% | 71.67% | 28.03% |
| Frozen GCN, 25% | 68.88% | 24.89% |
| Frozen GCN, 0% | 51.30% | 16.21% |

Means use training seeds 13/29/47. Corrupted GCN results additionally average mask seeds 101/202/303; endpoints are identical across masks, not independent replicates. All seeds, mask draws, graph counts, class supports and degree slices are in the saved aggregate CSV/JSON. At zero citation pairs the GCN retains self-loops and its graph-trained weights: **it is not a retrained MLP**. Macro-F1 fixes the full 40-class universe; 38 classes occur in this sampled training split and 38 in test. These are descriptive, exploratory results, not confidence intervals, causality or universal model rankings.

![Measured missing-edge response](experiments/2026-10-28/edge-retention.png)

## Run locally

Python 3.12, CPU; no paid key, server, GPU or graph-library extension required. Install into an isolated environment using `pip install -r requirements.txt`.

```powershell
python -m unittest discover -s tests -v
python graph_lab.py download data/arxiv.zip
python graph_lab.py run --archive data/arxiv.zip --output local-runs/baseline --protocol experiments/2026-10-28/protocol.json
python edge_stress.py run --archive data/arxiv.zip --baseline local-runs/baseline --output local-runs/stress --protocol experiments/2026-10-28/protocol.json
python edge_stress.py inspect --report local-runs/stress --split test --degree-bin 0-2 --keep 0.5 --export local-runs/my-slice.csv
```

Inspect the published aggregate results without downloading or fitting:

```powershell
python edge_stress.py inspect --report experiments/2026-10-28 --split test --degree-bin 0-2 --keep 0.5 --export my-slice.json
```

Choose `all`, `0-2`, `3-10` or `11+` degree bins, `valid`/`test`, and a measured keep fraction. CSV and JSON exports contain the exact filtered aggregate rows, not individual papers or hidden labels. Existing exports and run directories are protected against accidental overwrite. Invalid bins/levels and unsupported extensions fail clearly. This is a documented local CLI workflow, not a hosted website.

## What is controlled

The previous label-independent BFS sampler and 30,000-node cap are unchanged. It uses 1,024 seeded anchors, sorted-neighbour BFS, deterministic restarts and sorted final IDs; labels, features and split masks are not sampler inputs. The induced graph discards external neighbours, affecting degree and class distributions. Official through-2017/2018/2019-onward masks are restricted without resplitting. Train-only feature standardization has a 1e-6 standard-deviation floor.

Both networks use 128→64→40 linear layers, ReLU, hidden dropout 0.5 and 10,856 parameters, with matched seed-specific initialization. Adam uses learning rate 0.01 and weight decay 0.0005. Maximum 200 epochs, validation patience 25, earliest best-accuracy checkpoint. Each fit was capped at 300 seconds, six fits at most 30 minutes total; every actual fit finished by validation patience. Recorded fit times are run metadata, not matched latency results.

For stress testing, directed citations become unique undirected nonself pairs. One uniform priority per pair and corruption seed creates nested 100/75/50/25/0% retention masks; the same pairs are used across training seeds. Every node and split stays fixed. The graph is symmetrized, self-loops remain, symmetric degree normalization is recomputed, and saved GCN weights are reloaded without retraining. Original-degree bins stay fixed so subgroup membership cannot change with corruption.

## Checks, outputs and limits

Thirteen unit/integration checks cover an independent hand-computed sparse normalization/message oracle, isolated nodes, duplicate/reciprocal edges, finite gradients, dense gradient parity, label-free deterministic sampling/remapping, official mask consistency, training-only scaling, held-out-label invariance of optimizer updates, independent confusion-matrix metrics, checkpoint replay, nested edge masks and filtered CSV/JSON export/error behavior. The real run replays all six checkpoints exactly and independently verifies every stress metric. All preset levels are retained.

The baseline saves training histories, checkpoints, logits, sampled IDs, masks and an audit of preprocessing. The stress run saves predictions and hashes locally. The public release contains authored code/figures, protocols, aggregate outputs, exact stdout and compact hash records only. It does not distribute provider records or per-node audit data. Use `python render_figures.py` to regenerate the three authored figures from the public aggregates.

The capped BFS graph favours connected neighbourhoods and has strong class imbalance. Its transductive features include original word-embedding pretraining assumptions. Random uniform edge loss is one artificial failure model, not a measured production loss distribution; no corruption-aware retraining or adversarial mask search was performed. No scientific novelty, full-benchmark, deployment, ranking-of-people or business-outcome claim is made.

## Data, methods and licences

Original code and figures: MIT, see [LICENSE](LICENSE). Data: [Open Graph Benchmark ogbn-arxiv](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv), version1, ODC-BY according to the provider; derived from Microsoft Academic Graph (Wang et al.,2020), with supplied skip-gram word embeddings (Mikolov et al.,2013). Fetch locally from the provider; no data is bundled or relicensed as code. Method: Kipf and Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907v4), ICLR2017. No paper-reported numerical result is presented as ours. See the [source/licence ledger](experiments/2026-10-28/sources.json) and [complete results](experiments/2026-10-28/summary.json).
