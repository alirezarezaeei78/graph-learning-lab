# Message passing under directional edge removal

A citation graph can retain the same number of message arcs and give a frozen
classifier a different task. In this local experiment, reversing which endpoint
receives each citation message changed mean test accuracy from 72.31% to
61.67%, with the original normalization degrees kept fixed. Recomputing
degrees changed those results again, to 68.48% and 53.98%.

I tested this on an already exposed, 30,000-node citation subgraph using three
saved GCNs and three feature-only MLPs. No provider models were refitted. The
useful question is what happens when a trained message-passing operator changes,
and which parts of that change an aggregate accuracy number hides.

## Keep the task and weights fixed

The source is OGB ogbn-arxiv, with actual citation edges and supplied 128-dimensional
features. I reused the label-independent capped BFS sampler and all six saved
28 October checkpoints. The same 10,072 training, 7,059 validation and 12,869 test nodes
were retained. The original official time masks remain restricted to those nodes;
there is no fresh split. Feature standardization still uses training nodes only.

This is transductive: all selected features and graph edges, including later-node
edges, are visible. Only training labels previously updated model weights;
validation labels selected checkpoints. The new edge intervention and forward
pass accept no labels. Test labels score predictions afterward. These conditions
are different from a historical-online deployment simulation.

All six clean checkpoint replays matched the saved logits within the declared
tolerance. The full graph has 384,419 undirected pairs, represented as 768,838 message
arcs before self-loops. The unique original directed citation set has 385,857 arcs.
Both directional conditions retain exactly that count; reciprocal citations
remain present in both directions when supplied that way.

![Fixed split and explicit message-matrix orientation](01-direction-and-task.png)

*Figure 1. Actual split and arc counts. The matrix convention is explicit: a row
receives messages from its column. All 30,000 nodes and one self-loop per node stay.*

## Citation direction and message direction need separate names

For a supplied citation(u,v), paper u cites paper v. If the message matrix stores
A[u,v]=1, the receiver is row u: cited v sends to citing u. Reversing the matrix entry
to A[v,u]=1 makes citing u send to cited v. Naming a matrix “directed” does not
resolve this convention.

I compared the clean symmetric graph, both directional subsets, three seeded
uniform subsets of the clean arcs, and self-loops only. Each random subset
retains exactly 385,857 arcs, matching the directional conditions. Graph draws use
seeds 101/202/303 and are shared across model seeds 13/29/47. No label, score or
feature selects the retained arcs. Matching arc counts does not match degree
patterns or neighborhood content.

## Separate missing messages from changed scaling

The primary comparison freezes the clean degree vector, including self-loops:

`B = D_clean^(-1/2) (A + I) D_clean^(-1/2)`

The secondary ablation recomputes receiver-row degrees from each retained A+I,
then uses that same diagonal form on both sides. An asymmetric A produces an
operator that need not be symmetric or row-stochastic. This is a declared stress
on an undirected-trained GCN, not a directed-GCN method reproduction.

Freezing degrees isolates message removal from degree rescaling. Recomputing
degrees changes both. The two original/reversed primary operators were verified
as exact transposes. Clean operators matched the original normalized graph.
Exactly one self-loop was retained per node under both policies.

## The complete matched-node comparison

All entries below are percentages, averaged over the fixed three training seeds.
Random-control rows additionally pool all three graph draws, giving nine
seed/draw combinations. Those draws share nodes and weights; their range is
not an independent-sample confidence interval. Macro-F1 averages over the same
40-class universe with undefined per-class terms set to zero.

| GCN condition | Frozen-degree accuracy | Frozen-degree macro-F1 | Recomputed-degree accuracy | Recomputed-degree macro-F1 |
|---|---:|---:|---:|---:|
| Clean symmetric | 72.90 | 30.11 | 72.90 | 30.11 |
| Cited → citing | 72.31 | 27.25 | 68.48 | 25.68 |
| Citing → cited | 61.67 | 13.79 | 53.98 | 17.17 |
| Matched-count random arcs | 72.44 | 25.16 | 71.75 | 26.86 |
| Self loops only | 58.70 | 10.56 | 51.30 | 16.21 |

The unchanged feature-only MLP averaged 63.23% accuracy and 15.33% macro-F1.
The training-majority reference reached 51.35% accuracy and 1.70% macro-F1. The large
accuracy/macro-F1 gap belongs in the interpretation: 6,608 of 12,869 test labels are
from one class. There are no customer, employer or person-selection outcomes.

![Measured direction and normalization results with observed seed ranges](02-measured-direction-results.png)

*Figure 2. Every declared condition is retained. Points are means; bars show
observed minimum–maximum values over the specified seeds/draws, not confidence
intervals. Dashed lines show the unchanged MLP means.*

Cited-to-citing messages stayed near clean mean accuracy with frozen degrees,
but macro-F1 still fell from 30.11% to 27.25%.
The matched-count random control had a similar accuracy mean but a different
macro-F1 profile. The reverse condition fell below the MLP on mean accuracy.
These outcomes describe this frozen model and intervention, not a universal
ranking of graph directions or architectures.

The normalization ablation also changes the story. For citing-to-cited messages,
recomputed degrees reduced accuracy while increasing macro-F1 relative to the
frozen-degree version. Neither metric alone supplies a general “better” verdict.
Self-loops-only behavior changed too: under recomputation the operator is the
identity; with frozen clean degrees, it retains degree-dependent diagonal
attenuation. In both cases the weights were learned with the full graph. A GCN
with citation arcs removed is not a freshly trained feature-only MLP.

## Inspect supports and error transitions

Fixed original-degree groups contain 514 test nodes at degree 0–2, 3,885 at 3–10,
and 8,470 at 11+. Membership never changes with the intervention. This avoids
moving difficult nodes between bins while comparing their errors.

![Fixed-degree support and accuracy-change analysis](03-degree-failure-analysis.png)

*Figure 3. Mean accuracy changes in percentage points relative to the clean GCN
within the same fixed bin. Supports and clean-bin accuracy are shown. Random
control values pool the same declared draws; no subgroup is a new holdout.*

With frozen degrees, cited-to-citing messages gave a mean +0.82 percentage-point
change in the 3–10 degree group, alongside losses in the other two groups.
Recomputed degrees made that same group's change −4.76 points. Whole-test accuracy
hides this difference. Across the full 30,000-node graph, cited-to-citing removal
left 1,144 nodes with no nonself incoming messages, versus 11,769 for the reverse.
Those graph-support differences are diagnostics; this experiment does not
identify a causal explanation for individual errors.

The saved rows retain clean-correct→wrong, clean-wrong→correct and wrong-label
changes for every seed, split, degree bin and condition. For example, under
frozen degrees the cited-to-citing condition averaged 1,123 clean-correct→wrong
and 1,047 wrong→correct test nodes, a net 76 fewer correct predictions. Reporting
only changed predictions would hide that some errors were repaired.

## Reproduce the operator, not just the headline

The [runner and instructions](README.md) recover the same provider archive and
baseline models locally, verify their hashes, then execute all 14 operators and
42 GCN forward-pass outputs. No provider records, per-node predictions or model
parameters are redistributed. Code, frozen protocol, actual stdout,
[complete metrics](aggregate-metrics.csv), [JSON records](results.json),
[checks](checks.json) and editable figure sources are public.

Eight new tests include independent hand-computed directional normalization,
message-flow arithmetic, sparse-versus-dense two-layer prediction checks,
reciprocal/duplicate/isolated-node handling, exact-count random controls and
error-transition identities. All 21 relevant checks passed. Every measured metric
was also checked with a separately implemented integer confusion matrix, and
full-precision CSV/JSON metrics matched.

For a practical graph debugging workflow, write down who sends to whom, retain
a feature-only reference, fix nodes and class denominators, record self-loop and
degree policies, and inspect both aggregate and supported subgroup errors. A
statement such as “half the edges were removed” leaves several consequential
choices unspecified.

## Scope and sources

This is a new local intervention on a known, BFS-capped task. The induced graph
drops external neighbors and favors connected areas; the supplied embeddings
also carry broader pretraining exposure. The test was already inspected in the
October study. There is no independent validation, full-ogbn-arxiv benchmark
claim, strongest-model search, scientific novelty, latency benchmark or production
loss model. Directional removal and uniform random removal are constructed
stress conditions, not observed outage frequencies. No causal benefit is claimed.

Data: [Open Graph Benchmark ogbn-arxiv](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv),
version 1, ODC-BY per provider; Microsoft Academic Graph, Wang et al. (2020),
with supplied skip-gram features credited to Mikolov et al. (2013).
Established method: Kipf and Welling,
[Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907v4),
ICLR 2017, arXiv v4 revised 22 February 2017. Paper-reported results are not presented
as measurements from this experiment.
