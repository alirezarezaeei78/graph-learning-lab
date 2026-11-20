# Message passing under directional edge removal — frozen 20 November 2026

Research article, not an app release or new GNN method. Question: with the same
frozen undirected-trained GCN, how does retaining citation-oriented message arcs
versus their reverse change classification relative to matched-count random arc
removal and the same-feature MLP? Separate message removal from renormalization.
Outcomes are unknown; no direction/method will be selected as a winner beforehand.

## Recover the known task and frozen models

Use ogbn-arxiv version1, official provider archive SHA256
49f85c801589ecdcc52cfaca99693aaea7b8af16a9ac3f41dd85a5f3193fe276.
ODC-BY per OGB documentation; retain Wang et al.(2020)/Mikolov et al.(2013)
data/feature attribution. No provider rows, IDs, per-node logits or models public.
Source method: Kipf/Welling, ICLR2017, arXiv1609.02907v4 revised22February2017.
This applies a new local intervention to existing models; no new-paper claim.

Recover all six 28October checkpoints (GCN/MLP seeds13/29/47), original results,
protocol and local audit. Verify archive/checkpoint/code/protocol hashes. Rebuild
the identical label-independent 30,000-node BFS subgraph:1024anchors,
sampler seed20261022, sorted-neighbor expansion/restarts, sorted final IDs.
Selected-ID SHA256be815bb85947a9e592cbbd81d80dd5e4727720b060c18212cfd9353796846259.
Use identical official time masks:10072train through2017,7059valid2018,
12869test from2019. Training-only feature means/std, floor1e-6. Replay all six
clean-model logits against recorded arrays, tolerance rtol=atol=1e-6.

All selected features and real edges are visible transductively, including
later-node edges. Training labels previously updated weights; validation labels
selected checkpoints. No labels enter this intervention or prediction API.
This is not historical-online availability, an inductive study or full OGB score.
The task/test has been exposed since28October: exploratory sensitivity, not
independent validation. Do not refit/tune/select seeds from these results.

## Matrix orientation, matched-count interventions and normalization

Let each supplied citation (u,v) mean source paperu cites target paperv. Deduplicate
nonself directed citations. Matrix rows RECEIVE messages from column senders.
The original-orientation condition stores A[u,v]=1, so citedv sends to citingu.
The reversed condition stores A[v,u]=1, so citingu sends to citedv. Preserve
reciprocal citations in both conditions; do not impose an arbitrary orientation
on those pairs. Deduplicate before counting; report all actual counts/hashes.

Seven arc sets, fixed before evaluation:

1. Clean symmetrized union U of original and reversed citations.
2. Original matrix orientation (cited→citing messages).
3. Reversed matrix orientation (citing→cited messages).
4–6. Uniform exact-count subsets of U, without replacement, mask seeds101/202/303,
each retaining exactly as many arcs as the original directed set. Same subset
across all model seeds; no labels/features/masks drive arc selection.
7. No citation arcs (self-loops only).

Keep every node/mask/feature/checkpoint fixed. Add exactly one self-loop per node.
Primary operator: B=D_U^(-1/2)(A+I)D_U^(-1/2), with receiver-row degrees from
clean U+I frozen, for every condition. This isolates arc removal from rescaling.
Secondary ablation recomputes d_i=sum_j(A+I)[i,j] separately, then uses the same
left/right diagonal form D^(-1/2)(A+I)D^(-1/2). With an asymmetric A this matrix
need not be symmetric or row-stochastic. This is an explicit operator stress
on an undirected-trained GCN, not a claim to reproduce a directed GCN method.
Keep diagonal terms; do not silently add reverse arcs back. For frozen-clean
degrees, original/reversed operators must be exact transposes. Clean operators
under both policies must match the original normalized graph. Recomputed
self-loop-only operator is identity; frozen-degree one generally is not.

Evaluate all14operator conditions ×3GCN model seeds. The3MLP predictions have no
edge input and stay unchanged; carry the same seed-specific reference into every
condition. Report training-majority reference too. No retraining/speed claim.

## Metrics, independent checks and complete records

Primary test accuracy, secondary macro-F1 over fixed40classes, zero_division0.
Retain valid metrics but do not use them to tune/select. Report every model/mask
seed, supports and original undirected-degree bins0–2,3–10,11+ (fixed membership).
For each slice retain changed predictions, clean-correct→wrong and
clean-wrong→correct counts, plus remaining wrong-label changes. Report complete
node/arc counts, receiver-degree-zero counts before loops, mask hashes, class
supports and seed ranges. Training/mask spreads are descriptive, not confidence
intervals or independent replicates. Matched arc counts do not equal matched
degree distributions. Retain failures, null outcomes and all42GCN predictions.

Independent dense/loop normalization and message arithmetic on a synthetic
three-node citation fixture; original/reversed orientation, reciprocal/duplicate
edges, isolated nodes, self-loops and exact-count seeded subset checks. Compare
all metrics with a separately implemented integer confusion matrix. Verify
clean checkpoint replay, mask/ID/year equality and train-only preprocessing;
independent scalar per-node receiver counts; graph construction accepts no
labels. Permuting held-out labels must not change constructed operators/model
predictions (only scored outcomes). No target labels are added as features/edges.

Save script/tests, frozen protocol receipt, actual stdout/config/hardware and
dependency versions, input/checkpoint/graph/code hashes, aggregate CSV/JSON,
private logits/IDs/predictions and independent check records. Existing CPU,
4threads, deterministic Torch, 20-minute inference budget after input decode;
no neural fitting. Preserve incomplete work if budget or integrity checks fail.

Three original static figures: (1) actual split/intervention and explicit matrix
orientation, (2) all direction/random-control results under both normalizations,
(3) fixed-degree-bin support/error changes. Article explains the new tested
evaluation, meaningful baseline and limitations. Keep individual provider
artifacts local. Static cover when required; no video or GIF conversion.
No LinkedIn publication/scheduling submission in this preparation run. Native
queue/media/editor checks remain pending while browser control is stopped.
