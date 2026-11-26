# Node isolation with frozen GCN and MLP weights

Declared before intervention execution on 26 November 2026. This is a local
exploratory failure analysis, not new model training or independent validation.

Question: When equal numbers of nodes lose every non-self connection, how do
GCN/MLP comparisons change on identical evaluation nodes, including unselected
nodes that lose neighbours? No winner or outcome is prespecified.

Reuse the original 28 October trained checkpoints (GCN and feature-only MLP,
seeds13/29/47), the same30,000-node label-independent BFS induced ogbn-arxiv
task, original masks (train<=2017, validation2018, test>=2019), and train-only
feature mean/scale. Verify archive, selected IDs, labels, edges, years, masks,
preprocessing and checkpoint hashes before evaluation. Replay all six clean
models against saved logits. Do not fit, tune, choose checkpoints or alter masks.

The official provider archive is ODC-BY: credit Open Graph Benchmark, MAG
(Wang et al.,2020) and skip-gram features (Mikolov et al.,2013). Keep provider
records, node IDs/edges/features/labels, checkpoints and predictions local.
Publish code, hashes and aggregate results only. Obtain data from the provider.

Construct the same binary symmetric citation graph, remove non-self edges
incident to either endpoint of a selected set, retain all nodes and add exactly
one self-loop each. Original degree means symmetric distinct non-self degree.
Six conditions: clean (empty selection);600 lowest-degree nodes;600 highest-
degree nodes; and600 uniformly sampled nodes without replacement for each of
seeds101/202/303. For degree ties, smaller original local index comes first.
Select from all30,000 nodes using only original degree/IDs and random seed:
no labels, predictions, errors or time-mask membership select the intervention.
All altered conditions select2% of nodes, not equal edge budgets. Do not infer
a causal effect of degree from differences between these selection strategies.

Primary operator: D_new^-1/2 (A_cut+I) D_new^-1/2, recomputing both endpoint
degrees. Secondary sensitivity: keep the clean D on both sides. Weights stay
fixed under both. A frozen-degree isolated node has diagonal1/(d_clean+1),
whereas a recomputed-degree isolated node has diagonal1. Neither is the
separately trained MLP: biases/weights and the training graph context differ.

Report validation/test accuracy, macro-F1 over a fixed40-class universe
(zero_division=0), changed-prediction count/share, correct-to-wrong,
wrong-to-correct and wrong-label changes. For every condition, score each
model/seed and its clean prediction on exactly the same selected indices.
Use original degree bins0-2,3-10,11+ plus all. Report all supports, including
zero-size strata (null rates), and class supports. Groups: all, selected,
unselected, collateral_isolated (unselected nodes newly at degree0), and
unselected_nonisolated. Selected+collateral+unselected_nonisolated partition
all nodes here because the original graph has no isolates; verify this.
Groups and bins overlap and are not independent samples. Report means and
min/max across three fitted seeds; random summaries may pool nine
weight-seed/mask-seed combinations, labelled descriptive, not confidence
intervals. Baseline MLP must remain exactly unchanged for each intervention.

Independent checks: small dense graph oracle for incident-edge removal and
both normalizations; deterministic/invalid/all/empty selection checks; no
selected incident arcs; all retained arcs are original symmetric arcs; scalar
degree counts; unchanged original masks and source files; fixed40-class
confusion arithmetic separate from sklearn; correct/wrong transition accounting;
JSON/CSV numerical round-trip; six clean checkpoint replays. Shuffle held-out
targets for one high-degree intervention: graph and logits must be unchanged,
only scores may change. This checks API separation, not absence of all leakage.

Known exposure: this capped task was evaluated in October and the20 November
directional stress analysis. All present outcomes are exploratory. Transductive
features/edges include later papers; time masks do not make it an online-time
simulation. No full OGB, independent holdout, scientific novelty/SOTA, causal
business benefit, deployment, runtime superiority or directed-GCN reproduction.
Novelty relative to20 November: targeted node isolation, collateral isolation,
matched group/degree analysis and changed-prediction accounting, instead of
global directional/arc-count deletion. Existing global self-loop results are
not relabelled as a new experiment.

Budget: existing CPU,4 Torch threads, deterministic inference;20 minutes after
decode; no new neural fits. Preserve all failures and incomplete work. Save
source/protocol/input/model/output hashes, actual stdout, dependency/hardware
versions, private predictions, aggregate JSON/CSV and independent checks.
Produce original static measured plots and an explicitly synthetic schematic;
retain SVG sources and PNG exports. No video. Native Chrome owner/activity/
queue/media checks remain pending while browser control is stopped. This
preparation run does not submit or schedule a LinkedIn item.
