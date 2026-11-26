"""Declared node-isolation audit of existing GCN/MLP checkpoints; no fitting."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
import torch
from graph_lab import (NodeClassifier, induced_task, load_archive, normalized_graph,
                       select_nodes, sha256, standardized_features)
from directional_stress import canonical_arcs, operator, score, array_sha, save

SEEDS = [13, 29, 47]
MASK_SEEDS = [101, 202, 303]
POLICIES = ['recomputed_receiver_degree', 'frozen_clean_degree']


def selection_plans(degree, count=600):
    """Selection accepts topology only, never targets, scores or split labels."""
    d = np.asarray(degree)
    if d.ndim != 1 or not np.issubdtype(d.dtype, np.integer) or (d < 0).any():
        raise ValueError('Require a nonnegative integer degree vector')
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or not 0 <= count <= len(d):
        raise ValueError('Invalid node count')
    ids = np.arange(len(d), dtype=np.int64)
    plans = {'clean': np.empty(0, dtype=np.int64),
             'low_degree': np.sort(np.lexsort((ids, d))[:count]),
             'high_degree': np.sort(np.lexsort((ids, -d.astype(np.int64)))[:count])}
    for seed in MASK_SEEDS:
        plans[f'random_{seed}'] = np.sort(np.random.default_rng(seed).choice(len(d), count, replace=False))
    return plans


def isolate_arcs(n, arcs, selected):
    """Remove every non-self arc with a selected endpoint; retain node indexing."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError('Require n>=1')
    a = canonical_arcs(n, arcs)
    chosen = np.asarray(selected)
    if chosen.ndim != 1 or not np.issubdtype(chosen.dtype, np.integer):
        raise ValueError('Require one-dimensional integer node indices')
    if len(np.unique(chosen)) != len(chosen) or (len(chosen) and (chosen.min() < 0 or chosen.max() >= n)):
        raise ValueError('Invalid/repeated selected index')
    mask = np.zeros(n, dtype=bool)
    mask[chosen] = True
    return a[~(mask[a[:, 0]] | mask[a[:, 1]])]


def strata(degree, current_degree, selected):
    n = len(degree)
    chosen = np.zeros(n, dtype=bool)
    chosen[selected] = True
    collateral = ~chosen & (current_degree == 0) & (degree > 0)
    groups = {'all': np.ones(n, dtype=bool), 'selected': chosen,
              'unselected': ~chosen, 'collateral_isolated': collateral,
              'unselected_nonisolated': ~chosen & (current_degree > 0)}
    bins = {'all': np.ones(n, dtype=bool), '0-2': degree <= 2,
            '3-10': (degree >= 3) & (degree <= 10), '11+': degree >= 11}
    assert np.all(chosen.astype(int) + collateral.astype(int) + groups['unselected_nonisolated'].astype(int) == 1)
    return groups, bins


def row_score(truth, prediction, clean):
    result = score(truth, prediction, clean)
    result['changed_prediction_share'] = result['changed_from_clean'] / len(truth) if len(truth) else None
    return result


def run(archive, baseline, output, protocol):
    baseline, output, protocol = map(Path, [baseline, output, protocol])
    frozen = json.loads(protocol.with_name('protocol-frozen.json').read_text(encoding='utf-8'))
    assert sha256(protocol) == frozen['sha256']
    original = json.loads((baseline / 'results.json').read_text(encoding='utf-8'))
    assert original['status'] == 'completed' and sha256(archive) == original['archive_sha256']
    protected = {name: sha256(baseline / name) for name in original['audit_hashes']}
    assert protected == original['audit_hashes']
    output.mkdir(parents=True, exist_ok=False)
    private = output / 'private'
    private.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    raw = load_archive(archive)
    ids = select_nodes(len(raw[0]), raw[2], 30000, 20261022, 1024)
    assert array_sha(ids) == original['selected_ids_sha256']
    x, y, citations, masks, years = induced_task(*raw, ids)
    old = np.load(baseline / 'local-audit.npz', allow_pickle=False)
    for name, actual in [('original_node_ids', ids), ('edges', citations), ('y', y), ('years', years), *masks.items()]:
        np.testing.assert_array_equal(actual, old[name])
    z, mean, scale = standardized_features(x, masks['train'])
    np.testing.assert_array_equal(mean, old['feature_mean'])
    np.testing.assert_array_equal(scale, old['feature_scale'])
    clean_graph, degree = normalized_graph(len(x), citations)
    assert len(x) == 30000 and (degree > 0).all()
    features = torch.from_numpy(z)
    full = canonical_arcs(len(x), np.vstack([citations, citations[:, ::-1]]))
    np.testing.assert_array_equal(degree, np.bincount(full[:, 0], minlength=len(x)))
    plans = selection_plans(degree, frozen['node_selection_count'])
    models, clean_predictions, replays = {}, {}, []
    for seed in SEEDS:
        for name in ['GCN', 'MLP']:
            model = NodeClassifier()
            model.load_state_dict(torch.load(baseline / f'{name.lower()}-{seed}.pt', map_location='cpu', weights_only=True))
            model.eval()
            with torch.no_grad():
                logits = model(features, clean_graph if name == 'GCN' else None).numpy()
            expected = np.load(baseline / f'{name.lower()}-{seed}-predictions.npz', allow_pickle=False)['logits']
            np.testing.assert_allclose(logits, expected, rtol=1e-6, atol=1e-6)
            replays.append({'model': name, 'seed': seed, 'max_abs_reload_error': float(np.max(np.abs(logits - expected)))})
            models[name, seed], clean_predictions[name, seed] = model, logits.argmax(axis=1)
            if name == 'MLP':
                np.savez_compressed(private / f'mlp-{seed}-clean.npz', predictions=logits.argmax(axis=1), node_ids=ids)
    report = {'status': 'running', 'question': 'Targeted node isolation and collateral effects on a frozen GCN/MLP comparison',
              'protocol_sha256': frozen['sha256'], 'protocol_frozen_at': frozen['frozen_at'],
              'archive_sha256': original['archive_sha256'], 'baseline_results_sha256': sha256(baseline / 'results.json'),
              'baseline_protocol_sha256': original['protocol_sha256'], 'source_artifact_hashes': protected,
              'nodes': len(x), 'selected_ids_sha256': array_sha(ids), 'clean_nonself_arcs': len(full),
              'clean_undirected_pairs': len(full) // 2, 'clean_isolates': int((degree == 0).sum()),
              'split_supports': {k: {'n': len(idx), 'class_support_40': np.bincount(y[idx], minlength=40).tolist()} for k, idx in masks.items()},
              'checkpoint_replays': replays, 'graphs': [], 'supports': [], 'rows': [],
              'no_new_model_fits': True, 'model_seeds': SEEDS, 'mask_seeds': MASK_SEEDS,
              'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                              'processor': platform.processor(), 'device': 'CPU', 'threads': 4,
                              'dependencies': {n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'scipy', 'torch', 'scikit-learn', 'matplotlib']}},
              'exposure': 'Known repeatedly evaluated28October capped task; exploratory, transductive and later edges/features visible; not full OGB or independent validation',
              'budget_note': 'Equal selected node counts; unequal removed-edge budgets. No causal degree-effect or runtime claim.'}
    started = time.perf_counter()
    for condition, selected in plans.items():
        cut = isolate_arcs(len(x), full, selected)
        # A second scalar edge pass checks degrees, exclusion and symmetry.
        counts = np.zeros(len(x), dtype=np.int64)
        selected_set = set(selected.tolist())
        for receiver, sender in cut:
            assert receiver not in selected_set and sender not in selected_set
            counts[receiver] += 1
        np.testing.assert_array_equal(canonical_arcs(len(x), cut[:, ::-1]), cut)
        assert (counts[selected] == 0).all()
        groups, bins = strata(degree, counts, selected)
        graph_record = {'condition': condition, 'selected_nodes': len(selected),
                        'selected_local_ids_sha256': array_sha(selected), 'retained_arcs': len(cut),
                        'removed_undirected_pairs': (len(full) - len(cut)) // 2,
                        'arcs_sha256': array_sha(cut), 'isolated_nodes': int((counts == 0).sum()),
                        'collateral_isolated_nodes': int(groups['collateral_isolated'].sum()), 'self_loops': len(x)}
        report['graphs'].append(graph_record)
        for split in ['valid', 'test']:
            for group, member in groups.items():
                for bin_name, bin_member in bins.items():
                    idx = masks[split][(member & bin_member)[masks[split]]]
                    report['supports'].append({'condition': condition, 'split': split, 'group': group,
                        'original_degree_bin': bin_name, 'n': len(idx),
                        'class_support_40': np.bincount(y[idx], minlength=40).tolist()})
        for policy in POLICIES:
            graph, current_degree = operator(len(x), cut, policy, degree + 1)
            np.testing.assert_array_equal(current_degree, counts)
            assert graph._nnz() == len(cut) + len(x)
            if condition == 'clean':
                np.testing.assert_array_equal(graph.indices().numpy(), clean_graph.indices().numpy())
                np.testing.assert_array_equal(graph.values().numpy(), clean_graph.values().numpy())
            if condition == 'high_degree' and policy == POLICIES[0]:
                shuffled_y = y.copy()
                heldout = np.concatenate([masks['valid'], masks['test']])
                shuffled_y[heldout] = y[np.random.default_rng(101).permutation(heldout)]
                rebuilt = isolate_arcs(len(x), full, selection_plans(degree, 600)['high_degree'])
                np.testing.assert_array_equal(rebuilt, cut)
                def target_probe(truth):
                    with torch.no_grad():
                        values = models['GCN', 13](features, graph).numpy()
                    return values, row_score(truth[masks['test']], values[masks['test']].argmax(1), clean_predictions['GCN', 13][masks['test']])
                a, first = target_probe(y)
                b, second = target_probe(shuffled_y)
                np.testing.assert_array_equal(a, b)
                report['heldout_label_probe'] = {'purpose': 'API/leakage check only, not a model condition',
                    'heldout_labels_changed': int((y[heldout] != shuffled_y[heldout]).sum()),
                    'graph_unchanged': True, 'logits_unchanged_exact': True,
                    'original_score': first, 'shuffled_score': second}
            for seed in SEEDS:
                if time.perf_counter() - started > frozen['inference_budget_seconds']:
                    raise TimeoutError('Declared audit budget exceeded')
                with torch.no_grad():
                    logits = models['GCN', seed](features, graph).numpy()
                assert np.isfinite(logits).all()
                prediction = logits.argmax(axis=1)
                if condition == 'clean':
                    np.testing.assert_array_equal(prediction, clean_predictions['GCN', seed])
                np.savez_compressed(private / f'gcn-{seed}-{policy}-{condition}.npz', predictions=prediction, node_ids=ids)
                for model_name, pred in [('GCN', prediction), ('MLP', clean_predictions['MLP', seed])]:
                    clean = clean_predictions[model_name, seed]
                    for split in ['valid', 'test']:
                        for group, member in groups.items():
                            for bin_name, bin_member in bins.items():
                                idx = masks[split][(member & bin_member)[masks[split]]]
                                report['rows'].append({'condition': condition, 'normalization': policy, 'model': model_name,
                                    'seed': seed, 'split': split, 'group': group, 'original_degree_bin': bin_name,
                                    **row_score(y[idx], pred[idx], clean[idx])})
            print(json.dumps({**graph_record, 'normalization': policy}), flush=True)
            save(output / 'results-running.json', report)
    assert protected == {name: sha256(baseline / name) for name in protected}
    for name, actual in [('y', y), ('years', years), *masks.items()]:
        np.testing.assert_array_equal(actual, old[name])
    assert len(report['graphs']) == 6 and len(report['rows']) == 2880 and len(report['supports']) == 240
    report['private_predictions'] = {f.name: sha256(f) for f in sorted(private.iterdir())}
    assert len(report['private_predictions']) == 39
    report.update(status='completed', wall_seconds_audit_only=time.perf_counter() - started,
        checks={'six_clean_checkpoint_replays': True, 'original_masks_ids_years_edges_preprocessing_unchanged': True,
                'all_nodes_self_loops_retained': True, 'independent_scalar_degrees_and_confusion_metrics': True,
                'symmetric_retained_original_arcs_only': True, 'source_artifact_hashes_unchanged': True,
                'zero_support_strata_retained': True, 'heldout_targets_not_used_by_operator_or_model': True})
    save(output / 'results.json', report)
    pd.DataFrame(report['rows']).to_csv(output / 'aggregate-metrics.csv', index=False, lineterminator='\n', float_format='%.17g')
    print(json.dumps({'status': 'completed', 'metric_rows': len(report['rows']), 'supports': len(report['supports']),
                      'private_predictions': len(report['private_predictions']), 'checks': report['checks']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['archive', 'baseline', 'output', 'protocol']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    run(a.archive, a.baseline, a.output, a.protocol)
