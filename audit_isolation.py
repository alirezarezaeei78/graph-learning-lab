"""Independently verify saved predictions and add matched-clean subgroup scores."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from graph_lab import normalized_graph, sha256
from isolation_stress import selection_plans, isolate_arcs, strata
from directional_stress import canonical_arcs, save


def confusion_oracle(truth, prediction):
    """Fixed40-class integer confusion arithmetic, independent of sklearn."""
    if not len(truth):
        return {'n': 0, 'correct': 0, 'accuracy': None, 'macro_f1_40': None}
    confusion = np.zeros((40, 40), dtype=np.int64)
    for a, b in zip(truth, prediction):
        confusion[int(a), int(b)] += 1
    tp = np.diag(confusion)
    denom = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(40), where=denom != 0)
    return {'n': len(truth), 'correct': int(tp.sum()), 'accuracy': float(tp.sum()/len(truth)),
            'macro_f1_40': float(f1.sum()/40)}


def audit(run_dir, baseline, destination):
    run_dir, baseline, destination = map(Path, [run_dir, baseline, destination])
    r = json.loads((run_dir/'results.json').read_text(encoding='utf-8'))
    assert r['status'] == 'completed'
    old = np.load(baseline/'local-audit.npz', allow_pickle=False)
    y, edges, ids = old['y'], old['edges'], old['original_node_ids']
    _, degree = normalized_graph(len(y), edges)
    full = canonical_arcs(len(y), np.vstack([edges, edges[:, ::-1]]))
    plans = selection_plans(degree, 600)
    clean = {}
    for seed in r['model_seeds']:
        for name in ['GCN', 'MLP']:
            a = np.load(baseline/f'{name.lower()}-{seed}-predictions.npz', allow_pickle=False)
            np.testing.assert_array_equal(a['node_ids'], ids)
            clean[name, seed] = a['logits'].argmax(axis=1)
    current, chosen_indices = {}, {}
    for condition, selected in plans.items():
        cut = isolate_arcs(len(y), full, selected)
        counts = np.bincount(cut[:,0], minlength=len(y))
        groups, bins = strata(degree, counts, selected)
        for split in ['valid', 'test']:
            idx = old[split]
            for group, member in groups.items():
                for bin_name, bin_member in bins.items():
                    chosen_indices[condition, split, group, bin_name] = idx[(member & bin_member)[idx]]
    for filename, expected in r['private_predictions'].items():
        assert sha256(run_dir/'private'/filename) == expected
        a = np.load(run_dir/'private'/filename, allow_pickle=False)
        np.testing.assert_array_equal(a['node_ids'], ids)
        current[filename] = a['predictions']
    for row in r['rows']:
        c, model, seed, policy = row['condition'], row['model'], row['seed'], row['normalization']
        filename = f'gcn-{seed}-{policy}-{c}.npz' if model == 'GCN' else f'mlp-{seed}-clean.npz'
        idx = chosen_indices[c, row['split'], row['group'], row['original_degree_bin']]
        truth, pred, base = y[idx], current[filename][idx], clean[model,seed][idx]
        scored, original = confusion_oracle(truth, pred), confusion_oracle(truth, base)
        for key, value in scored.items():
            if value is None:
                assert row[key] is None
            else:
                np.testing.assert_allclose(row[key], value, rtol=1e-12, atol=1e-12)
        counts = {'changed_from_clean': int((pred != base).sum()),
                  'correct_to_wrong': int(((base == truth) & (pred != truth)).sum()),
                  'wrong_to_correct': int(((base != truth) & (pred == truth)).sum()),
                  'wrong_label_change': int(((base != truth) & (pred != truth) & (pred != base)).sum())}
        assert all(row[k] == v for k,v in counts.items())
        assert row['correct'] - original['correct'] == row['wrong_to_correct'] - row['correct_to_wrong']
        row['clean_correct_same_nodes'] = original['correct']
        row['clean_accuracy_same_nodes'] = original['accuracy']
        row['clean_macro_f1_40_same_nodes'] = original['macro_f1_40']
        row['accuracy_delta_pp'] = 100*(scored['accuracy']-original['accuracy']) if len(idx) else None
        if model == 'MLP':
            np.testing.assert_array_equal(pred, base)
            assert row['changed_from_clean'] == 0
    for support in r['supports']:
        idx = chosen_indices[support['condition'], support['split'], support['group'], support['original_degree_bin']]
        assert support['n'] == len(idx)
        np.testing.assert_array_equal(support['class_support_40'], np.bincount(y[idx], minlength=40))
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination/'aggregate-metrics.csv'
    df = pd.DataFrame(r['rows'])
    df.to_csv(csv_path,index=False,lineterminator='\n',float_format='%.17g')
    exported = pd.read_csv(csv_path, float_precision='round_trip')
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            np.testing.assert_allclose(df[col], exported[col], rtol=0, atol=0, equal_nan=True)
        else:
            assert df[col].tolist() == exported[col].tolist()
    checks = {'status': 'passed', 'raw_results_sha256': sha256(run_dir/'results.json'),
              'metric_rows_verified': len(df), 'supports_verified': len(r['supports']),
              'private_prediction_files_verified': len(r['private_predictions']),
              'independent_integer_confusion_and_transitions': True, 'matched_clean_subgroup_scores_added': True,
              'all_mlp_predictions_unchanged': True, 'json_csv_round_trip_exact': True,
              'provider_records_exported': False, 'zero_support_strata': int((df.n == 0).sum())}
    r['independent_audit'] = checks
    save(destination/'results.json', r)
    save(destination/'checks.json', checks)
    print(json.dumps(checks), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['run-dir', 'baseline', 'destination']:
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    audit(a.run_dir,a.baseline,a.destination)
