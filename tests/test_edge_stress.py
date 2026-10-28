import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from edge_stress import canonical_pairs, retained_pairs, independent_metrics, inspect_report
from graph_lab import normalized_graph


class EdgeStressContracts(unittest.TestCase):
    def test_binary_canonical_pairs_and_nested_label_free_masks(self):
        edges = np.array([[1, 0], [0, 1], [1, 2], [2, 2], [2, 3]])
        pairs = canonical_pairs(5, edges)
        np.testing.assert_array_equal(pairs, [[0, 1], [1, 2], [2, 3]])
        np.testing.assert_array_equal(pairs, canonical_pairs(5, edges[::-1]))
        last = set(map(tuple, pairs))
        for keep in (1, .75, .5, .25, 0):
            selected = retained_pairs(pairs, keep, 101)
            current = set(map(tuple, selected))
            self.assertTrue(current <= last)
            last = current
        np.testing.assert_array_equal(retained_pairs(pairs, 1, 101), pairs)
        self.assertEqual(len(retained_pairs(pairs, 0, 101)), 0)
        for bad in (-.1, 1.1, float('nan')):
            with self.assertRaises(ValueError): retained_pairs(pairs, bad, 101)

    def test_zero_edges_keeps_exact_identity_and_all_nodes(self):
        graph, degree = normalized_graph(5, np.empty((0, 2), dtype=int))
        np.testing.assert_array_equal(graph.to_dense().numpy(), np.eye(5))
        np.testing.assert_array_equal(degree, np.zeros(5))

    def test_metric_oracle_includes_absent_classes(self):
        acc, f1 = independent_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2]))
        self.assertEqual(acc, .5)
        self.assertAlmostEqual(f1, ((2/3) + .5)/40)

    def test_inspect_filter_export_parity_and_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            rows = [dict(model=m, seed=s, split=sp, original_degree_bin=d,
                         keep_fraction=k, accuracy=.5, n=10)
                    for m in ('MLP', 'GCN') for s in (13, 29, 47)
                    for sp in ('valid', 'test') for d in ('all', '0-2') for k in (1, .5)]
            pd.DataFrame(rows).to_csv(base/'aggregate-stress.csv', index=False)
            selected = inspect_report(base, 'test', '0-2', .5, base/'slice.csv')
            self.assertEqual(len(selected), 6)
            pd.testing.assert_frame_equal(selected.reset_index(drop=True), pd.read_csv(base/'slice.csv'))
            inspect_report(base, 'test', '0-2', .5, base/'slice.json')
            self.assertEqual(len(json.loads((base/'slice.json').read_text())), 6)
            with self.assertRaises(FileExistsError): inspect_report(base, export=base/'slice.csv')
            for args in [('train','all',None), ('test','typo',None), ('test','all',.3)]:
                with self.assertRaises(ValueError): inspect_report(base,*args)


if __name__ == '__main__': unittest.main()
