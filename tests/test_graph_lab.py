import copy
import gzip
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import torch

from graph_lab import (NodeClassifier, induced_task, metrics, normalized_graph,
                       optimization_step, select_nodes, standardized_features,
                       train_model, undirected_binary, validate_inputs, run)


class GraphContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_hand_calculated_normalization_and_isolate(self):
        # Path 0--1--2, isolate 3. Include a duplicate, reciprocal and input loop.
        edges = np.array([[0, 1], [0, 1], [1, 0], [1, 2], [2, 2]])
        adj, degrees = normalized_graph(4, edges)
        root6 = np.sqrt(6.0)
        expected = np.array([[1/2, 1/root6, 0, 0],
                             [1/root6, 1/3, 1/root6, 0],
                             [0, 1/root6, 1/2, 0], [0, 0, 0, 1]])
        np.testing.assert_allclose(adj.to_dense().numpy(), expected, rtol=1e-6)
        np.testing.assert_array_equal(degrees, [1, 2, 1, 0])
        values = torch.tensor([[2.0], [3.0], [5.0], [11.0]])
        actual = torch.sparse.mm(adj, values).numpy().ravel()
        np.testing.assert_allclose(actual, [1 + 3/root6, 1 + 7/root6, 2.5 + 3/root6, 11], rtol=1e-6)

    def test_gradient_matches_independent_dense_operator(self):
        adj, _ = normalized_graph(4, np.array([[0, 1], [1, 2]]))
        torch.manual_seed(13)
        a = NodeClassifier(3, 5, 2, dropout=0)
        b = copy.deepcopy(a)
        x = torch.tensor([[1., 0., 2.], [3., 1., 0.], [2., 2., 1.], [0., 4., 1.]])
        a(x, adj).square().sum().backward()
        dense = adj.to_dense()
        h = torch.relu(b.first(dense @ x))
        expected = b.second(dense @ h)
        expected.square().sum().backward()
        for p, q in zip(a.parameters(), b.parameters()):
            self.assertTrue(torch.isfinite(p.grad).all())
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6)

    def test_sampler_is_deterministic_label_independent_and_capped(self):
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]])
        left = select_nodes(9, edges, cap=6, sampler_seed=4, anchors=1)
        right = select_nodes(9, edges[::-1], cap=6, sampler_seed=4, anchors=1)
        np.testing.assert_array_equal(left, right)
        self.assertEqual(len(left), 6)
        np.testing.assert_array_equal(select_nodes(9, edges, cap=100), np.arange(9))
        # Isolated graph exercises deterministic component restarts.
        isolated = select_nodes(7, np.empty((0, 2), dtype=int), cap=5, anchors=1)
        self.assertEqual(len(np.unique(isolated)), 5)

    def test_induced_mapping_and_time_masks(self):
        x = np.arange(6*128, dtype=np.float32).reshape(6, 128)
        y = np.arange(6)
        years = np.array([2016, 2017, 2018, 2018, 2019, 2020])
        masks = {"train": np.array([0, 1]), "valid": np.array([2, 3]), "test": np.array([4, 5])}
        edges = np.array([[0, 2], [2, 4], [1, 5], [4, 0]])
        xx, yy, ee, mm, tt = induced_task(x, y, edges, masks, years, np.array([0, 2, 4]))
        np.testing.assert_array_equal(ee, [[0, 1], [1, 2], [2, 0]])
        np.testing.assert_array_equal(yy, [0, 2, 4])
        np.testing.assert_array_equal(mm['test'], [2])
        broken = dict(masks, test=np.array([0, 5]))
        with self.assertRaises(ValueError):
            validate_inputs(x, y, edges, broken, years)
        with self.assertRaises(ValueError):
            undirected_binary(6, np.array([[0, 6]]))

    def test_standardizer_uses_only_training_nodes(self):
        x = np.array([[1., 2.], [3., 2.], [1000., -1000.]])
        _, mean, scale = standardized_features(x, np.array([0, 1]))
        np.testing.assert_allclose(mean, [2, 2])
        np.testing.assert_allclose(scale, [1, 1e-6])
        changed = x.copy()
        changed[2] *= 10
        _, other_mean, other_scale = standardized_features(changed, np.array([0, 1]))
        np.testing.assert_array_equal(mean, other_mean)
        np.testing.assert_array_equal(scale, other_scale)

    def test_train_step_cannot_see_heldout_labels(self):
        torch.manual_seed(29)
        original = NodeClassifier(3, 5, 2, dropout=0)
        x = torch.arange(18, dtype=torch.float32).reshape(6, 3) / 18
        idx = torch.tensor([0, 1, 2])
        labels = torch.tensor([0, 1, 0, 1, 0, 1])
        changed = labels.clone()
        changed[3:] = 1 - changed[3:]
        states = []
        for target in (labels, changed):
            model = copy.deepcopy(original)
            opt = torch.optim.Adam(model.parameters(), lr=.01)
            optimization_step(model, opt, x, idx, target[idx])
            states.append(copy.deepcopy(model.state_dict()))
        for name in states[0]:
            torch.testing.assert_close(states[0][name], states[1][name], rtol=0, atol=0)

    def test_metric_arithmetic_fixed_class_universe(self):
        y = np.array([0, 0, 1, 1])
        pred = np.array([0, 1, 1, 2])
        result = metrics(y, pred)
        self.assertEqual(result['correct'], 2)
        self.assertEqual(result['accuracy'], .5)
        self.assertAlmostEqual(result['macro_f1_40'], ((2/3) + .5) / 40)

    def test_both_models_fit_and_checkpoint_roundtrip(self):
        # Synthetic fixture only: checks the runner, not graph benchmark quality.
        rng = np.random.default_rng(13)
        x = torch.from_numpy(rng.normal(size=(12, 128)).astype(np.float32))
        adj, _ = normalized_graph(12, np.array([[i, i+1] for i in range(11)]))
        for graph in (None, adj):
            model, logits, history, fit = train_model(x, torch.arange(6), torch.tensor([0, 1, 0, 1, 0, 1]),
                torch.arange(6, 9), torch.tensor([0, 1, 0]), graph, 13, epochs=3, patience=2)
            self.assertEqual(logits.shape, (12, 40))
            self.assertTrue(np.isfinite(logits).all())
            self.assertGreaterEqual(len(history), 1)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'model.pt'
                torch.save(model.state_dict(), path)
                replay = NodeClassifier()
                replay.load_state_dict(torch.load(path, weights_only=True))
                replay.eval()
                with torch.no_grad():
                    np.testing.assert_allclose(replay(x, graph).numpy(), logits, rtol=1e-6, atol=1e-6)

    def test_archive_to_saved_six_fit_report_synthetic_fixture(self):
        # Authored synthetic fixture, never presented as an OGB model result.
        rng = np.random.default_rng(29)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            archive = base / 'fixture.zip'
            arrays = {
                'raw/node-feat.csv.gz': rng.normal(size=(18, 128)),
                'raw/node-label.csv.gz': np.arange(18) % 3,
                'raw/node_year.csv.gz': np.repeat([2017, 2018, 2019], 6),
                'raw/edge.csv.gz': np.array([[i, (i+1) % 18] for i in range(18)]),
                'split/time/train.csv.gz': np.arange(6),
                'split/time/valid.csv.gz': np.arange(6, 12),
                'split/time/test.csv.gz': np.arange(12, 18),
            }
            with zipfile.ZipFile(archive, 'w') as target:
                for name, values in arrays.items():
                    text = io.StringIO()
                    np.savetxt(text, values, delimiter=',')
                    target.writestr('arxiv/' + name, gzip.compress(text.getvalue().encode()))
            protocol = base / 'fixture-only-protocol.json'
            protocol.write_text(json.dumps(dict(seeds=[13, 29, 47], torch_threads=2,
                node_cap=18, sampler_seed=20261022, anchors=3, epochs=2, patience=2,
                expected_full_nodes=18, expected_full_directed_edges=18,
                wall_seconds_per_fit=20)), encoding='utf-8')
            destination = base / 'fixture-output'
            run(archive, destination, protocol)
            results = json.loads((destination / 'results.json').read_text())
            self.assertEqual(results['status'], 'completed')
            self.assertEqual(len(results['fits']), 6)
            self.assertEqual({r['seed'] for r in results['fits']}, {13, 29, 47})
            self.assertTrue(all(r['reload_max_abs_error'] == 0 for r in results['fits']))
            self.assertEqual(len(list(destination.glob('*-predictions.npz'))), 6)
            self.assertEqual({r['n'] for r in results['metrics']}, {6})


if __name__ == '__main__':
    unittest.main(verbosity=2)
