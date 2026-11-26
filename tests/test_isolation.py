import unittest
import numpy as np
from isolation_stress import selection_plans, isolate_arcs, strata, row_score
from directional_stress import canonical_arcs, operator


class IsolationContracts(unittest.TestCase):
    def test_tie_order_and_exact_random_count(self):
        plans = selection_plans(np.array([2, 1, 2, 4, 1]), 2)
        np.testing.assert_array_equal(plans['low_degree'], [1, 4])
        np.testing.assert_array_equal(plans['high_degree'], [0, 3])
        for key, values in plans.items():
            self.assertEqual(len(values), 0 if key == 'clean' else 2)
            np.testing.assert_array_equal(values, selection_plans(np.array([2, 1, 2, 4, 1]), 2)[key])
            self.assertEqual(len(np.unique(values)), len(values))

    def test_incident_cut_against_python_pair_oracle(self):
        pairs = [(0, 1), (1, 2), (2, 3), (1, 3), (3, 4)]
        arcs = np.array(pairs + [(v, u) for u, v in pairs] + [(0, 1)])
        expected = sorted((u, v) for u, v in set(map(tuple, arcs)) if u not in {1, 4} and v not in {1, 4})
        np.testing.assert_array_equal(isolate_arcs(5, arcs, np.array([1, 4])), expected)

    def test_empty_and_all_selection(self):
        arcs = np.array([[0, 1], [1, 0]])
        np.testing.assert_array_equal(isolate_arcs(2, arcs, np.array([], dtype=int)), arcs)
        self.assertEqual(isolate_arcs(2, arcs, np.array([0, 1])).shape, (0, 2))

    def test_dense_normalization_oracle_and_isolated_diagonal(self):
        arcs = np.array([[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]])
        degree = np.array([1, 2, 2, 1])
        cut = isolate_arcs(4, arcs, np.array([1]))
        dense = np.eye(4)
        for u, v in cut:
            dense[u, v] = 1
        for policy in ['recomputed_receiver_degree', 'frozen_clean_degree']:
            graph, current = operator(4, cut, policy, degree + 1)
            reference = dense.sum(1) if policy.startswith('recomputed') else degree + 1
            expected = dense / np.sqrt(reference[:, None] * reference[None, :])
            np.testing.assert_allclose(graph.to_dense().numpy(), expected, rtol=1e-6, atol=1e-7)
            np.testing.assert_array_equal(current, [0, 0, 1, 1])
            self.assertAlmostEqual(float(graph.to_dense()[1, 1]), 1 if policy.startswith('recomputed') else 1/3, places=6)

    def test_collateral_partition_and_original_bins(self):
        degree = np.array([1, 2, 2, 1])
        groups, bins = strata(degree, np.array([0, 0, 1, 1]), np.array([1]))
        np.testing.assert_array_equal(np.flatnonzero(groups['collateral_isolated']), [0])
        np.testing.assert_array_equal(np.flatnonzero(groups['unselected_nonisolated']), [2, 3])
        self.assertEqual(int(bins['0-2'].sum()), 4)
        self.assertEqual(int(bins['11+'].sum()), 0)

    def test_count_degree_and_index_validation(self):
        for bad in [-1, 4, 1.2, True]:
            with self.assertRaises(ValueError):
                selection_plans(np.array([1, 2, 3]), bad)
        for degree in [np.array([-1, 2]), np.array([1.5, 2]), np.array([[1, 2]])]:
            with self.assertRaises(ValueError):
                selection_plans(degree, 1)
        for values in [np.array([0, 0]), np.array([2]), np.array([-1]), np.array([0.5]), np.array([[0]])]:
            with self.assertRaises(ValueError):
                isolate_arcs(2, np.array([[0, 1]]), values)

    def test_zero_support_and_independent_transition_counts(self):
        empty = row_score(np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=int))
        self.assertEqual(empty['n'], 0)
        self.assertIsNone(empty['accuracy'])
        self.assertIsNone(empty['changed_prediction_share'])
        result = row_score(np.array([0, 1, 2, 2]), np.array([1, 1, 0, 2]), np.array([0, 0, 1, 2]))
        self.assertEqual(result['correct_to_wrong'], 1)
        self.assertEqual(result['wrong_to_correct'], 1)
        self.assertEqual(result['wrong_label_change'], 1)
        self.assertEqual(result['changed_from_clean'], 3)
        self.assertEqual(result['changed_prediction_share'], .75)
        self.assertEqual(result['accuracy'], .5)
        self.assertAlmostEqual(result['macro_f1_40'], (2/3+2/3)/40)

    def test_selection_and_graph_do_not_accept_targets(self):
        import inspect
        self.assertEqual(list(inspect.signature(selection_plans).parameters), ['degree', 'count'])
        self.assertEqual(list(inspect.signature(isolate_arcs).parameters), ['n', 'arcs', 'selected'])

    def test_publication_audit_confusion_against_hand_fractions(self):
        from audit_isolation import confusion_oracle
        actual = confusion_oracle(np.array([0, 0, 1]), np.array([0, 1, 1]))
        self.assertEqual(actual['correct'], 2)
        self.assertEqual(actual['accuracy'], 2/3)
        self.assertAlmostEqual(actual['macro_f1_40'], 1/30)
        self.assertIsNone(confusion_oracle(np.array([], dtype=int), np.array([], dtype=int))['macro_f1_40'])


if __name__ == '__main__':
    unittest.main()
