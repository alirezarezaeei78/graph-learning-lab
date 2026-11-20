import unittest
import numpy as np
import torch
from directional_stress import canonical_arcs, intervention_arcs, operator, score
from graph_lab import NodeClassifier, normalized_graph


class DirectionChecks(unittest.TestCase):
    def setUp(self):
        self.citations=np.array([[0,1],[2,1]],dtype=np.int64)
        self.conditions=intervention_arcs(3,self.citations)
        self.degree=np.array([2,3,2])

    def test_frozen_direction_by_hand(self):
        a,_=operator(3,self.conditions['cited_to_citing'],'frozen_clean_degree',self.degree)
        expected=np.array([[.5,1/np.sqrt(6),0],[0,1/3,0],[0,1/np.sqrt(6),.5]])
        np.testing.assert_allclose(a.to_dense().numpy(),expected,rtol=1e-7)
        # A row receives the cited paper's message: only node1 has a feature.
        x=torch.tensor([[0.],[6.],[0.]])
        np.testing.assert_allclose(torch.sparse.mm(a,x).numpy().ravel(),[np.sqrt(6),2,np.sqrt(6)],rtol=1e-7)
        b,_=operator(3,self.conditions['citing_to_cited'],'frozen_clean_degree',self.degree)
        np.testing.assert_array_equal(a.to_dense().numpy().T,b.to_dense().numpy())

    def test_recomputed_degrees_differ_by_direction(self):
        a,degree=operator(3,self.conditions['cited_to_citing'],'recomputed_receiver_degree',self.degree)
        np.testing.assert_array_equal(degree,[1,0,1])
        expected=np.array([[.5,1/np.sqrt(2),0],[0,1,0],[0,1/np.sqrt(2),.5]])
        np.testing.assert_allclose(a.to_dense().numpy(),expected,rtol=1e-7)
        b,_=operator(3,self.conditions['citing_to_cited'],'recomputed_receiver_degree',self.degree)
        expected=np.array([[1,0,0],[1/np.sqrt(3),1/3,1/np.sqrt(3)],[0,0,1]])
        np.testing.assert_allclose(b.to_dense().numpy(),expected,rtol=1e-7)

    def test_clean_parity_and_self_loop_ablation(self):
        old,_=normalized_graph(3,self.citations)
        for policy in ['frozen_clean_degree','recomputed_receiver_degree']:
            graph,_=operator(3,self.conditions['clean_symmetric'],policy,self.degree)
            np.testing.assert_array_equal(graph.to_dense().numpy(),old.to_dense().numpy())
        empty=self.conditions['self_loops_only']
        frozen,_=operator(3,empty,'frozen_clean_degree',self.degree)
        recomputed,_=operator(3,empty,'recomputed_receiver_degree',self.degree)
        np.testing.assert_allclose(frozen.to_dense().numpy(),np.diag(1/self.degree),rtol=1e-7)
        np.testing.assert_array_equal(recomputed.to_dense().numpy(),np.eye(3))

    def test_duplicate_reciprocal_and_isolated_nodes(self):
        raw=np.array([[0,1],[1,0],[0,1],[0,0]])
        c=intervention_arcs(3,raw)
        np.testing.assert_array_equal(c['cited_to_citing'],c['citing_to_cited'])
        self.assertEqual(len(c['clean_symmetric']),2)
        graph,degree=operator(3,c['clean_symmetric'],'recomputed_receiver_degree',[2,2,1])
        self.assertEqual(graph._nnz(),5);self.assertEqual(degree[2],0)
        self.assertEqual(graph.to_dense().numpy()[2,2],1)

    def test_exact_count_random_controls_and_replay(self):
        other=intervention_arcs(3,self.citations[::-1])
        for name,value in self.conditions.items():
            np.testing.assert_array_equal(value,other[name])
            if name.startswith('random_count_'):
                self.assertEqual(len(value),len(self.citations))
                self.assertTrue(set(map(tuple,value))<=set(map(tuple,self.conditions['clean_symmetric'])))

    def test_sparse_two_layer_prediction_matches_dense_arithmetic(self):
        graph,_=operator(3,self.citations,'frozen_clean_degree',self.degree)
        model=NodeClassifier(input_dim=2,hidden=2,classes=2,dropout=0)
        with torch.no_grad():
            model.first.weight.copy_(torch.tensor([[1.,2.],[-1.,1.]]));model.first.bias.copy_(torch.tensor([.5,-.5]))
            model.second.weight.copy_(torch.tensor([[2.,-1.],[1.,3.]]));model.second.bias.copy_(torch.tensor([-.1,.2]))
        model.eval();x=np.array([[1.,2.],[3.,-1.],[0.,1.]],dtype=np.float32)
        a=np.array([[.5,1/np.sqrt(6),0],[0,1/3,0],[0,1/np.sqrt(6),.5]])
        h=np.maximum((a@x)@np.array([[1.,-1.],[2.,1.]])+[.5,-.5],0)
        expected=(a@h)@np.array([[2.,1.],[-1.,3.]])+[-.1,.2]
        with torch.no_grad():actual=model(torch.from_numpy(x),graph).numpy()
        np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-6)

    def test_error_transition_accounting_and_empty_slice(self):
        result=score(np.array([0,0,1,1]),np.array([1,0,0,0]),np.array([0,1,1,0]))
        self.assertEqual(result['accuracy'],.25);self.assertEqual(result['macro_f1_40'],.01)
        self.assertEqual(result['correct_to_wrong'],2);self.assertEqual(result['wrong_to_correct'],1)
        self.assertEqual(result['changed_from_clean'],3)
        empty=score(np.array([],dtype=int),np.array([],dtype=int),np.array([],dtype=int))
        self.assertIsNone(empty['accuracy']);self.assertIsNone(empty['macro_f1_40'])

    def test_invalid_arcs_and_normalization(self):
        for edges in [np.array([0,1]),np.array([[0.,1.]]),np.array([[0,3]]),np.array([[-1,1]])]:
            with self.assertRaises(ValueError):canonical_arcs(3,edges)
        for policy,degree in [('bad',self.degree),('frozen_clean_degree',[1,0,1])]:
            with self.assertRaises(ValueError):operator(3,self.citations,policy,degree)


if __name__=='__main__':unittest.main()
