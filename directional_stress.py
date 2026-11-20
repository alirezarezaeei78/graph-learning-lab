"""Frozen GCN directional-arc and normalization sensitivity; no refitting."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from graph_lab import (NodeClassifier, induced_task, load_archive, metrics,
                       normalized_graph, select_nodes, sha256, standardized_features)
from edge_stress import independent_metrics

SEEDS = [13, 29, 47]
MASK_SEEDS = [101, 202, 303]
POLICIES = ['frozen_clean_degree', 'recomputed_receiver_degree']


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')


def array_sha(x):
    return hashlib.sha256(np.asarray(x, dtype='<i8').tobytes()).hexdigest()


def canonical_arcs(n, arcs):
    a = np.asarray(arcs)
    if n < 1 or a.ndim != 2 or a.shape[1] != 2 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError('Require integer receiver/sender pairs, shape(E,2), n>=1')
    if a.size and (a.min() < 0 or a.max() >= n):
        raise ValueError('Arc endpoint outside node range')
    a = a[a[:, 0] != a[:, 1]]  # Exactly one self-loop is added later.
    return np.unique(a.astype(np.int64), axis=0)


def intervention_arcs(n, citations):
    original = canonical_arcs(n, citations)
    reverse = canonical_arcs(n, original[:, ::-1])
    full = canonical_arcs(n, np.vstack([original, reverse]))
    conditions = {'clean_symmetric': full, 'cited_to_citing': original,
                  'citing_to_cited': reverse}
    for seed in MASK_SEEDS:
        selected = np.sort(np.random.default_rng(seed).choice(len(full), len(original), replace=False))
        conditions['random_count_'+str(seed)] = full[selected]
    conditions['self_loops_only'] = np.empty((0, 2), dtype=np.int64)
    return conditions


def operator(n, arcs, policy, clean_degree):
    arcs = canonical_arcs(n, arcs)
    if policy not in POLICIES:
        raise ValueError('Unknown normalization policy')
    degree_ref = np.asarray(clean_degree, dtype=float)
    if degree_ref.shape != (n,) or not np.isfinite(degree_ref).all() or (degree_ref < 1).any():
        raise ValueError('Require positive finite clean degrees including self-loops')
    a = sp.coo_matrix((np.ones(len(arcs)), (arcs[:,0], arcs[:,1])), shape=(n,n)).tocsr()
    a.setdiag(1); a.sort_indices()
    current = np.asarray(a.sum(axis=1)).ravel()
    degree = degree_ref if policy == 'frozen_clean_degree' else current
    inv = degree ** -.5
    normalized = (sp.diags(inv) @ a @ sp.diags(inv)).tocoo()
    tensor = torch.sparse_coo_tensor(torch.from_numpy(np.stack([normalized.row,normalized.col]).astype(np.int64)),
        torch.from_numpy(normalized.data.astype(np.float32)),(n,n)).coalesce()
    return tensor, current.astype(np.int64)-1


def score(y, prediction, clean):
    if not len(y):
        return dict(n=0, correct=0, accuracy=None, macro_f1_40=None,
                    changed_from_clean=0, correct_to_wrong=0, wrong_to_correct=0, wrong_label_change=0)
    result=metrics(y,prediction)
    acc,f1=independent_metrics(y,prediction)
    np.testing.assert_allclose([result['accuracy'],result['macro_f1_40']],[acc,f1],rtol=1e-12,atol=1e-12)
    was=clean==y; now=prediction==y; changed=prediction!=clean
    result.update(changed_from_clean=int(changed.sum()),correct_to_wrong=int((was & ~now).sum()),
                  wrong_to_correct=int((~was & now).sum()),wrong_label_change=int((~was & ~now & changed).sum()))
    assert result['changed_from_clean']==result['correct_to_wrong']+result['wrong_to_correct']+result['wrong_label_change']
    assert result['correct']-int(was.sum())==result['wrong_to_correct']-result['correct_to_wrong']
    return result


def run(archive, baseline, output, protocol):
    baseline,output,protocol=map(Path,[baseline,output,protocol])
    frozen=json.loads(protocol.with_name('protocol-frozen.json').read_text(encoding='utf-8'))
    assert frozen['sha256']==sha256(protocol)
    original=json.loads((baseline/'results.json').read_text(encoding='utf-8'))
    assert original['status']=='completed' and original['archive_sha256']==sha256(archive)
    source_hashes={name:sha256(baseline/name) for name in ['local-audit.npz']+[f'{m}-{s}.pt' for m in ['gcn','mlp'] for s in SEEDS]}
    assert all(value==original['audit_hashes'][name] for name,value in source_hashes.items())
    output.mkdir(parents=True,exist_ok=False)
    private=output/'private';private.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    raw=load_archive(archive)
    assert len(raw[0])==169343 and len(raw[2])==1166243
    ids=select_nodes(len(raw[0]),raw[2],30000,20261022,1024)
    assert array_sha(ids)==original['selected_ids_sha256']
    x,y,citations,masks,years=induced_task(*raw,ids)
    old=np.load(baseline/'local-audit.npz',allow_pickle=False)
    for name,actual in [('original_node_ids',ids),('edges',citations),('y',y),('years',years),*masks.items()]:
        np.testing.assert_array_equal(actual,old[name])
    z,mean,scale=standardized_features(x,masks['train'])
    np.testing.assert_array_equal(mean,old['feature_mean']);np.testing.assert_array_equal(scale,old['feature_scale'])
    features=torch.from_numpy(z);conditions=intervention_arcs(len(x),citations)
    clean_graph,degree=normalized_graph(len(x),citations)
    clean_degrees=degree+1
    forward,_=operator(len(x),conditions['cited_to_citing'],POLICIES[0],clean_degrees)
    reverse,_=operator(len(x),conditions['citing_to_cited'],POLICIES[0],clean_degrees)
    transposed=torch.sparse_coo_tensor(forward.indices().flip(0),forward.values(),forward.shape).coalesce()
    np.testing.assert_array_equal(transposed.indices().numpy(),reverse.indices().numpy())
    np.testing.assert_array_equal(transposed.values().numpy(),reverse.values().numpy())
    models={};predictions={};checkpoints=[]
    for seed in SEEDS:
        for name in ['GCN','MLP']:
            m=NodeClassifier();m.load_state_dict(torch.load(baseline/f'{name.lower()}-{seed}.pt',map_location='cpu',weights_only=True));m.eval()
            with torch.no_grad():logits=m(features,clean_graph if name=='GCN' else None).numpy()
            expected=np.load(baseline/f'{name.lower()}-{seed}-predictions.npz',allow_pickle=False)['logits']
            np.testing.assert_allclose(logits,expected,rtol=1e-6,atol=1e-6)
            checkpoints.append({'model':name,'seed':seed,'max_abs_reload_error':float(np.max(np.abs(logits-expected)))})
            models[name,seed]=m;predictions[name,seed]=logits.argmax(axis=1)
    # A report-level counterfactual: changed held-out targets affect scoring only.
    shuffled_y=y.copy();heldout=np.concatenate([masks['valid'],masks['test']])
    shuffled_y[heldout]=y[np.random.default_rng(101).permutation(heldout)]
    def labelled_report(truth):
        with torch.no_grad():values=models['GCN',13](features,clean_graph).numpy()
        return values,metrics(truth[masks['test']],values[masks['test']].argmax(axis=1))
    probe_original,probe_score=labelled_report(y)
    probe_shuffled,shuffled_score=labelled_report(shuffled_y)
    np.testing.assert_array_equal(probe_original,probe_shuffled)
    np.testing.assert_array_equal(y,old['y'])
    label_probe={'heldout_labels_changed':int((shuffled_y[heldout]!=y[heldout]).sum()),
                 'logits_unchanged_exact':True,'source_labels_unchanged':True,
                 'original_test_score':probe_score,'shuffled_test_score':shuffled_score,
                 'purpose':'Leakage/API check only; shuffled-target scores are not an evaluated model condition'}
    report={'status':'running','question':'Direction versus matched-count arc removal under frozen or recomputed normalization',
        'protocol_sha256':frozen['sha256'],'protocol_frozen_at':frozen['frozen_at'],
        'archive_sha256':original['archive_sha256'],'baseline_results_sha256':sha256(baseline/'results.json'),
        'baseline_protocol_sha256':original['protocol_sha256'],'source_artifact_hashes':source_hashes,
        'nodes':len(x),'selected_ids_sha256':array_sha(ids),'supplied_induced_citations':len(citations),
        'unique_nonself_directed_citations':len(conditions['cited_to_citing']),
        'unique_undirected_pairs':len(conditions['clean_symmetric'])//2,
        'split_supports':{k:{'n':len(v),'class_support_40':np.bincount(y[v],minlength=40).tolist(),
            'degree_bins':{'0-2':int((degree[v]<=2).sum()),'3-10':int(((degree[v]>=3)&(degree[v]<=10)).sum()),'11+':int((degree[v]>=11).sum())}} for k,v in masks.items()},
        'checkpoint_replays':checkpoints,'heldout_label_probe':label_probe,'graphs':[],'rows':[],'private_predictions':{},
        'no_new_model_fits':True,'seeds':SEEDS,'mask_seeds':MASK_SEEDS,
        'environment':{'python':platform.python_version(),'platform':platform.platform(),'threads':4,
            'dependencies':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','torch','scikit-learn','matplotlib']}},
        'exposure':'Known28October capped task; exploratory, transductive, later edges visible; no independent validation/full OGB/causal claim',
        'normalization_note':'Asymmetric operator stress on undirected-trained weights; recomputed receiver degree uses the same diagonal on both sides, not a row-stochastic/directed-GCN claim'}
    started=time.perf_counter()
    for policy in POLICIES:
        for condition,arcs in conditions.items():
            if time.perf_counter()-started>1200:raise TimeoutError('Declared inference budget exceeded')
            graph,current_degree=operator(len(x),arcs,policy,clean_degrees)
            assert graph._nnz()==len(arcs)+len(x)
            expected_counts=np.zeros(len(x),dtype=np.int64)
            for receiver,_ in arcs:expected_counts[receiver]+=1
            np.testing.assert_array_equal(current_degree,expected_counts)
            if condition=='clean_symmetric':
                np.testing.assert_array_equal(graph.indices().numpy(),clean_graph.indices().numpy())
                np.testing.assert_array_equal(graph.values().numpy(),clean_graph.values().numpy())
            g={'normalization':policy,'condition':condition,'citation_arcs':len(arcs),'arcs_sha256':array_sha(arcs),
               'self_loops':len(x),'zero_receiver_degree_before_loops':int((current_degree==0).sum()),
               'mask_seed':int(condition.rsplit('_',1)[1]) if condition.startswith('random_count_') else None}
            report['graphs'].append(g)
            for seed in SEEDS:
                with torch.no_grad():logits=models['GCN',seed](features,graph).numpy()
                assert np.isfinite(logits).all()
                pred=logits.argmax(axis=1)
                if condition=='clean_symmetric':np.testing.assert_array_equal(pred,predictions['GCN',seed])
                target=private/f'gcn-{seed}-{policy}-{condition}.npz'
                np.savez_compressed(target,logits=logits,predictions=pred,node_ids=ids)
                report['private_predictions'][target.name]=sha256(target)
                for name,current in [('GCN',pred),('MLP',predictions['MLP',seed])]:
                    clean=predictions[name,seed]
                    for split in ['valid','test']:
                        idx=masks[split]
                        for label,selected in [('all',idx),('0-2',idx[degree[idx]<=2]),('3-10',idx[(degree[idx]>=3)&(degree[idx]<=10)]),('11+',idx[degree[idx]>=11])]:
                            report['rows'].append({**g,'model':name,'seed':seed,'split':split,'original_degree_bin':label,
                                **score(y[selected],current[selected],clean[selected])})
            print(json.dumps(g),flush=True);save(output/'results-running.json',report)
    prior=int(np.bincount(y[masks['train']],minlength=40).argmax())
    report['majority_reference']=[{'split':s,**metrics(y[idx],np.full(len(idx),prior))} for s,idx in masks.items() if s!='train']
    assert len(report['private_predictions'])==42 and len(report['graphs'])==14 and len(report['rows'])==672
    report.update(status='completed',wall_seconds_audit_only=time.perf_counter()-started,
        checks={'identical_selected_ids_edges_years_masks_and_train_preprocessing':True,'six_checkpoint_replays':True,
                'clean_operator_and_prediction_equality':True,'independent_receiver_count_and_confusion_metrics':True,
                'all_nodes_and_self_loops_retained':True,'all_random_controls_exact_arc_count':all(len(conditions[k])==len(conditions['cited_to_citing']) for k in conditions if k.startswith('random_count_'))})
    save(output/'results.json',report)
    pd.DataFrame(report['rows']).to_csv(output/'aggregate-metrics.csv',index=False,lineterminator='\n',float_format='%.17g')
    print(json.dumps({'status':'completed','graphs':14,'gcn_predictions':42,'metric_rows':672,'checks':report['checks']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['archive','baseline','output','protocol']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.archive,a.baseline,a.output,a.protocol)
