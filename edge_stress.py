"""Inference-only, paired missing-edge study and local aggregate result explorer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from graph_lab import (NodeClassifier, induced_task, load_archive, metrics,
                       normalized_graph, save_json, select_nodes, sha256,
                       standardized_features, undirected_binary)


def canonical_pairs(n, edges):
    adjacency = undirected_binary(n, edges)
    upper = sp.triu(adjacency, k=1, format="coo")
    pairs = np.column_stack([upper.row, upper.col]).astype(np.int64)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


def retained_pairs(pairs, fraction, mask_seed):
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("keep fraction must be in [0, 1]")
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("Expected canonical (E, 2) edge pairs")
    priorities = np.random.default_rng(mask_seed).random(len(pairs))
    return pairs[priorities < fraction]


def independent_metrics(y, pred):
    confusion = np.zeros((40, 40), dtype=np.int64)
    np.add.at(confusion, (y, pred), 1)
    den = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * confusion.diagonal(), den,
                   out=np.zeros(40), where=den > 0)
    return float(confusion.trace() / confusion.sum()), float(f1.mean())


def stress(archive, baseline, output, protocol):
    baseline, out = Path(baseline), Path(output)
    cfg = json.loads(Path(protocol).read_text(encoding="utf-8"))
    original = json.loads((baseline / "results.json").read_text(encoding="utf-8"))
    if original["status"] != "completed" or original["protocol_sha256"] != sha256(protocol):
        raise ValueError("Baseline must be complete and use this frozen protocol")
    if original["archive_sha256"] != sha256(archive):
        raise ValueError("Data archive differs from baseline")
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=False)
    raw = load_archive(archive)
    ids = select_nodes(len(raw[0]), raw[2], cfg["node_cap"], cfg["sampler_seed"], cfg["anchors"])
    x, y, edges, masks, years = induced_task(*raw, ids)
    if hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest() != original["selected_ids_sha256"]:
        raise ValueError("Node selection changed")
    features = torch.from_numpy(standardized_features(x, masks["train"])[0])
    pairs = canonical_pairs(len(x), edges)
    clean_graph, original_degree = normalized_graph(len(x), pairs)
    models = {}
    clean_predictions = {}
    for seed in cfg["seeds"]:
        for name in ("MLP", "GCN"):
            model = NodeClassifier()
            model.load_state_dict(torch.load(baseline / f"{name.lower()}-{seed}.pt",
                                            map_location="cpu", weights_only=True))
            model.eval()
            with torch.no_grad():
                logits = model(features, clean_graph if name == "GCN" else None).numpy()
            recorded = np.load(baseline / f"{name.lower()}-{seed}-predictions.npz")["logits"]
            np.testing.assert_allclose(logits, recorded, rtol=1e-6, atol=1e-6)
            models[name, seed] = model
            clean_predictions[name, seed] = logits.argmax(axis=1)
    rows, graphs = [], []
    local_prediction_hashes = {}
    for mask_seed in cfg["stress_test"]["mask_seeds"]:
        for fraction in cfg["stress_test"]["keep_fractions"]:
            kept = retained_pairs(pairs, fraction, mask_seed)
            graph, degree = normalized_graph(len(x), kept)
            graph_record = {"mask_seed": mask_seed, "keep_fraction": fraction,
                            "retained_pairs": len(kept), "total_pairs": len(pairs),
                            "actual_keep_fraction": len(kept) / len(pairs),
                            "isolated_nodes": int((degree == 0).sum()),
                            "pairs_sha256": hashlib.sha256(kept.astype('<i8').tobytes()).hexdigest()}
            graphs.append(graph_record)
            for seed in cfg["seeds"]:
                with torch.no_grad():
                    logits = models["GCN", seed](features, graph).numpy()
                if not np.isfinite(logits).all():
                    raise AssertionError("Nonfinite corruption logits")
                pred = logits.argmax(axis=1)
                if fraction == 1:
                    np.testing.assert_array_equal(pred, clean_predictions["GCN", seed])
                prediction_path = out / f"local-gcn-{seed}-mask-{mask_seed}-keep-{fraction:g}.npz"
                np.savez_compressed(prediction_path, predictions=pred,
                                    test_logits=logits[masks['test']], node_ids=ids)
                local_prediction_hashes[prediction_path.name] = sha256(prediction_path)
                for name, predictions in (("GCN", pred), ("MLP", clean_predictions["MLP", seed])):
                    for split in ("valid", "test"):
                        idx = masks[split]
                        for label, selected in (("all", idx),
                            ("0-2", idx[original_degree[idx] <= 2]),
                            ("3-10", idx[(original_degree[idx] >= 3) & (original_degree[idx] <= 10)]),
                            ("11+", idx[original_degree[idx] >= 11])):
                            if not len(selected):
                                continue
                            result = metrics(y[selected], predictions[selected])
                            acc, f1 = independent_metrics(y[selected], predictions[selected])
                            np.testing.assert_allclose([result['accuracy'], result['macro_f1_40']],
                                                       [acc, f1], rtol=1e-12, atol=1e-12)
                            rows.append({**graph_record, "model": name, "seed": seed,
                                "split": split, "original_degree_bin": label, **result,
                                "changed_from_clean": int((predictions[selected] !=
                                     clean_predictions[name, seed][selected]).sum())})
            print(json.dumps(graph_record), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "aggregate-stress.csv", index=False)
    report = {"status": "completed", "protocol_sha256": sha256(protocol),
        "baseline_results_sha256": sha256(baseline / 'results.json'),
        "archive_sha256": sha256(archive), "nodes": len(x),
        "original_pairs": len(pairs), "graphs": graphs,
        "rows": rows, "local_prediction_hashes": local_prediction_hashes,
        "checks": {"all_checkpoint_replays_pass": True,
                   "all_metrics_match_independent_confusion_oracle": True,
                   "clean_graph_predictions_match_baseline": True},
        "limits": ["Inference-only missing edges; no retraining under corruption",
                   "Same exposed capped task, not a full OGB score or independent external validation",
                   "Training/mask seed spread is descriptive, not a confidence interval",
                   "Zero citation edges leaves graph-trained weights and self-loops; not a retrained MLP"]}
    save_json(out / "results.json", report)


def inspect_report(report, split="test", degree_bin="all", keep=None, export=None):
    frame = pd.read_csv(Path(report) / "aggregate-stress.csv")
    if split not in ("valid", "test") or degree_bin not in ("all", "0-2", "3-10", "11+"):
        raise ValueError("Unknown split or degree bin")
    selected = frame[(frame["split"] == split) & (frame["original_degree_bin"] == degree_bin)]
    if keep is not None:
        if keep not in selected['keep_fraction'].unique():
            raise ValueError("Keep fraction was not measured")
        selected = selected[selected["keep_fraction"] == keep]
    if selected.empty:
        raise ValueError("No measurements match the requested slice")
    if export:
        destination = Path(export)
        if destination.exists():
            raise FileExistsError("Refusing to overwrite an existing export")
        if destination.suffix.lower() == ".csv":
            selected.to_csv(destination, index=False)
        elif destination.suffix.lower() == ".json":
            destination.write_text(selected.to_json(orient="records", indent=2), encoding="utf-8")
        else:
            raise ValueError("Export must be .csv or .json")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    for arg in ("archive", "baseline", "output", "protocol"):
        run.add_argument("--" + arg, type=Path, required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--report", type=Path, required=True)
    inspect.add_argument("--split", default="test")
    inspect.add_argument("--degree-bin", default="all")
    inspect.add_argument("--keep", type=float)
    inspect.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        stress(args.archive, args.baseline, args.output, args.protocol)
    else:
        print(inspect_report(args.report, args.split, args.degree_bin, args.keep, args.export)
              .to_string(index=False))
