"""Auditable CPU GCN/MLP comparison on a declared ogbn-arxiv subgraph.

No benchmark data is bundled. Download only from the official provider.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import time
import urllib.request
import zipfile
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

DATA_URL = "https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"
SEEDS = (13, 29, 47)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def download(path):
    """HTTPS with normal certificate verification; never accept a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".partial")
    with urllib.request.urlopen(DATA_URL, timeout=60) as response, pending.open("wb") as out:
        while block := response.read(1024 * 1024):
            out.write(block)
    with zipfile.ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise ValueError("Dataset archive integrity check failed")
    pending.replace(path)


def validate_inputs(x, y, edges, masks, years):
    n = len(x)
    if x.ndim != 2 or x.shape[1] != 128 or not np.isfinite(x).all():
        raise ValueError("Expected finite 128-dimensional OGB node features")
    if len(y) != n or len(years) != n or y.min() < 0 or y.max() >= 40:
        raise ValueError("Invalid labels/years")
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.min() < 0 or edges.max() >= n:
        raise ValueError("Edge index outside node range")
    membership = np.zeros(n, dtype=np.int8)
    for key, idx in masks.items():
        if len(np.unique(idx)) != len(idx) or len(idx) == 0 or idx.min() < 0 or idx.max() >= n:
            raise ValueError(f"Invalid {key} mask")
        membership[idx] += 1
    if not np.all(membership == 1):
        raise ValueError("Masks must be disjoint and cover all nodes")
    if not ((years[masks['train']] <= 2017).all()
            and (years[masks['valid']] == 2018).all()
            and (years[masks['test']] >= 2019).all()):
        raise ValueError("Official temporal-mask contract failed")


def load_archive(path):
    # Read individual members without extracting arbitrary archive paths.
    with zipfile.ZipFile(path) as archive:
        def read(member, dtype):
            with archive.open("arxiv/" + member) as handle:
                return pd.read_csv(handle, header=None, compression="gzip", dtype=dtype).to_numpy()
        x = read("raw/node-feat.csv.gz", np.float32)
        y = read("raw/node-label.csv.gz", np.int64).ravel()
        years = read("raw/node_year.csv.gz", np.int64).ravel()
        edges = read("raw/edge.csv.gz", np.int64)
        masks = {k: read(f"split/time/{k}.csv.gz", np.int64).ravel()
                 for k in ("train", "valid", "test")}
    validate_inputs(x, y, edges, masks, years)
    return x, y, edges, masks, years


def undirected_binary(n, edges, self_loops=False):
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("edges must have shape (E, 2)")
    if edges.size and (edges.min() < 0 or edges.max() >= n):
        raise ValueError("Edge index outside node range")
    row = np.concatenate([edges[:, 0], edges[:, 1]])
    col = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sp.coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n)).tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.data[:] = 1
    if self_loops:
        adj.setdiag(1)
    adj.sort_indices()
    return adj


def select_nodes(n, edges, cap=30000, sampler_seed=20261022, anchors=1024):
    """Label-independent deterministic BFS over sorted real citation neighbours.

    Anchors are the first 1,024 IDs of a seeded permutation. Subsequent nodes
    enter in sorted-neighbour BFS order. Disconnected restarts use that same
    permutation. Labels, features and time masks are not inputs.
    """
    if cap <= 0 or anchors <= 0:
        raise ValueError("cap and anchors must be positive")
    cap = min(cap, n)
    adj = undirected_binary(n, edges)
    order = np.random.default_rng(sampler_seed).permutation(n)
    initial = order[:min(anchors, cap)]
    chosen = np.zeros(n, dtype=bool)
    chosen[initial] = True
    queue = deque(initial.tolist())
    count, restart = len(initial), 0
    while count < cap:
        if not queue:
            while chosen[order[restart]]:
                restart += 1
            node = int(order[restart])
            chosen[node] = True
            count += 1
            queue.append(node)
            continue
        node = queue.popleft()
        for neighbour in adj.indices[adj.indptr[node]:adj.indptr[node + 1]]:
            if not chosen[neighbour]:
                chosen[neighbour] = True
                queue.append(int(neighbour))
                count += 1
                if count == cap:
                    break
    return np.flatnonzero(chosen)


def induced_task(x, y, edges, masks, years, selected):
    if len(np.unique(selected)) != len(selected):
        raise ValueError("Repeated node ID")
    mapping = np.full(len(x), -1, dtype=np.int64)
    mapping[selected] = np.arange(len(selected))
    mapped = mapping[edges]
    kept_edges = mapped[(mapped >= 0).all(axis=1)]
    subset_masks = {k: mapping[idx][mapping[idx] >= 0] for k, idx in masks.items()}
    result = x[selected], y[selected], kept_edges, subset_masks, years[selected]
    validate_inputs(*result)
    return result


def standardized_features(x, train_idx):
    mean = x[train_idx].mean(axis=0, dtype=np.float64)
    scale = x[train_idx].std(axis=0, dtype=np.float64)
    scale = np.maximum(scale, 1e-6)
    return ((x - mean) / scale).astype(np.float32), mean, scale


def normalized_graph(n, edges):
    adj = undirected_binary(n, edges, self_loops=True)
    degree = np.asarray(adj.sum(axis=1)).ravel()
    inv = degree ** -0.5
    norm = sp.diags(inv) @ adj @ sp.diags(inv)
    coo = norm.tocoo()
    tensor = torch.sparse_coo_tensor(
        torch.from_numpy(np.stack([coo.row, coo.col]).astype(np.int64)),
        torch.from_numpy(coo.data.astype(np.float32)), (n, n)).coalesce()
    return tensor, degree.astype(np.int64) - 1


class NodeClassifier(nn.Module):
    def __init__(self, input_dim=128, hidden=64, classes=40, dropout=0.5):
        super().__init__()
        self.first = nn.Linear(input_dim, hidden)
        self.second = nn.Linear(hidden, classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj=None):
        if adj is not None:
            x = torch.sparse.mm(adj, x)
        x = self.dropout(torch.relu(self.first(x)))
        if adj is not None:
            x = torch.sparse.mm(adj, x)
        return self.second(x)


def optimization_step(model, optimizer, x, train_idx, train_labels, adj=None):
    # This function cannot see validation/test labels.
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(x, adj)[train_idx], train_labels)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    loss.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError("Non-finite gradient")
    optimizer.step()
    return float(loss.detach())


def train_model(x, train_idx, train_labels, valid_idx, valid_labels, adj, seed,
                epochs=200, patience=25, wall_seconds=1800):
    torch.manual_seed(seed)
    model = NodeClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    best, best_epoch, best_state, history = -1.0, 0, None, []
    started = time.perf_counter()
    reason = "epoch_limit"
    for epoch in range(1, epochs + 1):
        loss = optimization_step(model, optimizer, x, train_idx, train_labels, adj)
        model.eval()
        with torch.no_grad():
            logits = model(x, adj)
            score = float((logits[valid_idx].argmax(1) == valid_labels).float().mean())
        history.append({"epoch": epoch, "train_loss": loss, "valid_accuracy": score})
        if score > best:
            best, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            reason = "validation_patience"
            break
        if time.perf_counter() - started >= wall_seconds:
            reason = "wall_budget"
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(x, adj).numpy()
    return model, logits, history, {
        "seed": seed, "best_epoch": best_epoch, "epochs_run": epoch,
        "stop_reason": reason, "wall_seconds": time.perf_counter() - started,
        "best_valid_accuracy": best,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def metrics(y, prediction):
    # Macro-F1 always uses the same declared 40-class universe, zero_division=0.
    return {"n": len(y), "correct": int((y == prediction).sum()),
            "accuracy": float(accuracy_score(y, prediction)),
            "macro_f1_40": float(f1_score(y, prediction, labels=np.arange(40), average="macro", zero_division=0))}


def run(archive, destination, protocol):
    cfg = json.loads(Path(protocol).read_text(encoding="utf-8"))
    if cfg["seeds"] != list(SEEDS):
        raise ValueError("Unexpected protocol seed list")
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(True)
    raw_x, raw_y, raw_edges, raw_masks, raw_years = load_archive(archive)
    if len(raw_x) != cfg["expected_full_nodes"] or len(raw_edges) != cfg["expected_full_directed_edges"]:
        raise ValueError("Archive counts do not match the declared dataset/fixture")
    ids = select_nodes(len(raw_x), raw_edges, cfg["node_cap"], cfg["sampler_seed"], cfg["anchors"])
    x, y, edges, masks, years = induced_task(raw_x, raw_y, raw_edges, raw_masks, raw_years, ids)
    z, mean, scale = standardized_features(x, masks["train"])
    adj, degree = normalized_graph(len(x), edges)
    features = torch.from_numpy(z)
    train_idx, valid_idx = (torch.from_numpy(masks[k]) for k in ("train", "valid"))
    train_y, valid_y = (torch.from_numpy(y[masks[k]]) for k in ("train", "valid"))
    np.savez_compressed(out / "local-audit.npz", original_node_ids=ids, edges=edges, y=y,
                        years=years, train=masks["train"], valid=masks["valid"], test=masks["test"],
                        feature_mean=mean, feature_scale=scale)
    report = {
        "status": "running", "task": "Modified ogbn-arxiv: label-independent capped induced subgraph",
        "claim_scope": "Local exploratory comparison; not the full OGB benchmark or an online-time simulation",
        "archive_sha256": sha256(archive), "protocol_sha256": sha256(protocol),
        "original_nodes": len(raw_x), "original_directed_edges": len(raw_edges),
        "nodes": len(x), "induced_directed_edges": len(edges),
        "undirected_edges_without_loops": int(degree.sum() // 2),
        "isolated_nodes_before_self_loops": int((degree == 0).sum()),
        "selected_ids_sha256": hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
        "splits": {k: {"n": len(idx), "class_support_40": np.bincount(y[idx], minlength=40).tolist()}
                   for k, idx in masks.items()},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "device": "cpu", "threads": torch.get_num_threads()},
        "fits": [], "metrics": [],
    }
    save_json(out / "results.json", report)
    prior = np.bincount(y[masks["train"]], minlength=40).argmax()
    fitted = []
    # No test metrics until all six fits have been selected using validation only.
    for seed in SEEDS:
        for name, graph in (("MLP", None), ("GCN", adj)):
            print(f"Starting {name}, seed={seed}", flush=True)
            model, logits, history, fit = train_model(
                features, train_idx, train_y, valid_idx, valid_y, graph, seed,
                cfg["epochs"], cfg["patience"], cfg["wall_seconds_per_fit"])
            checkpoint = out / f"{name.lower()}-{seed}.pt"
            torch.save(model.state_dict(), checkpoint)
            replay = NodeClassifier()
            replay.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            replay.eval()
            with torch.no_grad():
                reloaded = replay(features, graph).numpy()
            max_error = float(np.max(np.abs(reloaded - logits)))
            if not np.allclose(reloaded, logits, rtol=1e-6, atol=1e-6):
                raise AssertionError("Checkpoint reload changed logits")
            fit.update(model=name, reload_max_abs_error=max_error)
            report["fits"].append(fit)
            save_json(out / f"{name.lower()}-{seed}-training.json", history)
            np.savez_compressed(out / f"{name.lower()}-{seed}-predictions.npz", logits=logits, node_ids=ids)
            fitted.append((name, seed, logits.argmax(1)))
            print(json.dumps(fit), flush=True)
            save_json(out / "results.json", report)
    for name, seed, pred in [("Train-majority", None, np.full(len(y), prior))] + fitted:
        for split in ("valid", "test"):
            idx = masks[split]
            report["metrics"].append({"model": name, "seed": seed, "split": split, **metrics(y[idx], pred[idx])})
            for label, selector in (("0-2", degree <= 2), ("3-10", (degree >= 3) & (degree <= 10)),
                                    ("11+", degree >= 11)):
                chosen = idx[selector[idx]]
                if len(chosen):
                    report["metrics"].append({"model": name, "seed": seed, "split": split,
                        "degree_bin": label, **metrics(y[chosen], pred[chosen])})
    report["status"] = "completed"
    report["audit_hashes"] = {p.name: sha256(p) for p in out.iterdir() if p.is_file() and p.name != "results.json"}
    save_json(out / "results.json", report)
    pd.DataFrame(report["metrics"]).to_csv(out / "aggregate-metrics.csv", index=False)
    print(json.dumps({"status": report["status"], "nodes": len(x), "fits": len(report["fits"])}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("download")
    fetch.add_argument("path", type=Path)
    execute = sub.add_parser("run")
    execute.add_argument("--archive", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--protocol", type=Path, default=Path("experiments/2026-10-22/protocol.json"))
    args = parser.parse_args()
    if args.command == "download":
        download(args.path)
    else:
        run(args.archive, args.output, args.protocol)
