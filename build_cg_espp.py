"""Rebuild the 100 ESPPs on real column-generation duals (data/cg_espp_n1000_k100).

Each instance is the pricing problem of a CVRP column generation at one RMP
dual pi, with capacity dropped:

    s -> j  :  d_0j - pi_j        (leave the depot, collect customer j)
    i -> j  :  d_ij - pi_j        (i, j customers, j in the symmetric kNN of i, k = 100)
    i -> t  :  d_i0               (return to the depot)

d is the TSPLIB EUC_2D distance (Euclidean, rounded to the nearest integer).
Weights are divided by their max |w| per instance so they lie in [-1, 1] like the
training data; this leaves the optimal path unchanged. Data.rc_raw holds the
unscaled reduced costs and Data.scale the divisor.

What is shipped in data/cg_duals/, so no column generation has to be run:
    vrp/*.vrp       the five n = 1000 CVRP instances (XML100 generator, seeds in instances.csv)
    duals.npy       the 100 RMP duals, one row per ESPP (shape 100 x 1000)
    stages.csv      where each dual comes from in its CG run (stage, call, RMP objective, ...)

The duals were harvested from a column generation (covering RMP solved by
Gurobi, Julia labeling ESPPRC pricer restricted to the same kNN arcs, heuristic
dominance, 3 s and at most 200 columns per pricing call, singleton start); per
CVRP instance, 20 duals evenly spaced over the run's distinct duals. That CG
code belongs to a separate project and is not part of this package.

Usage (from the package root):
    python build_cg_espp.py                     # -> data/cg_espp_n1000_k100.{pt,csv}
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist

from create_lib_dataset import SINK, SOURCE, parse_coords, to_data
from create_xml_dataset import knn_pairs
from utils.graph_update import (
    add_spectral_distance_as_edge_attr,
    add_spectral_features_directed,
    assign_node_features_directed,
)

COLS = ["id", "instance", "cvrp_idx", "layout", "depot_pos", "cust_pos", "demand_type",
        "route_size", "capacity", "type", "stage", "cg_call", "cg_calls_total",
        "cg_duals_total", "stage_frac", "rmp_obj", "obj_progress", "ncols", "exact_dom",
        "espprc_min_rc", "espprc_found", "pi_mean", "pi_max", "scale", "n_nodes", "n_edges",
        "frac_negative_inner", "frac_negative_source", "cg_status", "build_s"]


def parse_args():
    a = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--duals-dir", default="data/cg_duals")
    a.add_argument("--knn", type=int, default=100)
    a.add_argument("--output-dir", default="data")
    return a.parse_args()


def euc2d(coords: np.ndarray) -> np.ndarray:
    """TSPLIB EUC_2D: Euclidean distance rounded to the nearest integer."""
    return np.rint(cdist(coords, coords, metric="euclidean"))


def knn_mask(coords_customers: np.ndarray, k: int) -> np.ndarray:
    """Symmetric kNN over customers, as a boolean (n, n) matrix (0-based customers)."""
    nbr = knn_pairs(coords_customers, k)
    n = len(coords_customers)
    m = np.zeros((n, n), dtype=bool)
    rows = np.repeat(np.arange(n), nbr.shape[1])
    m[rows, nbr.ravel()] = True
    return m | m.T


def espp_graph(coords, dist, pi, mask, scale=None):
    """ESPP on reduced costs; node 0 = s, 1 = t, customer i (1..n) = node i + 1."""
    n = len(pi)
    g = nx.DiGraph()
    g.add_nodes_from(range(n + 2))
    w = {}
    for j in range(1, n + 1):
        w[(SOURCE, j + 1)] = dist[0, j] - pi[j - 1]
        w[(j + 1, SINK)] = dist[j, 0]
    ii, jj = np.nonzero(mask)
    for a, b in zip(ii, jj):
        w[(a + 2, b + 2)] = dist[a + 1, b + 1] - pi[b]
    vals = np.fromiter(w.values(), dtype=np.float64)
    scale = float(np.abs(vals).max()) if scale is None else scale
    for (u, v), x in w.items():
        g.add_edge(u, v, weight=x / scale, rc_raw=x)
    lo, hi = coords.min(0), coords.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    scaled = 5.0 * (coords - lo) / span
    for v in range(n + 2):
        c = scaled[0] if v in (SOURCE, SINK) else scaled[v - 1]
        g.nodes[v]["pos"] = (float(c[0]), float(c[1]))
    return g, scale


def main():
    args = parse_args()
    root = Path(args.duals_dir)
    inst = pd.read_csv(root / "instances.csv").set_index("idx")
    stages = pd.read_csv(root / "stages.csv")
    duals = np.load(root / "duals.npy")
    assert len(duals) == len(stages), "duals.npy and stages.csv disagree"

    cache = {}
    data_list, rows = [], []
    for r, pi in zip(stages.to_dict("records"), duals):
        t0 = time.perf_counter()
        if r["cvrp_idx"] not in cache:
            coords = parse_coords(Path(inst.loc[r["cvrp_idx"], "vrp"]).read_text())
            cache[r["cvrp_idx"]] = (coords, euc2d(coords), knn_mask(coords[1:], args.knn))
        coords, dist, mask = cache[r["cvrp_idx"]]
        g, scale = espp_graph(coords, dist, pi, mask)
        assign_node_features_directed(g, SOURCE, SINK)
        add_spectral_features_directed(g, k=4)
        add_spectral_distance_as_edge_attr(g)
        data = to_data(g)
        data.rc_raw = torch.tensor([g[u][v]["rc_raw"] for u, v in g.edges()], dtype=torch.float64)
        data.scale = scale
        ei = data.edge_index.numpy(); w = data.raw_weight.numpy()
        inner = (ei[0] != SOURCE) & (ei[1] != SINK)
        r.update(pi_mean=float(pi.mean()), pi_max=float(pi.max()), scale=scale,
                 n_nodes=int(data.num_nodes), n_edges=int(ei.shape[1]),
                 frac_negative_inner=float((w[inner] < 0).mean()),
                 frac_negative_source=float((w[ei[0] == SOURCE] < 0).mean()),
                 build_s=time.perf_counter() - t0)
        data_list.append(data)
        rows.append(r)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"cg_espp_n1000_k{args.knn}"
    torch.save(data_list, out / f"{stem}.pt")
    pd.DataFrame(rows)[COLS].to_csv(out / f"{stem}.csv", index=False)
    print(f"{len(data_list)} ESPPs -> {out / stem}.pt")


if __name__ == "__main__":
    main()
