"""Create unlabeled ESPP transfer datasets.

This is for graph sizes where the Julia UInt64-mask labeling solver is not
applicable, e.g. 200 nodes.  It writes PyG Data objects with the same feature
schema expected by the existing models, plus metadata, but no ESPP reference.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import from_networkx
from tqdm import tqdm

from utils.create_graph import generate_ba_graph, generate_er_graph
from utils.detect_negative_cycle import has_negative_cycle_bellman_ford
from utils.graph_update import (
    add_spectral_distance_as_edge_attr,
    add_spectral_features_directed,
    assign_node_features_directed,
    assign_random_positions,
    compute_edge_length,
)


SOURCE = 0
SINK = 1


def parse_args():
    parser = argparse.ArgumentParser(description="Generate unlabeled ESPP transfer data.")
    parser.add_argument("--node-count", type=int, default=200)
    parser.add_argument("--graph-types", nargs="+", choices=["ER", "BA", "GRID"], default=["ER", "BA", "GRID"])
    parser.add_argument("--graphs-per-type", type=int, default=30)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--output-prefix", default="transfer_200_er_ba_grid")
    parser.add_argument("--er-p-min", type=float, default=0.1)
    parser.add_argument("--er-p-max", type=float, default=0.5)
    parser.add_argument("--ba-m-ratio-min", type=float, default=0.05)
    parser.add_argument("--ba-m-ratio-max", type=float, default=0.25)
    parser.add_argument("--edge-weight-min", type=float, default=-1.0)
    parser.add_argument("--edge-weight-max", type=float, default=1.0)
    parser.add_argument("--skip-negative-cycle-check", action="store_true")
    return parser.parse_args()


def factor_pair_near_square(n):
    best = (1, n)
    best_gap = n - 1
    for rows in range(1, int(math.sqrt(n)) + 1):
        if n % rows == 0:
            cols = n // rows
            gap = abs(cols - rows)
            if gap < best_gap:
                best = (rows, cols)
                best_gap = gap
    return best


def generate_exact_grid_graph(total_nodes, source=SOURCE, sink=SINK):
    if total_nodes < 4:
        raise ValueError("GRID graphs need at least 4 total nodes.")

    n_inner = total_nodes - 2
    num_rows, num_cols = factor_pair_near_square(n_inner)

    graph = nx.DiGraph()
    graph.add_nodes_from(range(total_nodes))
    inner_ids = list(range(2, total_nodes))
    random.shuffle(inner_ids)
    coord_to_id = {
        (i, j): inner_ids[i * num_cols + j]
        for i in range(num_rows)
        for j in range(num_cols)
    }

    for node in inner_ids:
        graph.add_edge(source, node)
        graph.add_edge(node, sink)

    for i in range(num_rows):
        for j in range(num_cols):
            u = coord_to_id[(i, j)]
            if j + 1 < num_cols:
                v = coord_to_id[(i, j + 1)]
                graph.add_edge(u, v) if random.random() < 0.5 else graph.add_edge(v, u)
            if i + 1 < num_rows:
                v = coord_to_id[(i + 1, j)]
                graph.add_edge(u, v) if random.random() < 0.5 else graph.add_edge(v, u)

    return graph, num_rows, num_cols


def generate_graph(graph_type, number_of_nodes, args):
    extra_edge_prob = None
    ba_m = None
    grid_row = None
    grid_col = None

    if graph_type == "ER":
        extra_edge_prob = float(np.random.uniform(args.er_p_min, args.er_p_max))
        graph = generate_er_graph(
            number_of_nodes,
            extra_edge_prob=extra_edge_prob,
            allow_cycles=True,
            source=SOURCE,
            sink=SINK,
        )
    elif graph_type == "BA":
        m_ratio = float(np.random.uniform(args.ba_m_ratio_min, args.ba_m_ratio_max))
        middle_nodes = number_of_nodes - 2
        ba_m = max(1, min(middle_nodes - 1, int(m_ratio * number_of_nodes)))
        graph = generate_ba_graph(number_of_nodes, ba_m, allow_cycles=True, source=SOURCE, sink=SINK)
    elif graph_type == "GRID":
        graph, grid_row, grid_col = generate_exact_grid_graph(number_of_nodes, source=SOURCE, sink=SINK)
    else:
        raise ValueError(f"Unsupported graph type: {graph_type}")

    return graph, extra_edge_prob, ba_m, grid_row, grid_col


def graph_to_data(graph):
    data = from_networkx(graph, group_node_attrs=["x"], group_edge_attrs=["weight", "spec_dist"])
    data.source = SOURCE
    data.sink = SINK
    data.x = torch.cat([data.x, data.spec], dim=-1)
    data.raw_weight = deepcopy(data.edge_attr[:, 0])
    data["weight"] = data.edge_attr[:, 0]
    data.node_attr = data.x
    return data


def main():
    args = parse_args()
    np.random.seed(args.seed)
    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{args.output_prefix}.csv"
    pt_path = output_dir / f"{args.output_prefix}.pt"

    rows = []
    data_list = []
    graph_id = 0
    total = len(args.graph_types) * args.graphs_per_type
    with tqdm(total=total) as progress:
        for graph_type in args.graph_types:
            for _ in range(args.graphs_per_type):
                start_time = time.perf_counter()
                graph, er_p, ba_m, grid_row, grid_col = generate_graph(graph_type, args.node_count, args)
                assign_random_positions(graph)
                compute_edge_length(
                    graph,
                    [args.edge_weight_min, args.edge_weight_max],
                    SOURCE,
                    SINK,
                )
                assign_node_features_directed(graph, SOURCE, SINK)
                add_spectral_features_directed(graph, k=4)
                add_spectral_distance_as_edge_attr(graph)
                generate_time = time.perf_counter() - start_time

                neg_start = time.perf_counter()
                has_neg_cycle = (
                    None
                    if args.skip_negative_cycle_check
                    else has_negative_cycle_bellman_ford(graph)
                )
                neg_check_time = time.perf_counter() - neg_start

                data = graph_to_data(graph)
                data_list.append(data)
                rows.append(
                    {
                        "id": graph_id,
                        "type": graph_type,
                        "n_nodes": len(graph.nodes),
                        "n_edges": len(graph.edges),
                        "er_p": f"{er_p:.3f}" if er_p is not None else None,
                        "ba_m": ba_m,
                        "grid_row": grid_row,
                        "grid_col": grid_col,
                        "has_negc": has_neg_cycle,
                        "g_t": generate_time,
                        "c_t": neg_check_time,
                    }
                )
                graph_id += 1
                progress.update(1)

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    torch.save(data_list, pt_path)
    print(f"Saved metadata to {csv_path}")
    print(f"Saved dataset to {pt_path}")


if __name__ == "__main__":
    main()
