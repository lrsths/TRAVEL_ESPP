"""Deploy a trained ESPP-NNAA checkpoint on a graph you build yourself.

Run from the package root:  python example_own_graph.py
"""
import random

import networkx as nx
import torch
from torch_geometric.loader import DataLoader

from create_transfer_dataset import graph_to_data
from decoding import decode_sampled_path_improved
from gnn_model_subgradient_revised import build_model
from utils.graph_update import (add_spectral_distance_as_edge_attr,
                                add_spectral_features_directed,
                                assign_node_features_directed)

# 1. your instance: nodes 0..n-1, source 0, sink 1, arc attribute "weight",
#    node attribute "pos" in [0, 5]^2, and the zero-weight skeleton 0->v->1
random.seed(0)
n = 60
G = nx.DiGraph()
G.add_nodes_from(range(n))
for v in range(2, n):
    G.add_edge(0, v, weight=0.0)
    G.add_edge(v, 1, weight=0.0)
for u in range(2, n):
    for v in range(2, n):
        if u != v and random.random() < 0.2:
            G.add_edge(u, v, weight=random.uniform(-1, 1))
for v in G.nodes:
    G.nodes[v]["pos"] = (random.uniform(0, 5), random.uniform(0, 5))

# 2. the same features the training data carries
assign_node_features_directed(G, 0, 1)
add_spectral_features_directed(G, k=4)
add_spectral_distance_as_edge_attr(G)
data = next(iter(DataLoader([graph_to_data(G)], batch_size=1)))

# 3. one forward pass -> edge probabilities p_uv
ck = torch.load("checkpoints/library_tables/ER_g0.8_K1_s42_ER_model.pt",
                weights_only=False, map_location="cpu")
model = build_model(ck["ablation"], **ck["build_kwargs"])
model.load_state_dict(ck["state_dict"])
model.eval()
with torch.no_grad():
    p = model(data, bf_tau=0.2)["edge_probs"]

# 4. decode: best of 200 elementary rollouts at tau = 0.2
edge_list = [tuple(e) for e in data.edge_index.t().tolist()]
path = decode_sampled_path_improved(G, edge_list, p, 0, 1,
                                    num_samples=200, seed=0, tau=0.2)
cost = sum(G[a][b]["weight"] for a, b in zip(path[:-1], path[1:]))
print(len(path), "nodes, cost", round(cost, 3))
