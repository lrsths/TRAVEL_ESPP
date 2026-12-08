import random
import torch
import numpy as np
import networkx as nx
from scipy.sparse import linalg as sp_linalg


def assign_random_positions(G):
    """Randomize the 'pos' attribute of each node."""
    for node in G.nodes:
        G.nodes[node]['pos'] = (random.uniform(0, 5), random.uniform(0, 5))


def compute_edge_length_with_target_pos_rate(G, weight_range, target_pos_rate, source=0, sink=1):
    edges=[(u,v) for u, v in G.edges() if u != source and v !=sink]
    num_positive = int(len(edges)* target_pos_rate)
    positive_indices = set(np.random.choice(len(edges), num_positive, replace=False))

    for idx, (u, v) in enumerate(edges):
        if idx in positive_indices:
            length = np.random.uniform(0, weight_range[1])
        else:
            length =np.random.uniform(weight_range[0], 0)
        G[u][v]['weight'] = length

    for u, v in G.edges():
        if u == source or v== sink:
            G[u][v]['weight'] = 2




def compute_edge_length(G, weight_range, source=0, sink=1):
    for u, v in G.edges():
        if u == source or v == sink:
            G[u][v]['weight'] = 0
        else:
            length = random.uniform(weight_range[0], weight_range[1])
            G[u][v]['weight'] = length


def assign_node_features_directed(G, source, sink):
    for node in G.nodes():
        # Basic in/out degree
        in_deg = float(G.in_degree(node))
        out_deg = float(G.out_degree(node))

        # Source/Sink indicator
        is_source = 1.0 if node == source else 0.0
        is_sink = 1.0 if node == sink else 0.0

        # Prepare accumulators for sums, min, max
        sum_in_pos_w, sum_in_neg_w = 0.0, 0.0
        sum_out_pos_w, sum_out_neg_w = 0.0, 0.0

        # We'll track min/max with placeholders
        # Setting to None to detect if we found any edges
        min_in_pos_w, max_in_pos_w = None, None
        min_in_neg_w, max_in_neg_w = None, None
        min_out_pos_w, max_out_pos_w = None, None
        min_out_neg_w, max_out_neg_w = None, None

        # ----------------------
        # Incoming edges
        # ----------------------
        for pred in G.predecessors(node):
            w = G[pred][node]["weight"]
            if w >= 0:
                # Positive incoming
                sum_in_pos_w += w
                if min_in_pos_w is None or w < min_in_pos_w:
                    min_in_pos_w = w
                if max_in_pos_w is None or w > max_in_pos_w:
                    max_in_pos_w = w
            else:
                # Negative incoming
                abs_w = abs(w)
                sum_in_neg_w += abs_w
                if min_in_neg_w is None or abs_w < min_in_neg_w:
                    min_in_neg_w = abs_w
                if max_in_neg_w is None or abs_w > max_in_neg_w:
                    max_in_neg_w = abs_w

        # ----------------------
        # Outgoing edges
        # ----------------------
        for succ in G.successors(node):
            w = G[node][succ]["weight"]
            if w >= 0:
                # Positive outgoing
                sum_out_pos_w += w
                if min_out_pos_w is None or w < min_out_pos_w:
                    min_out_pos_w = w
                if max_out_pos_w is None or w > max_out_pos_w:
                    max_out_pos_w = w
            else:
                # Negative outgoing
                abs_w = abs(w)
                sum_out_neg_w += abs_w
                if min_out_neg_w is None or abs_w < min_out_neg_w:
                    min_out_neg_w = abs_w
                if max_out_neg_w is None or abs_w > max_out_neg_w:
                    max_out_neg_w = abs_w

        # If a node had no edges in a category, store 0 for min/max
        # so that "no edges" is represented as zero (you can also store e.g. float('inf') if you prefer).
        def zero_if_none(x):
            return x if x is not None else 0.0

        min_in_pos_w = zero_if_none(min_in_pos_w)
        max_in_pos_w = zero_if_none(max_in_pos_w)
        min_in_neg_w = zero_if_none(min_in_neg_w)
        max_in_neg_w = zero_if_none(max_in_neg_w)
        min_out_pos_w = zero_if_none(min_out_pos_w)
        max_out_pos_w = zero_if_none(max_out_pos_w)
        min_out_neg_w = zero_if_none(min_out_neg_w)
        max_out_neg_w = zero_if_none(max_out_neg_w)

        # Collect all features into one vector
        feat = torch.tensor([
            is_source, is_sink,
            in_deg, out_deg,
            sum_in_pos_w, sum_in_neg_w,
            sum_out_pos_w, sum_out_neg_w,
            min_in_pos_w, max_in_pos_w,
            min_in_neg_w, max_in_neg_w,
            min_out_pos_w, max_out_pos_w,
            min_out_neg_w, max_out_neg_w
        ], dtype=torch.float)

        # Store on the node
        G.nodes[node]["x"] = feat.tolist()


def add_spectral_features_directed(G, k: int = 4, gamma: float = 3.0, eps: float = 1e-8):
    w_vals = np.array([d["weight"] for _, _, d in G.edges(data=True)], dtype=float)
    w_min, w_max = w_vals.min(), w_vals.max()

    for u, v, data in G.edges(data=True):
        w_norm = (data["weight"] - w_min) / (w_max - w_min + eps)
        data["sim"] = float(np.exp(-gamma * w_norm))

    nodes_sorted = sorted(G.nodes())
    L_ = nx.directed_laplacian_matrix(G, nodelist=nodes_sorted, weight="sim")

    try:
        evals, evecs = sp_linalg.eigs(L_, k=k, which="SR")  # 'SR' = Smallest Real part
    except Exception as e:
        print("eigs failed; falling back to k=1 ->", e)
        evals, evecs = sp_linalg.eigs(L_, k=1, which="SR")

    evecs = np.real(evecs)

    for i, node in enumerate(nodes_sorted):
        G.nodes[node]["spec"] = evecs[i, 1:].tolist()


def add_spectral_distance_as_edge_attr(G):

    for u, v in G.edges():
        if G[u][v]['weight'] > 0:
            G[u][v]["spec_dist"] = 0
        else:
            G[u][v]["spec_dist"] = 1

