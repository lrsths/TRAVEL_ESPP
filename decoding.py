"""The ESPP-NNAA decoder: sequential sampling + best-of-N, Eq. (34) / Prop. 3.

Each rollout walks from the source, sampling among *unvisited* successors in
proportion to softmax(logit(p_uv) / tau), and stops when it steps into the sink
or gets stuck; the cheapest of `num_samples` completed rollouts is returned.
Every path it returns is elementary.

`decode_sampled_path_improved` is copied verbatim from the research repository's
`decoding.py`, which also holds a dozen earlier decoders that no experiment in
the paper uses; only this one is packaged here. `decoding_v2.decode_path_v2`
is an optional drop-in with the same signature (see README).
"""
import random

import networkx as nx
import numpy as np
import torch


def decode_sampled_path_improved(
        G: nx.DiGraph,
        edge_list,
        edge_probs: torch.Tensor,
        source: int, sink: int,
        *,
        num_samples: int = 1000,
        seed: int | None = None,
        max_path_length: int = None,
        tau: float = 1.0,
        randomized: bool = False,
        verbose: bool = False):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
    
    if max_path_length is None:
        max_path_length = G.number_of_nodes()
    
    edge_probs = edge_probs.detach().cpu().numpy()
    p_dict = {tuple(e): float(p) for e, p in zip(edge_list, edge_probs)}
    best_path, best_cost = None, float("inf")
    
    node_outgoing = {}
    for u in G.nodes():
        out_edges = [(u, v) for v in G.successors(u)]
        if not out_edges:
            continue
        if randomized:
            logits = np.zeros(len(out_edges))
        else:
            p = np.array([p_dict.get(e, 1e-8) for e in out_edges], dtype=np.float64)
            p = np.clip(p, 1e-12, 1-1e-12)
            logits = (np.log(p) - np.log(1 - p)) / tau

        # Store LOGITS, not probabilities. The softmax is taken later over the
        # unvisited successors only. Normalising here and renormalising after
        # masking is algebraically the same but numerically is not: the clip
        # bounds the logit range at +-27.6, so at tau = 0.05 the span reaches
        # 1100 and every entry but the argmax underflows to exactly 0. If the
        # argmax is then visited, the surviving weights sum to 0 and the
        # renormalisation produced NaN -- which np.random.choice raises on.
        # Saturated p (a cost-only objective drives p to 0/1) hits this reliably.
        node_outgoing[u] = {v: z for (_, v), z in zip(out_edges, logits)}
    
    for sample_idx in range(num_samples):
        path, visited_count = [source], {source: 1}
        cur = source
        valid = True
        backtrack_count = 0
        
        while cur != sink and len(path) <= max_path_length:
            if cur not in node_outgoing or not node_outgoing[cur]:
                valid = False
                if verbose:
                    print(f"  Sample {sample_idx}: No outgoing edges from {cur}")
                break
            
            probs_dict = node_outgoing[cur]
    
            unvisited = {v: p for v, p in probs_dict.items() 
                        if visited_count.get(v, 0) == 0}
            
            if unvisited:
                candidates = list(unvisited.keys())
                z = np.array([unvisited[v] for v in candidates], dtype=np.float64)
                z = z - z.max()                       # softmax over the survivors only
                weights = np.exp(z)
                weights /= weights.sum()
                nxt = np.random.choice(candidates, p=weights)
                if verbose:
                    print(f"  Sample {sample_idx}: normal move {cur}→{nxt}, "
                          f"p={weights[candidates.index(nxt)]:.4f}")
            else:
                
                valid = False
                if verbose:
                    print(f"  Sample {sample_idx}: Stuck at {cur}, no unvisited neighbors")
                break
            
            path.append(nxt)
            visited_count[nxt] = visited_count.get(nxt, 0) + 1
            cur = nxt
        
        if valid and cur == sink:
            cost = sum(G[u][v]['weight'] for u, v in zip(path[:-1], path[1:]))
            if cost < best_cost:
                best_cost, best_path = cost, path
                if verbose:
                    print(f"  Sample {sample_idx}: SUCCESS, cost={cost:.2f}, path_len={len(path)}, backtrack={backtrack_count}")
        elif verbose:
            print(f"  Sample {sample_idx}: FAILED (valid={valid}, cur={cur}, path_len={len(path)})")
    
    return best_path if best_path is not None else ["No valid path found"]
