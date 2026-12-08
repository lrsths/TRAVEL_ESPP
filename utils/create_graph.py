import networkx as nx
import random
import math


def generate_er_graph(num_nodes, extra_edge_prob, allow_cycles, source=0, sink=1):
    G = nx.DiGraph()
    G.add_nodes_from(range(num_nodes))

    # Star skeleton: 0 → v → 1
    for v in range(2, num_nodes):
        G.add_edge(source, v)
        G.add_edge(v, sink)

    # Extra Erdős–Rényi edges among the middle nodes
    middle = range(2, num_nodes)
    for u in middle:
        for v in middle:
            if u == v or G.has_edge(u, v):
                continue
            if random.random() < extra_edge_prob:
                G.add_edge(u, v)
                if not allow_cycles and not nx.is_directed_acyclic_graph(G):
                    G.remove_edge(u, v)

    assert nx.has_path(G, source, sink), "Connectivity failure."
    return G


def generate_ba_graph(num_nodes, m, allow_cycles, source=0, sink=1):
    """
    Directed graph with Barabási–Albert wiring among the middle nodes.
      • node 0 = source  (no in-edges)
      • node 1 = sink    (no out-edges)
      • nodes 2…(n-1) each get 0→v and v→1
      • BA edges among nodes 2…(n-1) with parameter m
    """
    if num_nodes < max(3, m + 2):
        raise ValueError("num_nodes must be at least m+2 (≥3).")

    G = nx.DiGraph()
    G.add_nodes_from(range(num_nodes))

    middle_num = num_nodes - 2
    middle_original_ids = range(middle_num)
    middle_final_ids = range(2, num_nodes)

    ba_undirected = nx.barabasi_albert_graph(n=middle_num, m=m)

    for v in middle_final_ids:
        G.add_edge(source, v)
        G.add_edge(v, sink)

    id_map = dict(zip(middle_original_ids, middle_final_ids))

    for u0, v0 in ba_undirected.edges():

        u, v = id_map[u0], id_map[v0]
        if random.random() < 0.5:
            tail, head = u, v
        else:
            tail, head = v, u

        if G.has_edge(tail, head):
            continue
        G.add_edge(tail, head)

        if not allow_cycles and not nx.is_directed_acyclic_graph(G):
            G.remove_edge(tail, head)

    assert nx.has_path(G, source, sink), "Connectivity failure."
    return G

def generate_kregular_graph(num_nodes, k, allow_cycles, source=0, sink=1):
    """
    Directed graph with k-regular graph wiring among the middle nodes.
      • node 0 = source  (no in-edges)
      • node 1 = sink    (no out-edges)
      • nodes 2…(n-1) each get 0→v and v→1
      • k-regular edges among nodes 2…(n-1) with parameter k
    """
    if num_nodes < 3:
        raise ValueError("num_nodes must be at least 3.")
    
    middle_num = num_nodes - 2
    
    if k >= middle_num or k < 0:
        raise ValueError(f"k must be between 0 and {middle_num - 1}.")
    
    if (middle_num * k) % 2 != 0:
        raise ValueError(f"Cannot create {k}-regular graph with {middle_num} nodes. "
                        f"Sum of degrees must be even.")
    
    G = nx.DiGraph()
    G.add_nodes_from(range(num_nodes))
    
    middle_original_ids = range(middle_num)
    middle_final_ids = range(2, num_nodes)
    
    kregular_undirected = nx.random_regular_graph(d=k, n=middle_num)
    
    for v in middle_final_ids:
        G.add_edge(source, v)
        G.add_edge(v, sink)
    
    id_map = dict(zip(middle_original_ids, middle_final_ids))
    
    for u0, v0 in kregular_undirected.edges():
        u, v = id_map[u0], id_map[v0]
        
        if random.random() < 0.5:
            tail, head = u, v
        else:
            tail, head = v, u
        
        if G.has_edge(tail, head):
            continue
        
        G.add_edge(tail, head)
        
        if not allow_cycles and not nx.is_directed_acyclic_graph(G):
            G.remove_edge(tail, head)
    
    assert nx.has_path(G, source, sink), "Connectivity failure."
    return G

def generate_grid_graph(number_of_nodes, source=0, sink=1):
    G = nx.DiGraph()
    num_rows, num_cols = random_near_product(number_of_nodes)

    n_inner = num_rows * num_cols
    total_nodes = n_inner + 2

    inner_ids = list(range(2, total_nodes))
    random.shuffle(inner_ids)

    coord_to_id = {(i, j): inner_ids[i * num_cols + j]
                   for i in range(num_rows) for j in range(num_cols)}

    pos = {0: (-1, -1), 1: (num_cols, -num_rows)}
    pos.update({nid: (j, -i) for (i, j), nid in coord_to_id.items()})
    G.add_nodes_from(range(total_nodes))

    # G.nodes[source]["grid_pos"] = (-1, -1)
    # G.nodes[sink]["grid_pos"] = (num_rows, num_cols)
    #
    # for (i, j), nid in coord_to_id.items():
    #     G.nodes[nid]["grid_pos"] = (i, j)

    for nid in inner_ids:
        G.add_edge(source, nid)
        G.add_edge(nid, sink)

    for i in range(num_rows):
        for j in range(num_cols):
            u = coord_to_id[(i, j)]
            if j + 1 < num_cols:
                v = coord_to_id[(i, j + 1)]
                if random.random() < 0.5:
                    G.add_edge(u, v)
                else:
                    G.add_edge(v, u)
            if i + 1 < num_rows:
                v = coord_to_id[(i + 1, j)]
                if random.random() < 0.5:
                    G.add_edge(u, v)
                else:
                    G.add_edge(v, u)

    return G, num_rows, num_cols


def random_near_product(n, rel_tol=0.05, max_tries=500, min_val=2):
    root = math.sqrt(n)
    best_pair = (min_val, min_val)
    best_err = float("inf")
    for _ in range(max_tries):
        factor = math.exp(random.uniform(-0.69, 0.69))
        b = max(min_val, int(round(root * factor)))
        a = max(min_val, int(round(n / b)))
        err = abs(a * b - n) / n
        if err < best_err:
            best_err = err
            best_pair = (a, b)
        if err <= rel_tol:
            return a, b

    return best_pair


# 示例
if __name__ == "__main__":
    n = 12345
    A, B = random_near_product(n, rel_tol=0.03)  # 相对误差 3%
    print(f"n={n}, A={A}, B={B}, A*B={A * B}, rel_err={abs(A * B - n) / n:.2%}")
