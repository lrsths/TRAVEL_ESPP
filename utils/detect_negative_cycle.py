def has_negative_cycle_bellman_ford(g):
    """
    Detect negative cycle using Bellman-Ford algorithm.

    Args:
        edges: list of tuples (u, v, weight)
        n: number of vertices

    Returns:
        True if negative cycle exists, False otherwise
    """
    # Initialize distances

    n = len(g.nodes)
    dist = [float('inf')] * n
    dist[0] = 0

    # Relax edges n-1 times
    for i in range(n - 1):
        for u, v in g.edges:
            weight = g[u][v]['weight']
            try:
                a = dist[u] + weight
                b = dist[v] + weight

            except IndexError:
                print(u, v)
                print(n)

            if dist[u] != float('inf') and dist[u] + weight < dist[v]:
                dist[v] = dist[u] + weight

    # Check for negative cycle
    for u, v in g.edges:
        weight = g[u][v]['weight']

        if dist[u] != float('inf') and dist[u] + weight < dist[v]:
            return True

    return False
