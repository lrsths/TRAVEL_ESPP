"""Build ESPP instances on TSPLIB / CVRPLIB topologies for zero-shot transfer.

Motivation: ER and BA with U[-1,1] weights turn out to be easy -- the
assignment-problem relaxation behind `solvers/milp_espp.py` is near-tight there,
and Gurobi closes every instance up to n = 1000 in seconds. Real-world instance
libraries have *clustered* geometry, which is the classic hard case for
AP-plus-subtour branch-and-cut, so this pulls the node layouts from TSPLIB and
the CVRPLIB X set and rebuilds ESPP instances on top of them.

What is taken from the library and what is not:

* **Taken: the point set.** TSP and CVRP are defined on complete metric graphs,
  so the only real structure an instance carries is where its nodes sit. That
  geometry is clustered in ways neither ER nor BA reproduces.
* **Built: a sparse topology.** A complete graph would erase the structure, so
  edges come from a symmetric k-nearest-neighbour graph over the coordinates.
  This is what makes the instance geometric rather than random.
* **Replaced: the weights.** Per the experiment design, edge weights are
  U[-1,1] (`--weight-mode uniform`), matching the training distribution so the
  only shift is topological. `--weight-mode metric` instead rescales the true
  Euclidean distances affinely onto [-1,1], which keeps the metric structure and
  is the harder variant.

Everything else follows `create_dataset_julia.py` exactly, because the models
are applied zero-shot and any deviation in feature construction would be
measuring the wrong thing:

    node 0 = source (no in-edges), node 1 = sink (no out-edges)
    star skeleton 0 -> v -> 1 for every middle node v
    every edge incident to source or sink has weight 0
    x = [16 degree/weight statistics, 3 spectral coordinates]
    edge_attr = [weight, spec_dist]

`pos` keeps the *real* coordinates, affinely rescaled to the [0, 5]^2 box that
`assign_random_positions` samples during training, so the feature stays in
distribution while carrying the instance's geometry.

Usage:
    python create_lib_dataset.py --family tsplib --knn 10 \
        --output-prefix lib_tsplib_100 --target-sizes 100
    python create_lib_dataset.py --family cvrplib --weight-mode metric ...
"""

from __future__ import annotations

import argparse
import gzip
import io
import random
import re
import urllib.request
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import from_networkx

from utils.graph_update import (
    add_spectral_distance_as_edge_attr,
    add_spectral_features_directed,
    assign_node_features_directed,
)

SOURCE, SINK = 0, 1

TSPLIB_URL = "https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/{name}.tsp.gz"
# The official CVRPLIB host reorganised its media paths; this mirror carries the
# X set verbatim (same headers, same coordinates).
CVRPLIB_URL = "https://raw.githubusercontent.com/PyVRP/Instances/main/CVRP/{name}.vrp"
# The X set tops out at n=1001. Anything larger comes from the XXL
# (Arnold-Gendreau-Sorensen) set, which lives in its own subdirectory.
CVRPLIB_XXL_URL = ("https://raw.githubusercontent.com/PyVRP/Instances/main/"
                   "CVRP/XXL/{name}.vrp")
XXL_NAMES = {"Leuven1", "Leuven2", "Antwerp1", "Antwerp2", "Ghent1", "Ghent2",
             "Brussels1", "Brussels2", "Flanders1", "Flanders2"}

# TSPLIB instances with a NODE_COORD_SECTION, grouped by the size bucket they
# land in once source and sink are added. Explicit-matrix instances are skipped:
# without coordinates there is no geometry to build a kNN graph from.
TSPLIB = {
    100: ["kroA100", "kroB100", "kroC100", "kroD100", "kroE100", "rd100",
          "eil101", "lin105", "pr107", "pr124", "bier127", "ch130"],
    200: ["kroA200", "kroB200", "ts225", "tsp225", "pr226", "gil262",
          "pr264", "a280", "pr299", "d198", "rat195", "lin318"],
    500: ["rd400", "fl417", "pr439", "pcb442", "d493", "u574", "rat575",
          "p654", "d657", "gr666", "u724", "rat783"],
    1000: ["pr1002", "u1060", "vm1084", "pcb1173", "d1291", "rl1304",
           "rl1323", "nrw1379", "fl1400", "u1432", "fl1577", "d1655"],
    # 1000 < n <= 2000 and 2000 < n <= 5000: the ranges where beam search stops
    # converging inside a usable budget on the synthetic family
    1500: ["pr1002", "u1060", "vm1084", "pcb1173", "d1291", "rl1304", "rl1323",
           "nrw1379", "fl1400", "u1432", "fl1577", "d1655", "vm1748", "u1817",
           "rl1889"],
    3500: ["d2103", "u2152", "u2319", "pr2392", "pcb3038", "fl3795", "fnl4461"],
}

# CVRPLIB X set: 100 instances spanning n = 100..1000 with deliberately varied
# customer distributions (random, clustered, random-clustered) and depot
# placements, which is exactly the geometric diversity ER/BA lack.
CVRPLIB = {
    100: ["X-n101-k25", "X-n106-k14", "X-n110-k13", "X-n115-k10",
          "X-n120-k6", "X-n125-k30", "X-n129-k18", "X-n134-k13",
          "X-n139-k10", "X-n143-k7", "X-n148-k46", "X-n153-k22"],
    200: ["X-n186-k15", "X-n190-k8", "X-n195-k51", "X-n200-k36",
          "X-n204-k19", "X-n209-k16", "X-n214-k11", "X-n219-k73",
          "X-n223-k34", "X-n228-k23", "X-n233-k16", "X-n242-k48"],
    500: ["X-n459-k26", "X-n469-k138", "X-n480-k70", "X-n491-k59",
          "X-n502-k39", "X-n513-k21", "X-n524-k153", "X-n536-k96",
          "X-n548-k50", "X-n561-k42", "X-n573-k30", "X-n586-k159"],
    1000: ["X-n895-k37", "X-n916-k207", "X-n936-k151", "X-n957-k87",
           "X-n979-k58", "X-n1001-k43", "X-n856-k95", "X-n876-k59",
           "X-n819-k171", "X-n837-k142", "X-n783-k48", "X-n801-k40"],
    # The X set stops at n=1001, so 1000 < n <= 2000 has essentially nothing to
    # offer and 2000 < n <= 5000 has only the two smallest XXL instances.
    1500: ["X-n1001-k43"],
    3500: ["Leuven1", "Leuven2"],
}


def parse_args():
    a = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--family", choices=["tsplib", "cvrplib"], required=True)
    a.add_argument("--target-sizes", nargs="+", type=int, default=[100, 200, 500, 1000])
    a.add_argument("--per-size", type=int, default=12)
    a.add_argument("--knn", type=int, default=10,
                   help="each middle node links to its k nearest neighbours "
                        "(symmetrised, so out-degree is >= k)")
    a.add_argument("--weight-mode", choices=["uniform", "metric"], default="uniform")
    a.add_argument("--weight-min", type=float, default=-1.0)
    a.add_argument("--weight-max", type=float, default=1.0)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--cache-dir", default="data/lib_cache")
    a.add_argument("--offline", action="store_true",
                   help="never download: instances missing from --cache-dir are "
                        "skipped (for a cache filled by hand, see README)")
    a.add_argument("--skip", nargs="*", default=[],
                   help="instances to leave out. The paper's TSPLIB sets lack gil262, "
                        "which was a 404 when they were built; pass --skip gil262 to "
                        "reproduce them (in uniform mode the weights come from one RNG "
                        "stream, so an extra instance shifts every later one)")
    a.add_argument("--output-dir", default="data")
    a.add_argument("--output-prefix", required=True)
    return a.parse_args()


def fetch(url: str, cache: Path) -> str:
    """Download once, then read from disk. Returns the decoded instance text."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        with urllib.request.urlopen(url, timeout=60) as r:
            blob = r.read()
        if url.endswith(".gz"):
            blob = gzip.decompress(blob)
        cache.write_bytes(blob)
    return cache.read_text(errors="replace")


def parse_coords(text: str) -> np.ndarray | None:
    """Pull NODE_COORD_SECTION out of a TSPLIB-format file.

    Both .tsp and .vrp use the same section layout: `index x y`, terminated by
    the next all-caps keyword line (DEMAND_SECTION, DEPOT_SECTION, EOF, ...).
    """
    lines = text.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines)
                     if ln.strip().upper().startswith("NODE_COORD_SECTION"))
    except StopIteration:
        return None
    pts = []
    for ln in lines[start + 1:]:
        s = ln.strip()
        if not s:
            continue
        if re.match(r"^[A-Z_]+\s*(:|$)", s):      # next section header
            break
        parts = s.split()
        if len(parts) < 3:
            break
        try:
            pts.append((float(parts[1]), float(parts[2])))
        except ValueError:
            break
    return np.asarray(pts, dtype=np.float64) if len(pts) >= 3 else None


def build_graph(coords: np.ndarray, knn: int, weight_mode: str,
                wmin: float, wmax: float, rng: random.Random) -> nx.DiGraph:
    """Middle nodes = the instance's points; source and sink are prepended.

    Middle node i of the library sits at graph index i + 2, so indices 0 and 1
    stay free for the source and sink the training convention requires.
    """
    m = len(coords)
    g = nx.DiGraph()
    g.add_nodes_from(range(m + 2))

    # geometric kNN over the real coordinates, symmetrised into both directions
    d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    k = min(knn, m - 1)
    nbr = np.argpartition(d2, k - 1, axis=1)[:, :k]
    for i in range(m):
        for j in nbr[i]:
            j = int(j)
            g.add_edge(i + 2, j + 2, dist=float(np.sqrt(d2[i, j])))
            g.add_edge(j + 2, i + 2, dist=float(np.sqrt(d2[i, j])))

    # star skeleton, matching generate_er_graph / generate_ba_graph
    for v in range(2, m + 2):
        g.add_edge(SOURCE, v, dist=0.0)
        g.add_edge(v, SINK, dist=0.0)

    if weight_mode == "metric":
        inner = [(u, v) for u, v in g.edges() if u != SOURCE and v != SINK]
        ds = np.array([g[u][v]["dist"] for u, v in inner])
        lo, hi = ds.min(), ds.max()
        for (u, v), d in zip(inner, ds):
            g[u][v]["weight"] = float(wmin + (wmax - wmin) * (d - lo) / (hi - lo + 1e-12))
    for u, v in g.edges():
        if u == SOURCE or v == SINK:
            g[u][v]["weight"] = 0.0          # matches compute_edge_length
        elif weight_mode == "uniform":
            g[u][v]["weight"] = rng.uniform(wmin, wmax)

    # real geometry, rescaled into the [0,5]^2 box training used
    lo, hi = coords.min(0), coords.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    scaled = 5.0 * (coords - lo) / span
    g.nodes[SOURCE]["pos"] = (0.0, 0.0)
    g.nodes[SINK]["pos"] = (5.0, 5.0)
    for i in range(m):
        g.nodes[i + 2]["pos"] = (float(scaled[i, 0]), float(scaled[i, 1]))
    return g


def to_data(g: nx.DiGraph):
    data = from_networkx(g, group_node_attrs=["x"],
                         group_edge_attrs=["weight", "spec_dist"])
    data.source = SOURCE
    data.sink = SINK
    data.x = torch.cat([data.x, data.spec], dim=-1)
    data.raw_weight = data.edge_attr[:, 0].clone()
    data["weight"] = data.edge_attr[:, 0]
    data.node_attr = data.x
    return data


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    catalogue = TSPLIB if args.family == "tsplib" else CVRPLIB
    url = TSPLIB_URL if args.family == "tsplib" else CVRPLIB_URL
    suffix = ".tsp.gz" if args.family == "tsplib" else ".vrp"
    cache = Path(args.cache_dir) / args.family

    rows, data_list = [], []
    for size in args.target_sizes:
        names = catalogue.get(size, [])
        kept = 0
        for name in names:
            if kept >= args.per_size:
                break
            src = (CVRPLIB_XXL_URL if (args.family == "cvrplib"
                                       and name in XXL_NAMES) else url)
            if name in args.skip:
                print(f"  skip {name}: --skip")
                continue
            if args.offline and not (cache / f"{name}{suffix}").exists():
                print(f"  skip {name}: not in {cache} (--offline)")
                continue
            try:
                text = fetch(src.format(name=name), cache / f"{name}{suffix}")
            except Exception as e:                        # noqa: BLE001
                print(f"  skip {name}: download failed ({e})")
                continue
            coords = parse_coords(text)
            if coords is None:
                print(f"  skip {name}: no NODE_COORD_SECTION")
                continue

            g = build_graph(coords, args.knn, args.weight_mode,
                            args.weight_min, args.weight_max, rng)
            assign_node_features_directed(g, SOURCE, SINK)
            add_spectral_features_directed(g, k=4)
            add_spectral_distance_as_edge_attr(g)
            data = to_data(g)
            data_list.append(data)
            rows.append({
                "id": len(data_list) - 1,
                "type": args.family.upper(),
                "instance": name,
                "size_bucket": size,
                "n_nodes": int(data.num_nodes),
                "n_edges": int(data.edge_index.size(1)),
                "n_lib_points": len(coords),
                "knn": args.knn,
                "weight_mode": args.weight_mode,
                "has_negc": None,
            })
            kept += 1
            print(f"  {name}: {len(coords)} points -> n={data.num_nodes} "
                  f"m={data.edge_index.size(1)}")
        if kept < args.per_size:
            print(f"WARNING: bucket {size} has {kept} of {args.per_size} instances")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(data_list, out / f"{args.output_prefix}.pt")
    pd.DataFrame(rows).to_csv(out / f"{args.output_prefix}.csv", index=False)
    print(f"\nWrote {len(data_list)} graphs to {out / args.output_prefix}.pt")


if __name__ == "__main__":
    main()
