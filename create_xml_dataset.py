"""Build ESPP instances on CVRPLIB XML100-generator point sets.

The library study (`create_lib_dataset.py`) ran out of instances above n = 1000:
CVRPLIB has one X instance near 1000 and two XXL ones near 3000-4000. This
builder generates its own point sets with the official XML100 generator
(Queiroga et al. 2022, after Uchoa et al. 2017; `third_party/xml100/generator.py`,
downloaded unmodified from galgos.inf.puc-rio.br/cvrplib) and rebuilds ESPP on
top of them exactly as the library builder does:

    node 0 = source, node 1 = sink, star skeleton 0 -> v -> 1 at weight 0
    middle nodes = depot + n customers, symmetric kNN over the coordinates
    weights = Euclidean distance of each kNN arc mapped affinely onto [-1, 1]
    x = [16 degree/weight statistics, 3 spectral coordinates]

Generator arguments `n depotPos custPos demandType avgRouteSize instanceID
randSeed`. Only the coordinates enter ESPP, so demandType = 1 and
avgRouteSize = 3 are fixed. depotPos is drawn from {1 random, 2 centred,
3 cornered}; custPos from {1 R, 2 C, 3 RC} -- uniformly per instance in the
`random` layout mode, or cycled R, C, RC, R, C, RC ... in `balanced` mode
(the pilot).

Seeds: gen_seed = SPLIT_OFFSET[split] + n * 1000 + idx, so the pilot and test
splits cannot share a generator seed; `--check-against` additionally hashes
every point set against another split's raw files and fails on any repeat.

Differences from `create_lib_dataset.build_graph`, both deliberate:

* the kNN comes from a cKDTree, not a dense |V| x |V| distance matrix;
* ties at the k-th neighbour are broken by (squared distance, index). The grid
  is integral, so exact distance ties are common, and `np.argpartition` breaks
  them arbitrarily -- the old builder is not reproducible across numpy builds
  on such inputs. `--verify-dense` checks the two agree up to those ties.

Usage:
    python create_xml_dataset.py --split pilot --sizes 1000 2000 5000 \
        --per-size 6 --layout-mode balanced --knn 10 30 50 100
    python create_xml_dataset.py --split test --per-size 50 --knn 30 \
        --check-against data/xml_raw/pilot
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from create_lib_dataset import SINK, SOURCE, parse_coords, to_data
from utils.graph_update import (
    add_spectral_distance_as_edge_attr,
    add_spectral_features_directed,
    assign_node_features_directed,
)

GENERATOR = Path(__file__).resolve().parent / "third_party" / "xml100" / "generator.py"
# "cg" seeds the CVRP instances whose column-generation duals become ESPPs
# (harvest_cg_duals.py); it lives here so every split shares one seed space.
SPLIT_OFFSET = {"test": 0, "pilot": 10_000_000, "cg": 20_000_000}
LAYOUT = {1: "R", 2: "C", 3: "RC"}
DEMAND_TYPE, ROUTE_SIZE = 1, 3


def parse_args():
    a = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--split", choices=sorted(SPLIT_OFFSET), required=True)
    a.add_argument("--sizes", nargs="+", type=int, default=[1000, 2000, 5000],
                   help="number of customers passed to the generator")
    a.add_argument("--per-size", type=int, default=50)
    a.add_argument("--layout-mode", choices=["random", "balanced"], default="random")
    a.add_argument("--knn", nargs="+", type=int, default=[10])
    a.add_argument("--weight-min", type=float, default=-1.0)
    a.add_argument("--weight-max", type=float, default=1.0)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--raw-dir", default="data/xml_raw")
    a.add_argument("--output-dir", default="data")
    a.add_argument("--check-against", default="",
                   help="raw dir of another split; abort if any point set repeats")
    a.add_argument("--verify-dense", action="store_true",
                   help="compare the first graph of each (n, k) with the dense builder")
    return a.parse_args()


def instance_specs(split: str, sizes, per_size: int, layout_mode: str):
    """Deterministic (n, idx, depot_pos, cust_pos, gen_seed) for every instance."""
    specs = []
    for n in sizes:
        for idx in range(per_size):
            seed = SPLIT_OFFSET[split] + n * 1000 + idx
            pick = random.Random(seed)
            depot = pick.randint(1, 3)
            cust = (idx % 3) + 1 if layout_mode == "balanced" else pick.randint(1, 3)
            specs.append((n, idx, depot, cust, seed))
    return specs


def generate(n, idx, depot, cust, seed, raw_root: Path,
             demand_type: int = DEMAND_TYPE, route_size: int = ROUTE_SIZE) -> Path:
    """Run the unmodified generator in its own output directory.

    The generator names its file from the arguments and instanceID only, never
    the seed, so each (split, n) gets its own directory and idx is the ID.
    """
    out = raw_root / f"n{n}"
    out.mkdir(parents=True, exist_ok=True)
    name = f"XML{n}_{depot}{cust}{demand_type}{route_size}_{idx:02d}.vrp"
    path = out / name
    if not path.exists():
        subprocess.run([sys.executable, "-I", str(GENERATOR), str(n), str(depot),
                        str(cust), str(demand_type), str(route_size), str(idx),
                        str(seed)], cwd=out, check=True, capture_output=True)
    if not path.exists():
        raise RuntimeError(f"generator produced no {path}")
    return path


def knn_pairs(coords: np.ndarray, k: int) -> np.ndarray:
    """k nearest neighbours per point, ties broken by (squared distance, index).

    Returns an (m, k) array of neighbour indices. Squared distances are computed
    exactly from the integer coordinates, so ties are detected exactly.
    """
    m = len(coords)
    k = min(k, m - 1)
    tree = cKDTree(coords)
    q = min(m, k + 1 + 32)
    _, cand = tree.query(coords, k=q)
    cand = np.asarray(cand)
    out = np.empty((m, k), dtype=np.int64)
    ci = coords.astype(np.int64)
    for i in range(m):
        c = cand[i][cand[i] != i]
        d2 = ((ci[c] - ci[i]) ** 2).sum(1)
        order = np.lexsort((c, d2))
        kth = d2[order[k - 1]]
        # the candidate window must reach past the k-th distance, else a tied
        # neighbour could be missing from it; fall back to the exact row
        if q < m and d2.max() <= kth:
            c = np.delete(np.arange(m), i)
            d2 = ((ci[c] - ci[i]) ** 2).sum(1)
            order = np.lexsort((c, d2))
        out[i] = c[order[:k]]
    return out


def build_graph_knn(coords: np.ndarray, knn: int, wmin: float, wmax: float) -> nx.DiGraph:
    """`create_lib_dataset.build_graph` in metric mode, with `knn_pairs` for the kNN."""
    m = len(coords)
    g = nx.DiGraph()
    g.add_nodes_from(range(m + 2))
    nbr = knn_pairs(coords, knn)
    for i in range(m):
        for j in nbr[i]:
            j = int(j)
            d = float(np.sqrt(((coords[i] - coords[j]) ** 2).sum()))
            g.add_edge(i + 2, j + 2, dist=d)
            g.add_edge(j + 2, i + 2, dist=d)
    for v in range(2, m + 2):
        g.add_edge(SOURCE, v, dist=0.0)
        g.add_edge(v, SINK, dist=0.0)

    inner = [(u, v) for u, v in g.edges() if u != SOURCE and v != SINK]
    ds = np.array([g[u][v]["dist"] for u, v in inner])
    lo, hi = ds.min(), ds.max()
    for (u, v), d in zip(inner, ds):
        g[u][v]["weight"] = float(wmin + (wmax - wmin) * (d - lo) / (hi - lo + 1e-12))
    for u, v in g.edges():
        if u == SOURCE or v == SINK:
            g[u][v]["weight"] = 0.0

    lo, hi = coords.min(0), coords.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    scaled = 5.0 * (coords - lo) / span
    g.nodes[SOURCE]["pos"] = (0.0, 0.0)
    g.nodes[SINK]["pos"] = (5.0, 5.0)
    for i in range(m):
        g.nodes[i + 2]["pos"] = (float(scaled[i, 0]), float(scaled[i, 1]))
    return g


def coord_hash(coords: np.ndarray) -> str:
    """Order-independent fingerprint of a point set."""
    pts = np.unique(coords.astype(np.int64), axis=0)
    return hashlib.sha1(pts.tobytes()).hexdigest()


def build_one(job):
    """Worker: one (instance, k) -> Data plus its metadata row."""
    spec, vrp, knn, wmin, wmax = job
    n, idx, depot, cust, seed = spec
    t0 = time.perf_counter()
    coords = parse_coords(Path(vrp).read_text())
    g = build_graph_knn(coords, knn, wmin, wmax)
    assign_node_features_directed(g, SOURCE, SINK)
    add_spectral_features_directed(g, k=4)
    add_spectral_distance_as_edge_attr(g)
    data = to_data(g)
    w = data.raw_weight.numpy()
    ei = data.edge_index.numpy()
    inner = (ei[0] != SOURCE) & (ei[1] != SINK)
    row = {
        "instance": Path(vrp).stem,
        "type": "XML",
        "layout": LAYOUT[cust],
        "n_customers": n,
        "idx": idx,
        "depot_pos": depot,
        "cust_pos": cust,
        "gen_seed": seed,
        "n_nodes": int(data.num_nodes),
        "n_edges": int(ei.shape[1]),
        "n_lib_points": len(coords),
        "knn": knn,
        "mean_inner_outdeg": float(inner.sum() / len(coords)),
        "weight_mode": "metric",
        "frac_negative_arcs": float((w[inner] < 0).mean()),
        "coord_hash": coord_hash(coords),
        "has_negc": None,
        "build_s": time.perf_counter() - t0,
    }
    return data, row


def verify_dense(vrp: Path, knn: int, wmin: float, wmax: float):
    """Edge sets of the cKDTree and dense builders, compared up to kNN ties."""
    from create_lib_dataset import build_graph
    coords = parse_coords(vrp.read_text())
    a = build_graph_knn(coords, knn, wmin, wmax)
    b = build_graph(coords, knn, "metric", wmin, wmax, random.Random(0))
    ea, eb = set(a.edges()), set(b.edges())
    common = ea & eb
    werr = max((abs(a[u][v]["weight"] - b[u][v]["weight"]) for u, v in common),
               default=0.0)
    # every arc in only one of the two graphs must be a tie at the k-th distance
    ci = coords.astype(np.int64)
    d2 = ((ci[:, None, :] - ci[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.iinfo(np.int64).max)
    kth = np.sort(d2, axis=1)[:, knn - 1]
    untied = [(u, v) for u, v in ea ^ eb
              if d2[u - 2, v - 2] != kth[u - 2] and d2[v - 2, u - 2] != kth[v - 2]]
    print(f"  verify {vrp.name} k={knn}: |E| {len(ea)} vs {len(eb)}, "
          f"only-one-side {len(ea ^ eb)} (non-tie {len(untied)}), "
          f"max |dw| on common arcs {werr:.2e}")
    if untied:
        raise AssertionError(f"{len(untied)} differing arcs are not kNN ties")


GENERATOR_URL = "https://galgos.inf.puc-rio.br/cvrplib/uploads/files/xml100/generator.py"
GENERATOR_SHA256 = "460c9913057328b6f24ae523998cb0731fbf61304c8ce01c09ec0fb7fcb3c827"


def main():
    args = parse_args()
    if not GENERATOR.exists():
        raise SystemExit(f"XML100 generator not found at {GENERATOR}.\nDownload it from "
                         f"{GENERATOR_URL} (sha256 {GENERATOR_SHA256}), or run "
                         f"`SETS=xml bash scripts/make_data.sh`, which does it for you.")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raw_root = Path(args.raw_dir) / args.split
    specs = instance_specs(args.split, args.sizes, args.per_size, args.layout_mode)

    vrps = [generate(*s, raw_root) for s in specs]
    print(f"{len(vrps)} point sets under {raw_root}")

    hashes = {coord_hash(parse_coords(p.read_text())): p for p in vrps}
    if len(hashes) != len(vrps):
        raise AssertionError("duplicate point sets inside this split")
    if args.check_against:
        other = {coord_hash(parse_coords(p.read_text())): p
                 for p in Path(args.check_against).rglob("*.vrp")}
        clash = sorted(set(hashes) & set(other))
        if clash:
            raise AssertionError(f"{len(clash)} point sets repeat across splits, "
                                 f"e.g. {hashes[clash[0]]} == {other[clash[0]]}")
        print(f"disjoint from {args.check_against} ({len(other)} point sets)")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for n in args.sizes:
        for knn in args.knn:
            sel = [(s, p) for s, p in zip(specs, vrps) if s[0] == n]
            if args.verify_dense:
                verify_dense(sel[0][1], knn, args.weight_min, args.weight_max)
            jobs = [(s, str(p), knn, args.weight_min, args.weight_max) for s, p in sel]
            t0 = time.perf_counter()
            with Pool(min(args.workers, len(jobs))) as pool:
                results = pool.map(build_one, jobs)
            data_list = [d for d, _ in results]
            rows = [dict(id=i, **r) for i, (_, r) in enumerate(results)]
            stem = f"xml_{args.split}_n{n}_k{knn}"
            torch.save(data_list, out / f"{stem}.pt")
            pd.DataFrame(rows).to_csv(out / f"{stem}.csv", index=False)
            df = pd.DataFrame(rows)
            print(f"{stem}: {len(rows)} graphs, nodes {df.n_nodes.min()}-{df.n_nodes.max()}, "
                  f"edges mean {df.n_edges.mean():.0f}, neg arcs "
                  f"{df.frac_negative_arcs.mean():.3f}, build {df.build_s.mean():.1f}s/graph "
                  f"({time.perf_counter() - t0:.0f}s wall), layouts "
                  f"{df.layout.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
