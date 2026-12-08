"""Zero-shot size transfer: evaluate a trained checkpoint on graphs it never saw.

`run_subgradient_gnn.py` trains and tests inside one `--input-pt`. This is the
missing half: load checkpoints written with `--save-model` and decode on a
different dataset entirely, so a model trained at n = 100 can be scored at
n = 200 / 500 / 1000.

The model is size-agnostic by construction -- every operation is a scatter over
the edge list -- so nothing has to be re-fit. The interesting question is
whether the *structural* part transfers: the refinement of Eqs. (20)-(23) is an
unrolled Bellman-like iteration, which should carry across sizes in a way a
learned size-specific mapping would not. Pass K = 0 checkpoints alongside K = 1
ones to test exactly that.

Costs are compared to a uniform-sampling control on the same graphs, since the
absolute objective is not comparable across sizes (bigger graphs admit longer,
cheaper paths).

Usage:
    python run_transfer.py data/n100_costonly/ER_K1_s42_ER_model.pt \
        --targets data/transfer_200_er_ba_grid.pt data/transfer_500_er_ba.pt
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from decoding import decode_sampled_path_improved
from gnn_model_subgradient_revised import build_model

TAG = re.compile(r"(?P<gt>[A-Z]+)_K(?P<K>\d+)_s(?P<seed>\d+)")


def parse_args():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("checkpoints", nargs="+")
    a.add_argument("--targets", nargs="+", required=True,
                   help="datasets to evaluate on; each may hold several graph types")
    a.add_argument("--device", default="cuda:0")
    a.add_argument("--limit", type=int, default=30, help="graphs per (target, type)")
    a.add_argument("--num-samples", type=int, default=200)
    a.add_argument("--decode-seed", type=int, default=0,
                   help="RNG seed for the sampled decoder; the heatmap is "
                        "deterministic, so this isolates decode variance from "
                        "training variance")
    a.add_argument("--tau", type=float, default=0.2)
    a.add_argument("--match-type", action="store_true",
                   help="only score graphs whose type matches the checkpoint's")
    a.add_argument("--uniform-control", action="store_true",
                   help="also decode with uniform sampling, as a per-size floor")
    a.add_argument("--out-csv", default="data/transfer/transfer.csv")
    return a.parse_args()


def graph_type_of(data):
    """ER / BA / GRID is not stored on the Data objects; infer from the metadata
    CSV sitting next to the .pt when present, else fall back to 'unknown'."""
    return getattr(data, "_gtype", "unknown")


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    targets = {}
    for t in args.targets:
        path = Path(t)
        dl = torch.load(path, weights_only=False)
        csv = path.with_suffix(".csv")
        meta = pd.read_csv(csv) if csv.exists() else None
        types = (meta["type"].tolist() if meta is not None
                 else ["unknown"] * len(dl))
        # keep a stable per-graph identity so results can be joined against the
        # MILP optima instance by instance; the library datasets carry a real
        # instance name, the synthetic ones only an index
        names = (meta["instance"].tolist()
                 if meta is not None and "instance" in meta.columns
                 else [str(i) for i in range(len(dl))])
        for i, (d, ty, nm) in enumerate(zip(dl, types, names)):
            d._gtype = ty
            d._gidx = i
            d._gname = nm
        targets[path.stem] = dl
        print(f"{path.stem}: {len(dl)} graphs, n={int(dl[0].num_nodes)}, "
              f"types={sorted(set(types))}")

    rows = []
    for ck_path in args.checkpoints:
        ck = torch.load(ck_path, weights_only=False)
        stem = Path(ck_path).stem.replace("_model", "")
        m = TAG.match(stem)
        model = build_model(ck["ablation"], **ck["build_kwargs"]).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()

        for tname, dl in targets.items():
            sel = [d for d in dl
                   if not args.match_type or graph_type_of(d) == ck["graph_type"]]
            by_type = {}
            for d in sel:
                by_type.setdefault(graph_type_of(d), []).append(d)

            for ty, graphs in by_type.items():
                chosen = graphs[: args.limit]
                # batch_size=1 preserves order, and PyG does not collate the
                # underscore-prefixed identity attributes, so zip them back on
                for src, data in zip(chosen, DataLoader(chosen, batch_size=1)):
                    data = data.to(device)
                    n = int(data.num_nodes)
                    source, sink = int(data.source[0]), int(data.sink[0])
                    t0 = time.perf_counter()
                    # the CG-dual set stores weights in float64; the model wants
                    # float32, but costs below keep using the float64 raw_weight
                    inp = data.clone()
                    for key in inp.keys():
                        if torch.is_tensor(inp[key]) and inp[key].dtype == torch.float64:
                            inp[key] = inp[key].float()
                    with torch.no_grad():
                        out = model(inp, decouple_mode="joint", bf_tau=0.2)
                    fwd = time.perf_counter() - t0
                    p = out["edge_probs"].cpu()
                    ei = data.edge_index.cpu().numpy()
                    w = data.raw_weight.cpu().numpy().astype(np.float64)

                    G = nx.DiGraph()
                    G.add_nodes_from(range(n))
                    edge_list = []
                    for k in range(ei.shape[1]):
                        u, v = int(ei[0, k]), int(ei[1, k])
                        G.add_edge(u, v, weight=float(w[k]))
                        edge_list.append((u, v))

                    def run(**kw):
                        t1 = time.perf_counter()
                        pi = decode_sampled_path_improved(
                            G, edge_list, p, source, sink,
                            num_samples=args.num_samples,
                            seed=args.decode_seed, tau=args.tau, **kw)
                        ok = (isinstance(pi, list) and len(pi) >= 2
                              and pi[0] != "No valid path found")
                        return ((float(sum(G[a][b]["weight"]
                                           for a, b in zip(pi[:-1], pi[1:]))) if ok else np.nan),
                                (len(pi) - 1 if ok else np.nan),
                                time.perf_counter() - t1)

                    cost, plen, dec_t = run()
                    rec = {"cfg": stem, "trained_on": ck["graph_type"],
                           # two run dirs can share a stem (ER_K1_s42 exists for
                           # both cost_only and path_only), so the ablation has
                           # to come off the checkpoint or the rows collide
                           "ablation": ck["ablation"],
                           # the checkpoint is authoritative; the filename
                           # regex only covers the `<GT>_K<k>_s<seed>` naming
                           # and misses variants like `ER_g0.8_K1_s42`
                           "K": int(ck["build_kwargs"].get(
                               "num_fixedpoint_iters",
                               int(m["K"]) if m else -1)),
                           "seed": int(ck.get("seed",
                                              int(m["seed"]) if m else -1)),
                           "num_samples": args.num_samples,
                           "decode_seed": args.decode_seed,
                           "target": tname, "n_nodes": n, "type": ty,
                           "graph_idx": getattr(src, "_gidx", -1),
                           "instance": getattr(src, "_gname", ""),
                           "n_edges": int(ei.shape[1]),
                           "cost": cost, "path_len": plen,
                           "forward_s": fwd, "decode_s": dec_t}
                    if args.uniform_control:
                        rec["cost_uniform"] = run(randomized=True)[0]
                    rows.append(rec)
            print(f"  {stem} -> {tname} done")

    df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    pd.set_option("display.width", 250)

    key = ["type", "ablation", "K", "n_nodes"]
    cols = ["cost"] + (["cost_uniform"] if args.uniform_control else []) + \
           ["path_len", "forward_s", "decode_s"]
    print("\n=== zero-shot transfer, mean over graphs and seeds ===")
    print(df.groupby(key)[cols].mean().to_string(float_format=lambda v: f"{v:10.3f}"))
    if df["seed"].notna().any():
        per_seed = df.groupby(key + ["seed"])["cost"].mean()
        print("\n  std of the per-seed means:")
        print(per_seed.groupby(key).std().to_string(float_format=lambda v: f"{v:10.3f}"))
    if args.uniform_control:
        g = df.groupby(key)[["cost", "cost_uniform"]].mean()
        print("\n  advantage over uniform sampling (fraction of the uniform cost):")
        print(((g["cost"] - g["cost_uniform"]) / g["cost_uniform"].abs())
              .to_string(float_format=lambda v: f"{v:10.3f}"))
    print(f"\nSaved to {args.out_csv}")


if __name__ == "__main__":
    main()
