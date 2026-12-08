"""Sweep the decoder temperature on a trained checkpoint. No retraining.

``decode_sampled_path_improved`` samples successors from
softmax(logit(p_uv)/tau) over each node's out-edges. tau is therefore the only
knob that converts the learned *ranking* into a sampling distribution, and the
production setting (tau = 1.0) was never tuned. This sweeps it on the test split
the checkpoint was held out on.

Usage:
    python sweep_decode_tau.py data/n100_diag/ER_full_ER_model.pt [...] \
        --input-pt data/train_100_er_ba_200.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from decoding import decode_sampled_path_improved
from gnn_model_subgradient_revised import build_model


def parse_args():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("checkpoints", nargs="+")
    a.add_argument("--input-pt", default="data/train_100_er_ba_200.pt")
    a.add_argument("--device", default="cuda:0")
    a.add_argument("--limit", type=int, default=40)
    a.add_argument("--num-samples", type=int, default=200)
    a.add_argument("--taus", type=float, nargs="+",
                   default=[0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5])
    a.add_argument("--group-by", default="cfg", choices=["cfg", "ablation"],
                   help="'ablation' averages over seeds, for the results table")
    a.add_argument("--guide", default="p", choices=["p", "q", "neg_w"],
                   help="what to decode from. 'p' = the learned edge probs; "
                        "'q' = sigmoid of -(w + d_v), i.e. L_decision's own target "
                        "of Eq. (29) built from the model's potential, standardised "
                        "so the decoder's logit(.)/tau reads it as the score itself; "
                        "'neg_w' = the same for -w, as a floor")
    a.add_argument("--out-csv", default="data/n100_diag/decode_tau.csv")
    return a.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_list = torch.load(args.input_pt, weights_only=False)

    rows = []
    for ck_path in args.checkpoints:
        ck = torch.load(ck_path, weights_only=False)
        model = build_model(ck["ablation"], **ck["build_kwargs"]).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()

        for data in DataLoader([data_list[i] for i in ck["test_indices"][: args.limit]],
                               batch_size=1):
            data = data.to(device)
            n = int(data.num_nodes)
            source, sink = int(data.source[0]), int(data.sink[0])
            with torch.no_grad():
                out = model(data, decouple_mode="joint", bf_tau=0.2)
            p = out["edge_probs"].cpu()
            ei = data.edge_index.cpu().numpy()
            w = data.raw_weight.cpu().numpy().astype(np.float64)

            if args.guide != "p":
                d = out["node_values"].cpu().numpy().astype(np.float64)
                z = -(w + d[ei[1]]) if args.guide == "q" else -w
                z = (z - z.mean()) / max(z.std(), 1e-12)
                p = torch.as_tensor(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))))

            G = nx.DiGraph()
            G.add_nodes_from(range(n))
            edge_list = []
            for k in range(ei.shape[1]):
                u, v = int(ei[0, k]), int(ei[1, k])
                G.add_edge(u, v, weight=float(w[k]))
                edge_list.append((u, v))

            rec = {"cfg": Path(ck_path).stem.replace("_model", ""),
                   "gt": ck["graph_type"], "ablation": ck["ablation"],
                   "seed": ck.get("seed", -1)}
            for tau in args.taus:
                pi = decode_sampled_path_improved(
                    G, edge_list, p, source, sink,
                    num_samples=args.num_samples, seed=0, tau=tau)
                ok = isinstance(pi, list) and len(pi) >= 2 and pi[0] != "No valid path found"
                rec[f"tau_{tau}"] = (
                    float(sum(G[a][b]["weight"] for a, b in zip(pi[:-1], pi[1:])))
                    if ok else np.nan)
                rec[f"len_{tau}"] = len(pi) - 1 if ok else np.nan
            rows.append(rec)
        print(f"  {Path(ck_path).name} done")

    df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    pd.set_option("display.width", 240)
    tau_cols = [f"tau_{t}" for t in args.taus]
    key = ["gt", args.group_by]
    cost = df.groupby(key)[tau_cols].mean()
    print("\n=== Mean decoded cost vs decoder temperature (lower is better) ===")
    print(cost.to_string(float_format=lambda v: f"{v:9.3f}"))

    if args.group_by == "ablation" and df["seed"].nunique() > 1:
        # spread across seeds, computed on per-seed means so it reports run-to-run
        # variability rather than graph-to-graph variability
        per_seed = df.groupby(key + ["seed"])[tau_cols].mean()
        print(f"\n  std over {df['seed'].nunique()} seeds:")
        print(per_seed.groupby(key).std().to_string(float_format=lambda v: f"{v:9.3f}"))

    print("\n  best tau per row:")
    for k, row in cost.iterrows():
        best = row.idxmin()
        base = row.get("tau_1.0", np.nan)
        delta = (f", {100 * (row[best] - base) / abs(base):+.1f}% vs tau_1.0"
                 if np.isfinite(base) and base != 0 else "")
        print(f"    {k}: {best} -> {row[best]:.3f}{delta}")

    print("\n=== Mean decoded path length ===")
    print(df.groupby(key)[[f"len_{t}" for t in args.taus]]
          .mean().to_string(float_format=lambda v: f"{v:9.2f}"))
    print(f"\nSaved to {args.out_csv}")


if __name__ == "__main__":
    main()
