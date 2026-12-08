"""Train and evaluate ShortestPathGNN_edge_hop (gnn_model_subgradient_revised.py)
on ER / BA / GRID ESPP datasets and decode elementary s-t paths with
``decode_sampled_path_improved`` from ``decoding.py``.

This is the main entry point for the ESPP-NNAA model of the paper. Outputs a
per-graph results CSV and a per-type summary in the shared results schema used
by the baseline runners, so all methods can be compared side-by-side.
"""

import argparse
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from decoding import decode_sampled_path_improved
from gnn_model_subgradient_revised import ShortestPathGNN_edge_hop, build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input-pt',
                   default='data/espp_50_er_ba_grid_julia_label100k.pt')
    p.add_argument('--metadata-csv',
                   default='data/espp_50_er_ba_grid_julia_label100k.csv')
    p.add_argument('--output-csv',
                   default='data/subgradient_gnn_results.csv')
    p.add_argument('--save-model', action='store_true',
                   help='write <output-csv stem>_<type>_model.pt (weights plus the '
                        'constructor kwargs needed to rebuild the model)')
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--num-layers', type=int, default=3)
    p.add_argument('--hidden1', type=int, default=64)
    p.add_argument('--hidden2', type=int, default=64)
    p.add_argument('--edge-hidden', type=int, default=128)
    p.add_argument('--dropout', type=float, default=0.25)
    p.add_argument('--K-internal', type=int, default=2)
    p.add_argument('--num-fixedpoint-iters', type=int, default=3)
    # The refinement has two halves: p -> d (the masked Bellman sweep) and
    # d -> p (the edge update, whose input includes a cycle-risk feature).
    # num_fixedpoint_iters = 0 removes both at once; these isolate one each.
    p.add_argument('--no-refine-bellman', action='store_true',
                   help='keep the edge update but never run the Bellman sweep')
    p.add_argument('--no-refine-cycle', action='store_true',
                   help='zero the cycle-risk feature (width unchanged)')
    p.add_argument('--backbone', default='espp', choices=['espp', 'gat'],
                   help="encoder to put under the shared heads and the shared "
                        "loss. With 'gat' and --num-fixedpoint-iters 0 the model "
                        "has no structural access to Bellman or cycle "
                        "information and can only receive it through "
                        "--lambda-align / --lambda-ncc")
    p.add_argument('--num-inner-iters', type=int, default=3)
    p.add_argument('--lmda', type=float, default=0.8)
    p.add_argument('--fp-gamma', type=float, default=None,
                   help="discount inside the refinement's inner Bellman sweep, Eq. (23). "
                        "gamma < 1 is what keeps the sweep contractive when the graph has "
                        "a negative cycle; it also biases the fixed point away from the "
                        "shortest-path potential. Defaults to --lmda")
    p.add_argument('--fp-damping', type=float, default=None,
                   help='Mann relaxation on the outer logit update of the refinement. '
                        'Unrelated to --fp-gamma despite sharing --lmda historically. '
                        'Defaults to --lmda')
    p.add_argument('--beta', type=float, default=30.0)
    p.add_argument('--bf-tau', type=float, default=0.2)
    # loss weights of Eq. (32); see README for why these need re-tuning per graph size
    p.add_argument('--lambda-cost', type=float, default=1.0,
                   help='weight on the cost term of L_path, Eq. (26). Eq. (26) divides the '
                        'cost by |E| and the flow penalty by |V|, so cost starts ~|E|/|V| '
                        'weaker; set to |E|/|V| to equalise them')
    p.add_argument('--lambda-flow', type=float, default=10.0,
                   help='weight of the flow-conservation term inside L_path, Eq. (26)')
    p.add_argument('--lambda-conc', type=float, default=0.0,
                   help="per-node concentration pressure sum_u (1 - sum_v p~_uv^2), i.e. "
                        "(1 - 1/effective support). Flow conservation alone cannot "
                        "distinguish an integral path from a diffuse fractional flow")
    p.add_argument('--flow-normalizer', default='degree',
                   choices=['nodes', 'edges', 'degree', 'degree_st'],
                   help="flow-term normaliser: 'nodes' = Eq. (26) as written (1/|V|); "
                        "'edges' = Eq. (26) scaled by |V|/|E|; "
                        "'degree' = scale each node's imbalance by its own degree")
    p.add_argument('--lambda-align', type=float, default=1.0,
                   help='weight of L_align = L_value + L_decision, Eq. (32)')
    p.add_argument('--lambda-ncc', type=float, default=1.0,
                   help='weight of the negative-cycle surrogate Phi_NCC, Eq. (32)')
    p.add_argument('--ncc-residual', default='r', choices=['r', 'delta'],
                   help="which residual Phi_NCC weights by p. 'r' = Eq. (10), "
                        "[d_u - w_uv - d_v]_+, which is DECREASING in w_uv and so "
                        "opposes the cost gradient. 'delta' = the Bellman slack of "
                        "Eq. (18), w_uv + d_v - T(d)(u), same zero set but INCREASING "
                        "in w_uv, so it agrees with the cost term and with L_decision, "
                        "and it is the quantity eps_p of Eq. (19) maximises")
    p.add_argument('--ncc-p-weighting', default='raw', choices=['normalized', 'raw'],
                   help="'raw' = Eq. (11) verbatim (p_uv * r_uv); 'normalized' = weight by p "
                        "renormalised over each node's out-edges, so Phi cannot be minimised "
                        "by collapsing p")
    p.add_argument('--lambda-resid', type=float, default=0.0,
                   help='weight of the unweighted mean(r) dual-feasibility residual inside '
                        'the NCC group; its gradient on the potentials does not vanish with p')
    p.add_argument('--ncc-detach-p', action='store_true',
                   help='detach p inside Phi_NCC, making it a penalty on the potentials only. '
                        'Closes the p -> 0 escape while keeping the p-weighting')
    p.add_argument('--decision-tight-mask', action='store_true',
                   help="restrict the L_decision target q of Eq. (29) to edges with r_uv == 0, "
                        "so L_decision and Phi_NCC stop pulling p in opposite directions")
    p.add_argument('--align-support', action='store_true',
                   help="take the L_align Bellman min over the support of p (detached) "
                        "instead of over every successor, so L_value targets the "
                        "path-consistent potential rather than the shortest-walk one")
    p.add_argument('--tau-bellman', type=float, default=0.2,
                   help='temperature of the soft Bellman operator in the loss, Eq. (16)')
    p.add_argument('--K-bellman', type=int, default=3,
                   help='number of soft Bellman updates for the decision target, Eq. (27)')
    p.add_argument('--ablation', default='full',
                   choices=['full', 'no_flow', 'no_value', 'no_decision',
                            'no_align', 'no_ncc', 'path_only', 'cost_only'])
    p.add_argument('--decouple-mode', default='joint',
                   choices=['joint', 'train_p', 'train_d'])
    p.add_argument('--clip-grad', type=float, default=1.0)
    p.add_argument('--num-samples', type=int, default=200)
    p.add_argument('--decode-tau', type=float, default=1.0)
    p.add_argument('--train-ratio', type=float, default=0.8)
    p.add_argument('--graph-types', nargs='+',
                   default=['ER', 'BA', 'GRID'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit-per-type', type=int, default=0)
    return p.parse_args()


TRACKED_TERMS = ('loss_path', 'loss_align', 'loss_ncc',
                 'path_loss', 'flow_penalty', 'conc_penalty', 'loss_value', 'loss_decision',
                 'loss_ncc_weighted', 'loss_ncc_resid', 'r_mean', 'eps_d')


def train_one_epoch(model, loader, optimizer, device, *,
                    decouple_mode='joint', bf_tau=0.2, clip_grad=1.0):
    """One epoch on the objective of Eq. (32). Returns (total, {term: value})."""
    model.train()
    running = 0.0
    graphs = 0
    sums = {k: 0.0 for k in TRACKED_TERMS}
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch, decouple_mode=decouple_mode, bf_tau=bf_tau)
        loss = out['loss']
        if not torch.isfinite(loss):
            continue
        loss.backward()
        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        running += loss.item() * batch.num_graphs
        graphs += batch.num_graphs
        for k in TRACKED_TERMS:
            sums[k] += float(out[k].item()) * batch.num_graphs
    n = max(graphs, 1)
    return running / n, {k: v / n for k, v in sums.items()}


@torch.no_grad()
def evaluate(model, loader, device, *, bf_tau=0.2, num_samples=200,
             decode_tau=1.0, seed=0):
    """Run forward to get edge_probs per graph, decode elementary paths."""
    model.eval()
    records = []
    for batch in loader:
        batch = batch.to(device)
        forward_start = time.perf_counter()
        out = model(batch, decouple_mode='joint', bf_tau=bf_tau)
        forward_time = time.perf_counter() - forward_start
        edge_probs_all = out['edge_probs'].detach().cpu()
        batch_vec = batch.batch.cpu()
        edge_index = batch.edge_index.cpu()
        raw_w = batch.raw_weight.cpu()
        num_graphs = int(batch.num_graphs)
        forward_time_per_graph = forward_time / max(num_graphs, 1)

        path_loss = out['path_loss']
        if torch.is_tensor(path_loss) and path_loss.dim() == 0:
            path_loss_scalar = float(path_loss.item())
        else:
            path_loss_scalar = None

        ptr = batch.ptr.cpu()

        for g in range(num_graphs):
            start = int(ptr[g].item())
            end = int(ptr[g + 1].item())
            N = end - start

            mask = (edge_index[0] >= start) & (edge_index[0] < end)
            ei = edge_index[:, mask] - start
            w = raw_w[mask]
            ep = edge_probs_all[mask]

            source = int(batch.source[g].item()) if torch.is_tensor(batch.source) else 0
            sink = int(batch.sink[g].item()) if torch.is_tensor(batch.sink) else 1

            G = nx.DiGraph()
            G.add_nodes_from(range(N))
            edge_list = []
            for k in range(ei.size(1)):
                u = int(ei[0, k]); v = int(ei[1, k])
                G.add_edge(u, v, weight=float(w[k]))
                edge_list.append((u, v))

            decode_start = time.perf_counter()
            path = decode_sampled_path_improved(
                G, edge_list, ep, source, sink,
                num_samples=num_samples, seed=seed, tau=decode_tau,
            )
            path_decode_time = time.perf_counter() - decode_start
            ok = isinstance(path, list) and len(path) >= 2 and path[0] != "No valid path found"
            if ok:
                decoded_cost = sum(G[u][v]['weight'] for u, v in zip(path[:-1], path[1:]))
            else:
                decoded_cost = None

            # Also compute the "expected cost" under edge_probs (no normalization),
            # i.e. sum_uv prob_uv * c_uv — comparable to bi-level's expected_cost.
            expected_cost = float((ep * w).sum().item())

            records.append({
                'expected_cost': expected_cost,
                'decoded_cost': decoded_cost,
                'path_ok': ok,
                'path_len': len(path) if ok else 0,
                'model_forward_time_s': forward_time_per_graph,
                'path_decode_time_s': path_decode_time,
                'solve_time_s': forward_time_per_graph + path_decode_time,
            })
    return records


def summarize(records, meta_rows):
    exp_costs = np.array([r['expected_cost'] for r in records])
    # Datasets above 64 nodes have no exact ESPP reference (the Julia labeler is
    # capped by its UInt64 visited mask), so reference-dependent fields are
    # reported only when the metadata actually carries espp_cost.
    has_ref = all('espp_cost' in m and pd.notna(m['espp_cost']) for m in meta_rows)
    espp_costs = (np.array([float(m['espp_cost']) for m in meta_rows])
                  if has_ref else np.full(len(records), np.nan))
    valid = [(r['decoded_cost'], e) for r, e in zip(records, espp_costs)
             if r['decoded_cost'] is not None]
    summary = {
        'n_total': len(records),
        'n_valid_decoded': len(valid),
        'avg_expected_cost': float(exp_costs.mean()),
    }
    if has_ref:
        summary['avg_espp_cost'] = float(espp_costs.mean())
    if records and 'solve_time_s' in records[0]:
        solve_times = np.array([float(r['solve_time_s']) for r in records])
        summary['total_solve_time_s'] = float(solve_times.sum())
        summary['avg_solve_time_s'] = float(solve_times.mean())
        summary['avg_model_forward_time_s'] = float(np.mean([
            float(r.get('model_forward_time_s', 0.0)) for r in records
        ]))
        summary['avg_path_decode_time_s'] = float(np.mean([
            float(r.get('path_decode_time_s', 0.0)) for r in records
        ]))
    if valid:
        dec = np.array([v[0] for v in valid])
        summary['avg_decoded_cost'] = float(dec.mean())
        if has_ref:
            ref = np.array([v[1] for v in valid])
            summary['avg_gap_decoded_minus_espp'] = float((dec - ref).mean())
            summary['win_rate'] = float((dec <= ref + 1e-6).mean())
    return summary


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA requested but not available; falling back to CPU.')
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    print(f'Using device: {device}')

    print('Loading dataset...')
    data_list = torch.load(args.input_pt, weights_only=False)
    meta = pd.read_csv(args.metadata_csv)

    sample = data_list[0]
    node_in_dim = int(sample.node_attr.size(-1))
    edge_in_dim = int(sample.edge_attr.size(-1))
    pos_dim = int(sample.pos.size(-1))
    print(f'node_in_dim={node_in_dim} edge_in_dim={edge_in_dim} pos_dim={pos_dim}')

    all_records = []
    type_summaries = {}

    for gt in args.graph_types:
        indices = meta.index[meta['type'] == gt].tolist()
        if args.limit_per_type and args.limit_per_type > 0:
            indices = indices[: args.limit_per_type]
        if not indices:
            print(f'No graphs found for type {gt}')
            continue

        print(f'\n=== Graph type: {gt} ({len(indices)} graphs) ===')
        type_data = [data_list[i] for i in indices]
        type_meta = meta.iloc[indices].reset_index(drop=True)

        n_train = int(len(type_data) * args.train_ratio)
        train_data = type_data[:n_train]
        test_data = type_data[n_train:]
        test_meta = type_meta.iloc[n_train:].reset_index(drop=True)
        test_indices = indices[n_train:]

        train_loader = DataLoader(train_data, batch_size=args.batch_size,
                                  shuffle=True)
        test_loader = DataLoader(test_data, batch_size=args.batch_size,
                                 shuffle=False)

        build_kwargs = dict(
            num_layers=args.num_layers,
            in_dim=node_in_dim,
            hidden1=args.hidden1,
            hidden2=args.hidden2,
            edge_in_dim=edge_in_dim,
            edge_hidden_dim=args.edge_hidden,
            pos_dim=pos_dim,
            dropout=args.dropout,
            K_internal=args.K_internal,
            num_fixedpoint_iters=args.num_fixedpoint_iters,
            refine_bellman=not args.no_refine_bellman,
            refine_cycle=not args.no_refine_cycle,
            backbone=args.backbone,
            num_inner_iters=args.num_inner_iters,
            lmda=args.lmda,
            fp_gamma=args.fp_gamma,
            fp_damping=args.fp_damping,
            beta=args.beta,
            lambda_cost=args.lambda_cost,
            lambda_flow=args.lambda_flow,
            lambda_conc=args.lambda_conc,
            flow_normalizer=args.flow_normalizer,
            lambda_align=args.lambda_align,
            lambda_ncc=args.lambda_ncc,
            ncc_p_weighting=args.ncc_p_weighting,
            ncc_residual=args.ncc_residual,
            lambda_resid=args.lambda_resid,
            ncc_detach_p=args.ncc_detach_p,
            decision_tight_mask=args.decision_tight_mask,
            align_support=args.align_support,
            tau_bellman=args.tau_bellman,
            K_bellman=args.K_bellman,
        )
        model = build_model(args.ablation, **build_kwargs).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        print(f'Training: {len(train_data)} | Test: {len(test_data)} '
              f'| ablation={args.ablation} | decouple_mode={args.decouple_mode}')

        t_start = time.time()
        for epoch in range(args.epochs):
            loss, terms = train_one_epoch(
                model, train_loader, optimizer, device,
                decouple_mode=args.decouple_mode, bf_tau=args.bf_tau,
                clip_grad=args.clip_grad,
            )
            if (epoch + 1) % max(1, args.epochs // 10) == 0 or epoch == 0:
                print(f'  Epoch {epoch+1:03d}/{args.epochs}: total={loss:.4f}  '
                      f"L_path={terms['loss_path']:.4f} "
                      f"(cost={terms['path_loss']:.4f} flow={terms['flow_penalty']:.4f} "
                      f"conc={terms['conc_penalty']:.4f})  "
                      f"L_align={terms['loss_align']:.4f} "
                      f"(value={terms['loss_value']:.4f} decision={terms['loss_decision']:.4f})  "
                      f"Phi_NCC={terms['loss_ncc']:.4f} "
                      f"(w={terms['loss_ncc_weighted']:.4f} resid={terms['loss_ncc_resid']:.4f})  "
                      f"r={terms['r_mean']:.4f}  eps_d={terms['eps_d']:.4f}")
        train_time = time.time() - t_start
        print(f'  Training time: {train_time:.1f}s')

        if args.save_model:
            ckpt_path = Path(args.output_csv).with_name(
                Path(args.output_csv).stem + f'_{gt}_model.pt')
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'state_dict': model.state_dict(),
                        'ablation': args.ablation,
                        'build_kwargs': build_kwargs,
                        'graph_type': gt,
                        'seed': args.seed,
                        'test_indices': test_indices}, ckpt_path)
            print(f'  Saved model to {ckpt_path}')

        print('  Decoding paths on the test split...')
        decode_start = time.time()
        test_records = evaluate(
            model, test_loader, device,
            bf_tau=args.bf_tau,
            num_samples=args.num_samples,
            decode_tau=args.decode_tau,
            seed=args.seed,
        )
        decode_time = time.time() - decode_start

        meta_rows = [test_meta.iloc[i].to_dict() for i in range(len(test_records))]
        summary = summarize(test_records, meta_rows)
        summary['graph_type'] = gt
        summary['train_time_s'] = train_time
        summary['decode_time_s'] = decode_time
        type_summaries[gt] = summary

        print(f'  Results for {gt}:')
        for k, v in summary.items():
            if isinstance(v, float):
                print(f'    {k}: {v:.4f}')
            else:
                print(f'    {k}: {v}')

        for i, r in enumerate(test_records):
            row = {'graph_type': gt, 'graph_idx': int(test_indices[i])}
            row.update(r)
            meta_row = test_meta.iloc[i]
            if 'espp_cost' in test_meta.columns:
                row['espp_cost'] = float(meta_row['espp_cost'])
            if 'solver_status' in test_meta.columns:
                row['solver_status'] = meta_row['solver_status']
            all_records.append(row)

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_records).to_csv(out_path, index=False)

    summary_df = pd.DataFrame.from_dict(type_summaries, orient='index')
    summary_path = out_path.with_name(out_path.stem + '_summary.csv')
    summary_df.to_csv(summary_path)
    print(f'\nSaved per-graph results to {out_path}')
    print(f'Saved per-type summary to  {summary_path}')


if __name__ == '__main__':
    main()
