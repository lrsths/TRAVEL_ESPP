# TRAVEL: datasets, training and inference

This package holds everything needed to train and run **TRAVEL**, the method of
*Unsupervised Learning for the Elementary Shortest Path Problem (AAAI-27)*:
- the code that builds every dataset we generated ourselves, and download locations for the public benchmarks;
- the model and its loss, and the training driver;
- inference: zero-shot deployment on new graphs with the sampling decoder;
- the 12 trained checkpoints the paper's tables were computed from, and the training set.

## Layout

| file | role | origin in the research repo (`ESPP/`) |
|---|---|---|
| `gnn_model_subgradient_revised.py` | model `ShortestPathGNN_edge_hop` and every loss term of Eq. (32); `build_model(ablation, ...)` | same file, verbatim |
| `ablation/message_passing_updated.py` | encoder layer `MultiHopEdgeGATConv_ordering` | same file, verbatim |
| `run_subgradient_gnn.py` | **training**: trains one model per graph type, saves the checkpoint (`--save-model`), decodes the held-out 20% | same file, verbatim |
| `run_transfer.py` | **deployment / inference**: loads checkpoints and decodes on any dataset, zero-shot | same file, verbatim (it now casts float64 inputs to float32 for the model; costs stay float64) |
| `decoding.py` | **decoder** `decode_sampled_path_improved`: sequential sampling over unvisited successors, best of N (Eq. 34, Prop. 3) | the one function the paper uses, copied verbatim out of `decoding.py` (that file also holds a dozen unused earlier decoders) |
| `decoding_v2.py` | optional decoder `decode_path_v2` (best-stop, cost-aware sampling, insertion, or-opt). **Not used in the paper.** | same file, verbatim |
| `sweep_decode_tau.py` | re-decode a checkpoint at several temperatures without retraining (how τ was chosen) | same file, verbatim |
| `create_transfer_dataset.py`, `utils/` | synthetic ER / BA / GRID instances + node/edge features | same files, verbatim (`utils/lp_solution.py`, which needs Gurobi and is unused, is left out) |
| `create_lib_dataset.py` | TSPLIB / CVRPLIB instances (kNN topology, same features); downloads the public instances | same file plus two flags: `--offline` (read only `--cache-dir`) and `--skip` (leave instances out) |
| `create_xml_dataset.py` | XML100-generator point sets → k-NN ESPP instances (n = 1000 / 2000 / 5000) | same file plus a clear error when the generator is missing |
| `build_cg_espp.py` | the 100 ESPPs on real column-generation duals, rebuilt from `data/cg_duals/` | new; the graph construction is copied from `harvest_cg_duals.py` |
| `example_own_graph.py` | deploy a checkpoint on a graph you build yourself | new |
| `scripts/train_paper.sh` | train the paper configuration (ER, BA × seeds 42/43/44) | new; same flags as `run_n100_fpiters.sh` / `run_n100_gamma_k.sh` at K = 1, γ = 0.8 |
| `scripts/make_data.sh` | rebuild every dataset ESPP-NNAA is trained or evaluated on | new |
| `scripts/deploy_paper.sh` | the deployment runs: synthetic size transfer, library transfer, XML100 k-NN, CG-dual | new |
| `checkpoints/synthetic_tables/` | `{ER,BA}_K1_s{42,43,44}_*_model.pt`, behind the synthetic size-transfer table | `data/n100_fpiters/` |
| `checkpoints/library_tables/` | `{ER,BA}_g0.8_K1_s{42,43,44}_*_model.pt`, behind the TSPLIB/CVRPLIB and training-family tables | `data/n100_gamma_k/` |
| `data/train_100_er_ba_200.{pt,csv}` | training set: 200 ER + 200 BA graphs, n = 100 | same |
| `data/cg_duals/` | the 5 CVRP instances and the 100 RMP duals behind the CG-dual ESPPs | new (extracted from the CG runs) |
| `third_party/xml100/generator.py` | the public XML100 generator. **Not shipped**: `scripts/make_data.sh` downloads and checksums it | — |
## The method in one paragraph

1. **Encoder.** A 3-layer multi-hop edge-GAT encoder (hidden width 64, 2 hops, edge MLP width 128, dropout 0.25)
   embeds the graph.
2. **Initial heads.** They predict potentials `d⁰(v)`, with `d(t) = 0` pinned, and edge logits `z⁰_uv`
   (Eqs. 20–21).
3. **Refinement.** One structural-consistency step (K = 1, Eq. 23):
   - a `p`-masked, discounted soft-Bellman sweep updates `d`: 3 inner sweeps, γ = 0.8, β = 30;
   - the edge MLP then updates the logits from the slack `r_uv` and a cycle-risk feature, with Mann damping 0.8.
4. **Output.** `p_uv = σ(z_uv)`.
5. **Training loss.** `path_only` keeps only
   `L_path = (1/|E|) Σ w_uv p_uv + 10 · flow penalty`. The flow penalty uses the `degree` normaliser.
   Equations, flags and normalisers are documented inline in `gnn_model_subgradient_revised.py`.
6. **Other terms.** `L_value`, `L_decision` and `Φ_NCC` are still in the code but switched off by
   `--ablation path_only`. That is the configuration the paper reports.
7. **Deployment.** One forward pass, then the decoder: each rollout walks from `s`, sampling among *unvisited*
   successors with probability ∝ `softmax(logit(p_uv)/τ)`. The best of `S` rollouts is returned (τ = 0.2,
   S = 200). Every returned path is elementary.

## Environment

The release was verified with:

- Python 3.10.18
- torch 2.7.0 (CUDA 12.8)
- torch_geometric 2.6.1
- torch_scatter 2.1.2
- networkx 3.3
- numpy 2.2.6
- scipy 1.15.3
- pandas 2.2.3
- tqdm 4.67.1

See `requirements.txt`.

- **GPU is optional.** Pass `--device cpu`, or `DEVICE=cpu` to the deploy script.
- **Memory.** The cycle-risk feature builds dense `|V|×|V|` matrices. Memory per graph grows as `|V|²`, which
  is about 1.6 GB at n = 10 000.
- **Dataset tools.** `scripts/make_data.sh` needs `curl` and `sha256sum`, and network access for the public
  instances and the XML100 generator.

## Datasets

### Generated by us (code shipped)

| dataset(s) | builder | what it is |
|---|---|---|
| `train_100_er_ba_200` | `create_transfer_dataset.py` | **training set**: 200 Erdős–Rényi + 200 Barabási–Albert graphs, n = 100, interior weights U[-1, 1], zero-weight `s → v → t` skeleton. Also shipped in `data/`. |
| `transfer_{100,200}_er_ba_grid`, `transfer_{500,1000}_er_ba` | `create_transfer_dataset.py` | synthetic size-transfer targets (same generator, seed 123) |
| `xml_test_n{1000,2000,5000}_k100` | `create_xml_dataset.py` | XML100-generator point sets, 50 per size, each with its own random depot position and customer layout (R / C / RC). Symmetric k-NN topology (k = 100), each arc's Euclidean length mapped affinely onto [-1, 1]. Generator seed = 1000·n + idx. |
| `xml_pilot_n{1000,2000,5000}_k{10,30,50,100}` | `create_xml_dataset.py` | the pilot used to choose k: 6 point sets per size, R / C / RC ×2, seed = 10 000 000 + 1000·n + idx. It is disjoint from the test sets; `--check-against` verifies that by hashing every point set. |
| `cg_espp_n1000_k100` | `build_cg_espp.py` | 100 ESPPs whose weights are real pricing reduced costs: 5 n = 1000 CVRP instances (XML100 generator, random depot / layout / demand type / route length) × 20 RMP duals evenly spaced over a column-generation run. `s → j`: d₀ⱼ − πⱼ, `i → j`: dᵢⱼ − πⱼ on k-NN arcs (k = 100), `i → t`: dᵢ₀; capacity dropped; weights divided by their max \|w\| (raw values in `rc_raw`). The duals and instances are shipped, so no CG has to be run; see the docstring of `build_cg_espp.py` for how they were harvested. |

All builders are seeded. `scripts/make_data.sh` reproduces the files graph for graph (see Verification for the
one exception, spectral-coordinate signs).

### Public benchmarks (download)

| benchmark | used for | where to get it |
|---|---|---|
| **TSPLIB** | `lib_tsplib_*`, `biglib_tsplib_*`: the instances with a `NODE_COORD_SECTION` listed in `create_lib_dataset.TSPLIB` | <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/>; the builder fetches `tsp/<name>.tsp.gz` from there |
| **CVRPLIB X set** (Uchoa et al. 2017) | `lib_cvrplib_*`, `biglib_cvrplib_*` (`create_lib_dataset.CVRPLIB`) | <https://galgos.inf.puc-rio.br/cvrplib/>; the builder fetches them from the mirror <https://github.com/PyVRP/Instances> (`CVRP/<name>.vrp`), which carries the X set with the same headers and coordinates |
| **CVRPLIB XXL** (Arnold, Gendreau & Sørensen 2019): Leuven1, Leuven2 | `biglib_cvrplib_*` | CVRPLIB as above; mirror path `CVRP/XXL/<name>.vrp` |
| **XML100 instance generator** (Queiroga et al. 2022) | point sets of `xml_*` and of the 5 CVRP instances in `data/cg_duals/vrp/` | <https://galgos.inf.puc-rio.br/cvrplib/en/cvrp/xml100>, file <https://galgos.inf.puc-rio.br/cvrplib/uploads/files/xml100/generator.py>, SHA-256 `460c9913057328b6f24ae523998cb0731fbf61304c8ce01c09ec0fb7fcb3c827`. Place it at `third_party/xml100/generator.py`; `make_data.sh` downloads and checks it. Only node coordinates are used. |

**Offline use.** Put the files at:
- `data/lib_cache/tsplib/<name>.tsp.gz`;
- `data/lib_cache/cvrplib/<name>.vrp`;
- `third_party/xml100/generator.py`.

Then pass `--offline` to `create_lib_dataset.py`. Without it, missing files are downloaded into the same cache.

## Quick start

```bash
# 1) build the target sets
bash scripts/make_data.sh                       # train, synthetic, library, xml, cg
SETS="synthetic cg" bash scripts/make_data.sh   # or any subset; xml_pilot is opt-in

# 2) inference with the shipped checkpoints
bash scripts/deploy_paper.sh                    # writes runs/deploy/*.csv and prints per-size means
TARGETS="cg" bash scripts/deploy_paper.sh       # one target group only

# 3) train the paper configuration (~1 min per model on one GPU, 6 models)
bash scripts/train_paper.sh                     # writes runs/train/<GT>_K1_s<seed>_<GT>_model.pt
SYN_CKPTS=runs/train LIB_CKPTS=runs/train bash scripts/deploy_paper.sh   # deploy your own models

# 4) choose the decoder temperature on the training family's held-out split
python sweep_decode_tau.py runs/train/ER_K1_s42_ER_model.pt --input-pt data/train_100_er_ba_200.pt \
    --taus 0.05 0.1 0.2 0.5 1.0 --out-csv runs/tau_sweep.csv

# 5) your own graph
python example_own_graph.py
```

The scripts take environment overrides:

- `PY`: the Python interpreter.
- `GPUS=cuda:0,cuda:1`: ER and BA training run in parallel, one per device.
- `DEVICE`, `SEEDS`, `EPOCHS`, `OUTDIR`, `TARGETS`, `SETS`, `WORKERS`.

## Training

### Training output

`run_subgradient_gnn.py` prints one line per epoch with every term of Eq. (32). For `path_only`, only `L_path`
(cost + flow) is non-zero.

After training it decodes the held-out 20% of the family and writes:

- `<OUTDIR>/<tag>.csv`, one row per graph;
- `<tag>_summary.csv`;
- the checkpoint, a dict with:
  - `state_dict`;
  - `ablation`;
  - `build_kwargs`, everything needed to rebuild the model with `build_model`;
  - `graph_type`;
  - `seed`;
  - `test_indices`.

When you call the raw script directly, override four of its defaults:

- `--input-pt` / `--metadata-csv` point to a 50-node set that is not shipped. Use `data/train_100_er_ba_200.{pt,csv}`.
- `--ablation full` and `--num-fixedpoint-iters 3`. The paper uses `path_only` and 1.
- `--decode-tau 1.0`. The paper uses 0.2.
- `--device cuda:1`.

`scripts/train_paper.sh` sets all of them.

## Inference

`scripts/deploy_paper.sh` target groups:

| target | checkpoints | targets | decoder |
|---|---|---|---|
| `synthetic` | `synthetic_tables`, ER on ER (`--match-type`) | `transfer_{100,200,500,1000}`, 12 graphs per size | τ = 0.2, S = 200 |
| `library` | `library_tables`, ER and BA | every TSPLIB / CVRPLIB set | τ = 0.2, S = 200 (S = 50 on `biglib_*`) |
| `xml` | `library_tables`, all six | `xml_test_n{1000,2000,5000}_k100` | τ = 0.2, S = 50 |
| `cg` | `library_tables`, all six | `cg_espp_n1000_k100` | τ = 0.2, S = 50 |

### Deployment output

`run_transfer.py ckpt1.pt [ckpt2.pt ...] --targets a.pt [b.pt ...]` writes one row per (checkpoint, graph) with:

- `cost`, `path_len`;
- `forward_s`, `decode_s`.

It also prints the mean over graphs and the std over seeds.

Useful flags:

- `--match-type` scores a checkpoint only on graphs of its own family.
- `--limit` caps the number of graphs per (target, type).
- `--uniform-control` adds a uniform-sampling floor.

### Your own instances

A graph is valid model input when it follows the training convention:

- nodes `0..n-1`;
- source `0` (no in-arcs) and sink `1` (no out-arcs);
- a skeleton `0 → v → 1` for every other node `v`. Its arcs carry weight 0 on the synthetic and library sets
  and depot reduced costs on the CG-dual set; the model accepts either;
- arc attribute `weight`, roughly in `[-1, 1]` (scale it if it is not: the optimal path is unchanged);
- node attribute `pos` in `[0, 5]²`.

The features are computed by `assign_node_features_directed`, `add_spectral_features_directed(k=4)` and
`add_spectral_distance_as_edge_attr`. `graph_to_data` packs them into a PyG `Data` with these fields:

- `node_attr` (19 = 16 degree/weight statistics + 3 spectral coordinates);
- `edge_attr` (weight, spectral-distance flag);
- `pos`, `spec`, `raw_weight`, `source`, `sink`.

`example_own_graph.py` runs all four steps end to end.

To use the optional decoder, swap the import:

```python
from decoding_v2 import decode_path_v2   # same signature as decode_sampled_path_improved
```

|
## Things to know

- **GPU inference is not bit-reproducible, and at large n single graphs move a lot.**
  - `torch_scatter` sums with atomics, so p changes in the last bits from run to run.
  - The decoder seed is fixed, but a 5 000-step rollout diverges after one flipped choice.
  - Re-running the same checkpoint on the same n = 5 000 file changed 35 of 50 per-graph costs, by up to 46%.
  - The 50-graph mean moved by 0.7%.
  - Compare means over many graphs, not single graphs.
- **Spectral coordinates are defined up to sign.**
  - `add_spectral_features_directed` calls ARPACK without a fixed start vector.
  - Its eigenvectors' sign, and the basis of near-degenerate ones, therefore depend on which worker process built a graph.
  - `create_xml_dataset.py` builds in parallel, so regenerated XML sets match the originals in everything but these 3 coordinates.
  - The effect on results is within the run-to-run noise above.
  - `build_cg_espp.py` builds sequentially and reproduces its set exactly.
- **Two checkpoint sets.** The paper used two independently trained sets of the same configuration:
  - `n100_fpiters` (here `checkpoints/synthetic_tables`) for the synthetic size-transfer table;
  - `n100_gamma_k` (here `checkpoints/library_tables`) for the library, training-family, XML and CG-dual tables.

  GPU training is not bit-reproducible, so the two sets' weights differ.
- **Sample budget.** S = 200 up to n ≈ 1000 on the synthetic and library sets, S = 50 on the larger library
  buckets and on the XML and CG-dual sets. The deploy script does the same.
- **The CG-dual set.**
  - Its duals come from a time-capped heuristic pricer. The last stages are the tail of that run, not a certified
    LP optimum.
  - Arcs at s and t are not 0.
  - The decoder temperature τ = 0.2 was chosen on the synthetic family, and we keep it everywhere. On this set a
    lower τ decodes better (measured on the set itself, so not a tuned setting).
