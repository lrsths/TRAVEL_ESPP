import torch
import torch.nn.functional as F
from torch.nn import LayerNorm, Linear, ReLU, Sequential
from torch_geometric.nn import BatchNorm as BN
from torch_geometric.nn import GATConv
from torch_geometric.utils import softmax
from torch_scatter import scatter, scatter_add, scatter_logsumexp, scatter_max, scatter_min
from ablation.message_passing_updated import MultiHopEdgeGATConv_ordering

try:
    from qpth.qp import QPFunction

    HAS_QPTH = True
except ImportError:
    HAS_QPTH = False

from torch_geometric.utils import to_dense_adj

# torch.autograd.set_detect_anomaly(True)
# beta>>> the greater the sharper; 0.3>>>> the smaller the sharper
# `beta` and `lmda` below configure the *refinement* operator (Eq. 23), which is
# architecture. The *loss* uses the paper's plain soft Bellman operator (Eq. 16)
# with temperature `tau_bellman` and no discount.

# The training objective is Eq. (32):
#
#   L = L_path + lambda_align * (L_value + L_decision) + lambda_NCC * Phi_NCC
#
# Ablations switch off one component at a time.
ABLATIONS = {
    "full":        dict(flow=True,  value=True,  decision=True,  ncc=True),
    "no_flow":     dict(flow=False, value=True,  decision=True,  ncc=True),
    "no_value":    dict(flow=True,  value=False, decision=True,  ncc=True),
    "no_decision": dict(flow=True,  value=True,  decision=False, ncc=True),
    "no_align":    dict(flow=True,  value=False, decision=False, ncc=True),
    "no_ncc":      dict(flow=True,  value=True,  decision=True,  ncc=False),
    "path_only":   dict(flow=True,  value=False, decision=False, ncc=False),
    # Only the linear cost term of Eq. (26). The flow penalty is inert at the
    # `degree` normaliser (the trivial p == 0 costs ~2e-6) and the decoder never
    # reads p globally anyway, so this is `path_only` with the dead weight gone:
    #     L = (1/|E|) sum_uv w_uv p_uv
    "cost_only":   dict(flow=False, value=False, decision=False, ncc=False),
}


def split_params(model):
    p_params, d_params, shared_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        # p-branch: edge probability/policy
        if name.startswith("edge_mlp") or name.startswith("lin_prob") or name.startswith("out_prob"):
            p_params.append(p)

        # d-branch: node value
        elif name.startswith("lin_val") or name.startswith("out_val") or name.startswith("node_score_mlp"):
            d_params.append(p)

        # shared trunk
        else:
            shared_params.append(p)

    return p_params, d_params, shared_params


# original: 10; 150; 10; 50; 10; 10
class ShortestPathGNN_edge_hop(torch.nn.Module):
    def __init__(self, num_layers, in_dim, hidden1, hidden2, *,
                 edge_in_dim=2, edge_hidden_dim=128, pos_dim=2,
                 dropout=0.25, lbd_penalty=1.0, rho=0.1,
                 K_internal=2, checkpoint=False, lambda_entropy=0.5, temperature=1.0, clip_grad=1.0,
                 # --- loss components, Eq. (32) ---
                 use_flow: bool = True,
                 use_value: bool = True,
                 use_decision: bool = True,
                 use_ncc: bool = True,
                 # --- the two halves of the refinement of Eqs. (20)-(23) ---
                 # Each fixed-point iteration alternates p -> d (a masked
                 # soft-Bellman sweep that refines the potentials) and d -> p
                 # (an edge update fed by the slack r_uv and a cycle-risk
                 # feature). These flags switch off one half at a time, so the
                 # contribution of each can be attributed separately instead of
                 # only through num_fixedpoint_iters = 0, which removes both.
                 refine_bellman: bool = True,
                 refine_cycle: bool = True,
                 # "espp" = the multi-hop encoder of Sec. 4; "gat" = the plain
                 # GAT stack the heatmap baselines use. Only the encoder changes:
                 # the potential head, the edge head, the refinement loop and
                 # every term of Eq. (32) are shared, so a gat/espp pair differs
                 # in the backbone alone. Pairing backbone="gat" with
                 # num_fixedpoint_iters = 0 gives a model that can only receive
                 # Bellman and cycle information through the loss.
                 backbone: str = "espp",
                 lambda_cost: float = 1.0,     # weight on the cost term of L_path, Eq. (26)
                 lambda_flow: float = 10.0,    # inside L_path, Eq. (26)
                 lambda_conc: float = 0.0,     # per-node concentration pressure (off by default)
                 flow_normalizer: str = "degree",  # "nodes" (Eq. 26) | "edges" (x |V|/|E|) | "degree"
                 lambda_align: float = 1.0,    # weight on L_value + L_decision, Eq. (32)
                 lambda_ncc: float = 1.0,      # weight on Phi_NCC, Eq. (32)
                 ncc_p_weighting: str = "raw",  # "raw" = Eq. (11) verbatim | "normalized"
                 ncc_residual: str = "r",      # "r" = Eq. (10) | "delta" = Bellman slack, Eq. (18)
                 lambda_resid: float = 0.0,    # unweighted mean(r) inside the NCC group (off by default)
                 ncc_detach_p: bool = False,   # treat Phi_NCC as a penalty on d only
                 decision_tight_mask: bool = False,  # restrict q of Eq. (29) to r == 0 edges
                 align_support: bool = False,  # take the L_align Bellman min over supp(p) only
                 tau_bellman: float = 0.2,     # tau of the soft Bellman operator, Eq. (16)
                 K_bellman: int = 3,           # number of soft Bellman updates, Eq. (27)
                 # --- structural consistency refinement, Eqs. (20)-(23) ---
                 use_init_heads: bool = True,  # seed refinement with Eq. (20)/(21) heads
                 num_fixedpoint_iters: int = 4,
                 num_inner_iters: int = 3,
                 lmda: float = 0.8,
                 # `lmda` historically set two unrelated things at once: the
                 # discount inside the inner Bellman sweep (which is what makes
                 # the sweep a contraction when a negative cycle is present) and
                 # the Mann damping on the outer logit update. These split them.
                 # Both default to `lmda`, so old checkpoints rebuild unchanged.
                 fp_gamma: float | None = None,    # discount of Eq. (23)
                 fp_damping: float | None = None,  # outer relaxation factor
                 beta: float = 30.0,
                 ):
        super().__init__()
        self.lbd_penalty = lbd_penalty
        self.lambda_entropy = lambda_entropy
        #
        self.node_proj = Linear(in_dim, hidden2)
        self.bn_first = BN(hidden2)
        self.rank_mask = None  # used for topological ordering, None as initial value
        self.clip_grad = clip_grad

        self.use_init_heads = use_init_heads
        self.num_fixedpoint_iters = num_fixedpoint_iters
        self.num_inner_iters = num_inner_iters
        self.lmda = lmda
        self.fp_gamma = lmda if fp_gamma is None else fp_gamma
        self.fp_damping = lmda if fp_damping is None else fp_damping
        self.beta = beta

        if flow_normalizer not in ("nodes", "edges", "degree", "degree_st"):
            raise ValueError(f"unknown flow_normalizer {flow_normalizer!r}")
        self.flow_normalizer = flow_normalizer
        if ncc_p_weighting not in ("normalized", "raw"):
            raise ValueError(f"unknown ncc_p_weighting {ncc_p_weighting!r}")
        self.ncc_p_weighting = ncc_p_weighting
        if ncc_residual not in ("r", "delta"):
            raise ValueError(f"unknown ncc_residual {ncc_residual!r}")
        self.ncc_residual = ncc_residual
        self.lambda_resid = lambda_resid
        self.ncc_detach_p = ncc_detach_p
        self.decision_tight_mask = decision_tight_mask
        self.align_support = align_support
        self.lambda_cost = lambda_cost
        self.lambda_flow = lambda_flow
        self.lambda_conc = lambda_conc
        self.lambda_align = lambda_align
        self.lambda_ncc = lambda_ncc
        self.tau_bellman = tau_bellman
        self.K_bellman = K_bellman

        if backbone not in ("espp", "gat"):
            raise ValueError(f"unknown backbone {backbone!r}")
        self.backbone = backbone
        if backbone == "gat":
            # Same stack as ErdosEdgeHeatmap: GATConv with 4 averaged heads, an
            # edge channel lifted from the raw weight, LayerNorm residuals.
            # Width is hidden2 so every head downstream keeps its input size.
            self.gat_edge_lift = Linear(1, hidden2)
            self.gat_convs = torch.nn.ModuleList([
                GATConv(hidden2, hidden2, heads=4, concat=False, edge_dim=hidden2)
                for _ in range(num_layers)])
            self.gat_norms = torch.nn.ModuleList(
                [LayerNorm(hidden2) for _ in range(num_layers)])
            self.gat_dropout = dropout

        # Only the encoder actually in use is built, so a `gat` checkpoint does
        # not carry dead multi-hop weights and its parameter count is honest.
        self.convs = torch.nn.ModuleList([
            MultiHopEdgeGATConv_ordering(hidden2, edge_in_dim, K=K_internal,
                                         edge_hidden_dim=edge_hidden_dim,
                                         pos_dim=pos_dim,
                                         dropout=dropout,
                                         valid_hops=(1, 2, 3),
                                         checkpoint=checkpoint, topological_mask=self.rank_mask)
            for _ in range(num_layers)
        ] if backbone == "espp" else [])
        self.bns = torch.nn.ModuleList(
            [BN(hidden2) for _ in range(num_layers)] if backbone == "espp" else [])

        self.test1 = Linear(hidden2, hidden2)
        self.test2 = Linear(hidden2, hidden2)

        self.lin_prob = Linear(hidden2, hidden1)
        self.out_prob = Linear(hidden1, 1)
        self.lin_val = Linear(hidden2, hidden1)
        self.out_val = Linear(hidden1, 1)
        # new
        self.node_score_mlp = Sequential(
            Linear(hidden2, hidden1),
            ReLU(),
            Linear(hidden1, 1)
        )

        self.temperature = temperature
        torch.nn.init.zeros_(self.out_prob.bias)
        # previous 2
        self.edge_mlp = Sequential(
            Linear(2 * hidden2 + edge_in_dim + 3, edge_hidden_dim),
            ReLU(),
            Linear(edge_hidden_dim, 1)
        )

        self.edge_mlp_b = Sequential(
            Linear(2 * hidden2 + edge_in_dim + 1, edge_hidden_dim),
            ReLU(),
            Linear(edge_hidden_dim, 1)
        )

        # which loss components are active
        self.use_flow = use_flow
        self.use_value = use_value
        self.use_decision = use_decision
        self.use_ncc = use_ncc
        self.refine_bellman = refine_bellman
        self.refine_cycle = refine_cycle

    def forward(self, data, decouple_mode="joint", p_mix_alpha=0.5, bf_tau=0.2, num_fixedpoint_iters=4):
        node_attr, pos, edge_index, edge_attr, batch, spec = data.node_attr, data.pos, data.edge_index, data.edge_attr, data.batch, data.spec

        num_nodes, num_graphs = node_attr.size(0), batch.max().item() + 1

        x = F.relu(self.bn_first(self.node_proj(node_attr)))

        if self.backbone == "gat":
            # `edge_attr` is left as the dataset's own edge features, which is
            # what the ESPP encoder's convs would otherwise have rewritten; the
            # width is the same either way, so the heads below are unchanged.
            edge_msg = self.gat_edge_lift(data.raw_weight.unsqueeze(-1))
            for conv, norm in zip(self.gat_convs, self.gat_norms):
                x_res = x
                x = conv(x, edge_index, edge_attr=edge_msg)
                x = norm(x + x_res)
                x = F.relu(x)
                x = F.dropout(x, p=self.gat_dropout, training=self.training)
        else:
            for conv, bn in zip(self.convs, self.bns):
                x_res = x
                x, edge_attr, node_scores, node_values = conv(x, pos, edge_index, edge_attr, topological_mask=None,
                                                              spec=spec)
                x = bn(x)
                x = F.relu(x + x_res)

        w_orig = data.raw_weight  # [E]
        b = torch.zeros(num_nodes, device=x.device)
        is_sink = torch.zeros(num_nodes, dtype=torch.bool, device=x.device)
        for g in range(num_graphs):
            nodes = (batch == g).nonzero(as_tuple=True)[0]
            b[nodes[data.source[g]]] = 1.0
            b[nodes[data.sink[g]]] = -1.0
            is_sink[nodes[data.sink[g]]] = True

        # Section 3: t is a sink -- d(t) = 0 and its outgoing edges are removed.
        active_edge = ~is_sink[edge_index[0]]

        x_src, x_dst = x[edge_index[0]], x[edge_index[1]]

        # ------------------------------------------------------------------
        # Initial edge predictions and node potentials, Eqs. (20)-(22).
        # These seed the structural-consistency refinement below. Seeding them
        # with zeros instead leaves d_theta a deterministic function of
        # (G, w, p): the node head gets no gradient at all, so neither
        # L_value nor Phi_NCC can move the potentials and eps_d never falls.
        # ------------------------------------------------------------------
        if self.use_init_heads:
            # Eq. (20): d^(0)(v) = MLP_d(h_v), with d^(0)(t) = 0
            node_values = self.out_val(F.relu(self.lin_val(x))).squeeze(-1)
            node_values = node_values.masked_fill(is_sink, 0.0)
            # Eq. (21): z^(0)_uv = MLP_p(h_u || e_uv || h_v)
            edge_logits = self.edge_mlp_b(
                torch.cat([x_src, edge_attr, x_dst,
                           node_values[edge_index[1]].unsqueeze(-1)], dim=-1)
            ).squeeze(-1)
        else:  # legacy behaviour: start the refinement from zeros
            edge_logits = torch.zeros(edge_index.size(1), device=x.device)
            node_values = torch.zeros(num_nodes, device=x.device)

        from_val = node_values[edge_index[0]]
        to_val = node_values[edge_index[1]]

        for fp_iter in range(self.num_fixedpoint_iters):
            # step 1: get d from p
            node_values_input = node_values
            edge_logits_input = edge_logits
            # Compute edge probabilities from current logits
            edge_probs = torch.sigmoid(edge_logits_input)
            if self.refine_bellman:
                # Use edge_probs as mask for inner iterations
                node_values_new = differentiable_bellman_softmin_with_mask(
                    edge_index,
                    w_orig,
                    node_values_input,
                    edge_mask=edge_probs,  # Use edge probabilities as mask
                    beta=self.beta,
                    num_iters=self.num_inner_iters,
                    lmda=self.fp_gamma,
                    active_edge=active_edge,
                    sink_mask=is_sink,
                )
                node_values = node_values_new
            # else: the potentials stay at the encoder's estimate, so the edge
            # update still sees a slack and a cycle feature, just ones that are
            # never refined by a Bellman sweep

            r_ij = w_orig + to_val - from_val

            src = edge_index[0]
            dst = edge_index[1]
            from_val = node_values[src]
            to_val = node_values[dst]
            if self.refine_cycle:
                # map slack to a positive "cycle-risk weight": negative slack -> large weight
                tau_w = bf_tau  # or a separate hyperparam
                alpha_w = 0.2
                exp_clip = 5.0
                W_weights = alpha_w * torch.exp(torch.clamp(-r_ij / tau_w, min=-exp_clip, max=exp_clip))
                # dense W
                W_dense = to_dense_adj(edge_index, edge_attr=W_weights, max_num_nodes=num_nodes)[0]
                # stabilize so powers behave (sub-stochastic): max row-sum <= rho_target
                rho_target = 0.9
                eps = 1e-12
                row_sum_max = W_dense.sum(dim=1).max()
                scale = torch.clamp(rho_target / (row_sum_max + eps), max=1.0)
                W_dense = scale * W_dense
                # cycle feature: (I + W^T + (W^2)^T + ... + (W^{K-1})^T)_{src,dst}
                K = 6
                I = torch.eye(num_nodes, device=W_dense.device, dtype=W_dense.dtype)
                grad_total = I.clone()
                W_pow = I.clone()
                for _ in range(1, K):
                    W_pow = W_pow @ W_dense
                    grad_total = grad_total + W_pow.t()

                cycle_feat = grad_total[src, dst].unsqueeze(-1)  # [E,1]
            else:
                # zeroed rather than dropped, so the edge MLP keeps exactly the
                # same input width and parameter count as the full model
                cycle_feat = torch.zeros(edge_index.size(1), 1, device=x.device,
                                         dtype=w_orig.dtype)

            # prepare features for your edge MLP
            from_val_ = from_val.unsqueeze(-1)
            to_val_ = to_val.unsqueeze(-1)
            r_ij_ = r_ij.unsqueeze(-1)
            # cycle feat
            edge_repr = torch.cat([x_src, edge_attr, x_dst, to_val_, r_ij_, cycle_feat], dim=-1)

            new_logits = self.edge_mlp(edge_repr).squeeze(-1)
            edge_logits = self.fp_damping * new_logits + (1 - self.fp_damping) * edge_logits_input

        edge_probs = torch.sigmoid(edge_logits)
        edge_probs_raw = edge_probs

        # Refined outputs of Eq. (24). d(t) = 0 is pinned throughout.
        edge_probs_raw = torch.sigmoid(edge_logits)
        d_theta = node_values.masked_fill(is_sink, 0.0)

        # decouple_mode selects which representation receives gradient.
        if decouple_mode == "train_d":        # only the node potentials train
            p_theta = edge_probs_raw.detach()
            d_used = d_theta
        elif decouple_mode == "train_p":      # only the edge predictions train
            p_theta = edge_probs_raw
            d_used = d_theta.detach()
        else:                                 # "joint"
            p_theta = edge_probs_raw
            d_used = d_theta
        edge_probs_eff = p_theta

        # ------------------------------------------------------------------
        # Restrict to the active edge set: t's outgoing edges are removed.
        # ------------------------------------------------------------------
        a_src = edge_index[0][active_edge]
        a_dst = edge_index[1][active_edge]
        a_w = w_orig[active_edge]
        a_p = p_theta[active_edge]
        a_graph = batch[a_src]

        ones_n = torch.ones(num_nodes, device=x.device)
        # per-graph |V|, |E| and |V| - 1 for the normalisations in the paper
        n_nodes_g = scatter_add(ones_n, batch, dim=0, dim_size=num_graphs).clamp_min(1.0)
        n_edges_g = scatter_add(torch.ones_like(a_w), a_graph, dim=0, dim_size=num_graphs).clamp_min(1.0)
        n_inner_g = (n_nodes_g - 1.0).clamp_min(1.0)
        has_out = scatter_add(torch.ones_like(a_w), a_src, dim=0, dim_size=num_nodes) > 0

        # ------------------------------------------------------------------
        # L_path, Eq. (26)
        # ------------------------------------------------------------------
        cost_g = scatter_add(a_w * a_p, a_graph, dim=0, dim_size=num_graphs) / n_edges_g

        flow_out = scatter_add(a_p, a_src, dim=0, dim_size=num_nodes)
        flow_in = scatter_add(a_p, a_dst, dim=0, dim_size=num_nodes)
        imbalance = flow_out - flow_in - b                                    # g_theta(u) - b_u, Eq. (25)

        # Choice of normaliser for the flow term. Eq. (26) divides by |V|, but
        # every generator wires s to all middle nodes and all middle nodes to t
        # (utils/create_graph.py), so deg(s) = deg(t) = |V| - 2 by construction.
        # Those two hubs contribute O(|V|^2) to the sum, leaving an O(|V|)
        # residue after the 1/|V|: lambda_flow then means different things at
        # different graph sizes. See the README for measured magnitudes.
        if self.flow_normalizer == "edges":
            # Eq. (26) scaled by |V|/|E|. Cancels the hub growth whenever
            # |E| ~ |V|^2 (ER / BA); only partially on sparse families (GRID).
            flow_g = scatter_add(imbalance ** 2, batch, dim=0, dim_size=num_graphs) / n_edges_g
        elif self.flow_normalizer in ("degree", "degree_st"):
            # Scale each node's imbalance by its own degree, so the hub terms are
            # O(1) instead of O(|V|). Size- and topology-stable, further from Eq. (26).
            deg = (scatter_add(torch.ones_like(a_w), a_src, dim=0, dim_size=num_nodes)
                   + scatter_add(torch.ones_like(a_w), a_dst, dim=0, dim_size=num_nodes))
            if self.flow_normalizer == "degree_st":
                # s and t are the only nodes whose b_u is non-zero, i.e. the only
                # two that assert "a path must exist at all". Dividing them by
                # deg = O(|V|) makes p == 0 -- conservative at every interior node
                # -- cost only lambda_flow * 2/(|V| deg^2) ~ 2e-6, so the collapse
                # is essentially free. Leave those two un-discounted: the trivial
                # solution then costs lambda_flow * 2/|V|, which is O(1) against
                # L_align. Interior nodes keep the degree scaling, so this is
                # still size-stable, unlike plain "nodes".
                deg = deg.masked_fill(b != 0, 1.0)
            scaled = imbalance / deg.clamp_min(1.0)
            flow_g = scatter_add(scaled ** 2, batch, dim=0, dim_size=num_graphs) / n_nodes_g
        else:  # "nodes" -- Eq. (26) exactly as written
            flow_g = scatter_add(imbalance ** 2, batch, dim=0, dim_size=num_graphs) / n_nodes_g

        # Eq. (26) divides the cost by |E| and the flow penalty by |V|, so the cost
        # term starts out |E|/|V| ~ 31x weaker on these graphs (x lambda_flow, ~314x
        # in total). Once the flow constraint actually binds, the cheapest valid
        # s-t flow is a SHORT path, while the good ESPP solutions here are long
        # (~95 hops) chains of negative edges -- and the cost term is too weak to
        # prefer them. lambda_cost restores the balance; lambda_cost = |E|/|V|
        # is equivalent to normalising the cost by |V| as well.
        # Concentration / integrality pressure. Flow conservation is a *linear*
        # constraint: a unit s-t flow of mass |pi| is satisfied identically by one
        # integral path (p = 1 on |pi| edges) and by a diffuse fractional flow over
        # thousands of edges, and the fractional interior of that polytope is far
        # larger than its integral vertices -- so raising lambda_flow spreads p out
        # rather than concentrating it (measured: p_max 0.79 -> 0.16 as
        # lambda_flow 10 -> 300). This term supplies the missing pressure.
        #
        #   sum_u [ 1 - sum_v p~_uv^2 ],   p~ = p renormalised over u's out-edges
        #
        # 1 - sum_v p~^2 is 0 when p~ is one-hot and 1 - 1/|N+(u)| when uniform, so
        # it is exactly (1 - 1/effective support). p is NOT detached here: acting on
        # p is the whole point. Note it also opposes uniform collapse, which sends
        # p~ to uniform and the term to its maximum.
        p_norm = normalize_outgoing(a_p, torch.stack([a_src, a_dst]), num_nodes=num_nodes)
        collision = scatter_add(p_norm ** 2, a_src, dim=0, dim_size=num_nodes)
        n_out = scatter_add(torch.ones_like(a_w), a_src, dim=0, dim_size=num_nodes)
        conc_node = (1.0 - collision) * ((n_out > 1) & ~is_sink).to(a_p.dtype)
        conc_g = scatter_add(conc_node, batch, dim=0, dim_size=num_graphs) / n_inner_g

        lambda_flow = self.lambda_flow if self.use_flow else 0.0
        loss_path_g = (self.lambda_cost * cost_g
                       + lambda_flow * flow_g
                       + self.lambda_conc * conc_g)

        # ------------------------------------------------------------------
        # L_align = L_value + L_decision, Eq. (31)
        # ------------------------------------------------------------------
        # K soft Bellman updates, Eq. (27), starting from the refined potential.
        d_first = None
        # Optionally take the Bellman min over the support of p rather than over
        # every successor. Eqs. (27)-(30) as written ask for
        # d_u = min over ALL v of (w_uv + d_v), i.e. the shortest-*walk*
        # potential -- which does not exist once the graph has a negative cycle,
        # and is not the ESPP optimum even when it does. Restricting the min to
        # p's support matches the scope Phi_NCC already uses, and makes the
        # path-consistent potential d_path (d(v) = suffix cost to t along the
        # chosen path) a feasible target: at p = 1[optimal path], each node has
        # one support edge, so the restricted min is exactly w_uv* + d_v*.
        # p is detached, so this defines a *scope*, not a gradient path.
        align_mask = None
        if self.align_support:
            align_mask = normalize_outgoing(
                a_p.detach(), torch.stack([a_src, a_dst]), num_nodes=num_nodes)

        d_iter = d_used
        for k in range(self.K_bellman):
            d_iter = soft_bellman_update(
                d_iter, edge_index, w_orig, self.tau_bellman,
                num_nodes=num_nodes, active_edge=active_edge, sink_mask=is_sink,
                edge_mask=align_mask)
            if k == 0:
                d_first = d_iter

        # L_value, Eq. (28): squared gap to the first soft Bellman update, over u != t.
        value_sq = ((d_used - d_first) ** 2).masked_fill(is_sink, 0.0)
        value_g = scatter_add(value_sq, batch, dim=0, dim_size=num_graphs) / n_inner_g

        # L_decision, Eq. (30): cosine alignment against the Bellman-induced
        # successor distribution q of Eq. (29). q is a *target*, so it is detached.
        with torch.no_grad():
            q_logits = -(a_w + d_iter[a_dst]) / self.tau_bellman
            if self.decision_tight_mask:
                # Restrict q to the edges Phi_NCC does not penalise, so the two
                # terms stop fighting over the same edges. A node with no tight
                # outgoing edge keeps its full distribution (else softmax -> NaN).
                tight = (d_used[a_src] - a_w - d_used[a_dst]) <= 1e-9
                n_tight = scatter_add(tight.to(q_logits.dtype), a_src,
                                      dim=0, dim_size=num_nodes)
                keep = tight | (n_tight[a_src] == 0)
                q_logits = q_logits.masked_fill(~keep, float('-inf'))
            q = softmax(q_logits, a_src, num_nodes=num_nodes)
        decision_node = cosine_alignment_per_node(a_p, q, a_src, num_nodes)
        decision_node = decision_node * (has_out & ~is_sink).to(decision_node.dtype)
        decision_g = scatter_add(decision_node, batch, dim=0, dim_size=num_graphs) / n_inner_g

        value_g = value_g if self.use_value else torch.zeros_like(value_g)
        decision_g = decision_g if self.use_decision else torch.zeros_like(decision_g)
        loss_align_g = value_g + decision_g

        # ------------------------------------------------------------------
        # Phi_NCC, Eq. (11): positive Bellman violations r_uv, Eq. (10)
        # ------------------------------------------------------------------
        if self.ncc_residual == "delta":
            # Eq. (10)'s r_uv = [d_u - w_uv - d_v]_+ is *decreasing* in w_uv, so
            # dPhi/dp_uv = r_uv/|E| pushes hardest on exactly the cheapest edges
            # -- the ones the cost term of Eq. (26), L_decision's target q, and
            # the optimum itself all want high. Measured: corr(p, r) = +0.87,
            # and q's favourite edge sits at the 98th percentile of r.
            #
            # The Bellman slack of Eq. (18), delta_uv = w_uv + d_v - T(d)(u),
            # has the same zero set (both vanish on the optimal path under the
            # path-consistent potential d_path) but is *increasing* in w_uv, so
            # it pushes p toward cheap edges instead of away from them. It is
            # also the quantity Eq. (19)'s eps_p maximises, i.e. the dominant
            # term of the Theorem 1 bound, so penalising it tightens the
            # certificate directly. On the argmin edge it is exactly zero, which
            # is the same edge argmax q selects -- the two terms now agree.
            T_d = hard_bellman_update(
                d_used, edge_index, w_orig,
                num_nodes=num_nodes, active_edge=active_edge, sink_mask=is_sink)
            r_uv = F.relu(a_w + d_used[a_dst] - T_d[a_src])
        else:  # "r" -- Eq. (10) exactly as written
            r_uv = F.relu(d_used[a_src] - a_w - d_used[a_dst])

        # dPhi/dp_uv = r_uv/|E| >= 0, so p -> 0 minimises Phi without touching the
        # violations at all. Detaching p keeps the p-weighting (Phi still focuses
        # on the edges the model endorses) while making Phi a penalty on d alone.
        p_ncc_w = a_p.detach() if self.ncc_detach_p else a_p

        if self.ncc_p_weighting == "normalized":
            # Eq. (11) weights by the raw p_uv. But dPhi/dp_uv = r_uv/|E| >= 0,
            # so the cheapest way to minimise it is p -> 0 -- and dPhi/dd_u is
            # itself p-weighted, so once p collapses the gradient reaching the
            # potentials vanishes and the violations r are never reduced.
            # Normalising p over each node's outgoing edges makes Phi invariant
            # to the scale of p, closing that escape, and matches the
            # distribution the decoder actually samples from (Eq. 34).
            p_ncc = normalize_outgoing(p_ncc_w, torch.stack([a_src, a_dst]),
                                       num_nodes=num_nodes)
            ncc_weighted = scatter_add(p_ncc * r_uv, a_graph, dim=0,
                                       dim_size=num_graphs) / n_inner_g
        else:  # "raw" -- Eq. (11) exactly as written
            ncc_weighted = scatter_add(p_ncc_w * r_uv, a_graph, dim=0,
                                       dim_size=num_graphs) / n_edges_g

        # Unweighted dual-feasibility residual. Its gradient w.r.t. d does not
        # depend on p, so it keeps driving the violations down even when p is
        # small. By Prop. 2 it cannot reach zero while a negative cycle
        # survives, which is exactly the pressure the potentials need.
        ncc_resid = scatter_add(r_uv, a_graph, dim=0, dim_size=num_graphs) / n_edges_g

        ncc_g = ncc_weighted + self.lambda_resid * ncc_resid
        if not self.use_ncc:
            ncc_g = torch.zeros_like(ncc_g)
            ncc_weighted = torch.zeros_like(ncc_weighted)
            ncc_resid = torch.zeros_like(ncc_resid)

        # ------------------------------------------------------------------
        # Unified objective, Eq. (32)
        # ------------------------------------------------------------------
        loss_g = loss_path_g + self.lambda_align * loss_align_g + self.lambda_ncc * ncc_g
        total_loss = loss_g.mean()

        # Diagnostics. eps_d is the hard Bellman residual of Eq. (8) and feeds the
        # instance-wise optimality-gap certificate of Theorem 1; it is not trained on.
        with torch.no_grad():
            T_hard = hard_bellman_update(
                d_theta, edge_index, w_orig,
                num_nodes=num_nodes, active_edge=active_edge, sink_mask=is_sink)
            eps_d_g = scatter_max((d_theta - T_hard).abs(), batch, dim=0, dim_size=num_graphs)[0]

        violations = {
            'cost': cost_g.mean().detach().cpu(),
            'flow': flow_g.mean().detach().cpu(),
            'conc': conc_g.mean().detach().cpu(),
            'value': value_g.mean().detach().cpu(),
            'decision': decision_g.mean().detach().cpu(),
            'ncc': ncc_g.mean().detach().cpu(),
            'ncc_weighted': ncc_weighted.mean().detach().cpu(),
            'ncc_resid': ncc_resid.mean().detach().cpu(),
            'r_mean': r_uv.mean().detach().cpu(),
            'eps_d': eps_d_g.mean().detach().cpu(),
        }

        return {
            "loss": total_loss,
            "decouple_mode": decouple_mode,
            # the three components of Eq. (32), averaged over the batch
            "loss_path": loss_path_g.mean(),
            "loss_align": loss_align_g.mean(),
            "loss_ncc": ncc_g.mean(),
            "loss_ncc_weighted": ncc_weighted.mean(),
            "loss_ncc_resid": ncc_resid.mean(),
            "r_mean": r_uv.mean(),
            # individual terms
            "path_loss": cost_g.mean(),        # relaxed path cost, (1/|E|) sum w_uv p_uv
            "flow_penalty": flow_g.mean(),
            "conc_penalty": conc_g.mean(),
            "loss_value": value_g.mean(),
            "loss_decision": decision_g.mean(),
            "eps_d": eps_d_g.mean(),
            "eps_d_per_graph": eps_d_g,
            # tensors used by the decoder / callers
            "edge_probs": edge_probs_raw,
            # the pre-sigmoid score behind `edge_probs`, so a caller can put a
            # numerically stable BCE on it (run_supervised_heatmap.py does)
            "edge_logits": edge_logits,
            "edge_probs_eff": edge_probs_eff,
            "node_values": d_theta,
            "active_edge": active_edge,
            "b": b,
            "violations": violations,
        }


def _restrict(edge_index, edge_weight, active_edge):
    """Drop inactive edges (used to remove the sink's outgoing edges)."""
    if active_edge is None:
        return edge_index[0], edge_index[1], edge_weight
    return edge_index[0][active_edge], edge_index[1][active_edge], edge_weight[active_edge]


def soft_bellman_update(d, edge_index, edge_weight, tau, *, num_nodes,
                        active_edge=None, sink_mask=None, edge_mask=None):
    """One soft Bellman update, Eq. (16):

        T_tau(d)(u) = -tau * log sum_{v in N+(u)} exp(-(w_uv + d(v)) / tau),

    with T_tau(d)(t) = 0. No discounting -- this is the operator the theory in
    Section 3 is stated for, unlike the refinement operator
    ``differentiable_bellman_softmin_with_mask``. Nodes with no successor keep
    their current value, so they contribute nothing to the residual.

    ``edge_mask`` (in [0,1], already restricted to the active edges) narrows the
    min to a weighted subset of each node's out-edges -- pass a detached,
    per-node-normalised ``p`` to take the min over the support of ``p`` instead
    of over every successor. A uniform mask leaves the operator unchanged.
    """
    src, dst, w = _restrict(edge_index, edge_weight, active_edge)

    logits = -(w + d[dst]) / tau
    if edge_mask is not None:
        logits = logits + torch.log(edge_mask.clamp_min(1e-30)).clamp(min=-50.0)
    lse = scatter_logsumexp(logits, src, dim=0, dim_size=num_nodes)
    has_out = scatter_add(torch.ones_like(w), src, dim=0, dim_size=num_nodes) > 0
    # scatter_logsumexp fills empty groups with -inf; clear it before it spreads.
    lse = lse.masked_fill(~has_out, 0.0)

    T = torch.where(has_out, -tau * lse, d)
    if sink_mask is not None:
        T = T.masked_fill(sink_mask, 0.0)
    return T


def hard_bellman_update(d, edge_index, edge_weight, *, num_nodes,
                        active_edge=None, sink_mask=None):
    """The exact Bellman operator of Eq. (6), T(d)(u) = min_v {w_uv + d(v)}.

    Used only to report the hard residual eps_d of Eq. (8), which drives the
    instance-wise gap certificate of Theorem 1.
    """
    src, dst, w = _restrict(edge_index, edge_weight, active_edge)

    relaxed, _ = scatter_min(w + d[dst], src, dim=0, dim_size=num_nodes)
    has_out = scatter_add(torch.ones_like(w), src, dim=0, dim_size=num_nodes) > 0

    T = torch.where(has_out, relaxed, d)
    if sink_mask is not None:
        T = T.masked_fill(sink_mask, 0.0)
    return T


def cosine_alignment_per_node(p, q, src, num_nodes, eps=1e-12):
    """Per-node 1 - cos(p_u, q_u) over outgoing edges -- the summand of Eq. (30)."""
    pq = scatter_add(p * q, src, dim=0, dim_size=num_nodes)
    pp = scatter_add(p * p, src, dim=0, dim_size=num_nodes)
    qq = scatter_add(q * q, src, dim=0, dim_size=num_nodes)
    cos = pq / (pp.clamp_min(eps).sqrt() * qq.clamp_min(eps).sqrt() + eps)
    return 1.0 - cos.clamp(0.0, 1.0)


# normalize edge scores/probabilities so that for each source node, outgoing sum = 1
def normalize_outgoing(p, edge_index, num_nodes=None, eps=1e-12):
    src = edge_index[0]
    if num_nodes is None:
        num_nodes = int(src.max().item()) + 1 if src.numel() > 0 else 0
    denom = scatter_add(p, src, dim=0, dim_size=num_nodes)  # [N]
    return p / (denom[src] + eps)


# function to compute cosine similarity, for aligning bellman probability
def cosine_loss_grouped(a, b, group, eps=1e-12):
    # a_mean = scatter(a * b, group, dim=0, reduce='sum')
    # a_norm = scatter(a * a, group, dim=0, reduce='sum').sqrt()
    # b_norm = scatter(b * b, group, dim=0, reduce='sum').sqrt()
    #
    # cos_sim = torch.clip(a_mean / (a_norm * b_norm + 1e-8),0,1)

    num_groups = int(group.max().item()) + 1 if group.numel() > 0 else 0

    ab_sum = scatter(a * b, group, dim=0, dim_size=num_groups, reduce='sum')  # [G, D]
    a_ss = scatter(a * a, group, dim=0, dim_size=num_groups, reduce='sum')  # [G, D]
    b_ss = scatter(b * b, group, dim=0, dim_size=num_groups, reduce='sum')  # [G, D]

    a_norm = a_ss.clamp_min(eps).sqrt()  # [G, D]
    b_norm = b_ss.clamp_min(eps).sqrt()  # [G, D]

    denom = (a_norm * b_norm).clamp_min(eps)  # [G, D]
    cos_sim = (ab_sum / denom).clamp(0.0, 1.0)  # [G, D]

    return (1.0 - cos_sim.mean(dim=-1)).mean()

    # return (1 - cos_sim).mean()


def cosine_loss_nodewise_grouped(V_pred, V_after, edge_index):
    # edges (i -> j): propagate values from i to j
    group = edge_index[1]  # group by target nodes j
    a = V_pred[edge_index[0]]  # values from predecessors
    b = V_after[edge_index[1]]  # target values for those destinations

    # aggregate over incoming neighbors to j
    a_mean = scatter(a * b, group, dim=0, dim_size=V_pred.size(0), reduce='sum')
    a_norm = scatter(a * a, group, dim=0, dim_size=V_pred.size(0), reduce='sum').sqrt()
    b_norm = scatter(b * b, group, dim=0, dim_size=V_pred.size(0), reduce='sum').sqrt()
    cos_sim = a_mean / (a_norm * b_norm + 1e-8)

    return (1 - cos_sim).mean()


def compute_bellman_teacher(edge_index, w_orig, num_nodes, values_rev, values_fwd):
    # Reverse Bellman teacher
    relax_rev, best_rev = scatter_min(
        w_orig + values_rev[edge_index[1]],  # w + V_rev(v)
        edge_index[0], dim=0, dim_size=num_nodes)
    values_rev = torch.minimum(values_rev, relax_rev)
    teacher_rev = (edge_index[1] == best_rev[edge_index[0]]).float()

    # Forward Bellman teacherzh
    relax_fwd, best_fwd = scatter_min(
        values_fwd[edge_index[0]] + w_orig,  # V_fwd(u) + w
        edge_index[1], dim=0, dim_size=num_nodes)
    values_fwd = torch.minimum(values_fwd, relax_fwd)
    teacher_fwd = (edge_index[0] == best_fwd[edge_index[1]]).float()

    return values_rev, values_fwd, teacher_rev, teacher_fwd


def differentiable_bellman_softmin_with_mask(edge_index, edge_weight, node_values, edge_mask=None, beta=5, num_iters=5,
                                             lmda=1, active_edge=None, sink_mask=None):
    """Refinement operator F_d of Eq. (23): a p-masked, discounted soft Bellman
    sweep. This is *architecture*, not the loss -- the discount ``lmda`` keeps the
    sweep contractive on graphs with negative cycles. The loss uses the plain
    operator ``soft_bellman_update`` instead.
    """
    num_nodes = node_values.size(0)
    u, v, edge_weight = _restrict(edge_index, edge_weight, active_edge)
    if edge_mask is not None and active_edge is not None:
        edge_mask = edge_mask[active_edge]
    V = node_values
    eps = 1e-8

    # NEW: normalize mask over outgoing edges (per source node)
    if edge_mask is not None:
        edge_mask = edge_mask.clamp_min(eps)
        edge_mask = normalize_outgoing(edge_mask, torch.stack([u, v]), num_nodes=num_nodes, eps=eps)

    has_out = scatter_add(torch.ones_like(edge_weight), u, dim=0, dim_size=num_nodes) > 0

    for _ in range(num_iters):
        msg = edge_weight + lmda * V[v]
        # msg = edge_weight + V[v] we revise it here to make it convergence
        logits = -beta * msg

        if edge_mask is not None:
            logits = logits + torch.log(edge_mask).clamp(min=-50)

        lse = scatter_logsumexp(logits, u, dim=0, dim_size=num_nodes)
        lse = lse.masked_fill(~has_out, 0.0)
        V = torch.where(has_out, -1.0 / beta * lse, V)
        if sink_mask is not None:
            V = V.masked_fill(sink_mask, 0.0)

    return V


def build_model(ablation_name: str,
                num_fixedpoint_iters=4,
                num_inner_iters=3,
                lmda=0.8,
                beta=30.0,
                refine_bellman=True,
                refine_cycle=True,
                backbone="espp",
                **common_kwargs):
    flags = ABLATIONS[ablation_name]
    return ShortestPathGNN_edge_hop(
        refine_bellman=refine_bellman,
        refine_cycle=refine_cycle,
        backbone=backbone,
        use_flow=flags["flow"],
        use_value=flags["value"],
        use_decision=flags["decision"],
        use_ncc=flags["ncc"],
        num_fixedpoint_iters=num_fixedpoint_iters,
        num_inner_iters=num_inner_iters,
        lmda=lmda,
        beta=beta,
        **common_kwargs
    )
