import hashlib
import math
import os

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, degree, subgraph
from torch_sparse import SparseTensor
from torch_scatter import scatter
from scipy.special import comb

class Attacker:

    def __init__(self, data, args):
        self.original_data = data
        self.args = args
        self.device = data.x.device
        self.num_original_nodes = data.num_nodes
        self.num_features = data.num_features
        self.num_classes = data.num_classes
        self.alpha, self.beta = args.data_range
        self.base_seed = int(getattr(args, 'seed', 0) or 0)
        self._init_random_streams()

        self.SR_B, self.SR_C = None, None
        if self.args.mechanism == 'sr':
            self.SR_B, self.SR_C = self._get_sr_params()

        self.x_steps = getattr(args, 'x_steps', 1)

        self.observe_prob = getattr(args, 'observe_prob', 1.0)
        self.observed_adj_t = self._generate_observed_graph()

        self.target_nodes = self._identify_target_nodes()
        self.num_target_nodes = len(self.target_nodes)
        self.num_fake_nodes = self.num_target_nodes
        self.fake_node_indices = torch.arange(self.num_original_nodes, self.num_original_nodes + self.num_fake_nodes)

        self.feature_means = None
        self.label_counts = None
        if self.args.poison_strategy == 'maximal-difference-based' or self.args.label_popularity in ['popular',
                                                                                                     'unpopular']:
            self._precompute_statistics()

        self.stealth_quantile = getattr(self.args, 'attack_stealth_quantile', 0)
        self.MBM_B, self.MBM_C, self.MBM_m = self._get_mbm_params()
        self.PM_C, self.PM_m = self._get_pm_params()

        self.fake_features = self._generate_fake_features()
        self.fake_labels = self._generate_fake_labels()

    def _init_random_streams(self):
        stream_offsets = {
            'observe': 11,
            'target': 23,
            'stats': 37,
            'feature': 41,
            'label': 53,
            'edge': 67,
        }
        self._torch_rngs = {}
        for stream_name, offset in stream_offsets.items():
            generator = torch.Generator(device='cpu')
            generator.manual_seed(self.base_seed + offset)
            self._torch_rngs[stream_name] = generator
        self._np_rngs = {
            stream_name: np.random.default_rng(self.base_seed + 1000 + offset)
            for stream_name, offset in stream_offsets.items()
        }

    def _torch_rand(self, size, stream, device=None, dtype=torch.float32):
        if dtype is None or not torch.is_floating_point(torch.empty((), dtype=dtype)):
            dtype = torch.float32
        rand = torch.rand(size, generator=self._torch_rngs[stream], dtype=dtype)
        if device is not None:
            rand = rand.to(device)
        return rand

    def _torch_randperm(self, n, stream, device=None):
        perm = torch.randperm(n, generator=self._torch_rngs[stream])
        if device is not None:
            perm = perm.to(device)
        return perm

    def _torch_randint(self, low, high, size, stream, device=None):
        rand = torch.randint(low, high, size, generator=self._torch_rngs[stream])
        if device is not None:
            rand = rand.to(device)
        return rand

    def _sample_random_targets(self, num_target):
        all_node_indices = torch.arange(self.num_original_nodes)
        shuffled_indices = all_node_indices[self._torch_randperm(self.num_original_nodes, 'target')]
        return shuffled_indices[:num_target]

    def _topology_is_uninformative(self, degrees):
        return degrees.numel() == 0 or torch.all(degrees == degrees[0])

    def _observed_edge_pairs_for_centrality(self):
        row, col, _ = self.observed_adj_t.coo()
        row = row.detach().cpu().numpy()
        col = col.detach().cpu().numpy()
        edge_pairs = {
            (int(min(u, v)), int(max(u, v)))
            for u, v in zip(row.tolist(), col.tolist())
            if int(u) != int(v)
        }
        return sorted(edge_pairs)

    def _betweenness_cache_path(self, edge_pairs):
        cache_root = os.path.join(
            getattr(self.args, 'intermediate_data_root', 'intermediate_data'),
            'centrality'
        )

        os.makedirs(cache_root, exist_ok=True)
        edge_digest = hashlib.sha256(repr(edge_pairs).encode('utf-8')).hexdigest()[:16]
        dataset = getattr(self.args, 'dataset', 'unknown')
        observe_prob = getattr(self.args, 'observe_prob', 1.0)
        seed = getattr(self.args, 'seed', 0)
        filename = (
            f"betweenness_{dataset}_n{self.num_original_nodes}_m{len(edge_pairs)}_"
            f"op{observe_prob}_seed{seed}_{edge_digest}.pt"
        )
        return os.path.join(cache_root, filename)

    def _calculate_betweenness_scores(self):
        edge_pairs = self._observed_edge_pairs_for_centrality()
        cache_path = self._betweenness_cache_path(edge_pairs)
        if os.path.exists(cache_path):
            cached_scores = torch.load(cache_path, map_location='cpu')
            if isinstance(cached_scores, torch.Tensor) and cached_scores.numel() == self.num_original_nodes:
                return cached_scores.float()

        graph = nx.Graph()
        graph.add_nodes_from(range(self.num_original_nodes))
        graph.add_edges_from(edge_pairs)
        centrality = nx.betweenness_centrality(graph, normalized=True)
        scores = torch.tensor(
            [centrality.get(i, 0.0) for i in range(self.num_original_nodes)],
            dtype=torch.float32
        )
        torch.save(scores, cache_path)
        return scores

    def _generate_observed_graph(self):
        if self.observe_prob >= 1.0:
            return self.original_data.adj_t.clone()

        row, col, value = self.original_data.adj_t.coo()

        mask = row < col
        row_upper = row[mask]
        col_upper = col[mask]

        keep_mask = self._torch_rand(
            (row_upper.size(0),),
            'observe',
            device=row_upper.device,
            dtype=torch.float32
        ) < self.observe_prob
        row_kept = row_upper[keep_mask]
        col_kept = col_upper[keep_mask]

        row_sym = torch.cat([row_kept, col_kept])
        col_sym = torch.cat([col_kept, row_kept])

        if value is not None:
            val_upper = value[mask]
            val_kept = val_upper[keep_mask]
            val_sym = torch.cat([val_kept, val_kept])
            observed_adj_t = SparseTensor(row=row_sym, col=col_sym, value=val_sym,
                                          sparse_sizes=(self.num_original_nodes, self.num_original_nodes))
        else:
            observed_adj_t = SparseTensor(row=row_sym, col=col_sym,
                                          sparse_sizes=(self.num_original_nodes, self.num_original_nodes))
        return observed_adj_t

    def _identify_target_nodes(self):
        strategy = self.args.target_selection
        num_target = max(1, int(self.num_original_nodes * self.args.influence_ratio / (1 - self.args.influence_ratio)))
        if strategy == 'high-influence':
            degrees = self.observed_adj_t.sum(dim=1).to('cpu')
            if self._topology_is_uninformative(degrees):
                target_nodes = self._sample_random_targets(num_target)
            else:
                _, target_nodes = torch.topk(degrees, num_target, largest=True)
        elif strategy == 'low-influence':
            degrees = self.observed_adj_t.sum(dim=1).to('cpu')
            if self._topology_is_uninformative(degrees):
                target_nodes = self._sample_random_targets(num_target)
            else:
                _, target_nodes = torch.topk(degrees, num_target, largest=False)
        elif strategy == 'random':
            target_nodes = self._sample_random_targets(num_target)
        elif strategy == 'high-betweenness':
            betweenness_scores = self._calculate_betweenness_scores()
            if betweenness_scores.numel() == 0 or torch.all(betweenness_scores == betweenness_scores[0]):
                target_nodes = self._sample_random_targets(num_target)
            else:
                _, target_nodes = torch.topk(betweenness_scores, num_target, largest=True)
        else:
            raise ValueError(f"Unknown target selection strategy: {strategy}")
        return target_nodes.to(self.device)

    def _precompute_statistics(self):
        if self.args.poison_strategy == 'maximal-difference-based' and self.feature_means is None:
            train_x = self.original_data.x[self.original_data.train_mask]

            exact_means = train_x.mean(dim=0)

            c = getattr(self.args, 'mean_noise_c', 0.0)
            if c > 0:

                random_signs = torch.where(
                    self._torch_rand(exact_means.shape, 'stats', device=exact_means.device, dtype=exact_means.dtype) > 0.5,
                    torch.ones_like(exact_means),
                    -torch.ones_like(exact_means)
                )

                self.feature_means = exact_means * (1.0 + random_signs * c)
            else:
                self.feature_means = exact_means

        if self.args.label_popularity in ['popular', 'unpopular'] and self.label_counts is None:
            train_y = self.original_data.y[self.original_data.train_mask]
            self.label_counts = torch.bincount(train_y, minlength=self.num_classes)

    def _log_comb(self, n, k):
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

    def _calculate_C_d(self, d):

        if d % 2 != 0:
            k = (d - 1) // 2
            log_cd = (d - 1) * math.log(2) - self._log_comb(d - 1, k)
            return math.exp(log_cd)
        else:
            k = d // 2
            log_term = (d - 1) * math.log(2) - self._log_comb(d - 1, k)
            return math.exp(log_term) + 1

    def _calculate_sr_b(self, eps, d):
        if np.isinf(eps):
            return 1.0

        B_factor = (math.exp(eps) + 1) / (math.exp(eps) - 1)
        C_d = self._calculate_C_d(d)

        B_val = B_factor * C_d
        return B_val

    def _get_sr_params(self):
        d = self.num_features
        eps = self.args.x_eps
        if d <= 0: return 1.0, -1.0

        try:
            B_val = self._calculate_sr_b(eps, d)
        except Exception as e:
            print(f"Warning: Failed to calculate SR B value. Using B=1.0. Error: {e}")
            B_val = 1.0

        C_val = -B_val
        return B_val, C_val

    def _get_mbm_params(self):
        d, m_arg, eps = self.num_features, self.args.attack_m, self.args.x_eps
        if np.isinf(eps): return self.beta, self.alpha, d
        m = m_arg
        if m == -1: m = int(max(1, min(d, math.floor(eps / 2.18))))
        if m == 0: return (self.alpha + self.beta) / 2.0, (self.alpha + self.beta) / 2.0
        em = math.exp(eps / m)
        common_term = d * (self.beta - self.alpha) / (2 * m) * (em + 1) / (em - 1)
        offset = (self.alpha + self.beta) / 2
        B, C = common_term * 1 + offset, common_term * (-1) + offset
        return B, C, m

    def _get_pm_params(self):
        d, m_arg, eps = self.num_features, self.args.attack_m, self.args.x_eps
        if np.isinf(eps) or self.args.attack_type == 'input': return 1.0, d
        m = m_arg
        if m == -1: m = int(max(1, min(d, math.floor(eps / 2.5))))
        eps_m = eps / m
        z = math.exp(eps_m / 2)
        C_pm = 1.0 if math.isinf(z) else (z + 1) / (z - 1)
        return C_pm, m

    def _get_protected_nodes(self, gamma):
        if gamma <= 0: return set()
        num_protected = int(self.num_original_nodes * gamma)
        if num_protected == 0: return set()
        degrees = self.original_data.adj_t.sum(dim=1).to('cpu')
        _, protected_indices = torch.topk(degrees, num_protected, largest=True)
        return set(protected_indices.numpy().tolist())

    def _generate_fake_features(self):

        feature_dtype = self.original_data.x.dtype
        if self.args.attack_type == 'output':
            if self.args.mechanism == 'mbm':
                init_val = (self.alpha + self.beta) / 2.0
            elif self.args.mechanism == 'pm':
                init_val = 0.0
            elif self.args.mechanism == 'sr':
                init_val = 0.0
            else:
                init_val = 0.0
            fake_features = torch.full(
                (self.num_fake_nodes, self.num_features),
                fill_value=init_val,
                dtype=feature_dtype,
                device=self.device
            )
            if self.args.mechanism == 'sr':
                random_signs = torch.where(
                    self._torch_rand(fake_features.size(), 'feature', device=fake_features.device, dtype=fake_features.dtype) > 0.5,
                    torch.ones_like(fake_features),
                    -torch.ones_like(fake_features)
                )
                fake_features = random_signs * self.SR_B
        else:
            fake_features = torch.zeros(
                self.num_fake_nodes,
                self.num_features,
                dtype=feature_dtype,
                device=self.device
            )

        if self.args.mechanism == 'pm' and self.args.attack_type == 'output':
            C_pm, m = self.PM_C, self.PM_m
            d_over_m = self.num_features / m
            Q = self.stealth_quantile
            V_max = d_over_m * C_pm
            V_min = -V_max
            max_val_min_bound = V_max * Q
            max_val_sample_len = V_max - max_val_min_bound
            min_val_min_bound = V_min
            min_val_sample_len = (V_min * Q) - V_min
            get_max_val = lambda: (self._torch_rand((1,), 'feature').item() * max_val_sample_len) + max_val_min_bound
            get_min_val = lambda: (self._torch_rand((1,), 'feature').item() * min_val_sample_len) + min_val_min_bound
            num_to_sample = m
        elif self.args.mechanism in ['mbm', '1bm'] and self.args.attack_type == 'output':
            max_val, min_val, m = self.MBM_B, self.MBM_C, self.MBM_m
            get_max_val = lambda: max_val
            get_min_val = lambda: min_val
            num_to_sample = m
        elif self.args.mechanism == 'sr' and self.args.attack_type == 'output':

            max_val_sr = self.SR_B
            min_val_sr = -self.SR_B
            get_max_val = lambda: max_val_sr
            get_min_val = lambda: min_val_sr

            num_to_sample = self.num_features
        else:

            max_val, min_val = self.beta, self.alpha
            get_max_val = lambda: max_val
            get_min_val = lambda: min_val
            if self.args.mechanism in ['mbm', '1bm']:
                num_to_sample = self.MBM_m
            elif self.args.mechanism == 'pm':
                num_to_sample = self.PM_m
            else:
                num_to_sample = self.num_features

        if self.args.poison_strategy == 'random-index-based':
            for i in range(self.num_fake_nodes):
                indices = self._torch_randperm(self.num_features, 'feature')[:num_to_sample]
                for idx in indices:
                    fake_features[i, idx] = get_max_val() if self._torch_rand((1,), 'feature').item() > 0.5 else get_min_val()
        elif self.args.poison_strategy == 'maximal-difference-based':
            z = self.args.attack_z
            deltas = torch.maximum(self.feature_means - self.alpha, self.beta - self.feature_means)
            pool_size = min(z, self.num_features)
            candidate_indices = torch.topk(deltas, pool_size).indices
            num_to_sample = min(num_to_sample, pool_size)
            for i in range(self.num_fake_nodes):
                shuffled_pool = candidate_indices[self._torch_randperm(len(candidate_indices), 'feature', device=candidate_indices.device)]
                sampled_indices = shuffled_pool[:num_to_sample]
                for idx in sampled_indices:
                    if (self.feature_means[idx] - self.alpha) > (self.beta - self.feature_means[idx]):
                        fake_features[i, idx] = get_min_val()
                    else:
                        fake_features[i, idx] = get_max_val()
        else:
            raise ValueError(f"Unknown poison strategy: {self.args.poison_strategy}")

        return fake_features.to(self.device)

    def _generate_fake_labels(self):
        label_strategy, attack_type = self.args.label_popularity, self.args.attack_type
        if attack_type == 'output':
            y_eps, c = self.args.y_eps, self.num_classes
            if np.isinf(y_eps) or y_eps > 700:
                p, q = 1.0, 0.0
            else:
                exp_eps = math.exp(y_eps)
                q = 1.0 / (exp_eps + c - 1)
                p = q * exp_eps
            k = max(1, int(round(p + (c - 1) * q)))
            fake_labels_vector = torch.zeros(self.num_fake_nodes, self.num_classes)
            if label_strategy == 'random':
                for i in range(self.num_fake_nodes):
                    indices = self._torch_randperm(self.num_classes, 'label')[:k]
                    fake_labels_vector[i, indices] = 1
            elif label_strategy in ['popular', 'unpopular']:
                is_popular = (label_strategy == 'popular')
                sorted_labels = torch.argsort(self.label_counts, descending=is_popular)
                fake_labels_vector[:, sorted_labels[:k]] = 1
            return fake_labels_vector.float().to(self.device)
        elif attack_type == 'input':
            if label_strategy == 'random':
                return self._torch_randint(0, self.num_classes, (self.num_fake_nodes,), 'label', device=self.device)
            elif label_strategy in ['popular', 'unpopular']:
                is_popular = (label_strategy == 'popular')
                target_label = torch.argsort(self.label_counts, descending=is_popular)[0]
                return target_label.repeat(self.num_fake_nodes).to(self.device)
        raise ValueError(f"Unknown attack type: {attack_type}")

    def _generate_fake_edges_dynamic(self, gamma):
        protected_nodes = self._get_protected_nodes(gamma)
        new_edges = []
        new_edge_set = set()

        observed_adj = self.observed_adj_t.to_dense()

        reject_prob = getattr(self.args, 'reject_prob', 0.0)
        def try_add_edge(u, v):
            if v not in protected_nodes:
                if self._np_rngs['edge'].random() >= reject_prob:
                    edge = (int(u), int(v))
                    if edge not in new_edge_set:
                        new_edge_set.add(edge)
                        new_edges.append([u, v])

        def _select_direct_targets_for_fake(primary_target):
            target_pool = self.target_nodes.cpu().numpy()
            direct_target_fanout = max(1, int(getattr(self.args, 'direct_target_fanout', 1)))
            actual_fanout = min(direct_target_fanout, len(target_pool))
            direct_targets = [int(primary_target)]
            if actual_fanout <= 1:
                return direct_targets

            candidates = target_pool[target_pool != primary_target]
            if candidates.size == 0:
                return direct_targets
            extra_count = min(actual_fanout - 1, candidates.size)
            extra_targets = self._np_rngs['edge'].choice(candidates, extra_count, replace=False)
            direct_targets.extend(int(target) for target in extra_targets.tolist())
            return direct_targets

        if self.args.edge_strategy == '0-hop':
            for fake_idx in self.fake_node_indices:
                targets = self._np_rngs['edge'].choice(self.target_nodes.cpu().numpy(), self.args.k_edges, replace=False)
                for target_idx in targets: try_add_edge(fake_idx.item(), target_idx)
        elif '1-hop' in self.args.edge_strategy:
            target_assignment = self._np_rngs['edge'].choice(
                self.target_nodes.cpu().numpy(),
                self.num_fake_nodes,
                replace=False
            )
            all_fake_nodes_list = self.fake_node_indices.cpu().numpy().tolist()
            if self.args.edge_strategy == '1-hop-1-to-1':
                for i, fake_idx in enumerate(self.fake_node_indices):
                    current_id, target = fake_idx.item(), target_assignment[i]
                    for direct_target in _select_direct_targets_for_fake(target):
                        try_add_edge(current_id, direct_target)
                    edges_left = self.args.k_edges - 1
                    if edges_left > 0:

                        neighbors = (observed_adj[target] > 0).nonzero(as_tuple=True)[0]

                        if len(neighbors) > 0:
                            connect_to = neighbors if len(neighbors) < edges_left else neighbors[
                                self._torch_randperm(len(neighbors), 'edge', device=neighbors.device)[:edges_left]]
                            for n_idx in connect_to: try_add_edge(current_id, n_idx.item())
            elif self.args.edge_strategy == '1-hop-x-to-1':
                all_neighs = set()
                for t in self.target_nodes:
                    all_neighs.update((observed_adj[t] > 0).nonzero(as_tuple=True)[0].cpu().numpy().tolist())

                all_neighs = list(all_neighs)
                for i, fake_idx in enumerate(self.fake_node_indices):
                    current_id = fake_idx.item()
                    for direct_target in _select_direct_targets_for_fake(target_assignment[i]):
                        try_add_edge(current_id, direct_target)
                    edges_left = max(self.args.k_edges - 1, 0)
                    if edges_left > 0 and all_neighs:
                        secondary = self._np_rngs['edge'].choice(
                            all_neighs,
                            min(edges_left, len(all_neighs)),
                            replace=False
                        )
                        for n in secondary:
                            if n != current_id: try_add_edge(current_id, n)

        return torch.tensor(new_edges, dtype=torch.long).t().contiguous()

    def compute_homophily_metrics(self, edge_index, x, num_nodes):

        if edge_index.size(1) == 0:
            return np.array([]), np.array([])

        row, col = edge_index
        deg = degree(col, num_nodes, dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        x_j = x[row] * norm.view(-1, 1)
        x_neigh_agg = scatter(x_j, col, dim=0, dim_size=num_nodes, reduce='sum')

        node_hom = F.cosine_similarity(x, x_neigh_agg, dim=1)
        node_hom = torch.nan_to_num(node_hom, nan=0.0)

        x_u = x[row]
        x_v = x[col]
        edge_hom = F.cosine_similarity(x_u, x_v, dim=1)
        edge_hom = torch.nan_to_num(edge_hom, nan=0.0)

        return node_hom.detach().cpu().numpy(), edge_hom.detach().cpu().numpy()

    def _calculate_edge_pruning_metrics(self, original_edge_index, fake_edges, kept_edge_index):

        if fake_edges.numel() == 0:
            return {'tpr': 0.0, 'fpr': 0.0}

        def to_edge_set(edge_tensor):
            if edge_tensor.size(1) == 0: return set()
            src, dst = edge_tensor[0], edge_tensor[1]
            mask = src < dst
            src_sorted = torch.where(mask, src, dst)
            dst_sorted = torch.where(mask, dst, src)
            return set(zip(src_sorted.cpu().numpy().tolist(), dst_sorted.cpu().numpy().tolist()))

        real_edges = to_edge_set(original_edge_index)
        fake_edges_set = to_edge_set(fake_edges)
        kept_edges = to_edge_set(kept_edge_index)

        total_edges_before = real_edges.union(fake_edges_set)
        removed_edges = total_edges_before - kept_edges

        removed_fake = len(removed_edges.intersection(fake_edges_set))
        removed_real = len(removed_edges.intersection(real_edges))

        tpr = removed_fake / len(fake_edges_set) if len(fake_edges_set) > 0 else 0.0
        fpr = removed_real / len(real_edges) if len(real_edges) > 0 else 0.0

        return {'tpr': tpr, 'fpr': fpr}

    def _calculate_node_detection_metrics(self, total_num_nodes, fake_node_indices_global, pred_fake_mask):

        fake_mask_gt = torch.zeros(total_num_nodes, dtype=torch.bool, device=self.device)
        fake_mask_gt[fake_node_indices_global] = True

        tp = (pred_fake_mask & fake_mask_gt).sum().item()
        total_fake = fake_mask_gt.sum().item()

        real_mask_gt = ~fake_mask_gt
        fp = (pred_fake_mask & real_mask_gt).sum().item()
        total_real = real_mask_gt.sum().item()

        tpr = tp / total_fake if total_fake > 0 else 0.0
        fpr = fp / total_real if total_real > 0 else 0.0

        return {'tpr': tpr, 'fpr': fpr}

    def _prune_edges_by_jaccard(self, edge_index, num_nodes, threshold):

        print(f"  [Defense] Jaccard Pruning (Threshold={threshold})...")
        adj = torch.zeros((num_nodes, num_nodes), device=self.device)
        adj[edge_index[0], edge_index[1]] = 1.0

        intersection = torch.matmul(adj, adj)
        row, col = edge_index
        inter_vals = intersection[row, col]

        degrees = adj.sum(dim=1)
        union_vals = degrees[row] + degrees[col] - inter_vals
        union_vals = torch.clamp(union_vals, min=1.0)

        scores = inter_vals / union_vals
        mask = scores >= threshold
        return edge_index[:, mask]

    def _detect_nodes_by_homophily(self, edge_index, x, num_nodes, threshold):

        print(f"  [Defense] Node Homophily Detection (Threshold={threshold}, 1-Hop Aggregation)...")

        row, col = edge_index
        deg = degree(col, num_nodes, dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        x_j = x[row] * norm.view(-1, 1)
        x_neighbor_agg = scatter(x_j, col, dim=0, dim_size=num_nodes, reduce='sum')

        node_hom_scores = F.cosine_similarity(x, x_neighbor_agg, dim=1)

        node_hom_scores = torch.nan_to_num(node_hom_scores, nan=0.0)

        pred_fake_mask = node_hom_scores < threshold

        avg_score = node_hom_scores.mean().item()
        detected_count = pred_fake_mask.sum().item()
        print(f"    > Mean Node Homophily: {avg_score:.4f}")
        print(f"    > Detected {detected_count}/{num_nodes} nodes as suspicious (< {threshold})")

        return pred_fake_mask

    def get_poisoned_data(self, defense_type='none', defense_param=0.0, perturbed_real_x=None):

        gamma_val = defense_param if defense_type == 'gamma' else 0.0
        fake_edges = self._generate_fake_edges_dynamic(gamma_val)

        new_num_nodes = self.num_original_nodes + self.num_fake_nodes
        print('num_fake_nodes:', self.num_fake_nodes)
        real_x_to_use = perturbed_real_x if perturbed_real_x is not None else self.original_data.x
        final_x = torch.cat([real_x_to_use, self.fake_features], dim=0)

        row, col, _ = self.original_data.adj_t.to_symmetric().coo()
        original_edge_index = torch.stack([row, col], dim=0)

        if fake_edges.numel() > 0:
            full_edge_index = torch.cat([original_edge_index, fake_edges.to(self.device)], dim=1)
        else:
            full_edge_index = original_edge_index

        full_edge_index = to_undirected(full_edge_index, num_nodes=new_num_nodes)

        node_hom, edge_hom = self.compute_homophily_metrics(full_edge_index, final_x, new_num_nodes)
        homophily_dists = {'node_hom': node_hom, 'edge_hom': edge_hom}

        train_mask = torch.zeros(new_num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(new_num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(new_num_nodes, dtype=torch.bool)
        train_mask[:self.num_original_nodes] = self.original_data.train_mask
        val_mask[:self.num_original_nodes] = self.original_data.val_mask
        test_mask[:self.num_original_nodes] = self.original_data.test_mask
        train_mask[self.num_original_nodes:] = True

        placeholder_y = torch.zeros(new_num_nodes, dtype=torch.long)
        placeholder_y[:self.num_original_nodes] = self.original_data.y

        defense_stats = {'tpr': 0.0, 'fpr': 0.0}

        edge_index_to_return = full_edge_index
        x_to_return = final_x
        y_to_return = placeholder_y
        train_mask_to_return = train_mask
        val_mask_to_return = val_mask
        test_mask_to_return = test_mask

        if defense_type == 'jaccard':

            edge_index_to_return = self._prune_edges_by_jaccard(
                full_edge_index,
                new_num_nodes,
                threshold=defense_param
            )
            defense_stats = self._calculate_edge_pruning_metrics(original_edge_index, fake_edges, edge_index_to_return)
            print(
                f"  [Metrics] TPR (Fake Edges Removed): {defense_stats['tpr'] * 100:.2f}%, FPR (Real Edges Removed): {defense_stats['fpr'] * 100:.2f}%")

        elif defense_type == 'homophily':

            pred_fake_mask = self._detect_nodes_by_homophily(full_edge_index, final_x, new_num_nodes,
                                                             threshold=defense_param)

            fake_indices_global = torch.arange(self.num_original_nodes, new_num_nodes, device=self.device)
            defense_stats = self._calculate_node_detection_metrics(new_num_nodes, fake_indices_global, pred_fake_mask)
            print(
                f"  [Metrics] TPR (Fake Nodes Detected): {defense_stats['tpr'] * 100:.2f}%, FPR (Real Nodes Detected): {defense_stats['fpr'] * 100:.2f}%")

            keep_mask = ~pred_fake_mask

            x_to_return = final_x[keep_mask]
            y_to_return = placeholder_y[keep_mask]
            train_mask_to_return = train_mask[keep_mask]
            val_mask_to_return = val_mask[keep_mask]
            test_mask_to_return = test_mask[keep_mask]

            edge_index_to_return, _ = subgraph(keep_mask, full_edge_index, relabel_nodes=True)

        poisoned_data = Data(
            x=x_to_return,
            edge_index=edge_index_to_return,
            y=y_to_return,
            train_mask=train_mask_to_return,
            val_mask=val_mask_to_return,
            test_mask=test_mask_to_return
        )

        curr_nodes = x_to_return.size(0)
        poisoned_data.adj_t = SparseTensor.from_edge_index(
            poisoned_data.edge_index,
            sparse_sizes=(curr_nodes, curr_nodes)
        ).to(self.device)

        poisoned_data.num_classes = self.num_classes

        return poisoned_data, self.fake_features, self.fake_labels, defense_stats, homophily_dists
