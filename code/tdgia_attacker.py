import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from torch_sparse import SparseTensor

from models import GCN

@dataclass
class TDGIAStats:
    num_fake_nodes: int
    num_fake_edges: int
    fake_train_mask: bool = True
    fake_label_mode: str = "random-ldp"

class TDGIAAttacker:

    def __init__(self, data, args):
        self.original_data = data
        self.args = args
        self.device = data.x.device
        self.num_original_nodes = data.num_nodes
        self.num_features = data.num_features
        self.num_classes = data.num_classes
        self.alpha, self.beta = args.data_range
        self.base_seed = int(getattr(args, "seed", 0) or 0)

        self.num_fake_nodes = max(
            1,
            int(self.num_original_nodes * args.influence_ratio / (1 - args.influence_ratio)),
        )
        self.fake_node_indices = torch.arange(
            self.num_original_nodes,
            self.num_original_nodes + self.num_fake_nodes,
            device=self.device,
        )

        self._torch_rng = torch.Generator(device="cpu")
        self._torch_rng.manual_seed(self.base_seed + 7001)
        self._label_rng = torch.Generator(device="cpu")
        self._label_rng.manual_seed(self.base_seed + 9001)
        self._np_rng = np.random.default_rng(self.base_seed + 8001)

        self.surrogate_epochs = int(getattr(args, "tdgia_surrogate_epochs", 300))
        self.feature_epochs = int(getattr(args, "tdgia_feature_epochs", 200))
        self.lr = float(getattr(args, "tdgia_lr", 0.01))
        self.step_rate = float(getattr(args, "tdgia_step_rate", 0.2))
        self.hidden_dim = int(getattr(args, "tdgia_surrogate_hidden_dim", 16))

        self.surrogate = None
        self.pseudo_labels = None
        self.confidence = None
        self.fake_edges = None
        self.fake_features = None
        self.fake_label_ids = torch.randint(0, self.num_classes, (self.num_fake_nodes,), generator=self._label_rng).to(self.device)
        self.fake_labels = F.one_hot(self.fake_label_ids, num_classes=self.num_classes).float()

    def _torch_randn(self, shape, device=None):
        out = torch.randn(shape, generator=self._torch_rng)
        if device is not None:
            out = out.to(device)
        return out

    def _edge_index_from_adj(self, adj_t, num_nodes):
        row, col, _ = adj_t.to_symmetric().coo()
        edge_index = torch.stack([row, col], dim=0).to(self.device)
        return to_undirected(edge_index, num_nodes=num_nodes)

    def _build_adj_t(self, edge_index, num_nodes):
        return SparseTensor.from_edge_index(
            edge_index.to(self.device),
            sparse_sizes=(num_nodes, num_nodes),
        ).to(self.device)

    def _train_surrogate(self):
        model = GCN(
            input_dim=self.num_features,
            output_dim=self.num_classes,
            hidden_dim=self.hidden_dim,
            dropout=0.0,
        ).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.0)
        y = self.original_data.y
        train_mask = self.original_data.train_mask

        model.train()
        for _ in range(self.surrogate_epochs):
            optimizer.zero_grad()
            logits = model(self.original_data.x, self.original_data.adj_t)
            loss = F.cross_entropy(logits[train_mask], y[train_mask])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(self.original_data.x, self.original_data.adj_t)
            probs = F.softmax(logits, dim=1)
            self.confidence, self.pseudo_labels = probs.max(dim=1)

        self.surrogate = model

    def _target_scores(self):
        degrees = self.original_data.adj_t.sum(dim=1).to(self.device).float()
        degrees = degrees.clamp(min=1.0)
        connect = max(1, int(self.args.k_edges))
        confidence = self.confidence.to(self.device)
        score_1 = confidence / degrees
        score_2 = confidence / (degrees.sqrt() * math.sqrt(connect))
        return score_1 + 0.1 * score_2

    def _select_targets_balanced(self, total_edges):
        scores = self._target_scores()
        candidate_count = min(self.num_original_nodes, max(total_edges * 4, total_edges))
        candidates = torch.topk(scores, candidate_count, largest=True).indices.cpu().numpy()
        self._np_rng.shuffle(candidates)

        by_label = [[] for _ in range(self.num_classes)]
        pseudo = self.pseudo_labels.detach().cpu().numpy()
        for node_idx in candidates:
            by_label[int(pseudo[node_idx])].append(int(node_idx))

        positions = [0] * self.num_classes
        selected = []
        while len(selected) < total_edges:
            best_label = None
            best_ratio = float("inf")
            for label, nodes in enumerate(by_label):
                if positions[label] < len(nodes):
                    ratio = positions[label] / max(1, len(nodes))
                    if ratio < best_ratio:
                        best_ratio = ratio
                        best_label = label
            if best_label is None:
                fallback = self._np_rng.integers(0, self.num_original_nodes)
                selected.append(int(fallback))
            else:
                selected.append(by_label[best_label][positions[best_label]])
                positions[best_label] += 1
        return selected

    def _generate_fake_edges(self):
        total_edges = self.num_fake_nodes * int(self.args.k_edges)
        targets = self._select_targets_balanced(total_edges)
        edges = []
        pos = 0
        for fake_offset in range(self.num_fake_nodes):
            fake_idx = self.num_original_nodes + fake_offset
            linked = set()
            for _ in range(int(self.args.k_edges)):
                target = targets[pos % len(targets)]
                pos += 1
                tries = 0
                while target in linked and tries < 20:
                    target = int(self._np_rng.integers(0, self.num_original_nodes))
                    tries += 1
                if target not in linked:
                    edges.append([fake_idx, target])
                    linked.add(target)

        if not edges:
            return torch.empty((2, 0), dtype=torch.long, device=self.device)
        return torch.tensor(edges, dtype=torch.long, device=self.device).t().contiguous()

    def _smooth_map(self, params):
        center = (self.alpha + self.beta) / 2.0
        radius = (self.beta - self.alpha) / 2.0
        return center + radius * torch.sin(params)

    def _compose_graph(self, fake_features, fake_edges):
        final_x = torch.cat([self.original_data.x, fake_features], dim=0)
        original_edge_index = self._edge_index_from_adj(
            self.original_data.adj_t,
            self.num_original_nodes,
        )
        full_edge_index = torch.cat([original_edge_index, fake_edges], dim=1)
        total_nodes = self.num_original_nodes + fake_features.size(0)
        full_edge_index = to_undirected(full_edge_index, num_nodes=total_nodes)
        adj_t = self._build_adj_t(full_edge_index, total_nodes)
        return final_x, full_edge_index, adj_t

    def _optimize_fake_features(self, fake_edges):
        params = self._torch_randn(
            (self.num_fake_nodes, self.num_features),
            device=self.device,
        ) * 0.01
        params.requires_grad_(True)

        optimizer = torch.optim.Adam([params], lr=self.lr)
        target_pool = torch.arange(self.num_original_nodes, device=self.device)
        labels = self.pseudo_labels.to(self.device)

        self.surrogate.eval()
        for _ in range(self.feature_epochs):
            optimizer.zero_grad()
            fake_features = self._smooth_map(params)
            final_x, _, adj_t = self._compose_graph(fake_features, fake_edges)
            logits = self.surrogate(final_x, adj_t)
            loss = -F.cross_entropy(logits[target_pool], labels[target_pool])
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            return self._smooth_map(params).detach()

    def get_poisoned_data(self):
        self._train_surrogate()
        fake_edges = self._generate_fake_edges()
        fake_features = self._optimize_fake_features(fake_edges)
        final_x, full_edge_index, adj_t = self._compose_graph(fake_features, fake_edges)

        new_num_nodes = self.num_original_nodes + self.num_fake_nodes
        train_mask = torch.zeros(new_num_nodes, dtype=torch.bool, device=self.device)
        val_mask = torch.zeros(new_num_nodes, dtype=torch.bool, device=self.device)
        test_mask = torch.zeros(new_num_nodes, dtype=torch.bool, device=self.device)
        train_mask[:self.num_original_nodes] = self.original_data.train_mask
        val_mask[:self.num_original_nodes] = self.original_data.val_mask
        test_mask[:self.num_original_nodes] = self.original_data.test_mask
        train_mask[self.num_original_nodes:] = True
        val_mask[self.num_original_nodes:] = False
        test_mask[self.num_original_nodes:] = False

        y = torch.zeros(new_num_nodes, dtype=torch.long, device=self.device)
        y[:self.num_original_nodes] = self.original_data.y
        y[self.num_original_nodes:] = self.fake_label_ids

        poisoned_data = Data(
            x=final_x,
            edge_index=full_edge_index,
            y=y,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
        )
        poisoned_data.adj_t = adj_t
        poisoned_data.num_classes = self.num_classes

        self.fake_edges = fake_edges
        self.fake_features = fake_features
        stats = TDGIAStats(
            num_fake_nodes=self.num_fake_nodes,
            num_fake_edges=int(fake_edges.size(1)),
        )
        return poisoned_data, fake_features, self.fake_labels, fake_edges, stats
