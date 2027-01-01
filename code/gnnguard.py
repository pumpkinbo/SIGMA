import math

import torch
import torch.nn.functional as F
from torch.nn import Dropout, SELU
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_sparse import SparseTensor

from models import KProp

class GNNGuardMixin:
    def _init_gnnguard(self, prune_threshold=0.5, memory_init=0.5):
        self.prune_threshold = float(prune_threshold)
        memory_init = min(max(float(memory_init), 1e-4), 1.0 - 1e-4)
        self.memory_logit = torch.nn.Parameter(
            torch.tensor(math.log(memory_init / (1.0 - memory_init)), dtype=torch.float32)
        )
        self.edge_prune = torch.nn.Linear(2, 1, bias=False)
        torch.nn.init.ones_(self.edge_prune.weight)

    @staticmethod
    def _adj_coo(adj_t):
        row, col, value = adj_t.coo()
        if value is None:
            value = torch.ones(row.size(0), device=row.device)
        return row, col, value

    @staticmethod
    def _sparse_sizes(adj_t):
        try:
            return adj_t.sparse_sizes()
        except AttributeError:
            return adj_t.sizes()

    def _reverse_edge_values(self, row, col, values, num_nodes):
        if values.numel() == 0:
            return values
        key = row * num_nodes + col
        reverse_key = col * num_nodes + row
        order = torch.argsort(key)
        sorted_key = key[order]
        pos = torch.searchsorted(sorted_key, reverse_key)
        valid = (pos < sorted_key.numel()) & (sorted_key[pos.clamp(max=max(sorted_key.numel() - 1, 0))] == reverse_key)
        reverse_values = torch.zeros_like(values)
        if valid.any():
            reverse_values[valid] = values[order[pos[valid]]]
        return reverse_values

    def _guarded_adj(self, h, adj_t, previous_omega=None):
        row, col, base_value = self._adj_coo(adj_t)
        row = row.to(h.device)
        col = col.to(h.device)
        base_value = base_value.to(h.device).to(h.dtype)
        num_nodes = h.size(0)

        sim = F.cosine_similarity(h[row], h[col], dim=1)
        sim = torch.relu(torch.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0))

        denom = torch.zeros(num_nodes, device=h.device, dtype=h.dtype)
        denom.index_add_(0, row, sim)
        n_hat = torch.zeros(num_nodes, device=h.device, dtype=h.dtype)
        n_hat.index_add_(0, row, torch.ones_like(sim))
        alpha = sim / denom[row].clamp_min(1e-12)
        alpha = alpha * (n_hat[row] / (n_hat[row] + 1.0).clamp_min(1e-12))

        alpha_reverse = self._reverse_edge_values(row, col, alpha, num_nodes)
        prune_features = torch.stack([alpha, alpha_reverse], dim=1)
        keep_prob = torch.sigmoid(self.edge_prune(prune_features)).view(-1)
        hard_keep = (keep_prob >= self.prune_threshold).to(h.dtype)
        keep_gate = hard_keep + keep_prob - keep_prob.detach()
        pruned_alpha = alpha * keep_gate

        if previous_omega is None:
            omega = pruned_alpha
        else:
            beta = torch.sigmoid(self.memory_logit).to(h.dtype)
            omega = beta * previous_omega.to(h.device).to(h.dtype) + (1.0 - beta) * pruned_alpha

        weighted_value = base_value * omega
        guarded_adj = SparseTensor(
            row=row,
            col=col,
            value=weighted_value,
            sparse_sizes=self._sparse_sizes(adj_t),
        )
        return guarded_adj, omega

class GNNGuardBackbone(torch.nn.Module, GNNGuardMixin):
    def __init__(self, input_dim, output_dim, model, hidden_dim, dropout, prune_threshold, memory_init):
        super().__init__()
        self._init_gnnguard(prune_threshold=prune_threshold, memory_init=memory_init)
        self.activation = SELU(inplace=True)
        self.dropout = Dropout(p=dropout)
        if model == "gcn":
            self.conv1 = GCNConv(input_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, output_dim)
        elif model == "sage":
            self.conv1 = SAGEConv(in_channels=input_dim, out_channels=hidden_dim, normalize=False, root_weight=True)
            self.conv2 = SAGEConv(in_channels=hidden_dim, out_channels=output_dim, normalize=False, root_weight=True)
        elif model == "gat":
            heads = 4
            self.conv1 = GATConv(input_dim, hidden_dim, heads=heads, concat=True)
            self.conv2 = GATConv(heads * hidden_dim, output_dim, heads=1, concat=False)
        else:
            raise ValueError(f"Unsupported GNNGuard backbone: {model}")

    def forward(self, x, adj_t):
        guarded_adj_1, omega_1 = self._guarded_adj(x, adj_t)
        x = self.conv1(x, guarded_adj_1)
        x = self.activation(x)
        x = self.dropout(x)
        guarded_adj_2, omega_2 = self._guarded_adj(x, adj_t, previous_omega=omega_1)
        x = self.conv2(x, guarded_adj_2)
        return x, guarded_adj_2, omega_2

class GNNGuardNodeClassifier(torch.nn.Module):
    def __init__(
            self,
            input_dim,
            num_classes,
            model: dict(help='backbone GNN model', choices=['gcn', 'sage', 'gat']) = 'sage',
            hidden_dim: dict(help='dimension of the hidden layers') = 16,
            dropout: dict(help='dropout rate (between zero and one)') = 0.0,
            x_steps: dict(help='KProp step parameter for features', option='-kx') = 0,
            y_steps: dict(help='KProp step parameter for labels', option='-ky') = 0,
            forward_correction: dict(help='applies forward loss correction', option='--forward') = True,
            gnnguard_prune_threshold: dict(help='GNNGuard pruning threshold P0') = 0.5,
            gnnguard_memory_init: dict(help='initial layer-wise memory coefficient') = 0.5,
            gnnguard_guard_kprop: dict(help='use guarded adjacency for LPGNN KProp') = False,
    ):
        super().__init__()
        self.guard_kprop = gnnguard_guard_kprop
        self.x_prop = KProp(
            steps=x_steps,
            aggregator='add',
            add_self_loops=False,
            normalize=True,
            cached=not gnnguard_guard_kprop,
        )
        self.y_prop = KProp(steps=y_steps, aggregator='add', add_self_loops=False, normalize=True, cached=False,
                            transform=torch.nn.Softmax(dim=1))
        self.gnn = GNNGuardBackbone(
            input_dim=input_dim,
            output_dim=num_classes,
            model=model,
            hidden_dim=hidden_dim,
            dropout=dropout,
            prune_threshold=gnnguard_prune_threshold,
            memory_init=gnnguard_memory_init,
        )
        self.cached_yt = None
        self.forward_correction = forward_correction

    def forward(self, data):
        x, adj_t = data.x, data.adj_t
        if self.guard_kprop:
            x_guard_adj, _ = self.gnn._guarded_adj(x, adj_t)
            x = self.x_prop(x, x_guard_adj)
        else:
            x = self.x_prop(x, adj_t)

        logits, guarded_adj, _ = self.gnn(x, adj_t)
        p_y_x = F.softmax(logits, dim=1)
        p_yp_x = torch.matmul(p_y_x, data.T) if self.forward_correction else p_y_x
        y_adj = guarded_adj if self.guard_kprop else data.adj_t
        p_yt_x = self.y_prop(p_yp_x, y_adj)
        return p_y_x, p_yp_x, p_yt_x

    def training_step(self, data):
        p_y_x, p_yp_x, p_yt_x = self(data)
        if self.cached_yt is None:
            yp = data.y.clone().float()
            yp[data.test_mask] = 0
            with torch.no_grad():
                y_adj = data.adj_t
                if self.guard_kprop:
                    y_adj, _ = self.gnn._guarded_adj(data.x, data.adj_t)
                self.cached_yt = self.y_prop(yp, y_adj).detach()

        loss = self.cross_entropy_loss(p_y=p_yt_x[data.train_mask], y=self.cached_yt[data.train_mask], weighted=False)
        metrics = {
            'train/loss': loss.item(),
            'train/acc': self.accuracy(pred=p_y_x[data.train_mask], target=data.y[data.train_mask]) * 100,
            'train/maxacc': data.T[0, 0].item() * 100,
        }
        return loss, metrics

    def validation_step(self, data):
        p_y_x, p_yp_x, p_yt_x = self(data)
        metrics = {
            'val/loss': self.cross_entropy_loss(p_yp_x[data.val_mask], data.y[data.val_mask]).item(),
            'val/acc': self.accuracy(pred=p_y_x[data.val_mask], target=data.y[data.val_mask]) * 100,
            'test/acc': self.accuracy(pred=p_y_x[data.test_mask], target=data.y[data.test_mask]) * 100,
        }
        return metrics

    @staticmethod
    def accuracy(pred, target):
        from torch_geometric.utils import accuracy as accuracy_1d
        pred = pred.argmax(dim=1) if len(pred.size()) > 1 else pred
        target = target.argmax(dim=1) if len(target.size()) > 1 else target
        return accuracy_1d(pred=pred, target=target)

    @staticmethod
    def cross_entropy_loss(p_y, y, weighted=False):
        y_onehot = F.one_hot(y.argmax(dim=1))
        loss = -torch.log(p_y + 1e-20) * y_onehot
        loss *= y if weighted else 1
        loss = loss.sum(dim=1).mean()
        return loss
