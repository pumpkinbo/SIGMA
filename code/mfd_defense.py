import math
from itertools import combinations

import torch
from torch_sparse import SparseTensor

class MFDDefense:

    def __init__(
        self,
        x_eps,
        data_range,
        attack_m=-1,
        filter_ratio=0.0,
        min_support=3,
        z_threshold=3.0,
        pair_weight=1.0,
        tol=1e-6,
    ):
        self.x_eps = x_eps
        self.alpha, self.beta = data_range
        self.attack_m = attack_m
        self.filter_ratio = max(0.0, float(filter_ratio or 0.0))
        self.min_support = max(1, int(min_support))
        self.z_threshold = float(z_threshold)
        self.pair_weight = float(pair_weight)
        self.tol = float(tol)

    def _mbm_m(self, d):
        if math.isinf(self.x_eps):
            return d
        if self.attack_m == -1:
            return int(max(1, min(d, math.floor(self.x_eps / 2.18))))
        return int(max(1, min(d, self.attack_m)))

    def _mbm_values(self, d):
        m = self._mbm_m(d)
        rectifier_midpoint = (self.alpha + self.beta) / 2.0
        if math.isinf(self.x_eps):
            rectifier_scale = (self.beta - self.alpha) / 2.0
            sign_high_prob = 1.0
        else:
            em = math.exp(self.x_eps / m)
            rectifier_scale = (
                d * (self.beta - self.alpha) / (2.0 * m) * (em + 1.0) / (em - 1.0)
            )
            sign_high_prob = em / (em + 1.0)
        return m, rectifier_midpoint, rectifier_scale, sign_high_prob

    def _threshold(self, n, probability):
        expected = n * probability
        variance = n * probability * max(0.0, 1.0 - probability)
        return int(math.ceil(max(self.min_support, expected + self.z_threshold * math.sqrt(variance))))

    def _tokenize(self, x):
        n, d = x.size()
        m, rectifier_midpoint, rectifier_scale, sign_high_prob = self._mbm_values(d)
        tolerance = max(self.tol, self.tol * abs(rectifier_scale))
        sampled = torch.abs(x - rectifier_midpoint) > tolerance
        positive = x > rectifier_midpoint

        tokens_by_node = []
        token_support = torch.zeros(2 * d, dtype=torch.long, device=x.device)
        for node_idx in range(n):
            dims = sampled[node_idx].nonzero(as_tuple=False).view(-1)
            if dims.numel() == 0:
                tokens_by_node.append([])
                continue
            signs = positive[node_idx, dims].long()
            tokens = (dims * 2 + signs).long()
            token_support[tokens] += 1
            tokens_by_node.append(tokens.cpu().tolist())

        expected_token_support = n * (m / d) * sign_high_prob
        token_threshold = self._threshold(n, (m / d) * sign_high_prob)
        if m > 1 and d > 1:
            pair_probability = (m * (m - 1) / (d * (d - 1))) * (sign_high_prob ** 2)
        else:
            pair_probability = 0.0
        expected_pair_support = n * pair_probability
        pair_threshold = self._threshold(n, pair_probability) if pair_probability > 0 else math.inf
        return {
            "tokens_by_node": tokens_by_node,
            "token_support": token_support,
            "token_threshold": token_threshold,
            "expected_token_support": expected_token_support,
            "pair_threshold": pair_threshold,
            "expected_pair_support": expected_pair_support,
        }

    def _score_nodes(self, tokenized, num_nodes):
        token_support = tokenized["token_support"]
        hot_tokens = set(
            torch.nonzero(token_support >= tokenized["token_threshold"], as_tuple=False).view(-1).cpu().tolist()
        )

        pair_support = {}
        if math.isfinite(tokenized["pair_threshold"]):
            for tokens in tokenized["tokens_by_node"]:
                for pair in combinations(sorted(tokens), 2):
                    pair_support[pair] = pair_support.get(pair, 0) + 1
        hot_pairs = {
            pair for pair, support in pair_support.items() if support >= tokenized["pair_threshold"]
        }

        scores = torch.zeros(num_nodes, dtype=torch.float32)
        for node_idx, tokens in enumerate(tokenized["tokens_by_node"]):
            token_score = sum(1 for token in tokens if token in hot_tokens)
            pair_score = 0
            if hot_pairs:
                pair_score = sum(1 for pair in combinations(sorted(tokens), 2) if pair in hot_pairs)
            scores[node_idx] = token_score + self.pair_weight * pair_score
        return scores, hot_tokens, hot_pairs

    def _filter_graph(self, data, suspicious_mask):
        defended = data.clone()
        if hasattr(defended, "train_mask"):
            train_mask = defended.train_mask.clone()
            train_mask[suspicious_mask] = False
            defended.train_mask = train_mask

        row, col, value = defended.adj_t.coo()
        keep = ~(suspicious_mask[row] | suspicious_mask[col])
        kept_value = value[keep] if value is not None else None
        defended.adj_t = SparseTensor(
            row=row[keep],
            col=col[keep],
            value=kept_value,
            sparse_sizes=defended.adj_t.sparse_sizes(),
        ).to(row.device)
        return defended

    def __call__(self, data):
        num_nodes = data.num_nodes
        tokenized = self._tokenize(data.x)
        scores, hot_tokens, hot_pairs = self._score_nodes(tokenized, num_nodes)
        positive = scores > 0
        max_filter = int(math.ceil(num_nodes * self.filter_ratio))
        suspicious_mask = torch.zeros(num_nodes, dtype=torch.bool, device=data.x.device)

        if max_filter > 0 and positive.any():
            positive_indices = positive.nonzero(as_tuple=False).view(-1)
            positive_scores = scores[positive_indices.cpu()].to(data.x.device)
            k = min(max_filter, positive_indices.numel())
            _, order = torch.topk(positive_scores, k=k, largest=True)
            selected = positive_indices.to(data.x.device)[order]
            suspicious_mask[selected] = True

        defended = self._filter_graph(data, suspicious_mask)
        stats = {
            "suspicious_mask": suspicious_mask,
            "suspicious_nodes": int(suspicious_mask.sum().item()),
            "hot_tokens": len(hot_tokens),
            "hot_pairs": len(hot_pairs),
            "token_threshold": tokenized["token_threshold"],
            "pair_threshold": tokenized["pair_threshold"] if math.isfinite(tokenized["pair_threshold"]) else "N/A",
            "expected_token_support": tokenized["expected_token_support"],
            "expected_pair_support": tokenized["expected_pair_support"],
        }
        return defended, stats
