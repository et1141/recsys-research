"""LightGCN (arXiv:2002.02126), without dropout or feature transforms."""

from collections.abc import Collection, Mapping
from numbers import Integral

import torch
from torch import nn


def normalized_bipartite_graph(
    n_users: int, n_items: int, train: Mapping[int, Collection[int]]
) -> torch.Tensor:
    """Build D^-1/2 A D^-1/2 from binary training edges only.

    Both ID spaces include padding ID zero, which must have no edges. Duplicate
    interactions are rejected rather than silently increasing their weight.
    Isolated nodes have zero rows; no self loops are added.
    """
    for size in (n_users, n_items):
        if not isinstance(size, Integral) or isinstance(size, bool) or size <= 0:
            raise ValueError("graph sizes must be positive integers")
    users, items = [], []
    for user, history in train.items():
        if (
            not isinstance(user, Integral)
            or isinstance(user, bool)
            or not 0 < user < n_users
        ):
            raise ValueError("training user outside non-padding user map")
        seen = set()
        for item in history:
            if (
                not isinstance(item, Integral)
                or isinstance(item, bool)
                or not 0 < item < n_items
            ):
                raise ValueError("training item outside non-padding item map")
            if item in seen:
                raise ValueError("duplicate training interaction")
            seen.add(item)
            users.append(int(user))
            items.append(n_users + int(item))
    source = torch.tensor(users + items, dtype=torch.long)
    target = torch.tensor(items + users, dtype=torch.long)
    degree = torch.bincount(source, minlength=n_users + n_items).float()
    values = (degree[source] * degree[target]).rsqrt()
    return torch.sparse_coo_tensor(
        torch.stack((source, target)), values, (n_users + n_items,) * 2
    ).coalesce()


class LightGCN(nn.Module):
    """Trainable layer-zero embeddings and a fixed, train-only interaction graph.

    Normal(0, 0.1) initialization follows the authors' PyTorch implementation.
    Padding remains zero; isolated real nodes retain E^(0)/(K+1). No propagated
    embeddings are cached, so parameter updates and checkpoint loads take effect
    on the next forward call.
    """

    USER_ID, ITEM_ID, NEG_ITEM_ID = "user_id", "item_id", "neg_item_id"
    normalized_graph: torch.Tensor

    def __init__(
        self,
        n_users: int,
        n_items: int,
        train: Mapping[int, Collection[int]],
        *,
        embedding_size: int = 64,
        n_layers: int = 3,
    ):
        super().__init__()
        if (
            not isinstance(n_layers, Integral)
            or isinstance(n_layers, bool)
            or n_layers < 0
        ):
            raise ValueError("n_layers must be a nonnegative integer")
        if (
            not isinstance(embedding_size, Integral)
            or isinstance(embedding_size, bool)
            or embedding_size <= 0
        ):
            raise ValueError("embedding_size must be a positive integer")
        graph = normalized_bipartite_graph(n_users, n_items, train)
        self.n_users, self.n_items, self.n_layers = n_users, n_items, n_layers
        self.user_embedding = nn.Embedding(n_users, embedding_size, padding_idx=0)
        self.item_embedding = nn.Embedding(n_items, embedding_size, padding_idx=0)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
        with torch.no_grad():
            self.user_embedding.weight[0].zero_()
            self.item_embedding.weight[0].zero_()
        self.register_buffer("normalized_graph", graph)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        layer = torch.cat((self.user_embedding.weight, self.item_embedding.weight))
        combined = layer
        for _ in range(self.n_layers):
            layer = torch.sparse.mm(self.normalized_graph, layer)
            combined = combined + layer
        users, items = (combined / (self.n_layers + 1)).split(
            (self.n_users, self.n_items)
        )
        return users, items
