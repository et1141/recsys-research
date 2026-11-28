"""Causal SASRec backbone and an optional output-only static user residual.

Block order follows kang205/SASRec's model.py and modules.py: normalized
queries, unnormalized keys/values, normalized-query residual, then a normalized
pointwise feed-forward residual. There is no attention output projection.
"""

import math
from numbers import Integral

import torch
from torch import nn


class _Block(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width, eps=1e-8)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.attention_dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.LayerNorm(width, eps=1e-8)
        self.feedforward = nn.Sequential(
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.Dropout(dropout),
        )

    def forward(self, states: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        batch, length, width = states.shape
        normalized = self.attention_norm(states)

        def split(value):
            return value.reshape(batch, length, self.heads, -1).transpose(1, 2)

        queries = split(self.query(normalized))
        keys = split(self.key(states))
        values = split(self.value(states))
        logits = queries @ keys.transpose(-1, -2) / math.sqrt(width // self.heads)
        causal = torch.ones(length, length, dtype=torch.bool, device=states.device)
        allowed = causal.tril()[None, None] & valid[:, None, None, :]
        # Finite masked logits also keep entirely padded query rows finite.
        weights = torch.softmax(
            logits.masked_fill(~allowed, torch.finfo(logits.dtype).min), -1
        )
        weights = weights * allowed * valid[:, None, :, None]
        attention = self.attention_dropout(weights) @ values
        states = normalized + attention.transpose(1, 2).reshape(batch, length, width)
        normalized = self.feedforward_norm(states)
        states = normalized + self.feedforward(normalized)
        return states.masked_fill(~valid.unsqueeze(-1), 0)


class SASRec(nn.Module):
    """Encode padded item histories; item/user table sizes include padding ID 0.

    Learned absolute positions follow the author implementation. Histories use
    left padding and at most ``max_length`` columns. ``forward`` always returns
    backbone states, independent of users. ``output_states`` and ``query`` add
    the optional trainable user vector after the final normalization only.
    """

    def __init__(
        self,
        n_items: int,
        *,
        n_users: int | None = None,
        embedding_size: int = 64,
        max_length: int = 50,
        n_blocks: int = 2,
        n_heads: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        for name, value in (
            ("n_items", n_items),
            ("embedding_size", embedding_size),
            ("max_length", max_length),
            ("n_blocks", n_blocks),
            ("n_heads", n_heads),
        ):
            if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if n_users is not None and (
            not isinstance(n_users, Integral)
            or isinstance(n_users, bool)
            or n_users <= 0
        ):
            raise ValueError("n_users must be a positive integer or None")
        if embedding_size % n_heads:
            raise ValueError("embedding_size must be divisible by n_heads")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.n_items, self.n_users = n_items, n_users
        self.n_heads = n_heads
        self.embedding_size, self.max_length = embedding_size, max_length
        self.item_embedding = nn.Embedding(n_items, embedding_size, padding_idx=0)
        self.position_embedding = nn.Embedding(max_length, embedding_size)
        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [_Block(embedding_size, n_heads, dropout) for _ in range(n_blocks)]
        )
        self.final_norm = nn.LayerNorm(embedding_size, eps=1e-8)
        # Xavier initialization matches the author's TF embedding default.
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()
        # Build the optional treatment only after the backbone RNG consumption.
        self.user_embedding = (
            nn.Embedding(n_users, embedding_size, padding_idx=0)
            if n_users is not None
            else None
        )
        if self.user_embedding is not None:
            nn.init.xavier_uniform_(self.user_embedding.weight)
        with torch.no_grad():
            if self.user_embedding is not None:
                self.user_embedding.weight[0].zero_()

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """Return causal backbone states [batch, length, width], zero at padding."""
        if sequences.ndim != 2 or not 0 < sequences.shape[1] <= self.max_length:
            raise ValueError(
                "sequences must have shape [batch, length] within max_length"
            )
        valid = sequences.ne(0)
        positions = torch.arange(sequences.shape[1], device=sequences.device)
        states = self.item_embedding(sequences) * math.sqrt(self.embedding_size)
        states = self.embedding_dropout(states + self.position_embedding(positions))
        states = states.masked_fill(~valid.unsqueeze(-1), 0)
        for block in self.blocks:
            states = block(states, valid)
        return self.final_norm(states).masked_fill(~valid.unsqueeze(-1), 0)

    def output_states(
        self, sequences: torch.Tensor, user_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return prediction states h_t + p_u (or h_t for the pure variant)."""
        states = self(sequences)
        if self.user_embedding is not None:
            if user_ids is None or user_ids.shape != sequences.shape[:1]:
                raise ValueError(
                    "user_ids must have shape [batch] for the residual variant"
                )
            states = states + self.user_embedding(user_ids).unsqueeze(1)
        return states.masked_fill(sequences.eq(0).unsqueeze(-1), 0)

    def query(
        self, sequences: torch.Tensor, user_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the last real prediction state; empty histories return zero."""
        states = self.output_states(sequences, user_ids)
        positions = torch.arange(sequences.shape[1], device=sequences.device)
        last = positions.expand_as(sequences).masked_fill(sequences.eq(0), -1).amax(1)
        query = states[
            torch.arange(sequences.shape[0], device=sequences.device), last.clamp_min(0)
        ]
        return query.masked_fill(last.lt(0).unsqueeze(-1), 0)

    def score(
        self,
        sequences: torch.Tensor,
        candidate_ids: torch.Tensor,
        user_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score shared [C] or per-user [B,C] candidates with the tied item table."""
        query = self.query(sequences, user_ids)
        candidates = self.item_embedding(candidate_ids)
        if candidate_ids.ndim == 1:
            return query @ candidates.T
        if candidate_ids.ndim == 2 and candidate_ids.shape[0] == sequences.shape[0]:
            return (query.unsqueeze(1) * candidates).sum(-1)
        raise ValueError(
            "candidate_ids must have shape [candidates] or [batch, candidates]"
        )
