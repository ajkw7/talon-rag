"""PyTorch bi-encoder and cross-encoder architectures matching talon-embed."""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_TOKEN_ID = 0
UNK_TOKEN_ID = 1
SEP_TOKEN_ID = 2

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


class Vocab:
    """Word-level vocabulary aligned with `crates/talon-embed/src/tokenizer.rs`."""

    def __init__(self, token_to_id: dict[str, int], max_seq_len: int = 32) -> None:
        self.token_to_id = token_to_id
        self.max_seq_len = max_seq_len

    @classmethod
    def from_texts(cls, texts: list[str], max_seq_len: int = 32) -> Vocab:
        mapping: dict[str, int] = {
            "[pad]": PAD_TOKEN_ID,
            "[unk]": UNK_TOKEN_ID,
            "[sep]": SEP_TOKEN_ID,
        }
        next_id = 3
        for text in texts:
            for tok in tokenize(text):
                if tok not in mapping:
                    mapping[tok] = next_id
                    next_id += 1
        return cls(mapping, max_seq_len=max_seq_len)

    def encode(self, text: str) -> tuple[list[int], list[int]]:
        ids = [self.token_to_id.get(tok, UNK_TOKEN_ID) for tok in tokenize(text)][
            : self.max_seq_len
        ]
        real_len = len(ids)
        ids.extend([PAD_TOKEN_ID] * (self.max_seq_len - real_len))
        mask = [1] * real_len + [0] * (self.max_seq_len - real_len)
        return ids, mask

    def encode_pair(self, query: str, passage: str) -> tuple[list[int], list[int]]:
        budget = max(0, self.max_seq_len - 1)
        q_budget = budget // 2
        p_budget = budget - q_budget
        q_ids = [self.token_to_id.get(t, UNK_TOKEN_ID) for t in tokenize(query)][:q_budget]
        p_ids = [self.token_to_id.get(t, UNK_TOKEN_ID) for t in tokenize(passage)][:p_budget]
        ids = (q_ids + [SEP_TOKEN_ID] + p_ids)[: self.max_seq_len]
        real_len = len(ids)
        ids.extend([PAD_TOKEN_ID] * (self.max_seq_len - real_len))
        mask = [1] * real_len + [0] * (self.max_seq_len - real_len)
        return ids, mask

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.token_to_id, indent=2, sort_keys=True), encoding="utf-8")

    def __len__(self) -> int:
        return len(self.token_to_id)


def masked_mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return summed / denom


class BiEncoder(nn.Module):
    """Lightweight PyTorch bi-encoder with masked mean pooling and L2 normalization."""

    def __init__(self, vocab_size: int, hidden_dim: int = 32, out_dim: int = 32) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=PAD_TOKEN_ID)
        self.proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.embedding(input_ids)
        pooled = masked_mean_pool(hidden, attention_mask)
        projected = self.proj(pooled)
        return F.normalize(projected, p=2, dim=-1)


class CrossEncoder(nn.Module):
    """Lightweight PyTorch cross-encoder producing scalar relevance logits."""

    def __init__(self, vocab_size: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=PAD_TOKEN_ID)
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.embedding(input_ids)
        pooled = masked_mean_pool(hidden, attention_mask)
        return self.scorer(pooled).squeeze(-1)
