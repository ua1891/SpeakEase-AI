"""Day 6 — PyTorch LSTM Next-Word Model, Vocabulary, and Dataset.

Architecture (matching Proposal Table 4.2):
  Token IDs (batch, seq_len=6) -> Embedding(vocab_size, 128, pad=0)
  -> LSTM(128, 128, batch_first=True) -> Dropout -> Linear(128, vocab_size)

Vocabulary is ALWAYS built strictly from the training split.
Left-padding ensures the final timestep always aligns with the most recent word.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset

WORD_RE = re.compile(r"[A-Za-z0-9']+")
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1


def tokenize_words(text: str) -> list[str]:
    return [w for w in WORD_RE.findall(str(text).lower()) if w]


class Vocabulary:
    def __init__(self, stoi: dict[str, int]):
        self.stoi = stoi
        self.itos = {idx: tok for tok, idx in stoi.items()}

    def __len__(self) -> int:
        return len(self.stoi)

    @classmethod
    def build_from_train(
        cls,
        prefixes: list[str],
        next_words: list[str],
        min_freq: int = 2,
        max_size: int = 8000,
    ) -> "Vocabulary":
        counts: Counter[str] = Counter()
        for pref in prefixes:
            counts.update(tokenize_words(pref))
        for w in next_words:
            tok = str(w).strip().lower()
            if tok:
                counts[tok] += 1

        stoi = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
        for tok, freq in counts.most_common():
            if freq < min_freq:
                break
            if tok in stoi:
                continue
            stoi[tok] = len(stoi)
            if len(stoi) >= max_size:
                break
        return cls(stoi)

    def encode_prefix(self, prefix: str, max_len: int = 6) -> list[int]:
        toks = tokenize_words(prefix)[-max_len:]
        ids = [self.stoi.get(t, UNK_ID) for t in toks]
        # Left-pad so index -1 is always the latest input token
        if len(ids) < max_len:
            ids = [PAD_ID] * (max_len - len(ids)) + ids
        return ids

    def encode_word(self, word: str) -> int:
        return self.stoi.get(str(word).strip().lower(), UNK_ID)

    def decode_id(self, idx: int) -> str:
        return self.itos.get(idx, UNK_TOKEN)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"stoi": self.stoi}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["stoi"])


class NextWordDataset(Dataset):
    """Dataset of left-padded prefix IDs and next-word target IDs."""

    def __init__(
        self,
        prefixes: list[str],
        next_words: list[str],
        vocab: Vocabulary,
        max_len: int = 6,
    ):
        self.raw_targets = [str(w).strip().lower() for w in next_words]
        self.x = torch.tensor(
            [vocab.encode_prefix(p, max_len=max_len) for p in prefixes],
            dtype=torch.long,
        )
        self.y = torch.tensor(
            [vocab.encode_word(w) for w in self.raw_targets],
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


class NextWordLSTM(nn.Module):
    """Embedding -> LSTM -> Dropout -> Linear next-word predictor."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(input_ids)            # (B, T, E)
        out, _ = self.lstm(emb)                    # (B, T, H)
        last_hidden = self.dropout(out[:, -1, :])  # (B, H)
        logits = self.fc(last_hidden)              # (B, V)
        return logits
