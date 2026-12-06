"""Dataset for paired source/target text used by the encoder-decoder model."""

import json
from typing import Any

import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset


class Seq2SeqDataset(Dataset):
    """Read JSONL rows with ``source`` and ``target`` text fields.

    ``input`` and ``output`` work as alternate field names. Each sequence gets
    a BOS token, an EOS token and right padding. Labels are the target IDs
    shifted by one position inside ``collate_seq2seq``.
    """

    def __init__(
        self,
        path: str,
        tokenizer_path: str,
        max_src_len: int = 256,
        max_tgt_len: int = 128,
    ):
        self.rows: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                source = row.get("source", row.get("input"))
                target = row.get("target", row.get("output"))
                if isinstance(source, str) and isinstance(target, str):
                    self.rows.append({"source": source, "target": target})

        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.bos_id = self.tokenizer.token_to_id("<|im_start|>")
        self.eos_id = self.tokenizer.token_to_id("<|im_end|>")
        self.pad_id = self.tokenizer.token_to_id("<pad>")
        if self.bos_id is None or self.eos_id is None or self.pad_id is None:
            raise ValueError("tokenizer must define pad, im_start and im_end tokens")

    def _encode(self, text: str, max_len: int) -> list[int]:
        room = max_len - 2
        ids = self.tokenizer.encode(text).ids[:room]
        ids = [self.bos_id, *ids, self.eos_id]
        return ids + [self.pad_id] * (max_len - len(ids))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        src = self._encode(row["source"], self.max_src_len)
        tgt = self._encode(row["target"], self.max_tgt_len)
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)


def collate_seq2seq(batch):
    """Return source IDs, decoder input IDs and shifted label IDs."""
    sources, targets = zip(*batch)
    src = torch.stack(sources)
    tgt = torch.stack(targets)
    return src, tgt[:, :-1], tgt[:, 1:]
