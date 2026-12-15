# Vendored verbatim from furrutiav/strassen-attention-neurips25 (commit
# 431ddc8, Apache-2.0), path data/match3/collate_fn.py. See dataset.py.
import torch
import torch.nn.functional as F


def collate_fn(batch):

    max_shape = max(item["shape"] for item in batch)
    padding = [max_shape - item["shape"] for item in batch]

    seq_padded = torch.stack([
        F.pad(item["seq_input"], (0, pad), mode="constant", value=0)
        for item, pad in zip(batch, padding)
    ])
    labels = torch.stack([
        F.pad(item["labels"], (0, pad), mode="constant", value=-100)
        for item, pad in zip(batch, padding)
    ])
    attention_mask = torch.stack([
        F.pad(
            torch.ones(item["shape"], dtype=torch.int64),
            (0, pad),
            mode="constant",
            value=0,)
        for item, pad in zip(batch, padding)
    ])

    position = torch.arange(max_shape).unsqueeze(0).expand(len(batch), -1)

    return {
        "seq": seq_padded.unsqueeze(-1),
        "batch_mask": {
            "attention_mask": attention_mask == 0,
            "mask": None,
        },
        "label": labels,
        "shape": position,
        "position": position.unsqueeze(-1),
    }
