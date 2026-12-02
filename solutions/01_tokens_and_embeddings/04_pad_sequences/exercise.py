import numpy as np


def pad_sequences(seqs: list, pad_value: int = 0, max_len: "int | None" = None) -> np.ndarray:
    if not seqs:
        return np.empty((0, 0), dtype=int)
    length = max(len(seq) for seq in seqs) if max_len is None else max_len
    batch = np.full((len(seqs), length), pad_value, dtype=int)
    for row, seq in enumerate(seqs):
        kept = seq[:length]
        batch[row, :len(kept)] = kept
    return batch
