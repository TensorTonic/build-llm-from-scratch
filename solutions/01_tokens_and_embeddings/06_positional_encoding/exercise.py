import numpy as np


def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    positions = np.arange(seq_len, dtype=float)[:, None]
    columns = np.arange(d_model)
    exponents = 2 * (columns // 2) / d_model
    angles = positions / np.power(float(base), exponents)[None, :]
    return np.where(columns % 2 == 0, np.sin(angles), np.cos(angles))
