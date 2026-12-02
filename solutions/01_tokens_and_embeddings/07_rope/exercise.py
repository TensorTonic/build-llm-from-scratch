import torch


def rotary_embed(
    q: torch.Tensor, k: torch.Tensor,
    positions: torch.Tensor, inv_freq: torch.Tensor,
) -> dict:
    steps = positions.float()
    if steps.ndim == 1:
        steps = steps.unsqueeze(0)
    angles = steps[:, None, :, None] * inv_freq.float()
    cosine = torch.cos(angles)
    sine = torch.sin(angles)

    def rotate(tensor):
        values = tensor.float()
        even = values[..., 0::2]
        odd = values[..., 1::2]
        pairs = torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1)
        return pairs.flatten(-2).to(tensor.dtype)

    return {"q_rotated": rotate(q), "k_rotated": rotate(k)}
