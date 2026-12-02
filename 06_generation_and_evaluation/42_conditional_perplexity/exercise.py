import torch


def conditional_perplexity(
    logits: torch.Tensor, target_ids: torch.Tensor, response_mask: torch.Tensor,
) -> dict:
    # TODO: average the negative log likelihood over masked-in tokens and exponentiate it
    pass
