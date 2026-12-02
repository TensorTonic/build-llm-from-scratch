import torch


def multiple_choice_likelihood(
    logits: torch.Tensor, token_ids: torch.Tensor, continuation_mask: torch.Tensor,
) -> dict:
    # TODO: sum masked target log probabilities per choice and pick the best choice
    pass
