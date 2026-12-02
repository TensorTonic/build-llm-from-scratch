import torch


def speculative_sampling(
    draft_tokens: torch.Tensor, draft_probabilities: torch.Tensor,
    target_probabilities: torch.Tensor, acceptance_random_values: torch.Tensor,
    residual_random_value: "int | float",
) -> dict:
    # TODO: accept draft tokens in order, then replace the first rejected one from the residual
    pass
