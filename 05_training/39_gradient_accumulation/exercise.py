import torch

def gradient_accumulation_step(
    param: torch.Tensor, microbatch_inputs: list[torch.Tensor],
    microbatch_targets: list[torch.Tensor], lr: float,
) -> dict:
    # TODO: accumulate microbatch gradients into the full-batch gradient and take one SGD step
    pass
