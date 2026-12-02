import torch

def parameter_matched_swiglu(
    x: torch.Tensor, w_g: torch.Tensor, w_v: torch.Tensor,
    w_o: torch.Tensor, base_params: int,
) -> dict:
    # TODO: pick the hidden width from the budget and run the SwiGLU block
    pass
