import torch

def wsd_learning_rate(
    total_steps: int, warmup_steps: int, stable_steps: int,
    peak_learning_rate: "int | float", final_ratio: "int | float",
) -> torch.Tensor:
    # TODO: return the float64 learning rate for every step of a warmup-stable-decay schedule
    pass
