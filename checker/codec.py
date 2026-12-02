try:
    import numpy as np
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None

TORCH_DTYPES = ["float32", "float64", "bfloat16", "int64", "int32", "int8", "uint8", "bool"]


class Rng:
    def __init__(self, seed):
        self.seed = seed


def is_rng(value):
    return np is not None and isinstance(value, np.random.Generator)


def is_tensor(value):
    return torch is not None and isinstance(value, torch.Tensor)


def is_array(value):
    return np is not None and isinstance(value, np.ndarray)


def is_np_scalar(value):
    return np is not None and isinstance(value, np.generic)


def encode(value):
    if is_tensor(value):
        stored = {"__tensor__": value.detach().tolist(), "dtype": str(value.dtype).replace("torch.", ""), "shape": list(value.shape)}
        if not value.is_contiguous():
            stored["contiguous"] = False
        if value.requires_grad:
            stored["requires_grad"] = True
            if value.grad is not None:
                stored["grad"] = value.grad.tolist()
        return stored
    if isinstance(value, Rng):
        return {"__rng__": value.seed}
    if is_array(value):
        return {"__ndarray__": value.tolist(), "dtype": str(value.dtype), "shape": list(value.shape)}
    if is_np_scalar(value):
        return value.item()
    if isinstance(value, tuple):
        return {"__tuple__": [encode(item) for item in value]}
    if isinstance(value, (set, frozenset)):
        return {"__set__": [encode(item) for item in sorted(value, key=repr)]}
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value) and not any(key.startswith("__") for key in value):
            return {key: encode(item) for key, item in value.items()}
        return {"__dict__": [[encode(key), encode(item)] for key, item in value.items()]}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"cannot store a value of type {type(value).__name__}")


def decode(value):
    if isinstance(value, list):
        return [decode(item) for item in value]
    if isinstance(value, dict):
        if "__tensor__" in value:
            if torch is None:
                raise ImportError("No module named 'torch'")
            tensor = torch.tensor(value["__tensor__"], dtype=getattr(torch, value["dtype"])).reshape(value["shape"])
            if not value.get("contiguous", True) and tensor.dim() >= 2:
                tensor = tensor.transpose(0, -1).contiguous().transpose(0, -1)
            elif not value.get("contiguous", True) and tensor.dim() == 1 and tensor.numel() > 1:
                tensor = torch.stack([tensor, tensor], dim=1)[:, 0]
            if value.get("requires_grad"):
                tensor.requires_grad_(True)
                if "grad" in value:
                    tensor.grad = torch.tensor(value["grad"], dtype=tensor.dtype).reshape(value["shape"])
            return tensor
        if "__rng__" in value:
            if np is None:
                raise ImportError("No module named 'numpy'")
            return np.random.default_rng(value["__rng__"])
        if "__ndarray__" in value:
            if np is None:
                raise ImportError("No module named 'numpy'")
            return np.array(value["__ndarray__"], dtype=value["dtype"]).reshape(value["shape"])
        if "__tuple__" in value:
            return tuple(decode(item) for item in value["__tuple__"])
        if "__set__" in value:
            return {freeze(decode(item)) for item in value["__set__"]}
        if "__dict__" in value:
            return {freeze(decode(key)): decode(item) for key, item in value["__dict__"]}
        return {key: decode(item) for key, item in value.items()}
    return value


def freeze(key):
    return tuple(freeze(item) for item in key) if isinstance(key, (list, tuple)) else key
