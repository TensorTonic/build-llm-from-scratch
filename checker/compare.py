import math

from checker.codec import is_array, is_np_scalar, is_tensor, np, torch


class Mismatch(Exception):
    pass


def describe(value):
    if is_tensor(value):
        return f"a tensor of shape {tuple(value.shape)} and dtype {str(value.dtype).replace('torch.', '')}"
    if is_array(value):
        return f"a NumPy array of shape {value.shape} and dtype {value.dtype}"
    if value is None:
        return "None"
    if isinstance(value, (list, tuple, set, dict)):
        return f"a {type(value).__name__} of {len(value)} items"
    return f"{type(value).__name__} {short(value)}"


def short(value):
    text = repr(value)
    return text if len(text) <= 120 else text[:117] + "..."


OPTIONS = {"ordered_keys": False, "int_as_float": False, "exact_float": False}


def number(value, loose):
    if is_tensor(value) and value.numel() == 1 and loose:
        return value.item()
    if is_np_scalar(value) and loose:
        return value.item()
    if is_array(value) and value.size == 1 and value.ndim == 0 and loose:
        return value.item()
    return value


def compare(actual, expected, atol, rtol, strict_dtype, path="result", loose=False):
    if is_tensor(expected):
        tensor(actual, expected, atol, rtol, strict_dtype, path)
    elif is_array(expected):
        array(actual, expected, atol, rtol, strict_dtype, path, loose)
    elif isinstance(expected, bool):
        got = number(actual, loose)
        if not isinstance(got, bool) or got != expected:
            raise Mismatch(f"{path}: expected {expected}, got {describe(actual)}")
    elif isinstance(expected, int):
        got = number(actual, loose)
        if type(got) is not int:
            raise Mismatch(f"{path}: expected a Python int ({expected}), got {describe(actual)}")
        if got != expected:
            raise Mismatch(f"{path}: expected {expected}, got {got}")
    elif isinstance(expected, float):
        got = number(actual, loose)
        if isinstance(got, bool) or not isinstance(got, (int, float)):
            raise Mismatch(f"{path}: expected a Python float near {expected:.6g}, got {describe(actual)}")
        if not loose and not OPTIONS["int_as_float"] and type(got) is int:
            raise Mismatch(f"{path}: expected a float near {expected:.6g}, got the int {got}")
        if OPTIONS["exact_float"] and type(got) is not float:
            raise Mismatch(f"{path}: expected a plain Python float near {expected:.6g}, got {describe(actual)}. Convert it with float().")
        same = (math.isnan(expected) and math.isnan(got)) or got == expected
        if not same and not math.isclose(got, expected, rel_tol=rtol, abs_tol=atol):
            raise Mismatch(f"{path}: expected {expected:.6g}, got {got:.6g}")
    elif isinstance(expected, str) or expected is None:
        if actual != expected or type(actual) is not type(expected):
            raise Mismatch(f"{path}: expected {short(expected)}, got {describe(actual)}")
    elif isinstance(expected, (list, tuple)):
        if loose and is_array(actual):
            actual = actual.tolist()
        same_kind = isinstance(actual, (list, tuple)) if loose else type(actual) is type(expected)
        if not same_kind:
            raise Mismatch(f"{path}: expected a {type(expected).__name__} of {len(expected)} items, got {describe(actual)}")
        if len(actual) != len(expected):
            raise Mismatch(f"{path}: expected {len(expected)} items, got {len(actual)}")
        for index, (got, want) in enumerate(zip(actual, expected)):
            compare(got, want, atol, rtol, strict_dtype, f"{path}[{index}]", loose)
    elif isinstance(expected, (set, frozenset)):
        if not isinstance(actual, (set, frozenset)):
            raise Mismatch(f"{path}: expected a set of {len(expected)} items, got {describe(actual)}")
        if set(actual) != set(expected):
            missing = sorted(set(expected) - set(actual), key=repr)
            extra = sorted(set(actual) - set(expected), key=repr)
            detail = f"{short(missing[0])} is missing" if missing else f"{short(extra[0])} should not be there"
            raise Mismatch(f"{path}: the sets differ, {detail}")
    elif isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise Mismatch(f"{path}: expected a dict with keys {short(sorted(map(str, expected)))}, got {describe(actual)}")
        missing = [key for key in expected if key not in actual]
        extra = [key for key in actual if key not in expected]
        if missing:
            raise Mismatch(f"{path}: the key {missing[0]!r} is missing")
        if extra:
            raise Mismatch(f"{path}: the key {extra[0]!r} is not part of the expected result")
        if OPTIONS["ordered_keys"] and list(actual) != list(expected):
            raise Mismatch(f"{path}: the keys are right but their order is wrong. Expected the order {short(list(expected))}, got {short(list(actual))}")
        for key, want in expected.items():
            compare(actual[key], want, atol, rtol, strict_dtype, f"{path}[{key!r}]", loose)
    else:
        raise Mismatch(f"{path}: the checker cannot compare a {type(expected).__name__}")


def family(kind):
    if kind == "b":
        return "bool"
    if kind in "fc":
        return "float"
    if kind in "iu":
        return "integer"
    return "other"


def tensor(actual, expected, atol, rtol, strict_dtype, path):
    if not is_tensor(actual):
        raise Mismatch(f"{path}: expected a torch.Tensor of shape {tuple(expected.shape)}, got {describe(actual)}")
    actual = actual.detach().cpu()
    name = lambda value: str(value.dtype).replace("torch.", "")
    kind = lambda value: "b" if value.dtype == torch.bool else ("f" if value.dtype.is_floating_point else "i")
    if tuple(actual.shape) != tuple(expected.shape):
        raise Mismatch(f"{path}: expected shape {tuple(expected.shape)}, got {tuple(actual.shape)}")
    if strict_dtype and actual.dtype != expected.dtype:
        raise Mismatch(f"{path}: expected dtype {name(expected)}, got {name(actual)}")
    if family(kind(actual)) != family(kind(expected)):
        raise Mismatch(f"{path}: expected a {family(kind(expected))} tensor, got a {family(kind(actual))} tensor")
    if expected.numel() == 0:
        return
    if kind(expected) == "f":
        values(actual.double().numpy(), expected.double().numpy(), atol, rtol, True, path)
    else:
        values(actual.numpy(), expected.numpy(), atol, rtol, False, path)


def array(actual, expected, atol, rtol, strict_dtype, path, loose):
    if loose and isinstance(actual, (list, tuple, int, float)) or loose and is_np_scalar(actual):
        try:
            actual = np.asarray(actual)
        except Exception:
            raise Mismatch(f"{path}: expected an array of shape {expected.shape}, got {describe(actual)}")
    if not is_array(actual):
        raise Mismatch(f"{path}: expected a NumPy array of shape {expected.shape}, got {describe(actual)}")
    if actual.shape != expected.shape:
        raise Mismatch(f"{path}: expected shape {expected.shape}, got {actual.shape}")
    if strict_dtype and actual.dtype != expected.dtype:
        raise Mismatch(f"{path}: expected dtype {expected.dtype}, got {actual.dtype}")
    floating = family(expected.dtype.kind) == "float"
    if family(actual.dtype.kind) == "other" or family(expected.dtype.kind) == "other":
        if actual.tolist() != expected.tolist():
            raise Mismatch(f"{path}: the arrays differ")
        return
    if family(actual.dtype.kind) != family(expected.dtype.kind) and not (loose and family(actual.dtype.kind) != "bool" and family(expected.dtype.kind) != "bool"):
        raise Mismatch(f"{path}: expected a {family(expected.dtype.kind)} array, got a {family(actual.dtype.kind)} array")
    if expected.size == 0:
        return
    if floating or family(actual.dtype.kind) == "float":
        values(actual.astype(np.float64), expected.astype(np.float64), atol, rtol, True, path)
    else:
        values(actual, expected, atol, rtol, False, path)


def values(got, want, atol, rtol, floating, path):
    close = np.isclose(got, want, rtol=rtol, atol=atol, equal_nan=True) if floating else got == want
    if bool(np.all(close)):
        return
    wrong = np.argwhere(~np.asarray(close))
    first = tuple(int(i) for i in wrong[0])
    where = "".join(f"[{i}]" for i in first)
    shown = "{:.6g}" if floating else "{}"
    raise Mismatch(
        f"{path}{where}: expected {shown.format(want[first].item())}, got {shown.format(got[first].item())}"
        f" ({len(wrong)} of {want.size} values differ)"
    )
