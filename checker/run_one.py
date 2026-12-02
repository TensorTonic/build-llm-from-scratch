import copy
import importlib.util
import io
import json
import os
import sys
import traceback
from contextlib import redirect_stdout

from checker.codec import decode, is_array, is_rng, is_tensor, np, torch
from checker.compare import OPTIONS, Mismatch, compare, describe


def load(source):
    spec = importlib.util.spec_from_file_location("exercise", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def changed(before, after):
    if is_rng(before):
        return False
    if is_tensor(before):
        if not is_tensor(after) or before.shape != after.shape or before.dtype != after.dtype:
            return True
        if before.requires_grad != after.requires_grad or (before.grad is None) != (after.grad is None):
            return True
        if before.grad is not None and not torch.equal(before.grad, after.grad):
            return True
        before, after = before.detach(), after.detach()
        return not torch.equal(before, after) and not bool(torch.isclose(before.double(), after.double(), rtol=0, atol=0, equal_nan=True).all())
    if is_array(before):
        if not is_array(after) or before.shape != after.shape or before.dtype != after.dtype:
            return True
        return not np.array_equal(before, after, equal_nan=before.dtype.kind in "fc")
    if isinstance(before, (list, tuple)):
        return len(before) != len(after) or any(changed(a, b) for a, b in zip(before, after))
    if isinstance(before, dict):
        return before.keys() != after.keys() or any(changed(before[key], after[key]) for key in before)
    return before != after


def trace(error, source):
    frames = [frame for frame in traceback.extract_tb(error.__traceback__) if os.path.abspath(frame.filename) == os.path.abspath(source)]
    lines = [f"{type(error).__name__}: {error}"]
    for frame in frames[-3:]:
        lines.append(f"  line {frame.lineno} in {frame.name}: {(frame.line or '').strip()}")
    return "\n".join(lines)


def rule_broken(spec, source):
    with open(source) as handle:
        text = handle.read()
    for needles, message in spec.get("requires", []):
        if not any(needle in text for needle in needles):
            return message
    for needles, message in spec.get("forbids", []):
        if any(needle in text for needle in needles):
            return message
    return None


def run(folder, source):
    with open(os.path.join(folder, "cases.json")) as handle:
        spec = json.load(handle)
    try:
        module = load(source)
    except Exception as error:
        return {"status": "error", "message": "your file could not be imported:\n" + trace(error, source)}
    names = sorted({case.get("function", spec["function"]) for case in spec["cases"]})
    for name in names:
        if not callable(getattr(module, name, None)):
            return {"status": "error", "message": f"the file must define a function named {name}"}
    OPTIONS["ordered_keys"] = spec.get("ordered_keys", False)
    OPTIONS["int_as_float"] = spec.get("int_as_float", False)
    OPTIONS["exact_float"] = spec.get("exact_float", False)
    broken = rule_broken(spec, source)
    atol, rtol = spec.get("atol", 1e-4), spec.get("rtol", 1e-4)
    results = []
    for case in spec["cases"]:
        args = decode(case["args"])
        expected = decode(case.get("expected"))
        raises = case.get("raises")
        original = copy.deepcopy(args)
        entry = {"name": case["name"], "passed": False, "message": ""}
        results.append(entry)
        try:
            actual = getattr(module, case.get("function", spec["function"]))(**args)
            if spec.get("consume", False) and actual is not None:
                if not hasattr(actual, "__next__"):
                    raise Mismatch("your function must be a generator that yields its results one at a time, but it returned " + describe(actual))
                actual = list(actual)
        except Mismatch as miss:
            entry["message"] = str(miss)
            continue
        except Exception as error:
            if raises and type(error).__name__ == raises:
                entry["passed"] = True
                entry["info"] = f"raised {raises}"
            elif raises:
                entry["message"] = f"expected your function to raise {raises}, but it raised:\n" + trace(error, source)
            else:
                entry["message"] = "your function raised an error:\n" + trace(error, source)
            continue
        if raises:
            entry["message"] = f"expected your function to raise {raises} for this input, but it returned a result"
            continue
        if actual is None:
            entry["message"] = "your function returned None. Replace the TODO with your implementation and return the result."
            continue
        first = None
        for accepted in [expected] + [decode(other) for other in case.get("alternatives", [])]:
            try:
                compare(actual, accepted, case.get("atol", atol), case.get("rtol", rtol), spec.get("strict_dtype", False), loose=spec.get("loose", False))
            except Mismatch as miss:
                first = first or miss
            else:
                first = None
                break
        if first:
            entry["message"] = str(first)
            continue
        if not spec.get("allow_mutation", False):
            touched = [name for name in args if changed(original[name], args[name])]
            if touched:
                entry["message"] = f"the result is right, but your function changed its input '{touched[0]}' (its values or its stored gradient). Work on a detached copy."
                continue
        if broken:
            entry["message"] = broken
            continue
        entry["passed"] = True
        entry["info"] = describe(actual) if is_tensor(actual) or is_array(actual) else type(actual).__name__
    return {"status": "ok", "cases": results}


def main():
    folder, source = sys.argv[1], sys.argv[2]
    if torch is not None:
        torch.set_num_threads(1)
    printed = io.StringIO()
    with redirect_stdout(printed):
        result = run(folder, source)
    text = printed.getvalue()
    if text:
        sys.stdout.write(text[-4000:])
        if not text.endswith("\n"):
            sys.stdout.write("\n")
    sys.stdout.write("@@RESULT@@" + json.dumps(result))


if __name__ == "__main__":
    main()
