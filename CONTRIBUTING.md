# Contributing

Thank you for helping with Build an LLM from Scratch. Bug reports, clearer wording, new test cases and new exercises are all welcome.

## Reporting a problem

Open an issue with the exercise number, the command you ran, the output, your operating system, and your Python, NumPy and PyTorch versions. If the checker accepted a wrong function or rejected a correct one, include the function.

## How an exercise is built

An exercise is a folder inside one of the stage folders with three files.

| File | Purpose |
| --- | --- |
| `README.md` | The task, a worked example, the test cases, the ideas involved and one hint |
| `exercise.py` | The starter. It has the imports and, for each function the cases call, the signature and one line that contains `TODO` |
| `cases.json` | The title, the site link, the function name, the tolerance and the cases |

A case stores the arguments by name and the expected result. Plain numbers, strings, lists and dictionaries with string keys are stored as they are, a NumPy array is stored under `__ndarray__`, and a PyTorch tensor is stored under `__tensor__`.

```json
{
  "name": "integer logits with a tie",
  "args": {
    "x": [2, 0, 2, -1]
  },
  "expected": {"__ndarray__": [0.45764027779301547, 0.06193487661559986, 0.45764027779301547, 0.02278456779836911], "dtype": "float64", "shape": [4]}
}
```

Tuples are stored under `__tuple__`, sets under `__set__`, and dictionaries with keys that are not strings under `__dict__`. A seeded NumPy random generator is stored under `__rng__` with its seed. A tensor entry can also carry `requires_grad`, a `grad` with the gradient it should arrive with, and `"contiguous": false` for a tensor that should arrive without contiguous memory. `checker/codec.py` has `encode` and `decode` if you would rather build a case in Python and write it out.

The top level of `cases.json` can also carry `atol` and `rtol` for the tolerance, `strict_dtype` to require the exact dtype, `loose` to accept the lenient types described in [docs/how-the-checker-works.md](docs/how-the-checker-works.md), and `allow_mutation` for a task that updates an argument in place. `consume` is for a function that must be a generator, and the checker then compares the list of what it yields. `int_as_float` accepts a Python `int` where a float is expected, `exact_float` requires a plain Python `float`, and `ordered_keys` also compares the order of dictionary keys. `requires` and `forbids` are lists of pairs, where each pair holds a list of strings to look for in the source file and the message to show when the rule is broken. A `requires` rule is broken when none of its strings appears, and a `forbids` rule is broken when any of them appears.

A case that should raise an error has a `raises` field with the name of the error type in place of `expected`. A case can also have a `function` field when the exercise checks more than one function, its own `atol` and `rtol`, and an `alternatives` list with further accepted results.

## Before you open a pull request

1. Run `python3 check.py` and confirm the starter of your exercise shows TODO.
2. Check your own solution against the cases, and confirm that a function with a typical bug fails at least one of them.
3. Keep inputs small. A case with a few hundred numbers is easier to read and to debug.
4. Use the library that the matching problem on TensorTonic uses, and keep the same function name and arguments.
5. Run `make selftest`.

## Style

Write in plain full sentences. Keep code free of comments apart from the `TODO` marker in a starter. The overview shows an exercise that does not pass as TODO for as long as its `exercise.py` contains that word, and as FAIL afterward. Links in documentation point to pages in this repository or to tensortonic.com.
