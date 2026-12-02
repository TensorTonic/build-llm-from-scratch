# 29. Gradient check of an autodiff graph

A backward pass can be wrong in ways that still let a model train badly instead of failing loudly, so every hand-written gradient deserves an independent test. The standard test nudges one input at a time, measures how the output moves, and compares that slope with the analytic gradient. This function runs that comparison for a small scalar expression graph.

## Task

This exercise uses NumPy, which is only needed for a scalar `tanh`.

Fill in `autodiff_gradient_check(leaves, operations, output_id, h)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `leaves` | list of dicts | each dict is `{"id": str, "value": number}` and describes one input of the expression |
| `operations` | list of dicts | each dict is `{"id": str, "op": str, "parents": list of str}` and describes one computed node |
| `output_id` | str | the id of the node to differentiate, which can be an operation or a leaf |
| `h` | float | the positive step used for the finite differences |

The `op` field is one of three strings.

| `op` | Parents | Value |
| --- | --- | --- |
| `"add"` | two ids | first parent plus second parent |
| `"mul"` | two ids | first parent times second parent |
| `"tanh"` | one id | hyperbolic tangent of the parent, computed with `np.tanh` |

Return a Python tuple `(analytic, numerical, max_error)`.

- `analytic` is a dict that maps each reachable leaf id to the exact derivative of the output with respect to that leaf, computed with the chain rule.
- `numerical` is a dict with the same keys. For a leaf `i`, its entry is `(f(x + h * e_i) - f(x)) / h`, where `f(x)` is the output at the given leaf values and `f(x + h * e_i)` is the output after adding `h` to the value of leaf `i` only.
- `max_error` is the largest absolute difference between the analytic and the numerical entry of the same leaf.
- All values are Python floats. A leaf value can arrive as an int, and the results are floats in that situation too, so an int such as `-3` in place of `-3.0` is not accepted.

These rules hold for every case.

- All ids are unique, every parent id exists, and the graph has no cycle.
- The operations can appear in any order in the list. An operation can be listed before the nodes it reads.
- Only the output node and the nodes it depends on take part. A leaf that the output does not depend on appears in neither dict.
- The part of the graph the output depends on is a tree, so no node in it is read more than once.
- The keys of both dicts follow the order of `leaves`. The checker compares the key order, so the right numbers under keys in another order fail.
- When `output_id` names a leaf, its analytic gradient is 1.0 and its numerical gradient still comes from the difference formula.
- The difference is a forward difference. A central difference gives different numbers and fails.
- Compute the analytic derivatives in your own code, without an automatic differentiation library, and leave `leaves` and `operations` unchanged.
- The checker compares numbers with a relative tolerance of 1e-9 and an absolute tolerance of 1e-11. The numerical entries contain rounding noise that depends on the exact formula, so the perturbed value has to be `value + h` and the difference has to be divided by `h`, as written above.

## Example

Take `leaves = [{"id": "x", "value": 0.0}]`, `operations = [{"id": "out", "op": "tanh", "parents": ["x"]}]`, `output_id = "out"` and `h = 0.1`.

The output at 0.0 is 0.0 and the slope of tanh there is exactly 1.0. Moving `x` to 0.1 gives an output of about 0.099668, so the forward difference is 0.099668 divided by 0.1, which is about 0.996680. The two gradients differ by about 0.003320.

The result is `({"x": 1.0}, {"x": 0.996680}, 0.003320)` to six decimals.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| output is a leaf, where the difference quotient is one up to rounding | The selected node is a leaf that another operation reads, and only that leaf appears in the two dicts. |
| single product, where forward differences are almost exact | A product is linear in each factor, so the two gradients agree to about thirteen digits, and moving both leaves at once does not. |
| tanh of a sum with a large step | The step is 0.01, the error is close to 0.004, and a central difference would report a far smaller one. |
| neuron with records out of order and an unused leaf | The output node is listed first, one leaf only feeds a dead operation, and every numerical gradient is above its analytic partner, so a signed maximum comes out negative. |
| errors of both signs across four leaves | Two numerical gradients are below the analytic ones and two are above by a wider margin, so the maximum has to be taken over absolute values. |
| polynomial tree with a tiny step | With a step of one millionth the error is pure rounding noise near 2e-10, which only matches when the formula is followed exactly. |
| int leaf values, with leaves listed in a different order from a traversal | Every leaf value is an int, so analytic gradients computed without a float come back as ints, and a walk down from the output meets the leaves in a different order from the list. |

## Ideas you need

- A forward difference approximates a derivative with an error that shrinks in proportion to the step.
- Each leaf needs its own perturbed forward pass with every other leaf at its original value.
- A very small step trades truncation error for rounding error, because two nearly equal outputs are subtracted.
- The analytic side is ordinary reverse-mode differentiation on a tree.
- Agreement between the two sides is judged by the worst leaf.

<details><summary>Hint</summary>

A helper that evaluates the output from a dict of leaf values can serve the base pass and every perturbed pass. Copy the leaf values before changing one of them, so the next leaf starts from the original point.

</details>

## Check it

```bash
python3 check.py 29
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Gradient check of an autodiff graph](https://www.tensortonic.com/problems/autograd-l05-autodiff-gradient-check).
