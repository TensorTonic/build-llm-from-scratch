# 25. Reverse-mode autodiff

Training a language model means asking how the loss changes when each weight changes, and reverse-mode automatic differentiation answers that for every weight in a single backward sweep. This function evaluates a small scalar expression graph and then walks it from the output back to the leaves, handing each node its share of the gradient. The same forward and backward sweeps, run over tensors, are what a deep learning framework performs on every training step.

## Task

This exercise uses NumPy, which is only needed for a scalar `tanh`.

Fill in `reverse_mode_autodiff(leaves, operations, output_id)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `leaves` | list of dicts | each dict is `{"id": str, "value": number}` and describes one input of the expression |
| `operations` | list of dicts | each dict is `{"id": str, "op": str, "parents": list of str}` and describes one computed node |
| `output_id` | str | the id of the node to evaluate and differentiate, which can be an operation or a leaf |

The `op` field is one of three strings.

| `op` | Parents | Value |
| --- | --- | --- |
| `"add"` | two ids | first parent plus second parent |
| `"mul"` | two ids | first parent times second parent |
| `"tanh"` | one id | hyperbolic tangent of the parent |

Return a Python tuple `(output, gradients)`.

- `output` is the value of the node named by `output_id`, as a Python float.
- `gradients` is a dict that maps a leaf id to the derivative of the output with respect to that leaf, as a Python float.

These rules hold for every case.

- All ids are unique, every parent id exists, and the graph has no cycle.
- A leaf value can be a float or an int. `output` and every gradient are floats in both situations, so an int such as `-8` in place of `-8.0` is not accepted.
- The operations can appear in any order in the list. An operation can be listed before the nodes it reads.
- Only the output node and the nodes it depends on, directly or through other nodes, take part. A leaf that the output does not depend on is left out of `gradients` entirely, and it does not get an entry of 0.0.
- The part of the graph the output depends on is a tree. No node in it is read more than once, so every leaf has exactly one path to the output.
- The keys of `gradients` follow the order of `leaves`. The checker compares the key order, so the right numbers under keys in another order fail.
- When `output_id` names a leaf, the output is that leaf's value and `gradients` holds that one leaf with gradient 1.0.
- Compute the derivatives in your own code with the chain rule, without an automatic differentiation library, and leave `leaves` and `operations` unchanged.
- The checker compares numbers with a relative tolerance of 1e-9, so nothing should be rounded.

## Example

Take `leaves = [{"id": "a", "value": 2.0}, {"id": "b", "value": 0.5}, {"id": "c", "value": -1.0}]`, `operations = [{"id": "out", "op": "mul", "parents": ["s", "b"]}, {"id": "s", "op": "add", "parents": ["a", "c"]}]` and `output_id = "out"`.

The node `s` is 2.0 plus -1.0, which is 1.0, and `out` is 1.0 times 0.5, which is 0.5. The output changes by `b` for every unit of `s`, and `s` changes by one unit for every unit of `a` or `c`, so both `a` and `c` get 0.5. The output changes by `s` for every unit of `b`, so `b` gets 1.0.

The result is `(0.5, {"a": 0.5, "b": 1.0, "c": 0.5})`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| output is a leaf, so nothing else is reachable | The selected node is a leaf that other operations read, and the answer still contains only that leaf with gradient 1.0. |
| product hands each leaf the other leaf's value | The two factors differ, so giving each factor its own value as the gradient is visible. |
| operations listed before the nodes they read | The list starts with the output node, which breaks a loop that evaluates operations in list order. |
| two tanh nodes in a row multiply their slopes | Each tanh contributes a slope taken at its own output, and using the input in its place changes the answer. |
| dead branch and unused leaf are left out | One leaf and two operations do not feed the output, and the reachable leaves appear in a different order from the order a traversal meets them. |
| inner node chosen as the output, with a zero-valued leaf | The selected node has an operation above it that must be ignored, and a zero factor makes several gradients exactly 0.0 while they stay in the dict. |
| whole-number int leaf values still give floats | Every leaf value is an int, so arithmetic that never converts to float returns ints for the output and the gradients. |

## Ideas you need

- A forward pass gives every reachable node a value, and a node can only be evaluated after its parents.
- The chain rule turns the gradient of a node into gradients for its parents through the local derivative of that one operation.
- The local derivatives are 1 for both inputs of an addition, the other input for a multiplication, and 1 minus the squared output for tanh.
- The backward sweep starts from the output with gradient 1.0 and visits a node only after the node that reads it.
- Reachability from the output decides which leaves are reported.

<details><summary>Hint</summary>

A recursive function that evaluates a node by first evaluating its parents never depends on the order of the `operations` list, and the order in which it finishes nodes is a valid order for the forward pass. The reverse of that order is valid for the backward sweep.

</details>

## Check it

```bash
python3 check.py 25
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Reverse-mode autodiff](https://www.tensortonic.com/problems/autograd-l05-reverse-mode-autodiff). For the background, read [Backpropagation](https://www.tensortonic.com/ml-math/calculus/backpropagation).
