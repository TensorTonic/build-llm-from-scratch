# 26. Shared-path gradient accumulation

Real networks reuse values all the time: a weight matrix serves every token position, a residual stream feeds both a sublayer and the skip connection, and tied embeddings appear at the input and the output. When a value is read in more than one place, its gradient is the sum of what flows back from each place. This function computes leaf gradients for a scalar expression graph in which nodes can be shared.

## Task

This exercise uses NumPy, which is only needed for a scalar `tanh`.

Fill in `shared_path_gradient_accumulation(leaves, operations, output_id)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `leaves` | list of dicts | each dict is `{"id": str, "value": number}` and describes one input of the expression |
| `operations` | list of dicts | each dict is `{"id": str, "op": str, "parents": list of str}` and describes one computed node |
| `output_id` | str | the id of the node to differentiate, which can be an operation or a leaf |

The `op` field is one of three strings.

| `op` | Parents | Value |
| --- | --- | --- |
| `"add"` | two ids | first parent plus second parent |
| `"mul"` | two ids | first parent times second parent |
| `"tanh"` | one id | hyperbolic tangent of the parent |

Return a dict that maps a leaf id to the derivative of the output with respect to that leaf, as a Python float.

These rules hold for every case.

- All ids are unique, every parent id exists, and the graph has no cycle.
- A leaf value can be a float or an int. Every gradient is a float in both situations, so an int such as `4` in place of `4.0` is not accepted.
- The operations can appear in any order in the list. An operation can be listed before the nodes it reads.
- A node can be read by several operations, and one operation can name the same node as both of its parents. Every such use counts. The gradient of a node is the sum, over every path from that node to the output, of the product of the local derivatives along the path.
- Only the output node and the nodes it depends on take part. A leaf that the output does not depend on is left out of the dict.
- A leaf that the output does depend on stays in the dict even when its contributions cancel to exactly 0.0.
- The keys follow the order of `leaves`. The checker compares the key order, so the right numbers under keys in another order fail.
- When `output_id` names a leaf, the result holds that one leaf with gradient 1.0, even if other operations read that leaf.
- Compute the derivatives in your own code, without an automatic differentiation library, and leave `leaves` and `operations` unchanged.
- The checker compares numbers with a relative tolerance of 1e-9, so nothing should be rounded.

## Example

Take `leaves = [{"id": "x", "value": 3.0}]`, `operations = [{"id": "sq", "op": "mul", "parents": ["x", "x"]}, {"id": "out", "op": "add", "parents": ["sq", "x"]}]` and `output_id = "out"`.

The expression is `x * x + x`. The leaf `x` reaches the output along three paths. Two of them go through `sq`, once as its first parent and once as its second, and each carries the value of the other factor, which is 3.0. The third goes straight into the addition and carries 1.0. The sum is 7.0, which matches the derivative `2x + 1` at 3.

The result is `{"x": 7.0}`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| output is a leaf that other operations also read | The operations above the selected leaf must not add anything to its gradient of 1.0. |
| leaf multiplied by itself under a tanh | One operation names the same parent twice, and counting it once halves the answer. |
| one hidden node feeds two operations | An intermediate node collects two contributions before it passes its gradient on. |
| node read by the output and by a deeper node, records out of order | A node is read at two different depths, so passing its gradient on as soon as the first contribution arrives gives a wrong result. |
| doubling three times gives eight paths | Three stacked self-additions give the leaf eight paths, which separates summing from overwriting at every level. |
| paths that cancel to zero still report the leaf, unused leaf is dropped | A reachable leaf with gradient exactly 0.0 stays in the dict, while a leaf that only feeds a dead operation is left out. |
| int leaf values, with leaves listed in a different order from a traversal | Every leaf value is an int, so arithmetic that never converts to float returns int gradients, and a walk down from the output meets the second leaf first. |

## Ideas you need

- The multivariable chain rule adds the contributions of all the places where a value is used.
- A node's gradient is complete only after every node that reads it has sent its contribution, which is what a topological order guarantees.
- Gradients start at zero and each contribution is added to the running total.
- The two parent slots of an operation are separate uses even when they hold the same id.
- Reachability and the size of the gradient are separate questions.

<details><summary>Hint</summary>

Evaluating nodes with a memoized recursive function gives an order in which every node comes after its parents. Walking that order backwards guarantees that all readers of a node are handled before the node itself, including when the graph has shared nodes.

</details>

## Check it

```bash
python3 check.py 26
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Shared-path gradient accumulation](https://www.tensortonic.com/problems/autograd-l06-shared-path-gradient-accumulation). For the background, read [Backpropagation](https://www.tensortonic.com/ml-math/calculus/backpropagation).
