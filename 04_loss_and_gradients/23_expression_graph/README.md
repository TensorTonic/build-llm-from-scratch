# 23. Scalar expression graph

Automatic differentiation starts by recording every value a computation produces together with the operation and the inputs that produced it. This function builds that record for scalar additions and multiplications, giving each node a value, a gradient slot and the IDs of its parents. A language model's loss is the last node of a much larger graph of the same kind, and backpropagation walks it from that node back to the parameters.

## Task

This exercise uses plain Python and needs no library.

Fill in `build_expression_graph(leaves, operations)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `leaves` | nonempty list of dicts | each dict has exactly the keys `"id"` (str) and `"data"` (int or float) and describes an input value |
| `operations` | list of dicts, possibly empty | each dict has exactly the keys `"id"` (str), `"op"` (`"+"` or `"*"`), `"left"` (str) and `"right"` (str) |

All IDs are unique. The `"left"` and `"right"` entries of an operation name a leaf or an operation that comes earlier in the lists, and they can both name the same node.

Return a Python tuple `(nodes, final_id)`.

`nodes` is a list of new dicts, one per leaf followed by one per operation, each in its input order. Every dict has exactly these five keys.

| Key | Leaf | Operation |
| --- | --- | --- |
| `"id"` | the leaf's ID | the operation's ID |
| `"data"` | the leaf's value as a Python float | left value plus right value for `"+"`, left value times right value for `"*"`, as a Python float |
| `"grad"` | `0.0` | `0.0` |
| `"op"` | `""` | `"+"` or `"*"` |
| `"parents"` | `[]` | `[left ID, right ID]` in that order |

`final_id` is the ID string of the last node in `nodes`. With no operations, that is the last leaf.

The rules are as follows.

- An operation's value is computed from the `"data"` of its two parents, which can themselves be operation results.
- `"parents"` always has two entries for an operation. When both operands are the same node, its ID appears twice.
- `"data"` is a float even when a leaf value arrives as an int, so `3` becomes `3.0`.
- The returned dicts are new objects. The dicts inside `leaves` and `operations` must come out unchanged.
- The result is a tuple that holds a list, and the two types are not interchangeable.

## Example

Take `leaves = [{"id": "w", "data": 0.5}, {"id": "x", "data": 4}, {"id": "b", "data": -1.0}]` and `operations = [{"id": "wx", "op": "*", "left": "w", "right": "x"}, {"id": "y", "op": "+", "left": "wx", "right": "b"}]`.

The product node holds 0.5 times 4.0, and the sum node adds -1.0 to that result. The output is

```
([{"id": "w",  "data": 0.5,  "grad": 0.0, "op": "",  "parents": []},
  {"id": "x",  "data": 4.0,  "grad": 0.0, "op": "",  "parents": []},
  {"id": "b",  "data": -1.0, "grad": 0.0, "op": "",  "parents": []},
  {"id": "wx", "data": 2.0,  "grad": 0.0, "op": "*", "parents": ["w", "x"]},
  {"id": "y",  "data": 1.0,  "grad": 0.0, "op": "+", "parents": ["wx", "b"]}],
 "y")
```

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one leaf and no operations | The final node is then a leaf, and its whole-number value has to come back as a float. |
| same node on both sides of an operation | Squaring a node or adding it to itself must list its ID twice in the parents. |
| whole-number leaf values become floats | Integer leaves flow into the operation results, and every value has to be a float. |
| last operation is not the deepest one | The final node is the last one created, even when an earlier node sits at the end of a longer chain. |
| left and right parents keep their order | The parent IDs are chosen so that sorting them would change their order. |
| unused leaf and a longer mixed chain | A leaf that no operation reads still gets a node, and later operations read earlier results. |

## Ideas you need

- A computation graph stores, for every value, which operation produced it and from which inputs.
- Looking a node up by ID is what lets a later operation read an earlier result.
- Every node starts with a gradient of zero, and a backward pass fills these slots in later.
- Returning new records keeps the caller's inputs intact.

<details><summary>Hint</summary>

A dict from node ID to value, filled in as nodes are created, gives each operation its two operands directly. `float(...)` on the leaf value is enough to make every later result a float.

</details>

## Check it

```bash
python3 check.py 23
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Scalar expression graph](https://www.tensortonic.com/problems/autograd-l02-build-expression-graph). For the background, read [The chain rule](https://www.tensortonic.com/ml-math/calculus/chain-rule).
