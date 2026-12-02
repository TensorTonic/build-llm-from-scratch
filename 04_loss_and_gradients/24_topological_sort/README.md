# 24. Topological sort of a computation graph

A computation graph can only be evaluated in an order where every node comes after the nodes it reads from, and backpropagation walks that same order in reverse. This function finds such an order for one chosen output node and the nodes it depends on. Every autodiff engine performs this step before it computes the gradients of a language model's loss.

## Task

This exercise uses plain Python and needs no library.

Fill in `topological_sort(nodes, output_id)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `nodes` | nonempty list of dicts | each dict has exactly the keys `"id"` (str) and `"parents"` (list of str), where the parents are the nodes this node reads from |
| `output_id` | str | the ID of the node whose evaluation order is wanted |

All IDs are unique, every parent ID belongs to some node in the list, no parents list repeats an ID, and the graph has no cycle. The list can be in any order, so a node can appear before its own parents.

Return a Python list of ID strings. The rules are as follows.

- The list contains `output_id` and every ancestor of it, which means its parents, their parents, and so on. Each ID appears once.
- Nodes that the output does not depend on are left out. This includes nodes that read from an ancestor without feeding the output.
- Every node comes after all of its parents.
- The order is built one node at a time. At each point, the candidates are the remaining nodes whose parents have all been placed already, and the candidate that appears earliest in `nodes` is placed next. This tie-break makes the answer unique.
- Leave `nodes` unchanged.

## Example

Take `output_id = "loss"` and

```
nodes = [{"id": "loss",   "parents": ["pred", "target"]},
         {"id": "target", "parents": []},
         {"id": "w",      "parents": []},
         {"id": "pred",   "parents": ["w"]},
         {"id": "debug",  "parents": ["pred"]}]
```

The output depends on `pred`, `target` and `w`. The node `debug` reads from `pred`, and the output does not read from `debug`, so it is left out.

At the start, `target` and `w` have no parents, and `target` comes earlier in the list. After that, `w` is the only candidate. Placing `w` makes `pred` a candidate, and placing `pred` makes `loss` one. The output is `["target", "w", "pred", "loss"]`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| single node | The smallest graph is one node that is its own output. |
| children listed before their parents | The list is in reverse dependency order, so returning the nodes as given is wrong. |
| newly ready node with an earlier position goes first | A node that becomes a candidate late can still sit earlier in the list than an older candidate, which a first-in-first-out queue and a depth-first walk both get wrong. |
| nodes that do not feed the output are left out | An unrelated input, a side branch and a node after the output all have to be dropped. |
| output is an input node that has children | When the output has no parents, the answer is that node alone. |
| shared ancestors in a shuffled list | Two branches share inputs, and the tie-break decides the order at several points. |

## Ideas you need

- A topological order of a directed acyclic graph places every node after its dependencies.
- The ancestors of a node are found by following parent links until none are left.
- A graph usually has many valid topological orders, and a tie-break rule is what selects a single one.
- The position of a node in the input list acts as its priority among the candidates.

<details><summary>Hint</summary>

Collecting the set of reachable IDs before ordering anything keeps the two concerns apart. Among the candidates, the choice depends on position in `nodes`, and the moment a node became a candidate plays no part.

</details>

## Check it

```bash
python3 check.py 24
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Topological sort of a computation graph](https://www.tensortonic.com/problems/autograd-l05-topological-sort). For the background, read [The chain rule](https://www.tensortonic.com/ml-math/calculus/chain-rule).
