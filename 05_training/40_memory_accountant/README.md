# 40. Mixed-precision training memory

Training keeps much more in memory than the weights. Every parameter has a gradient, the forward pass saves activations for the backward pass, and optimizers such as Adam keep extra tensors per parameter. With mixed precision each of these groups can use a different number of bytes per element, and this function adds up the bytes that each group needs from the tensor shapes alone.

## Task

This exercise uses plain Python with no packages.

Fill in `memory_accountant(param_shapes, param_bytes_per_element, grad_bytes_per_element, activation_shapes, activation_bytes_per_element, optimizer, optimizer_bytes_per_element)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `param_shapes` | list of shapes, each a list of ints that are 0 or more | the shape of every parameter tensor |
| `param_bytes_per_element` | int, 1 or more | bytes used by one parameter element |
| `grad_bytes_per_element` | int, 1 or more | bytes used by one gradient element |
| `activation_shapes` | list of shapes, each a list of ints that are 0 or more | the shape of every saved activation tensor |
| `activation_bytes_per_element` | int, 1 or more | bytes used by one activation element |
| `optimizer` | str | one of `"sgd"`, `"adagrad"` or `"adam"` |
| `optimizer_bytes_per_element` | int, 1 or more | bytes used by one element of optimizer state |

Return a Python dict with exactly the keys `"parameters"`, `"gradients"`, `"activations"`, `"optimizer_state"` and `"total"`. Every value is a Python int that counts bytes.

- The number of elements in a tensor is the product of the sizes in its shape.
- An empty shape `[]` describes a scalar, which has 1 element.
- A shape that contains a 0 describes a tensor with 0 elements.
- An empty list of shapes holds no tensors and contributes 0 bytes.
- `"parameters"` is the number of parameter elements times `param_bytes_per_element`.
- `"gradients"` covers one gradient tensor per parameter tensor, with the same shape, at `grad_bytes_per_element` per element.
- `"activations"` is the number of activation elements times `activation_bytes_per_element`.
- `"optimizer_state"` covers the state tensors that the optimizer keeps, each with the shape of a parameter tensor and `optimizer_bytes_per_element` per element. SGD keeps none, AdaGrad keeps one per parameter tensor, and Adam keeps two per parameter tensor.
- `"total"` is the sum of the other four values.
- The counts are exact for any size, including element counts that do not fit in 64 bits. Python ints handle this, while fixed-width integer types and floats do not.
- Leave both lists of shapes unchanged.

## Example

Take `param_shapes = [[3, 2], [2]]`, `param_bytes_per_element = 2`, `grad_bytes_per_element = 2`, `activation_shapes = [[5, 3]]`, `activation_bytes_per_element = 4`, `optimizer = "adagrad"` and `optimizer_bytes_per_element = 4`.

The parameters have 6 + 2 = 8 elements, so the parameters use 16 bytes and the gradients use 16 bytes. The activation tensor has 15 elements at 4 bytes each, which is 60 bytes. AdaGrad keeps one state tensor per parameter tensor, so its state has 8 elements at 4 bytes each, which is 32 bytes.

The output is `{"parameters": 16, "gradients": 16, "activations": 60, "optimizer_state": 32, "total": 124}`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| adam with four different widths | Each group has its own byte width, so a width applied to the wrong group changes the result, and Adam keeps two states. |
| sgd keeps no optimizer state | The optimizer state is 0 bytes for SGD, and there are no activation tensors. |
| empty shapes are scalars with one element | A shape of `[]` counts as 1 element for parameters and for activations. |
| a zero-sized dimension contributes nothing | A tensor with a 0 in its shape has 0 elements next to tensors that have some. |
| no parameters but some activations | With no parameter tensors, three of the four groups are 0 even with Adam. |
| element counts beyond 64 bits | The byte counts exceed the range of a 64-bit integer and still have to be exact. |

## Ideas you need

- The element count of a tensor is the product of its dimensions, and the product of no numbers is 1.
- Memory is the element count times the width of the stored type.
- Gradients mirror the parameter shapes, and optimizer state mirrors them zero, one or two times.
- Mixed precision assigns different widths to different groups of tensors.
- Python integers have no fixed size, which keeps large products exact.

<details><summary>Hint</summary>

One helper that returns the total element count of a list of shapes covers both lists. A lookup from the optimizer name to its number of state tensors removes the need for branches.

</details>

## Check it

```bash
python3 check.py 40
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Mixed-precision training memory](https://www.tensortonic.com/problems/cs336-l02-training-memory-accountant). For the background, read [Mixed precision](https://www.tensortonic.com/llm-internals/mixed-precision).
