# 39. Gradient accumulation equivalence

A batch that does not fit in memory can be split into smaller microbatches. Each microbatch runs its own forward and backward pass, the gradients add up, and the optimizer steps once at the end. This function performs that procedure for a linear model and has to land on exactly the gradient and the update that one pass over the full batch would give.

## Task

This exercise uses PyTorch.

Fill in `gradient_accumulation_step(param, microbatch_inputs, microbatch_targets, lr)` in `exercise.py`.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `param` | tensor of shape (D,), float32 or float64, with `requires_grad=True` | the weight vector `w` of a linear model, with D at least 1 |
| `microbatch_inputs` | list of tensors, each of shape (N_m, D) | the input rows of each microbatch |
| `microbatch_targets` | list of tensors, each of shape (N_m,) | one target per input row |
| `lr` | Python number, 0 or more | the learning rate |

Both lists have the same length. All tensors share the dtype of `param`. The microbatches can have different numbers of rows, a microbatch can have zero rows, and the total number of rows `N` across all microbatches is at least 1.

The model predicts `X @ w` for a matrix of input rows `X`. The loss is the mean squared error over the full batch, which is the sum of `(prediction - target) ** 2` over every row of every microbatch, divided by `N`. Every example has the same weight in that mean, whichever microbatch it sits in.

Return a Python dict with exactly these two keys.

| Key | Value |
| --- | --- |
| `"full_grad"` | tensor of shape (D,), the gradient of the full-batch loss with respect to `w` |
| `"new_param"` | tensor of shape (D,), equal to `param - lr * full_grad` |

- Both tensors have the same dtype as `param`. Float64 inputs give float64 results, and the checker requires the dtype to match.
- Use PyTorch autograd with one `backward()` call per microbatch and let the gradients accumulate. Take a single SGD step after the last microbatch.
- Leave `param`, the input tensors and the target tensors unchanged. This includes `param.grad`, which must be the same after the call as before it.
- The checker compares values to within about 0.00001 relative error.

`param` arrives the way the site passes it, as a leaf tensor that tracks gradients. In most cases its `.grad` is `None` and must still be `None` when your function returns. In one case it already carries a `.grad` from earlier work, and that tensor must still be there with the same values. The old gradient is unrelated to this step and must not leak into `full_grad`.

## Example

Take `param = [1.0, 0.0]`, `lr = 0.5` and two microbatches. The first has the inputs `[[1.0, 2.0]]` and the targets `[0.0]`. The second has the inputs `[[0.0, 1.0], [2.0, 0.0]]` and the targets `[1.0, 1.0]`.

The three predictions are 1, 0 and 2, so the errors are 1, -1 and 1. The gradient of the mean squared error is 2 divided by 3, times the sum of each error multiplied by its input row. That sum is `[1, 2] - [0, 1] + [2, 0] = [3, 1]`, so the gradient is `[2.0, 0.666667]`. The update subtracts half of it from `param`.

The output is `{"new_param": tensor([0.0, -0.333333]), "full_grad": tensor([2.0, 0.666667])}`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one microbatch is a plain SGD step | With a single microbatch, the result is an ordinary mean squared error step. |
| microbatches of different sizes | Sizes of 1, 4 and 2 give a wrong gradient when each microbatch is averaged on its own and the averages are combined equally. |
| one feature and one example per microbatch | The smallest shapes have D equal to 1 and a single row per microbatch. |
| float64 tensors stay float64 | The results keep the dtype of `param`. |
| a microbatch with no rows | An empty microbatch adds no gradient, yet it still raises the microbatch count that an equal average across microbatches divides by. |
| param already carries an old gradient | Backpropagating straight into `param` adds the new gradient to the old one, which gives a wrong `full_grad` and overwrites the stored gradient. |

## Ideas you need

- Calling `backward()` several times adds each new gradient to the `.grad` that is already stored on a leaf tensor.
- A mean over the full batch is a sum over all examples divided by the total count, and that sum can be split across microbatches.
- The scale applied to each microbatch loss decides whether the accumulated gradient matches the full-batch gradient.
- A detached copy of a tensor has its own gradient storage, separate from the original.

<details><summary>Hint</summary>

Count the rows of all microbatches before the loop. A microbatch loss written as a sum of squared errors divided by that total count accumulates to the full-batch mean, and it is 0 for a microbatch with no rows.

</details>

## Check it

```bash
python3 check.py 39
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Gradient accumulation equivalence](https://www.tensortonic.com/problems/cs336-l02-gradient-accumulation-step). For the background, read [Gradient accumulation](https://www.tensortonic.com/llm-internals/gradient-accumulation).
