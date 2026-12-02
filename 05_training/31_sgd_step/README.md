# 31. One full SGD training step

A training step runs the model forward, measures the loss, works out how the loss changes with every parameter, and moves the parameters a small distance against that gradient. This function does all of that for a single tanh neuron, with the gradients derived by hand. It also reports the loss before and after the update, which is the simplest way to see whether a step helped.

## Task

This exercise uses PyTorch.

Fill in `sgd_training_step(inputs, targets, weights, bias, learning_rate)` in `exercise.py`.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `inputs` | (B, n) float tensor | one example per row |
| `targets` | (B,) float tensor | the value the neuron should output for each example |
| `weights` | (n,) float tensor | the neuron's weights |
| `bias` | zero-dimensional float tensor | the neuron's bias |
| `learning_rate` | Python number, zero or larger | the step size |

All four tensors share one floating-point dtype, either float32 or float64. B can be zero.

The neuron predicts `p_i = tanh(x_i · weights + bias)` for row `x_i`, and the loss is the sum over the batch of `(p_i - y_i) ** 2`. The loss is a sum and is never divided by B. One gradient-descent step replaces each parameter with itself minus `learning_rate` times the gradient of the loss with respect to that parameter.

Return a Python tuple of six tensors in this order.

| Position | Shape | Value |
| --- | --- | --- |
| 0 | `()` | the loss at the original parameters |
| 1 | `()` | the loss at the updated parameters, on the same batch |
| 2 | (n,) | the updated weights |
| 3 | `()` | the updated bias |
| 4 | (n,) | the gradient of the original loss with respect to the weights |
| 5 | `()` | the gradient of the original loss with respect to the bias |

The rules are as follows.

- Both gradients are taken at the original weights and the original bias. The bias update must not see the new weights.
- Every returned tensor has the same dtype as the inputs. Do not round anything.
- An empty batch has a loss of 0 and gradients of 0, and the parameters come back unchanged.
- The supplied tensors must not be modified.
- The gradients have to come from your own formulas written with ordinary tensor arithmetic. A solution whose source contains `.backward(`, `autograd`, `.grad` or `requires_grad` is rejected.
- `weights` and `bias` arrive with `requires_grad=True`, the same way the site passes them, and in one case each already carries a `.grad` left over from earlier work. That stored gradient is unrelated to this step and must still be there, unchanged, when the function returns. PyTorch refuses to convert a tracked tensor with `.numpy()`, so detach it before any such conversion.
- `inputs`, `targets` and `weights` may be views that are not contiguous in memory.

## Example

Take `inputs = [[2.0, 1.0]]`, `targets = [1.0]`, `weights = [0.0, 0.0]`, `bias = 0.0` and `learning_rate = 0.1`, all in float64.

The prediction is `tanh(0) = 0`, so the loss before the update is `(0 - 1) ** 2 = 1`. The derivative of the loss with respect to the value inside the tanh is `2 * (0 - 1) * (1 - 0 ** 2) = -2`. Each weight gradient is that number times its input, which gives `[-4, -2]`, and the bias gradient is `-2`. The update moves the weights to `[0.4, 0.2]` and the bias to `0.2`. The new prediction is `tanh(0.8 + 0.2 + 0.2) = 0.833655`, and the new loss is `0.027671`.

The output is `(tensor(1.0), tensor(0.027671), tensor([0.4, 0.2]), tensor(0.2), tensor([-4.0, -2.0]), tensor(-2.0))`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one example and one weight | The smallest input shows whether the tanh derivative and the factor of 2 are both present. |
| three examples add their gradients | The loss is a sum, so averaging over the batch gives gradients that are three times too small. |
| zero learning rate with an old gradient stored on the parameters | The gradients are still nonzero here, and both losses must be equal. The weights and the bias also carry an old `.grad` that has nothing to do with the answer. |
| empty batch | With B equal to 0 the results are zeros of the right shape and dtype, with no NaN. |
| float64 tensors stored without contiguous memory | The dtype has to follow the inputs, and operations that need contiguous memory raise an error on the strided batch and targets. |
| step large enough to raise the loss | The second loss is larger than the first, which only comes out right when it is measured at the updated parameters. |

Values are compared with a relative tolerance of 1e-5 and an absolute tolerance of 1e-6, and the dtype must match exactly.

## Ideas you need

- The chain rule through a squared error and a tanh, whose derivative is one minus the square of its output.
- Every example in the batch contributes to the same parameters, so their gradients add.
- The bias behaves like a weight whose input is always 1.
- A simultaneous update reads every gradient before it changes any parameter.

<details><summary>Hint</summary>

Compute one number per example that says how the loss changes with the value inside the tanh. The weight gradient is the inputs matrix transposed and multiplied by that vector, and the bias gradient is the sum of that vector. Both expressions give zeros for an empty batch without a special case.

</details>

## Check it

```bash
python3 check.py 31
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [One full SGD training step](https://www.tensortonic.com/problems/autograd-l08-sgd-training-step).
