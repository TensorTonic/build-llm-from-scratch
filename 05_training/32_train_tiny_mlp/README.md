# 32. Train a tiny MLP

Training a network repeats one step many times: a forward pass, a loss, a backward pass, and an update of every parameter. This function runs that loop for a small multilayer perceptron with tanh units, using backpropagation written by hand. The same loop, with a larger model and a different loss, is what trains a language model.

## Task

This exercise uses PyTorch.

Fill in `train_tiny_micrograd_mlp(inputs, targets, weights, biases, learning_rate, steps)` in `exercise.py`.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `inputs` | (B, n) float tensor | one example per row |
| `targets` | (B,) float tensor | the value the network should output for each example |
| `weights` | list of 2D float tensors | one matrix per layer in forward order, with shape (layer output width, layer input width), so each row holds one neuron |
| `biases` | list of 1D float tensors | one vector per layer, with length equal to that layer's output width |
| `learning_rate` | Python number, zero or larger | the step size |
| `steps` | Python int, zero or larger | the number of updates to run |

All tensors share one floating-point dtype, either float32 or float64. B can be zero. There is at least one layer, the widths of neighboring layers match, and the last layer has exactly one neuron.

Each layer computes `H_out = tanh(H_in @ W.T + b)`, starting from `H_in = inputs`. Every layer applies tanh, including the last one. The prediction for an example is the single output of the last layer, and the loss is the sum over the batch of `(p_i - y_i) ** 2`, with no division by B. One update replaces every weight matrix and every bias vector with itself minus `learning_rate` times the gradient of the loss with respect to it. All gradients in one update are taken at the same parameter values, the ones the network had when that update began.

Return a Python tuple of five items in this order.

| Position | Type | Value |
| --- | --- | --- |
| 0 | tensor of shape (B,) | the predictions of the trained network |
| 1 | tensor of shape `()` | the loss of the trained network |
| 2 | list of tensors | the trained weight matrices, in the supplied order and shapes |
| 3 | list of tensors | the trained bias vectors, in the supplied order and shapes |
| 4 | list of `steps` tensors of shape `()` | the loss measured just before each update |

The rules are as follows.

- With `steps` equal to 0, the predictions, loss and parameters are those of the starting network and the loss history is an empty list.
- The final loss is measured after the last update, so it is not part of the history.
- An empty batch has a loss of 0, zero gradients and unchanged parameters, and the history still has `steps` entries.
- Every returned tensor has the same dtype as the inputs. Do not round anything.
- The supplied tensors and lists must not be modified.
- The gradients have to come from your own formulas written with ordinary tensor arithmetic. A solution whose source contains `.backward(`, `autograd`, `.grad` or `requires_grad` is rejected.
- The tensors may be views that are not contiguous in memory.

## Example

Take a network with two layers of one neuron each, in float64: `inputs = [[1.0, 0.0]]`, `targets = [0.0]`, `weights = [[[1.0, 0.0]], [[1.0]]]`, `biases = [[0.0], [0.0]]`, `learning_rate = 0.5` and `steps = 1`.

The hidden value is `tanh(1) = 0.761594` and the prediction is `tanh(0.761594) = 0.642015`, so the loss before the update is `0.412183`. The loss changes with the value inside the last tanh at a rate of `2 * 0.642015 * (1 - 0.412183) = 0.754774`. The second layer's weight gradient is that rate times the hidden value, `0.574832`, and its bias gradient is `0.754774`. Passing the rate back through the old second-layer weight of 1 and the first tanh gives `0.754774 * (1 - 0.580026) = 0.316986`, which is the gradient of the first bias and of the first weight whose input is 1. The weight whose input is 0 has a gradient of 0.

After the update the weights are `[[[0.841507, 0.0]], [[0.712584]]]` and the biases are `[[-0.158493], [-0.377387]]`. The trained network predicts `0.045483` with a loss of `0.002069`.

The output is `(tensor([0.045483]), tensor(0.002069), [tensor([[0.841507, 0.0]]), tensor([[0.712584]])], [tensor([-0.158493]), tensor([-0.377387])], [tensor(0.412183)])`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| zero steps returns the starting network | The loop body never runs, so the forward pass after the loop and the empty history have to stand on their own. |
| single neuron, one step | The smallest network checks the output-layer gradient with three examples adding up. |
| two layers, four steps | The gradient has to travel back through a hidden layer, and an error in any step compounds over four updates. |
| three layers in float64 | A deeper stack with unequal widths catches a transposed matrix, and the dtype has to follow the inputs. |
| empty batch | With B equal to 0 the predictions are an empty tensor, every loss is 0 and the parameters do not move. |
| tensors stored without contiguous memory | The batch, the targets and the first layer's weights and bias arrive as strided views, and operations that need contiguous memory raise an error on them. |

Values are compared with a relative tolerance of 1e-5 and an absolute tolerance of 1e-6, and the dtype must match exactly.

## Ideas you need

- Backpropagation carries one error signal per example and per neuron from the output layer toward the input.
- The derivative of tanh is one minus the square of its output, so the forward activations are needed again on the way back.
- A layer's weight gradient combines the error signal at its output with the activations at its input.
- The error signal for an earlier layer depends on the weights of the layer above it as they were during the forward pass.

<details><summary>Hint</summary>

Keep the activations of every layer from the forward pass, including the inputs. Collect the gradients of all layers before changing any parameter, because the backward pass through a layer must use the weights that produced the forward pass.

</details>

## Check it

```bash
python3 check.py 32
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Train a tiny MLP](https://www.tensortonic.com/problems/autograd-l08-train-tiny-micrograd-mlp).
