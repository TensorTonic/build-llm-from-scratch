# 16. Multi-layer perceptron forward pass

A multi-layer perceptron sends a vector through a chain of linear layers with a nonlinearity after each one. The feed-forward half of a transformer block is a small network of this kind, and keeping every intermediate output is what later makes backpropagation possible. This function runs the chain with tanh activations and returns the final output together with the output of every layer.

## Task

This exercise uses PyTorch.

Fill in `mlp_forward(inputs, weights, biases)` in `exercise.py`.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `inputs` | (n0,) float tensor | the input vector |
| `weights` | Python list of L tensors, layer `l` has shape (n_l, n_(l-1)) | one weight matrix per layer, where each row belongs to one output neuron |
| `biases` | Python list of L tensors, layer `l` has shape (n_l,) | one bias vector per layer |

There is at least one layer. Every width is at least 1, and the widths of neighboring layers match. All tensors share one dtype, which is float32 or float64 in the cases here.

The output of a layer is `tanh(W @ h + b)`, where `h` is the output of the layer before it and the first `h` is `inputs`. The tanh is applied after every layer, including the last one.

Return a Python tuple `(final, layer_outputs)`.

- `final` is the one-dimensional output tensor of the last layer.
- `layer_outputs` is a Python list with one one-dimensional tensor per layer, in forward order. It does not contain `inputs`, and its last entry holds the same values as `final`.
- Every returned tensor keeps the dtype of the inputs. The checker requires the exact dtype.
- Values are compared with a relative tolerance of 1e-5 and an absolute tolerance of 1e-6.
- `inputs`, `weights` and `biases` must be left unchanged. Any of these tensors can be a view that is not contiguous in memory.

## Example

Take a float64 network with `inputs = [1.0, -2.0]`, two layers, `weights = [[[0.5, 0.25], [-1.0, 0.0], [0.0, 1.0]], [[1.0, -1.0, 0.5]]]` and `biases = [[0.0, 0.5, 1.0], [-0.25]]`.

The first layer has the pre-activations `[0.0, -0.5, -1.0]`, and tanh turns them into `[0.0, -0.4621, -0.7616]`. The second layer computes `0.0 + 0.4621 - 0.3808 - 0.25`, which is about -0.1687, and tanh of that is about -0.1671.

The output is `(tensor([-0.1671]), [tensor([0.0000, -0.4621, -0.7616]), tensor([-0.1671])])`, with every tensor in float64.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one layer with one neuron | The smallest network still returns a tuple whose second part is a list with one tensor of shape (1,). |
| square weights that are not symmetric | Multiplying by the transpose keeps the shapes valid here and gives different numbers. |
| widths 3 to 4 to 2 in float32 | The widths change at every layer and the result must stay float32. |
| zero input leaves only the biases | The first layer output must be tanh of its bias, which fails when the bias is dropped. |
| three layers ending in a large pre-activation | The last layer saturates, so leaving out the final tanh gives a value far outside the range from -1 to 1. |
| every tensor stored without contiguous memory | The input vector, the weights and the biases arrive as strided views, and the result must not depend on memory layout. |

## Ideas you need

- A weight matrix with one row per output neuron maps a vector of the previous width to a vector of the next width.
- tanh squashes any real number into the open interval from -1 to 1.
- The output of one layer is the input of the next.
- The list of intermediate outputs is the trace that a backward pass reads.

<details><summary>Hint</summary>

`W @ h` multiplies a matrix by a one-dimensional tensor and returns a one-dimensional tensor. No reshaping is needed, and PyTorch operations keep the dtype of their operands.

</details>

## Check it

```bash
python3 check.py 16
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Multi-layer perceptron forward pass](https://www.tensortonic.com/problems/autograd-l07-mlp-forward).
