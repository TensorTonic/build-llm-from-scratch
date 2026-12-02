# 27. Local vector-Jacobian rules

Backpropagation never differentiates a whole network at once. Each operation only needs a small rule that turns the gradient arriving at its output into gradients for its own inputs, and the backward pass of a language model is thousands of these rules applied one after another. This function implements that rule for three scalar operations.

## Task

This exercise uses plain Python.

Fill in `local_vjp(operation, inputs, output, upstream_gradient)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `operation` | str | `"add"`, `"mul"` or `"tanh"` |
| `inputs` | list of numbers | the values the operation received in the forward pass, two for `"add"` and `"mul"`, one for `"tanh"` |
| `output` | number | the value the operation produced in the forward pass, saved for reuse |
| `upstream_gradient` | number | the derivative of the final result with respect to this operation's output |

Return a Python list of floats with one entry per input, in the order of `inputs`. Entry `i` is the upstream gradient multiplied by the derivative of the operation's output with respect to input `i`.

Write `g` for the upstream gradient, `a` and `b` for the first and second input, and `t` for the saved output.

| `operation` | Result |
| --- | --- |
| `"add"` | `[g, g]` |
| `"mul"` | `[g * b, g * a]` |
| `"tanh"` | `[g * (1 - t * t)]` |

- The saved `output` always equals the operation applied to `inputs`, and the tanh rule is expected to use it.
- All numbers are finite. They can be floats or ints, and every entry of the result is a float in both situations, so an int such as `-8` in place of `-8.0` is not accepted.
- Leave `inputs` unchanged.
- The checker compares numbers with a relative tolerance of 1e-9, so nothing should be rounded.

## Example

For `operation = "mul"`, `inputs = [4.0, -0.5]`, `output = -2.0` and `upstream_gradient = 3.0`, the first input gets 3.0 times -0.5 and the second gets 3.0 times 4.0. The result is `[-1.5, 12.0]`.

For `operation = "tanh"`, `inputs = [0.0]`, `output = 0.0` and `upstream_gradient = 2.0`, the slope is 1 minus 0 squared, so the result is `[2.0]`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| add passes the upstream gradient to both inputs | The upstream gradient is negative and different from 1, so returning plain ones is visible. |
| mul hands each input the other input's value | The inputs differ in size and sign, so a rule that pairs each input with its own value fails. |
| mul with a zero input | One contribution is zero and the other is not, and they must sit in the right positions. |
| tanh slope comes from the saved output | The slope is 1 minus the squared output, which differs from 1 minus the squared input and from 1 minus the output. |
| saturated tanh has an almost flat slope | The input is far from zero, the output is very close to -1, and the contribution is tiny. |
| zero upstream gradient silences a product | Every contribution is 0.0 when nothing flows in from above, whatever the inputs are. |
| whole-number int arguments still give floats | The inputs, the saved output and the upstream gradient are all ints, so a product that is never converted comes back as an int. |

## Ideas you need

- A vector-Jacobian product for a scalar operation is the upstream gradient times a local partial derivative.
- The partial derivative of a sum with respect to either term is 1.
- The partial derivative of a product with respect to one factor is the other factor.
- The derivative of tanh can be written with its own output, which is why the forward pass saves that output.

<details><summary>Hint</summary>

Nothing has to be recomputed from `inputs` for `"add"` or `"tanh"`. Only `"mul"` reads `inputs`, and it reads them crosswise.

</details>

## Check it

```bash
python3 check.py 27
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Local vector-Jacobian rules](https://www.tensortonic.com/problems/autograd-l05-local-vjp-rules).
