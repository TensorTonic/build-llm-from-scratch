# 28. Backward rules for exponentials and powers

Softmax and cross-entropy are built from exponentials, while normalization layers, squared errors and reciprocal square roots are built from powers. An autodiff engine needs a forward value and a backward rule for both before it can differentiate a language model's loss. This function evaluates the two operations at one point and returns what each sends back to its input for a given upstream gradient.

## Task

This exercise uses NumPy, which is only needed for a scalar exponential.

Fill in `exp_power_backward(x, exponent, upstream_gradient)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `x` | number | the input shared by both operations |
| `exponent` | number | the constant power `n`, which is not differentiated |
| `upstream_gradient` | number | the gradient `u` arriving at the output of each operation |

Return a Python tuple of four Python floats `(exp_output, exp_gradient, power_output, power_gradient)`.

| Entry | Value |
| --- | --- |
| `exp_output` | `e` raised to `x` |
| `exp_gradient` | `u` times `e` raised to `x` |
| `power_output` | `x` raised to `n` |
| `power_gradient` | `u` times `n` times `x` raised to `n - 1` |

- When `exponent` is zero, `power_output` is 1.0 and `power_gradient` is 0.0 for every `x`, including `x` equal to zero.
- A negative `x` only comes with a whole-number exponent, which may be negative.
- When `x` is zero, `exponent` is either zero or at least one.
- All inputs are finite and all four results are finite real numbers.
- The three arguments can be floats or ints. All four results are floats in both situations, so an int such as `8` in place of `8.0` is not accepted.
- The checker compares numbers with a relative tolerance of 1e-9, so nothing should be rounded.

## Example

For `x = 3.0`, `exponent = 2.0` and `upstream_gradient = 0.5`, the exponential is about 20.085537 and sends back half of that, 10.042768. The power is 9.0, its slope is 2 times 3, and it sends back 0.5 times 6.

The result is `(20.085537, 10.042768, 9.0, 3.0)` to six decimals.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| zero base with a zero exponent | The general gradient formula asks for zero raised to -1 here, so the zero-exponent rule has to be handled on its own. |
| zero base with exponent one | The slope of `x` is 1 at zero, and a formula that divides the power by `x` breaks. |
| zero base with a fractional exponent above one | Both the power and its gradient are exactly 0.0, and nothing may turn into NaN. |
| negative base with an odd negative exponent | The power is negative, the gradient is negative, and the gradient uses an even exponent one lower. |
| fractional exponent on a positive base | The exponent is not a whole number and the upstream gradient is negative. |
| zero exponent on a negative base | The power is the constant 1.0 with gradient 0.0, and the exponential of a negative number is small but positive. |
| whole-number int arguments still give floats | With an int base and an int exponent, Python returns an int power and an int gradient unless the values are converted. |

## Ideas you need

- The exponential is its own derivative, so its backward rule reuses the forward output.
- The power rule lowers the exponent by one and multiplies by the old exponent.
- A constant function has zero gradient, and `x` to the power zero is treated as the constant 1.
- An upstream gradient scales a local derivative and never changes the forward value.

<details><summary>Hint</summary>

Check for a zero exponent before touching the general power formula. For exponent one at `x` equal to zero, the factor `x` raised to zero should come out as 1.

</details>

## Check it

```bash
python3 check.py 28
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Backward rules for exponentials and powers](https://www.tensortonic.com/problems/autograd-l06-exp-power-backward).
