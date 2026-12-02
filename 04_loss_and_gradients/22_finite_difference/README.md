# 22. Finite-difference derivative

A derivative says how much a function's output moves when its input is nudged. This function estimates that slope for a polynomial by evaluating it at two nearby points, with no calculus involved. The same idea is used later to check the gradients that backpropagation produces for a language model's loss.

## Task

This exercise uses plain Python. NumPy is imported in the starter and may be used.

Fill in `finite_difference_derivative(coefficients, x, h)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `coefficients` | nonempty list of numbers | polynomial coefficients in ascending power order, so `coefficients[k]` multiplies `x` to the power `k` |
| `x` | number | the point at which the slope is estimated |
| `h` | positive number | the forward step |

The polynomial is `f(x) = coefficients[0] + coefficients[1] * x + coefficients[2] * x**2 + ...`. The coefficients and `x` can be ints or floats, and all inputs are finite.

Return a Python tuple of three Python floats `(f_x, f_x_plus_h, slope)`. NumPy scalars such as `np.float64` are rejected, here and on the site, so convert each value with `float()`.

- `f_x` is the polynomial evaluated at `x`.
- `f_x_plus_h` is the polynomial evaluated at `x + h`.
- `slope` is `(f_x_plus_h - f_x) / h`, the forward difference with the step that was passed in.

The rules are as follows.

- Use the forward difference exactly as defined. The analytic derivative and the central difference give different numbers and are not accepted.
- Work in 64-bit floating point, which is what Python floats are.
- All three results are floats even when every input is a whole number, so an int such as `13` in place of `13.0` is not accepted.
- The result is a tuple, and a list is not accepted.
- Leave `coefficients` unchanged and do not round anything.

## Example

Take `coefficients = [1.0, 0.0, 2.0]`, `x = 1.0` and `h = 0.5`. The polynomial is `1 + 2 * x**2`.

Its value at 1.0 is 3.0 and its value at 1.5 is 5.5. The forward difference is `(5.5 - 3.0) / 0.5`, so the output is `(3.0, 5.5, 5.0)`. The true derivative at 1.0 is 4.0, and the estimate is larger because the step is big and the curve bends upward.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one whole-number coefficient still gives floats | A constant polynomial has a slope of exactly 0.0, and all three results have to be floats. |
| whole-number coefficients and x | Integer inputs produce integer arithmetic in Python unless the values are converted. |
| large step on a cubic | With a step of 0.5 the forward difference is far from the analytic derivative and from the central difference. |
| zero coefficient in the middle and negative x | A missing power must keep its place in the list, and odd powers of a negative point change sign. |
| small step | A step of one millionth subtracts two nearly equal values, which is where a forward difference starts to lose digits. |
| large coefficients | Values above one hundred thousand must stay accurate relative to their size. |

## Ideas you need

- A forward difference is the slope of the straight line through the points at `x` and `x + h`.
- The estimate differs from the true derivative by an amount that shrinks with the step, and floating-point cancellation grows as the step shrinks.
- A polynomial stored in ascending power order pairs each coefficient with its index as the exponent.
- Python keeps ints and floats apart, and the type of a result follows the types of the operands.

<details><summary>Hint</summary>

Writing a small helper that evaluates the polynomial at any point keeps the two evaluations identical. Converting each coefficient with `float(...)` inside that helper settles the return types.

</details>

## Check it

```bash
python3 check.py 22
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Finite-difference derivative](https://www.tensortonic.com/problems/autograd-l01-finite-difference-derivative). For the background, read [Autograd from Scratch](https://www.tensortonic.com/study-plans/autograd-from-scratch).
