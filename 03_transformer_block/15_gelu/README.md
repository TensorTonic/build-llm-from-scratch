# 15. GELU activation

GELU multiplies each value by the probability that a standard normal variable falls below it. It is the activation inside the feed-forward network of GPT-style transformer blocks, where it passes large positive values almost unchanged and shrinks negative values smoothly toward zero. This function computes the exact form based on the error function.

## Task

This exercise uses NumPy and the standard `math` module.

Fill in `gelu(x)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `x` | nested Python list of finite numbers, any depth, never empty | the input values, given as ints or floats |

For every value `v`, compute

```
GELU(v) = (v / 2) * (1 + erf(v / sqrt(2)))
```

where `erf` is the Gaussian error function.

Return a NumPy array of floats with the same shape as `x`. A Python list is rejected.

- Use the exact formula. The tanh approximation and the sigmoid approximation of GELU differ from it by more than the tolerance.
- Values are compared with an absolute and relative tolerance of 1e-6.
- Only NumPy and the Python standard library are allowed, which matches the site. The checker rejects a file that mentions SciPy.
- NumPy has no error function of its own. `math.erf` works on one number at a time.

## Example

Take `x = [[-0.5, 0.5], [1.5, -3]]`.

For 0.5, `erf(0.5 / sqrt(2))` is about 0.382925, so the result is `0.25 * 1.382925`, which is about 0.345731. For -0.5 the error function changes sign, and the result is `-0.25 * 0.617075`, which is about -0.154269.

The output is `array([[-0.154269, 0.345731], [1.399789, -0.004050]])`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| a single value | The smallest input must still come back as an array of shape (1,). |
| whole numbers given as Python ints | Integer inputs must produce a float array, and zero must map to zero. |
| values where the tanh approximation is off | Between 1 and 3 in absolute value the common approximations miss by about 1e-4, far more than the tolerance. |
| far tails on both sides | Large negative inputs must give a value at or next to zero, and large positive inputs must come back unchanged. |
| tiny values next to moderate ones | Near zero the function behaves like half the input, and a 3 by 2 list checks the shape. |
| a three-level nested list | The output shape (2, 2, 3) must match the nesting of the input. |

## Ideas you need

- The standard normal cumulative distribution can be written with the error function.
- A scalar function can be applied to every entry of an array of any shape.
- GELU is smooth and slightly negative for negative inputs, unlike ReLU.
- The exact form and its fast approximations are different functions at the precision used here.

<details><summary>Hint</summary>

`np.vectorize` turns a function of one number into a function that accepts an array of any shape.

</details>

## Check it

```bash
python3 check.py 15
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [GELU activation](https://www.tensortonic.com/problems/gelu).
