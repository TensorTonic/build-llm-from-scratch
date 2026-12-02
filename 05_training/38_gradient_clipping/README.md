# 38. Gradient clipping by global norm

A single bad batch can produce a gradient that is far larger than usual, and one optimizer step with it can undo a lot of training. Clipping by global norm measures the length of the whole gradient and shrinks it to a fixed limit when it is too long, without changing its direction. Almost every language model training loop applies this between the backward pass and the optimizer step.

## Task

This exercise uses NumPy.

Fill in `clip_gradients(g, max_norm)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `g` | nested Python list of ints or floats, any number of dimensions, never empty | the gradient |
| `max_norm` | int or float, greater than 0 | the largest allowed L2 norm |

Return a NumPy array of floats with the same shape as `g`. A Python list is not accepted. The checker compares values to within 0.000001.

- The norm is the square root of the sum of the squares of every entry of `g`, across all dimensions at once. A matrix or a higher-dimensional gradient has one norm, with no separate norm per row.
- When the norm is less than or equal to `max_norm`, the result holds the same values as `g`.
- When the norm is larger than `max_norm`, every entry is multiplied by `max_norm / norm`, so the result has a norm of exactly `max_norm` and the same direction as `g`.
- A gradient that is already short is never scaled up.
- `g` can arrive as a list of integers, and the result is still an array of floats.

## Example

Take `g = [[1.0, 2.0], [2.0, 4.0]]` and `max_norm = 2.5`.

The squares add up to 1 + 4 + 4 + 16 = 25, so the norm is 5. That is larger than 2.5, so every entry is multiplied by 2.5 divided by 5, which is 0.5.

The output is `array([[0.5, 1.0], [1.0, 2.0]])`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| norm under the limit is returned unchanged | A function that always rescales to `max_norm` would make this gradient longer. |
| list of integers above the limit | The input holds Python ints, and the scaled result has fractional values. |
| matrix uses one norm for all rows | One row is short and another is long, so a per-row norm scales them differently. |
| three-dimensional gradient | The norm has to cover every entry of an array with three dimensions. |
| all-zero gradient | The norm is 0, and dividing by it would fill the result with NaN. |
| single negative entry with an integer limit | The sign is kept, and `max_norm` arrives as an int. |

## Ideas you need

- The L2 norm of an array treats all of its entries as one long vector.
- Multiplying a vector by a positive number changes its length and keeps its direction.
- Clipping is a condition followed by a rescale, which is different from clamping each entry to a range.
- A list of integers becomes an integer array unless a float dtype is requested.

<details><summary>Hint</summary>

Convert `g` to a float array before doing anything else. Compare the norm with `max_norm` before dividing by it, and the zero gradient never reaches the division.

</details>

## Check it

```bash
python3 check.py 38
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Gradient clipping by global norm](https://www.tensortonic.com/problems/gradient-clipping).
