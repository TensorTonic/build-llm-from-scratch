# 13. Xavier initialization

Xavier initialization picks the starting range of a weight matrix from the number of units feeding into the layer and the number of units it feeds. Weights drawn from that range keep the size of activations and gradients roughly steady from layer to layer, which matters before the first training step of any deep network. This function takes weights that were already drawn uniformly between 0 and 1 and rescales them into the Xavier uniform range.

## Task

This exercise uses plain Python and the standard `math` module.

Fill in `xavier_initialization(W, fan_in, fan_out)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `W` | list of rows, each a list of numbers between 0 and 1 | raw uniform draws, at least one row and one column |
| `fan_in` | int, at least 1 | number of input units of the layer |
| `fan_out` | int, at least 1 | number of output units of the layer |

The Xavier uniform limit is `L = sqrt(6 / (fan_in + fan_out))`. A raw value of 0 must map to `-L`, a raw value of 1 must map to `L`, and everything between follows the straight line through those two points.

Return a list of lists of floats with the same shape as `W`, with every value rounded to 4 decimal places.

- The limit comes from the `fan_in` and `fan_out` arguments. The shape of `W` is not always `fan_in` by `fan_out`.
- The checker compares values with an absolute tolerance of 1e-3, the same as the site, so a difference in the last rounded digit does not matter.
- `W` must be left unchanged.

## Example

Take `W = [[0.0, 0.25], [0.8, 1.0]]`, `fan_in = 3` and `fan_out = 9`.

The limit is `sqrt(6 / 12)`, which is about 0.7071. The raw value 0.25 sits a quarter of the way from `-L` to `L`, so it maps to `-0.3536`. The raw value 0.8 maps to `0.4243`.

The output is `[[-0.7071, -0.3536], [0.4243, 0.7071]]`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one weight with both fans equal to 1 | The smallest input gives the widest range, with a limit of about 1.7321. |
| endpoints and midpoint with unequal fans | Raw values of 0, 0.5 and 1 must land on `-L`, 0 and `L`, and the two fans differ so using only one of them is wrong. |
| fans differ from the shape of W | A 3 by 2 matrix arrives with fans of 7 and 5, so the limit cannot be read from the shape. |
| a single wide row | One row of six values checks that the output keeps the shape of the input. |
| large fans give a narrow range | With 96 units in total the limit is 0.25, and a wrong constant under the square root stands out. |

## Ideas you need

- A uniform distribution on `[-L, L]` has variance `L**2 / 3`, which is where the constant 6 comes from.
- The Xavier variance target is `2 / (fan_in + fan_out)`, a compromise between the forward and the backward pass.
- A value in `[0, 1]` can be moved to any interval with one scale and one shift.

<details><summary>Hint</summary>

The interval from `-L` to `L` has a width of `2 * L` and starts at `-L`.

</details>

## Check it

```bash
python3 check.py 13
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Xavier initialization](https://www.tensortonic.com/problems/xavier-initialization).
