# 18. Dropout in training mode

Dropout sets a random subset of activations to zero on every training step, which stops a network from leaning on any single unit. Transformer blocks apply it to attention weights and to the output of each sublayer. This function implements the inverted form, where the surviving values are scaled up during training so that nothing needs to change at inference time.

## Task

This exercise uses NumPy.

Fill in `dropout(x, p, rng)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `x` | nested list of numbers, any number of dimensions | the activations |
| `p` | float with `0 <= p < 1`, default 0.5 | probability of dropping each element |
| `rng` | `np.random.Generator` or `None` | source of the random numbers |

Return a tuple `(output, dropout_pattern)` of two NumPy float arrays with the same shape as `x`.

- `dropout_pattern` holds 0 at every dropped position and `1 / (1 - p)` at every kept position.
- `output` is `x` multiplied element by element with `dropout_pattern`.

The expected answers depend on the exact random numbers, so the draw must follow these rules.

- When `rng` is a generator, call `rng.random(shape)` exactly once, where `shape` is the shape of `x` as an array. This gives one number in `[0, 1)` per element, in the same layout as `x`.
- When `rng` is `None`, call `np.random.random(shape)` in its place.
- An element is kept when its random number `r` satisfies `r < 1 - p`, and it is dropped otherwise.
- The checker creates the generator with `np.random.default_rng(seed)` and passes it in unused. Do not create or reseed a generator yourself.

The rule that keeps an element when `r >= p` drops with the same probability and picks different positions. The checker stores the answer for both rules, and the site accepts both as well, so either one passes as long as the draw itself follows the rules above.

`x` must be left unchanged, and the work must be done with array operations instead of Python loops. The checker compares values with the default tolerances of `np.allclose`, the same as the site.

## Example

Take `x = [10, 20, 30, 40, 50]`, `p = 0.2` and `rng = np.random.default_rng(3)`.

The call `rng.random((5,))` returns about `[0.0856, 0.2368, 0.8013, 0.5822, 0.0941]`. The keep threshold is `1 - 0.2 = 0.8`, so only the third element is dropped. The scale for kept elements is `1 / 0.8 = 1.25`.

The pattern is `[1.25, 1.25, 0.0, 1.25, 1.25]` and the output is `[12.5, 25.0, 0.0, 50.0, 62.5]`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| p of 0 with no generator keeps everything | With `p = 0` nothing is dropped and the scale is 1, and `rng` is `None`, so code that assumes a generator is always present fails. |
| flat list with half dropped | A one-dimensional input with 11 elements and a scale of 2 checks the basic rule on a size that is not round. |
| 3 by 4 with a scale that is not round | With `p = 0.3` the scale is `1 / 0.7`, which exposes scaling by `1 / p` or by `1 - p`. |
| high rate leaves few survivors | With `p = 0.9` only a few elements survive with a scale of 10, so keeping with probability `p` gives a very different pattern. |
| three dimensions with a low rate | A 2 by 3 by 2 input checks that the draw uses the full shape and that negative values keep their sign. |
| zeros in the input still get a scaled pattern | A kept position holds `1 / (1 - p)` in the pattern even when the input value there is 0, so the pattern cannot be read back from the output. |

## Ideas you need

- Each element gets its own independent keep or drop decision with keep probability `1 - p`.
- Dividing the kept values by `1 - p` leaves the expected value of every element equal to its input value.
- A comparison between an array of uniform random numbers and a threshold gives a boolean array of the same shape.
- A seeded generator returns the same numbers in the same order every time, which makes a random function testable.

<details><summary>Hint</summary>

Build the pattern from the random draw alone, then get the output with one multiplication. Converting `x` with `np.array(x, dtype=float)` gives you the shape for the draw and leaves the list untouched.

</details>

## Check it

```bash
python3 check.py 18
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Dropout in training mode](https://www.tensortonic.com/problems/dropout-training).
