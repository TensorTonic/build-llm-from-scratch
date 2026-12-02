# 36. Cosine annealing schedule

Cosine annealing lowers the learning rate along half of a cosine wave. The rate changes slowly near the start and near the end of training and fastest in the middle, and it stops at a floor that can be above zero. It is the most common decay shape in language model training, and this function returns the rate for one step.

## Task

This exercise uses plain Python and the standard `math` module.

Fill in `cosine_annealing_schedule(base_lr, min_lr, total_steps, current_step)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `base_lr` | float, greater than `min_lr` | the learning rate at step 0 |
| `min_lr` | float or int, 0 or more | the floor that the rate reaches at the last step |
| `total_steps` | int, greater than 0 | the length of the schedule |
| `current_step` | int, from 0 to `total_steps` inclusive | the step to evaluate |

Return one Python float and do not round it. A NumPy `float64` scalar also passes, while a `float32` scalar does not. The checker compares your number with the expected one to within 0.000000001.

The rate at a step is

```
min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * current_step / total_steps))
```

- The angle is in radians and runs from 0 at step 0 to pi at the last step.
- The rate is `base_lr` at step 0 and `min_lr` at `current_step = total_steps`.
- The cosine term scales the distance between the two rates, and the floor is added back afterwards.

## Example

Take `base_lr = 1.0`, `min_lr = 0.2`, `total_steps = 8` and `current_step = 2`.

The angle is pi times 2 divided by 8, which is pi divided by 4, and its cosine is about 0.70710678. Half of the distance between the rates is 0.4, and 0.4 times 1.70710678 is about 0.68284271. Adding the floor of 0.2 gives `0.88284271`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| step zero with a nonzero floor | The schedule starts at exactly `base_lr`, even when the floor is above zero. |
| last step lands on the floor | The final rate is `min_lr`, which a formula that ignores the floor returns as 0. |
| midpoint is the average of both rates | Halfway through, the cosine is 0 and the rate is the mean of `base_lr` and `min_lr`. |
| step that is not a round fraction, floor of zero | Step 7 of 30 needs true division, and `min_lr` arrives as the integer 0. |
| past the midpoint with a floor | The cosine is negative in the second half of the schedule. |
| schedule of a single step | With `total_steps = 1`, the only step after step 0 is already the last one. |

## Ideas you need

- Progress through the schedule is a fraction between 0 and 1.
- The cosine of an angle between 0 and pi falls from 1 to -1, and shifting and halving it gives a factor that falls from 1 to 0.
- A decay toward a floor interpolates the distance to the floor and then adds the floor.
- `math.cos` works in radians.

<details><summary>Hint</summary>

Compute the factor `0.5 * (1 + cos(...))` on its own and confirm that it is 1 at step 0 and 0 at the last step. The remaining work is a linear blend between `min_lr` and `base_lr` with that factor.

</details>

## Check it

```bash
python3 check.py 36
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Cosine annealing schedule](https://www.tensortonic.com/problems/cosine-annealing-lr).
