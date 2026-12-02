# 35. Warmup and linear decay schedule

A language model is rarely trained with one fixed learning rate. The rate climbs from zero during the first steps, while the optimizer statistics are still noisy, and then falls back toward zero for the rest of the run. This function returns the learning rate that such a schedule assigns to one training step.

## Task

This exercise uses plain Python with no packages.

Fill in `warmup_decay_schedule(base_lr, warmup_steps, total_steps, current_step)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `base_lr` | float, greater than 0 | the peak learning rate |
| `warmup_steps` | int, 0 or more | the number of steps spent climbing to the peak |
| `total_steps` | int, greater than `warmup_steps` | the step at which the rate reaches zero |
| `current_step` | int, from 0 to `total_steps` inclusive | the step to evaluate |

Return one Python float, rounded to 6 decimal places.

- When `current_step` is smaller than `warmup_steps`, the rate is `base_lr * current_step / warmup_steps`. Step 0 therefore has a rate of 0 whenever there is a warmup.
- When `current_step` is equal to or larger than `warmup_steps`, the rate is `base_lr * (total_steps - current_step) / (total_steps - warmup_steps)`. The decay is measured from the end of the warmup, so the rate equals `base_lr` at `current_step = warmup_steps` and 0 at `current_step = total_steps`.
- When `warmup_steps` is 0 there is no climb, and step 0 already has the rate `base_lr`.

The checker compares your number with the expected one to within 0.000001.

## Example

Take `base_lr = 0.2`, `warmup_steps = 4` and `total_steps = 20`.

At `current_step = 1` the schedule is a quarter of the way through the warmup, so the rate is 0.2 times 1 divided by 4, which is `0.05`.

At `current_step = 12` the warmup is over. There are 8 steps left out of the 16 steps of decay, so the rate is 0.2 times 8 divided by 16, which is `0.1`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| warmup step that is not a round fraction | Step 3 of a 7-step warmup needs true division and rounding to 6 places. |
| step zero starts at zero | A warmup that counts from 1 gives a nonzero rate here. |
| the step where warmup ends | The boundary step belongs to the decay phase and has exactly the peak rate. |
| decay is measured from the end of a long warmup | With 40 warmup steps out of 100, dividing by the total step count gives a visibly different number. |
| no warmup at step zero | A warmup length of 0 must not cause a division by zero, and the rate is already at the peak. |
| final step reaches zero | The last step of the schedule has a rate of 0. |

## Ideas you need

- A schedule is a function from the step number to a learning rate, and the optimizer reads it once per step.
- Linear interpolation between two endpoints uses the fraction of the segment that has been covered.
- The two segments have different lengths, so each one needs its own denominator.
- The comparison that picks the phase decides which formula handles the boundary step.

<details><summary>Hint</summary>

Check which phase the step is in before dividing by `warmup_steps`. The decay fraction is the number of steps that remain divided by the length of the decay phase.

</details>

## Check it

```bash
python3 check.py 35
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Warmup and linear decay schedule](https://www.tensortonic.com/problems/warmup-decay-lr).
