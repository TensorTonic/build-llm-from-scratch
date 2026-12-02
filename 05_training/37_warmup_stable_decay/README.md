# 37. Warmup-stable-decay schedule

A warmup-stable-decay schedule has three phases. The learning rate climbs linearly to a peak, stays at the peak for a stretch of training, and then follows a cosine curve down to a fraction of the peak. This function builds the whole schedule at once, with one learning rate for every training step.

## Task

This exercise uses PyTorch.

Fill in `wsd_learning_rate(total_steps, warmup_steps, stable_steps, peak_learning_rate, final_ratio)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `total_steps` | int, 1 or more | the length of the schedule |
| `warmup_steps` | int, 0 or more | the number of steps in the warmup phase |
| `stable_steps` | int, 0 or more | the number of steps held at the peak |
| `peak_learning_rate` | int or float, greater than 0 | the peak learning rate |
| `final_ratio` | int or float, from 0 to 1 | the last learning rate divided by the peak |

The decay phase has `d = total_steps - warmup_steps - stable_steps` steps, and the inputs always leave `d` at 1 or more.

Return a CPU tensor of dtype `torch.float64` and shape `(total_steps,)`. It holds the warmup rates, then the stable rates, then the decay rates, in training order. The checker requires the float64 dtype and compares values to within about 0.0001 relative error.

- The warmup rate at index `t`, counted from 0, is `peak_learning_rate * (t + 1) / warmup_steps`. The first warmup rate is therefore above zero, and the last warmup rate equals the peak.
- Each of the `stable_steps` entries that follow equals `peak_learning_rate`.
- The decay rate at index `j`, counted from 0 inside the decay phase, is `peak_learning_rate * (final_ratio + (1 - final_ratio) * (1 + cos(pi * p)) / 2)`.
- The progress `p` is `j / (d - 1)` when `d` is larger than 1, so the first decay rate equals the peak and the last one equals `final_ratio * peak_learning_rate`.
- When `d` is 1, the progress `p` is 1, and the single decay rate is `final_ratio * peak_learning_rate`.
- A phase with a length of 0 adds no entries.

## Example

Take `total_steps = 7`, `warmup_steps = 2`, `stable_steps = 1`, `peak_learning_rate = 0.4` and `final_ratio = 0.25`.

The two warmup rates are 0.4 times 1 divided by 2 and 0.4 times 2 divided by 2, which are 0.2 and 0.4. One stable step holds 0.4. The decay phase has 4 steps with progress 0, 1/3, 2/3 and 1. The cosine factors `(1 + cos(pi * p)) / 2` are 1, 0.75, 0.25 and 0, which give multipliers of 1, 0.8125, 0.4375 and 0.25 on the peak.

The output is `tensor([0.2, 0.4, 0.4, 0.4, 0.325, 0.175, 0.1], dtype=torch.float64)`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| schedule of one step is a single decay step | The smallest schedule has only the final rate, and a progress of `j / (d - 1)` would divide by zero. |
| one decay step after warmup and stable phases | A one-step decay goes straight to the final rate after the peak. |
| decay only, with integer peak and ratio | Both empty phases add nothing, and integer arguments still have to produce float64 values. |
| two decay steps and no stable phase | The two decay rates are exactly the peak and the final rate. |
| phase lengths that are not round | Lengths of 5, 7 and 11 expose an off-by-one in any of the three phases. |
| final ratio of one keeps the decay flat | The decay phase stays at the peak when the final rate equals the peak. |

## Ideas you need

- The three phases are separate pieces with their own lengths, and the schedule is their concatenation.
- The warmup counts from 1, while the decay progress counts from 0 and includes both endpoints.
- A cosine factor that falls from 1 to 0 blends between the peak and the final rate.
- A segment with a single point has no interior, so its progress needs a separate definition.
- PyTorch creates float32 tensors by default, and float64 has to be requested.

<details><summary>Hint</summary>

`torch.linspace(0, 1, d, dtype=torch.float64)` gives the decay progress when `d` is larger than 1. Build each phase as its own float64 tensor and join them with `torch.cat`, which accepts tensors of length 0.

</details>

## Check it

```bash
python3 check.py 37
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Warmup-stable-decay schedule](https://www.tensortonic.com/problems/cs336-l11-wsd-learning-rate).
