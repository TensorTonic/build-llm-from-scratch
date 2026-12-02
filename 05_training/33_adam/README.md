# 33. Adam optimizer step

Adam keeps two running averages for every parameter, one of the gradient and one of the squared gradient, and uses their ratio to choose a step size for each parameter separately. This function performs one Adam update. It is the optimizer that most language models are trained with, usually in the AdamW form of the next exercise.

## Task

This exercise uses NumPy.

Fill in `adam_step(param, grad, m, v, t, lr, beta1, beta2, eps)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `param` | list of numbers, possibly nested | the current parameters |
| `grad` | list with the same shape | the gradient of the loss for each parameter |
| `m` | list with the same shape | the running average of the gradient from the previous step |
| `v` | list with the same shape | the running average of the squared gradient from the previous step |
| `t` | int, 1 or larger | the number of this step, counted from 1 |
| `lr` | float, default 0.001 | the learning rate |
| `beta1` | float, default 0.9 | the decay rate of `m` |
| `beta2` | float, default 0.999 | the decay rate of `v` |
| `eps` | float, default 1e-8 | a small constant that keeps the division safe |

The four lists arrive as plain Python lists. They can hold ints or floats and can be nested, for example a list of rows.

The update works element by element.

- The new first moment is `beta1 * m + (1 - beta1) * grad`.
- The new second moment is `beta2 * v + (1 - beta2) * grad ** 2`.
- Both moments start at zero, which makes them too small in early steps. The corrected first moment is the new first moment divided by `1 - beta1 ** t`, and the corrected second moment is the new second moment divided by `1 - beta2 ** t`.
- The new parameter is `param - lr * corrected_m / (sqrt(corrected_v) + eps)`. The constant `eps` is added after the square root.

Return a Python tuple `(param_new, m_new, v_new)` of three float NumPy arrays, each with the same shape as the input lists. The moments in the result are the new moments before bias correction, because those are the values the next step needs. Do not round anything, and do not modify the input lists.

## Example

Take `param = [1.0, -1.0]`, `grad = [0.5, -0.2]`, `m = [0.1, 0.0]`, `v = [0.01, 0.0]`, `t = 2` and `lr = 0.01`, with the default `beta1`, `beta2` and `eps`.

The new first moment is `[0.9 * 0.1 + 0.1 * 0.5, 0.1 * -0.2] = [0.14, -0.02]`. The new second moment is `[0.999 * 0.01 + 0.001 * 0.25, 0.001 * 0.04] = [0.01024, 0.00004]`. At step 2 the corrections divide by `1 - 0.81 = 0.19` and by `1 - 0.998001 = 0.001999`, which gives corrected moments of `[0.736842, -0.105263]` and `[5.122561, 0.020010]`. The steps are `0.01 * 0.736842 / 2.263308 = 0.003256` and `0.01 * -0.105263 / 0.141457 = -0.007441`.

The output is `(array([0.996744, -0.992559]), array([0.14, -0.02]), array([0.01024, 0.00004]))`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| first step from zero moments | At step 1 the bias correction is largest, and each parameter moves by almost exactly `lr` whatever the size of its gradient. |
| later step with running moments | The stored moments are nonzero and the correction uses the seventh power of each beta. |
| integer lists with a zero gradient entry | Lists of ints still have to give float arrays, and a zero gradient with zero moments must give a zero step and no NaN. |
| nested lists keep their shape | The input is a list of two rows, and all three results are 2 by 3 arrays. |
| epsilon large enough to change the step | With `eps = 0.5` the place where the constant is added changes the answer visibly. |
| short memory betas at step 12 | The betas are 0.5 and 0.9, so the defaults cannot be hard-coded. |

Values are compared with a relative tolerance of 1e-6 and an absolute tolerance of 1e-8.

## Ideas you need

- An exponential moving average blends the previous average with the newest value.
- An average that starts at zero is biased toward zero for the first steps, and the bias shrinks as `t` grows.
- Dividing by the root of the squared-gradient average makes the step size roughly independent of the gradient's scale.
- The state carried between steps is the uncorrected pair of moments.

<details><summary>Hint</summary>

Convert the four lists to float arrays at the top so that every later line is plain elementwise arithmetic. Keep the corrected moments in separate variables from the ones you return.

</details>

## Check it

```bash
python3 check.py 33
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Adam optimizer step](https://www.tensortonic.com/problems/adam-optimizer). For the background, read [Adaptive learning rates](https://www.tensortonic.com/ml-math/optimization/adaptive-rates).
