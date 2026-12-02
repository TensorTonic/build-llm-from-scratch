# 34. AdamW with decoupled weight decay

Weight decay shrinks every weight a little on each step, which keeps a model from relying on a few very large weights. AdamW applies that shrinkage directly to the weights, separately from the adaptive gradient step, and this function performs one such update. It is the standard optimizer for training transformer language models.

## Task

This exercise uses NumPy.

Fill in `adamw_step(w, m, v, grad, lr, beta1, beta2, weight_decay, eps)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `w` | list of numbers, possibly nested, not empty | the current weights |
| `m` | list with the same shape | the running average of the gradient from the previous step |
| `v` | list with the same shape | the running average of the squared gradient from the previous step |
| `grad` | list with the same shape | the gradient of the loss for each weight |
| `lr` | float above 0, default 0.001 | the learning rate |
| `beta1` | float from 0 up to but not including 1, default 0.9 | the decay rate of `m` |
| `beta2` | float from 0 up to but not including 1, default 0.999 | the decay rate of `v` |
| `weight_decay` | float, 0 or larger, default 0.01 | the strength of the weight decay |
| `eps` | float above 0, default 1e-8 | a small constant that keeps the division safe |

The four lists arrive as plain Python lists. They can hold ints or floats and can be nested.

The update works element by element.

- `new_m` is `beta1 * m + (1 - beta1) * grad`.
- `new_v` is `beta2 * v + (1 - beta2) * grad ** 2`.
- `new_w` is `w - lr * new_m / (sqrt(new_v) + eps) - lr * weight_decay * w`.

This version has no step counter and applies no bias correction to the moments. The decay term uses the weights as they were before the step, and it is scaled by the learning rate. The gradient that feeds `new_m` and `new_v` is the plain loss gradient, with no decay term mixed into it.

Return a dict with exactly the keys `"new_w"`, `"new_m"` and `"new_v"`. Each value is a float NumPy array with the same shape as the input lists. Do not round anything, and do not modify the input lists.

## Example

Take `w = [2.0]`, `m = [0.5]`, `v = [0.04]`, `grad = [1.0]`, `lr = 0.1` and `weight_decay = 0.1`, with the default `beta1`, `beta2` and `eps`.

The new first moment is `0.9 * 0.5 + 0.1 * 1.0 = 0.55`, and the new second moment is `0.999 * 0.04 + 0.001 * 1.0 = 0.04096`. The adaptive step is `0.1 * 0.55 / sqrt(0.04096) = 0.271758`. The decay step is `0.1 * 0.1 * 2.0 = 0.02`. The new weight is `2.0 - 0.271758 - 0.02 = 1.708242`.

The output is `{"new_w": array([1.708242]), "new_m": array([0.55]), "new_v": array([0.04096])}`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| first step from zero moments | Without bias correction the first adaptive step is about three times `lr` with the default betas, so a corrected version gives a different answer. |
| running moments are used as stored | The previous moments are nonzero and have to be blended with the new gradient. |
| zero gradient still decays the weights | The moments shrink, and the weights move from both the remaining momentum and the decay. |
| weight decay of zero | The update reduces to the adaptive step alone. |
| nested integer lists with heavy decay | Lists of int rows have to give 2 by 2 float arrays, and a decay of 0.5 makes any misplaced decay term visible. |
| beta1 of zero and a large epsilon | With `beta1 = 0` the first moment equals the gradient, and `eps = 0.1` shows where the constant is added. |

Values are compared with a relative tolerance of 1e-6 and an absolute tolerance of 1e-6.

## Ideas you need

- An exponential moving average blends the previous average with the newest value.
- Dividing by the root of the squared-gradient average gives every weight its own step size.
- Adding a decay term to the gradient sends it through that division, which weakens the decay for weights with large gradients.
- Decoupled decay shrinks every weight by the same fraction, `lr * weight_decay`, whatever its gradient history.

<details><summary>Hint</summary>

Convert the four lists to float arrays at the top. The new weight is the old weight minus two separate terms, and only one of them contains the moments.

</details>

## Check it

```bash
python3 check.py 34
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [AdamW with decoupled weight decay](https://www.tensortonic.com/problems/adamw-optimizer). For the background, read [Which optimizer to use](https://www.tensortonic.com/guides/which-optimizer-to-use).
