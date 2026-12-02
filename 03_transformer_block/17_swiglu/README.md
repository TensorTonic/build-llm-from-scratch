# 17. Parameter-matched SwiGLU block

SwiGLU is the feed-forward block used in many recent language models. It has three weight matrices where the classic block has two, so its hidden width is reduced to keep the parameter count near a given budget. This function picks that hidden width from the budget, runs the bias-free block, and reports how many parameters it used.

## Task

This exercise uses PyTorch. You may also import the standard `math` module.

Fill in `parameter_matched_swiglu(x, w_g, w_v, w_o, base_params)` in `exercise.py`.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `x` | (..., d) float32 or bfloat16 tensor, d at least 1 | inputs with the features along the last dimension |
| `w_g` | (d, H) tensor, H at least 1 | pool of gate weights |
| `w_v` | (d, H) tensor | pool of value weights |
| `w_o` | (H, d) tensor | pool of output weights |
| `base_params` | positive int | parameter budget `P` for the block |

All four tensors share one dtype. `H` is the largest hidden width that the weight pool supports.

The hidden width is the budget divided by `3 * d`, rounded to the nearest whole number with exact halves rounding up, and then limited to the range from 1 to `H`:

```
h = min(H, max(1, floor(P / (3 * d) + 0.5)))
```

The block uses the first `h` columns of `w_g` and `w_v` and the first `h` rows of `w_o`. Writing those slices as `Wg`, `Wv` and `Wo`:

```
SiLU(z) = z * sigmoid(z)
y = (SiLU(x @ Wg) * (x @ Wv)) @ Wo
```

The product between the gate and the value is elementwise. There are no biases.

Return a Python dict with exactly these three keys.

| Key | Value |
| --- | --- |
| `output` | tensor `y` with the same shape and dtype as `x` |
| `hidden_width` | the Python int `h` |
| `parameter_count` | the Python int `3 * d * h`, the number of weights actually used |

- Run the arithmetic in float32. When the tensors are bfloat16, convert them to float32, compute there, and convert `y` back to bfloat16 at the end.
- Both counts must be plain Python ints. A tensor or a float is rejected.
- Python's built-in `round` sends exact halves to the nearest even number, which does not match the rule above.
- The inputs must be left unchanged and can be non-contiguous views.
- The dtype of `output` must match the dtype of `x` exactly. Its values are compared with an absolute and relative tolerance of 1e-5 for float32 inputs and 3e-2 for bfloat16 inputs, the same tolerances the site uses.

## Example

Take `x = [[1.0, -1.0]]`, `w_g = [[2.0, 0.0, 1.0], [0.0, 1.0, 5.0]]`, `w_v = [[1.0, 3.0, 7.0], [-1.0, 1.0, 2.0]]`, `w_o = [[1.0, 0.5], [2.0, -1.0], [9.0, 9.0]]` and `base_params = 10`, all float32.

Here `d` is 2 and `H` is 3. The budget gives `10 / 6 + 0.5`, which is about 2.17, so `h` is 2 and the third column of `w_g` and `w_v` and the third row of `w_o` are ignored. The gate pre-activation is `[2.0, -1.0]`, and SiLU turns it into `[1.7616, -0.2689]`. The value is `[2.0, 2.0]`, so the gated hidden vector is `[3.5232, -0.5379]`. Multiplying by the first two rows of `w_o` gives `[2.4474, 2.2995]`.

The output is `{"output": tensor([[2.4474, 2.2995]]), "hidden_width": 2, "parameter_count": 12}`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| budget smaller than one hidden unit | A budget of 1 with `d` equal to 1 rounds to zero, and the width must be raised to 1. |
| half-way budget where round() would go down | The ratio is exactly 2.5, which must become 3, and the pool has a fourth unit that must stay unused. |
| budget far above the weight pool | The width is capped at `H`, and `parameter_count` reports the weights used and not the budget. |
| fraction above one half rounds up in a 3D input | A ratio of about 2.67 must become 3, which integer division gets wrong, and `x` has two leading dimensions. |
| fraction below one half rounds down | A ratio of about 2.17 must become 2, which rounding up gets wrong. |
| bfloat16 tensors that are not contiguous | The output must be bfloat16 after float32 arithmetic, with inputs that are transposed views. |

## Ideas you need

- A gated linear unit multiplies one projection of the input by a nonlinear function of another projection.
- SiLU, also called Swish, is the input times its own sigmoid.
- Three matrices of sizes `d` by `h`, `d` by `h` and `h` by `d` hold `3 * d * h` weights.
- Rounding half up can be written with a floor.
- Slicing columns of the input projections and rows of the output projection selects the same hidden units in all three matrices.

<details><summary>Hint</summary>

`math.floor` returns a Python int. Slicing a tensor returns a view and does not modify the original, and `.float()` on a bfloat16 tensor returns a new float32 tensor.

</details>

## Check it

```bash
python3 check.py 17
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Parameter-matched SwiGLU block](https://www.tensortonic.com/problems/cs336-l03-parameter-matched-swiglu).
