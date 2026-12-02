# 14. RMSNorm forward pass

RMSNorm rescales each feature vector so that its root mean square is close to 1, and then multiplies by a learned scale. Modern language models place it before the attention and feed-forward sublayers of every transformer block, where it replaces LayerNorm at a lower cost because no mean is subtracted. This function computes the forward pass for a tensor of any number of leading dimensions.

## Task

This exercise uses PyTorch.

Fill in `rmsnorm(x, g, epsilon)` in `exercise.py`.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `x` | (..., d) float32 or bfloat16 tensor, d at least 1 | feature vectors along the last dimension, with any number of leading dimensions including none |
| `g` | (d,) tensor with the same dtype as `x` | learned scale, one entry per feature |
| `epsilon` | positive float | stabilizer added under the square root |

For one feature vector `v` of width `d`, the result is

```
v / sqrt(mean(v ** 2) + epsilon) * g
```

where the mean runs over the `d` entries of that vector only, and the multiplication by `g` is elementwise.

Return a tensor with the same shape and dtype as `x`.

- Every vector along the last dimension is normalized on its own. Other vectors in the tensor do not influence it.
- The mean of the vector is not subtracted.
- `epsilon` is added to the mean of the squares, inside the square root.
- Run the arithmetic in float32. When `x` is bfloat16, convert `x` and `g` to float32, compute there, and convert the result back to bfloat16 at the end.
- `x` and `g` must be left unchanged. The input can be a non-contiguous view.
- The dtype of the result must match the dtype of `x` exactly. Values are compared with an absolute and relative tolerance of 1e-5 for float32 inputs and 2e-2 for bfloat16 inputs, the same tolerances the site uses.

## Example

Take `x = [[2.0, -2.0, 4.0, 0.0], [1.0, 1.0, 1.0, 1.0]]`, `g = [1.0, 0.5, -1.0, 3.0]` and `epsilon = 1e-6`, all float32.

The squares of the first row are 4, 4, 16 and 0, so their mean is 6 and the root mean square is about 2.4495. Dividing the row by that number gives `[0.8165, -0.8165, 1.6330, 0.0]`, and multiplying by `g` gives `[0.8165, -0.4082, -1.6330, 0.0]`. The second row already has a root mean square of 1, so it becomes `g` itself.

The output is `tensor([[0.8165, -0.4082, -1.6330, 0.0000], [1.0000, 0.5000, -1.0000, 3.0000]])`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| vectors of width 1 | With one feature the result is close to plus or minus `g`, except for a tiny value where `epsilon` is no longer negligible. |
| a zero vector next to nonzero ones | A zero vector must stay zero, and a version without `epsilon` returns NaN there. |
| small values where epsilon matters | The mean square is smaller than `epsilon`, so adding `epsilon` outside the square root gives a clearly different answer. |
| vectors with a nonzero mean in a 3D tensor | Subtracting the mean, as LayerNorm does, changes every one of these vectors, and each vector has its own scale. |
| a one-dimensional input | A single vector with no leading dimensions must work with the same code. |
| bfloat16 input that is not contiguous | The result must come back as bfloat16 after float32 arithmetic, from an input whose memory layout is a transposed view. |

## Ideas you need

- The root mean square of a vector is the square root of the average of its squared entries.
- Reducing over the last dimension while keeping that dimension lets the result broadcast against the input.
- RMSNorm differs from LayerNorm by skipping the centering step and the bias.
- Low-precision dtypes such as bfloat16 lose accuracy in sums of squares, which is why the arithmetic is done in float32.

<details><summary>Hint</summary>

`keepdim=True` on the reduction keeps a trailing dimension of size 1, so the division lines up for any number of leading dimensions. `x.float()` returns a new float32 tensor and leaves `x` alone.

</details>

## Check it

```bash
python3 check.py 14
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [RMSNorm forward pass](https://www.tensortonic.com/problems/cs336-l03-rmsnorm-forward).
