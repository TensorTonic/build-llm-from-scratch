# 07. Rotary position embeddings

Rotary position embeddings, or RoPE, put position information into attention by rotating the query and key vectors. Each vector is split into pairs of coordinates, and every pair is turned by an angle that grows with the token's position. The dot product of a rotated query and a rotated key then depends on the distance between the two positions, which is why many current language models use this scheme in place of an added position matrix.

## Task

This exercise uses PyTorch.

Fill in `rotary_embed(q, k, positions, inv_freq)` in `exercise.py`.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `q` | (B, H, S, D), float32 or bfloat16 | queries for B sequences, H heads, S positions and an even head width D |
| `k` | (B, H, S, D), same dtype as `q` | keys with the same layout |
| `positions` | (S,) or (B, S), float32 | the position of each token along the sequence |
| `inv_freq` | (D / 2,), float32 | one angular frequency per coordinate pair, in radians per position |

Return a Python dict with exactly the keys `"q_rotated"` and `"k_rotated"`. Each value is a tensor with the same shape and the same dtype as the matching input.

For a vector `x` at position `p`, pair `i` consists of the neighboring coordinates `x[2i]` and `x[2i + 1]`, with `i` from 0 to D / 2 - 1. The pair is rotated by the angle `theta = p * inv_freq[i]`.

```
out[2i]     = x[2i] * cos(theta) - x[2i + 1] * sin(theta)
out[2i + 1] = x[2i] * sin(theta) + x[2i + 1] * cos(theta)
```

- The same rule applies to `q` and to `k`, and each is rotated on its own.
- Every head uses the same angles.
- When `positions` has shape (S,), all B sequences share those positions. When it has shape (B, S), row `b` holds the positions of sequence `b`.
- Positions are used as given. They do not have to start at 0, increase or be whole numbers.
- Compute the angles and the rotation in float32, and convert each result to the dtype of its input at the end. A bfloat16 input is converted to float32 for the arithmetic.
- The inputs can be non-contiguous in memory.
- Leave all four inputs unchanged.
- The dtype is checked exactly. Values are compared with an absolute and relative tolerance of 1e-5 for float32 inputs and 2e-2 for bfloat16 inputs, the same tolerances the site uses.

## Example

Take one sequence, one head, two positions and D = 2, with `q = [[[[1, 2], [1, 2]]]]`, `k = [[[[0, -1], [3, 0]]]]`, `positions = [0, 2]` and `inv_freq = [0.25]`.

The first token sits at position 0, so its angle is 0 and its vectors stay as they are. The second token has the angle 2 times 0.25, which is 0.5 radians, with a cosine of 0.8776 and a sine of 0.4794. Its query becomes `[1 * 0.8776 - 2 * 0.4794, 1 * 0.4794 + 2 * 0.8776]` and its key becomes `[3 * 0.8776, 3 * 0.4794]`.

The output is `{"q_rotated": tensor([[[[1, 2], [-0.0813, 2.2346]]]]), "k_rotated": tensor([[[[0, -1], [2.6327, 1.4383]]]])}`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one pair at one nonzero position | The smallest input has a single rotation, which shows the direction of the turn. |
| shared positions that do not start at zero, two heads, two frequencies | The positions 4, 5 and 9 differ from the indices 0, 1 and 2, and pairing the first half of each vector with the second half gives wrong values. |
| each batch row has its own fractional positions | A (B, S) position tensor has to line up with the batch and sequence axes. |
| three frequencies read from tensors that are not contiguous | `view` fails on such tensors when it merges axes, and the same input kind appears in the hidden tests. |
| bfloat16 inputs keep their dtype through quarter turns | The angles are multiples of a quarter turn, so the correct result is exact in bfloat16 when the arithmetic runs in float32. |
| batch size equal to sequence length with positions per batch row | With B equal to S, a mix-up of the batch and sequence axes still broadcasts and gives wrong values. |

## Ideas you need

- A rotation of a two-dimensional point by an angle is a fixed linear map built from the cosine and sine of that angle.
- Rotating a query by one angle and a key by another leaves a dot product that depends on the difference of the angles.
- Broadcasting lines up a (B or 1, 1, S, D / 2) tensor of angles with the even and odd coordinates of a (B, H, S, D) tensor.
- Low-precision dtypes such as bfloat16 store results, and the trigonometry runs at float32 precision.

<details><summary>Hint</summary>

The slices `x[..., 0::2]` and `x[..., 1::2]` give the first and second coordinate of every pair. `torch.stack` on a new last axis followed by `flatten(-2)` interleaves two tensors back into the original layout.

</details>

## Check it

```bash
python3 check.py 07
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Rotary position embeddings](https://www.tensortonic.com/problems/cs336-l03-rotary-query-key-embeddings). For the background, read [RoPE](https://www.tensortonic.com/llm-internals/rope).
