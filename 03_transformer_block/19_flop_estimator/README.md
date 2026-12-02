# 19. Training FLOP estimator

The compute cost of a training step is usually estimated by counting floating-point operations, and almost all of them come from matrix multiplications. This function adds up the forward cost of a list of matrix multiplications plus a given attention cost, and then applies the common rule that the backward pass costs twice the forward pass. The same arithmetic is used to budget a training run before any model code exists.

## Task

This exercise uses plain Python with no imports.

Fill in `flop_estimator(matmuls, attention_flops=0)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `matmuls` | list of `[B, D, K]` lists of nonnegative ints, possibly empty | one entry per matrix multiplication, where `B` is the number of rows, `D` the input width and `K` the output width |
| `attention_flops` | nonnegative int, default 0 | forward cost of attention, already counted by the caller |

Multiplying a `B` by `D` matrix with a `D` by `K` matrix costs `2 * B * D * K` FLOPs, because every multiplication and every addition counts as one operation.

Return a Python dict with exactly these three keys, each holding a Python int.

| Key | Value |
| --- | --- |
| `forward_flops` | the sum of the costs of all entries of `matmuls`, plus `attention_flops` |
| `backward_flops` | twice `forward_flops` |
| `total_flops` | `forward_flops` plus `backward_flops` |

- An empty list contributes nothing, and so does an entry with a zero in any position.
- The attention cost is part of the forward cost, so it is also doubled in the backward estimate.
- The counts must be exact. Real training runs produce numbers that do not fit in 64 bits, so fixed-width integers and floats give wrong answers.
- `matmuls` must be left unchanged.

## Example

Take `matmuls = [[4, 8, 16], [4, 16, 2]]` and `attention_flops = 100`.

The first multiplication costs `2 * 4 * 8 * 16`, which is 1024, and the second costs `2 * 4 * 16 * 2`, which is 256. With the attention cost the forward pass takes 1380 FLOPs. The backward pass takes 2760, and the total is 4140.

The output is `{"forward_flops": 1380, "backward_flops": 2760, "total_flops": 4140}`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| empty list and no attention argument | All three counts must be the int 0, and the default value of `attention_flops` is used. |
| attention is the only work | With no multiplications the forward cost equals the attention cost, and 7 is odd so a stray factor of 2 shows. |
| one multiplication with the attention argument left out | Three different dimensions and no attention isolate the cost of a single entry. |
| entries with a zero dimension add nothing | A zero in the first, second or third position must each give no work without disturbing the other entries. |
| several layers plus an odd attention count | Entries with different shapes are summed, and the attention cost must be added once before the doubling. |
| counts that do not fit in 64 bits | The exact answer needs more than 64 bits, which breaks NumPy integers and floating-point arithmetic. |

## Ideas you need

- A matrix product with shapes (B, D) and (D, K) performs `B * D * K` multiplications and about the same number of additions.
- Backpropagation through a matrix multiplication computes two products of similar size, one for the weights and one for the inputs.
- Python integers have arbitrary precision.
- A default argument takes effect when the caller leaves the argument out.

<details><summary>Hint</summary>

Compute the forward count completely before deriving the other two numbers from it.

</details>

## Check it

```bash
python3 check.py 19
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Training FLOP estimator](https://www.tensortonic.com/problems/cs336-l02-training-flop-estimator).
