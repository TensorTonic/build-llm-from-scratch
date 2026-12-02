# 08. Batched attention scores

Attention starts by scoring every query position against every key position with a dot product. A transformer runs several attention heads at once, and each head works on its own slice of the model width. This function computes those raw scaled scores for a whole batch and all heads in one call, before any mask or softmax is applied.

## Task

This exercise uses PyTorch.

Fill in `attention_scores(q, k, num_heads)` in `exercise.py`.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `q` | (B, S_q, D) float32 or float64 tensor | one query vector of width D for each of the S_q query positions in each of the B sequences |
| `k` | (B, S_k, D) tensor with the same dtype as `q` | one key vector of width D for each of the S_k key positions |
| `num_heads` | Python int | the number of heads H, which always divides D |

All sizes are at least 1, and S_q and S_k can differ. The width axis is laid out as H consecutive blocks of `d_h = D / H` values. Head 0 owns coordinates 0 to `d_h - 1` of every vector, head 1 owns the next `d_h` coordinates, and the pattern continues to the last head.

Return a tensor of shape (B, H, S_q, S_k) with the same dtype as `q`. The entry at `[b, h, i, j]` is the dot product of the head `h` block of query `i` with the head `h` block of key `j` in sequence `b`, divided by the square root of `d_h`.

- The divisor uses the head width `d_h`. It does not use the full width D.
- Do not apply a softmax or a mask.
- Do not change `q` or `k` in place.
- The inputs can be stored without contiguous memory, so the function has to work for such tensors as well.
- The site version of this problem asks for `torch.einsum` to do the contraction. The checker compares values, shape and dtype only, so any equivalent tensor expression passes here.

## Example

Take `q = [[[2, 1, 0, 3]]]`, `k = [[[1, 1, 2, 0], [4, 0, 1, 1]]]` and `num_heads = 2`, so B is 1, S_q is 1, S_k is 2 and each head has width 2.

Head 0 sees the query `[2, 1]` and the keys `[1, 1]` and `[4, 0]`. The dot products are 3 and 8, and dividing by the square root of 2 gives 2.1213 and 5.6569. Head 1 sees the query `[0, 3]` and the keys `[2, 0]` and `[1, 1]`. The dot products are 0 and 3, which become 0 and 2.1213.

The output has shape (1, 2, 1, 2) and equals `[[[[2.1213, 5.6569]], [[0.0, 2.1213]]]]`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one token, one head, width one | The smallest input has a divisor of 1 and still needs all four output axes. |
| every head has width one | With D equal to H, each score is a single product, and dividing by the square root of D instead of `d_h` shows up immediately. |
| single head of width five | A width that is not a power of two with one head checks the plain scaled dot product. |
| two batches, more keys than queries, three heads | Different query and key lengths expose swapped output axes, and two sequences expose mixing across the batch. |
| more queries than keys, heads of width three | The opposite length order catches code that only works when keys outnumber queries. |
| float64 inputs stored without contiguous memory | The result must stay float64, and the split into heads must work on a tensor whose memory is not contiguous. |

## Ideas you need

- A width of D can be viewed as H blocks of `d_h` values without copying any data.
- Einstein summation names every axis, repeats the names that are multiplied together, and drops the names that are summed.
- The head axis has to move in front of the position axes in the output.
- Dividing by the square root of the head width keeps the spread of the scores independent of the head width.

<details><summary>Hint</summary>

After each input is reshaped to four axes, one `torch.einsum` call can produce the output directly. The subscript string needs separate letters for the query position and the key position, and shared letters for the batch, the head and the coordinate inside the head.

</details>

## Check it

```bash
python3 check.py 08
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Batched attention scores](https://www.tensortonic.com/problems/cs336-l02-einsum-attention-scores). For the background, read [The attention mechanism](https://www.tensortonic.com/llm-internals/attention-mechanism).
