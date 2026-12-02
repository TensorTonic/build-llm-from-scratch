# 11. Causal grouped-query attention

Grouped-query attention (GQA) keeps many query heads and lets several of them share one key head and one value head. The key and value tensors shrink by the group size, which also shrinks the KV cache that a model carries during generation. This function runs the full causal attention computation for that layout, from scores through the mask and the softmax to the weighted sum of values.

## Task

This exercise uses PyTorch.

Fill in `causal_gqa(q, k, v)` in `exercise.py`.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `q` | (B, H_q, S, D) float32 or bfloat16 tensor | one query vector of width D for each of S positions, H_q query heads and B sequences |
| `k` | (B, H_kv, S, D) tensor with the same dtype as `q` | the keys, with H_kv key heads |
| `v` | (B, H_kv, S, D) tensor with the same dtype as `q` | the values, with the same shape as `k` |

All sizes are at least 1, and H_kv always divides H_q. The group size is `G = H_q / H_kv`. Query head `h`, counted from zero, uses key and value head `h // G`. Query heads 0 to `G - 1` therefore share key and value head 0, the next G query heads share head 1, and the pattern continues. When G is 1 this is ordinary multi-head attention, and when H_kv is 1 every query head reads the same keys and values.

Return a tensor with the same shape and dtype as `q`. For each sequence and each query head, with `K` and `V` being the key and value head assigned to it:

- The score of query position `i` against key position `j` is the dot product of the two vectors divided by the square root of D.
- Scores with `j` greater than `i` are masked to negative infinity, so a position attends only to itself and to earlier positions.
- A softmax over the key positions turns each row of scores into weights.
- The output at position `i` is the weighted sum of the value vectors.

The remaining rules are these.

- Compute the scores, the softmax and the weighted sum in float32, and convert only the final result back to the dtype of `q`.
- Do not build copies of `k` or `v` repeated G times. The checker cannot see memory use, so this rule is on your honor, but it is the point of the exercise.
- Do not change `q`, `k` or `v` in place.
- The inputs can be stored without contiguous memory.
- The dtype must match `q` exactly. Values are compared with an absolute and relative tolerance of 1e-5 for float32 inputs and 3e-2 for bfloat16 inputs, the same tolerances the site uses.

## Example

Take B of 1, two query heads, one key and value head, two positions and a width of 1, so the divisor is 1.

```
q = [[[[0.0], [2.0]],
      [[0.0], [0.0]]]]
k = [[[[1.0], [3.0]]]]
v = [[[[10.0], [20.0]]]]
```

Position 0 can only see itself, so both query heads return the first value, 10. At position 1, query head 0 scores the two keys as 2 and 6. The softmax weights are 0.0180 and 0.9820, and the output is 19.8201. Query head 1 has a zero query, so both scores are 0, the weights are one half each, and the output is 15.

The output is `[[[[10.0], [19.8201]], [[10.0], [15.0]]]]`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one token, one head, width one | With one position the weight is 1 and the output equals the value. |
| equal head counts, ordinary causal attention | A group size of 1 must reduce to standard multi-head attention with a causal mask. |
| four query heads share a single key/value head | Every query head reads the same keys and values, and a width of 3 exposes a wrong or missing divisor. |
| six query heads in three groups of two, two batches | Consecutive query heads must share a key and value head, which fails when heads are assigned in a cycling order. |
| four query heads in two groups, inputs without contiguous memory | A sequence of four positions exercises the mask on tensors whose memory is not contiguous. |
| bfloat16 inputs keep their dtype | The result must come back as bfloat16, and the numbers are chosen so that the correct answer is exact in that dtype. |

## Ideas you need

- The H_q query heads can be seen as H_kv groups of G heads, and broadcasting lets one key head serve a whole group.
- A softmax over a row that holds negative infinity gives those entries a weight of exactly zero.
- The causal pattern depends only on the two position indices, so one S by S pattern serves every sequence and head.
- Low-precision dtypes such as bfloat16 lose accuracy in exponentials and sums, which is why the arithmetic runs in float32.

<details><summary>Hint</summary>

Reshaping `q` to (B, H_kv, G, S, D) gives it one more axis than `k`. An `einsum` whose subscripts leave the group axis out of the key operand, or a `matmul` against `k` with a size-one axis inserted, shares each key head across its group without copying it.

</details>

## Check it

```bash
python3 check.py 11
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Causal grouped-query attention](https://www.tensortonic.com/problems/cs336-l03-causal-grouped-query-attention). For the background, read [The attention mechanism](https://www.tensortonic.com/llm-internals/attention-mechanism).
