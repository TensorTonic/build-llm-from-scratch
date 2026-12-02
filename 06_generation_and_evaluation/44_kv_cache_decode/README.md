# 44. Attention decode step with a KV cache

During generation a model produces one token at a time, and the keys and values of earlier tokens never change. A KV cache stores them so that each new token only computes its own query, key and value and then attends over the stored ones. This function is one such decode step for grouped-query attention, where several query heads share each key and value head.

## Task

This exercise uses PyTorch. Fill in `kv_cache_decode_step(query, new_key, new_value, key_cache, value_cache, num_query_heads, num_kv_heads)` in `exercise.py`.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `query` | (B, Hq, D) | The query vector of the new token for every query head |
| `new_key` | (B, Hkv, D) | The key vector of the new token for every KV head |
| `new_value` | (B, Hkv, D) | The value vector of the new token for every KV head |
| `key_cache` | (B, Hkv, S, D) | The keys of the S earlier tokens, oldest first |
| `value_cache` | (B, Hkv, S, D) | The values of the S earlier tokens, oldest first |
| `num_query_heads` | int | Hq |
| `num_kv_heads` | int | Hkv, which divides Hq |

All five tensors share one dtype, which is float32, float64 or bfloat16. S can be 0, in which case the caches are empty tensors of shape (B, Hkv, 0, D). The tensors may be non-contiguous views.

Return a Python dict with exactly these three keys.

| Key | Shape | Meaning |
| --- | --- | --- |
| `output` | (B, Hq, D) | The attention output of the new token for every query head |
| `new_key_cache` | (B, Hkv, S + 1, D) | The key cache with the new key added |
| `new_value_cache` | (B, Hkv, S + 1, D) | The value cache with the new value added |

All three tensors have the dtype of the inputs. The dtype is checked exactly, and values are compared with an absolute and relative tolerance of 1e-4 for float32 and float64 inputs and 2.5e-2 for bfloat16 inputs, the same tolerances the site uses.

The rules are as follows.

- The new key and the new value go at position S, after every cached position. The order of the cached positions does not change.
- The group size is `G = Hq / Hkv`. Query head `j` uses KV head `j // G`, so query heads 0 to G - 1 share KV head 0, the next G query heads share KV head 1, and so on.
- The score of a query against position `s` is the dot product of the query with the key at `s` in the extended cache, divided by the square root of D.
- The attention weights are the softmax of the scores over all S + 1 positions. The new token attends to itself as well as to the cache.
- The output of a query head is the sum of the extended values weighted by its attention weights.
- Do the score, softmax and weighted-sum arithmetic in float32, then convert `output` to the input dtype. The caches are only concatenated, so their entries are copied without any arithmetic.
- Do not change the inputs. The intended solution lets the query heads of a group read the same key and value tensors, without building repeated copies of the KV heads.

## Example

```
query           = [[[0, 0], [2, 0]]]      B = 1, Hq = 2, D = 2
new_key         = [[[1, 0]]]              Hkv = 1
new_value       = [[[4, 8]]]
key_cache       = [[[[0, 1]]]]            S = 1
value_cache     = [[[[2, 0]]]]
num_query_heads = 2
num_kv_heads    = 1
```

Both query heads share the single KV head, whose extended keys are `[0, 1]` and `[1, 0]` and whose extended values are `[2, 0]` and `[4, 8]`. Query head 0 is all zeros, so both scores are 0, the weights are 0.5 each and the output is the average `[3, 4]`. Query head 1 has scores 0 and `2 / sqrt(2) = 1.4142`, which give weights 0.1956 and 0.8044 and the output `[3.6089, 6.4354]`.

```
{
  "output": tensor([[[3.0000, 4.0000], [3.6089, 6.4354]]]),
  "new_key_cache": tensor([[[[0., 1.], [1., 0.]]]]),
  "new_value_cache": tensor([[[[2., 0.], [4., 8.]]]]),
}
```

## What the checker runs

| Case | Why it exists |
| --- | --- |
| empty cache, the new token attends to itself | With S equal to 0 the only position is the new token, so the output equals the new value of the matching KV head. |
| one head with three cached positions and a head width of five | A missing division by the square root of D changes the weights, and so does leaving the new token out of the softmax. |
| four query heads share two KV heads in contiguous groups | Query heads 0 and 1 must read KV head 0, which differs from pairing head `j` with KV head `j % Hkv`. |
| six query heads over three KV heads with a head width of one | D is 1 and the group size is 2, with a batch of one. |
| float64 tensors stored as non-contiguous views | Every result must be float64, and `view` raises an error on these tensors. |
| bfloat16 tensors keep their dtype | The values are chosen so that the correct output is exact in bfloat16, and the three results must have that dtype. |

## Ideas you need

- Cached keys and values of earlier tokens stay valid because causal attention never lets them see later tokens.
- A decode step has one query position, so the attention matrix shrinks to one row per query head.
- Grouped-query attention can be expressed by giving the query tensor an extra group axis that broadcasts against the KV heads.
- Scaled dot-product attention divides the scores by the square root of the head width before the softmax.

<details><summary>Hint</summary>

Reshaping the query to (B, Hkv, G, D) lines its second axis up with the KV heads. `torch.einsum` can then contract it against keys of shape (B, Hkv, S + 1, D) directly.

</details>

## Check it

```bash
python3 check.py 44
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Attention decode step with a KV cache](https://www.tensortonic.com/problems/cs336-l10-kv-cache-decode-step). For the background, read [KV cache](https://www.tensortonic.com/llm-internals/kv-cache).
