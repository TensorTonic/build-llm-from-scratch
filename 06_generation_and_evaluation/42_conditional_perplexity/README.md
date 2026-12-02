# 42. Conditional perplexity

When a model is evaluated on prompt and response pairs, only the response tokens should count toward the score. Conditional perplexity is the perplexity of the response given the prompt, so prompt tokens and padding are left out of the average. This function computes it for a whole batch from the logits of one forward pass.

## Task

This exercise uses PyTorch. Fill in `conditional_perplexity(logits, target_ids, response_mask)` in `exercise.py`.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `logits` | (B, T, V) float32 or float64 | Unnormalized scores over the vocabulary at every position of every sequence |
| `target_ids` | (B, T) int64 | The token the model should predict at each position, already aligned with `logits` |
| `response_mask` | (B, T) bool | `True` where the position is a response token that counts |

The logits and the targets are already aligned, so no shifting is needed. V is at least 1. The mask can be `False` everywhere. The tensors may be non-contiguous views, and the logits can be as large as 1000 in magnitude.

Return a Python dict with exactly these three keys.

| Key | Type | Meaning |
| --- | --- | --- |
| `negative_log_likelihood` | Python float | The mean of `-log p(target)` over the selected positions |
| `perplexity` | Python float | `exp` of that mean |
| `selected_token_count` | Python int | How many positions the mask selects |

The rules are as follows.

- `p(target)` is the softmax of the logits over the vocabulary axis, read at the target id. The logarithm is the natural logarithm.
- The mean runs over all selected tokens in the batch together. A sequence with many response tokens weighs more than a sequence with few.
- Positions where the mask is `False` must not influence either number, whatever their logits and targets are.
- When no position is selected, return a negative log likelihood of `0.0`, a perplexity of `1.0` and a count of `0`.
- Compute the log probabilities in the dtype of `logits` and take their mean in float64.
- Return plain Python numbers, not tensors, and do not change the inputs. The floats are compared with a relative tolerance of 1e-5.

## Example

```
logits        = [[[2, 0, 0],
                  [0, 1, 0],
                  [0, 0, 3]]]
target_ids    = [[1, 1, 2]]
response_mask = [[False, True, True]]
```

The first position is part of the prompt and is skipped. At the second position the target has probability `e / (1 + e + 1) = 0.5761`, and its log probability is -0.5514. At the third position the target has probability `e^3 / (2 + e^3) = 0.9094`, and its log probability is -0.0949. The mean of the two negated values is 0.3232.

```
{"negative_log_likelihood": 0.323184, "perplexity": 1.381519, "selected_token_count": 2}
```

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one selected token | The smallest input has one sequence, one position and a mean over a single value. |
| nothing selected | A mean over zero tokens is NaN unless the empty case is handled. |
| prompt and padding positions hold very wrong targets | The masked positions have losses of 25 and 30, so any leak from them changes the result visibly. |
| sequences with different response lengths, one with none | Averaging per sequence and then across sequences gives a different number, and one sequence has no response tokens at all. |
| logits near 1000 overflow a hand-written softmax | `exp(1000)` is infinite, so the log probabilities need a stable formulation. |
| float64 logits stored as non-contiguous views | The tensors do not own contiguous memory, so `view` raises an error on them. |

## Ideas you need

- Log-softmax gives log probabilities directly and stays finite for large logits.
- Reading one entry per position along the vocabulary axis is a gather operation.
- A token-level average divides the sum of selected losses by the number of selected tokens.
- Perplexity is the exponential of the average negative log likelihood.

<details><summary>Hint</summary>

Indexing a (B, T) tensor with a boolean mask of the same shape returns a flat tensor of the selected entries. `float(...)` turns a tensor with one element into a Python float.

</details>

## Check it

```bash
python3 check.py 42
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Conditional perplexity](https://www.tensortonic.com/problems/cs336-l12-conditional-perplexity). For the background, read [Perplexity](https://www.tensortonic.com/ml-math/information-theory/perplexity).
