# 45. Exact speculative sampling

Speculative sampling lets a small draft model propose several tokens and has the large target model check all of them in one forward pass. This function is the accept-and-replace rule at the center of that scheme, and it is what makes the emitted tokens follow the target model's distribution exactly. A generation loop runs it once per speculation round, right after the target model has scored the proposals.

## Task

This exercise uses PyTorch. Fill in `speculative_sampling(draft_tokens, draft_probabilities, target_probabilities, acceptance_random_values, residual_random_value)` in `exercise.py`.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `draft_tokens` | (K,) int64 | The K tokens the draft model proposed, in order |
| `draft_probabilities` | (K, V) float32 or float64 | Row `i` is the draft distribution `q_i` over the vocabulary at position `i` |
| `target_probabilities` | (K, V) float32 or float64 | Row `i` is the target distribution `p_i` at position `i` |
| `acceptance_random_values` | (K,) same float dtype | One uniform value in [0, 1) per position, used for the accept test |
| `residual_random_value` | Python float in [0, 1), or the int 0 | The single uniform value used to pick a replacement token |

Return a Python dict with exactly these three keys.

| Key | Type | Meaning |
| --- | --- | --- |
| `tokens` | int64 tensor | The accepted proposals, followed by the replacement token if a proposal was rejected |
| `accepted_count` | Python int | How many proposals were accepted (the replacement does not count) |
| `rejected_at` | Python int or `None` | The zero-based position of the rejected proposal, or `None` when every proposal was accepted |

The rules are as follows.

- Positions are checked in order. With `x` the proposed token at position `i`, the acceptance probability is `a = min(1, p_i(x) / q_i(x))`.
- When `q_i(x)` is zero, `a` is 1 if `p_i(x)` is positive and 0 otherwise.
- The proposal is accepted when `acceptance_random_values[i]` is strictly less than `a`. A value equal to `a` is a rejection.
- The first rejection ends the round, and later proposals are ignored. The replacement comes from the residual distribution `r(v) = max(p_i(v) - q_i(v), 0)` divided by its sum over the vocabulary.
- The replacement is the smallest token index whose cumulative residual probability is strictly greater than `residual_random_value`. Rounding can leave the last cumulative value slightly below 1, and if no cumulative value is greater than the draw the replacement is the last token index with a positive residual.
- When every proposal is accepted, `tokens` equals `draft_tokens` and no extra token is added.
- All ratio and residual arithmetic is done in float64, whatever the input dtype is. The function must not draw random numbers of its own and must not change its inputs.

Every rejected row in the tests has a positive residual sum.

## Example

```
draft_tokens             = [1, 2]
draft_probabilities      = [[0.2, 0.5, 0.3],
                            [0.1, 0.3, 0.6]]
target_probabilities     = [[0.3, 0.4, 0.3],
                            [0.3, 0.5, 0.2]]
acceptance_random_values = [0.6, 0.7]
residual_random_value    = 0.8
```

At position 0 the proposal is token 1, so `a = 0.4 / 0.5 = 0.8`, and the draw 0.6 accepts it. At position 1 the proposal is token 2, so `a = 0.2 / 0.6 = 0.333`, and the draw 0.7 rejects it. The residual at position 1 is `[0.2, 0.2, 0]`, which normalizes to `[0.5, 0.5, 0]` with cumulative values `[0.5, 1, 1]`. The first cumulative value greater than 0.8 belongs to token 1.

```
{"tokens": tensor([1, 1]), "accepted_count": 1, "rejected_at": 1}
```

## What the checker runs

| Case | Why it exists |
| --- | --- |
| every proposal accepted, no extra token | The result must be the draft itself with `rejected_at` set to `None`. |
| single proposal rejected, replacement from the residual | With K equal to 1 the output is only the replacement, and sampling from the target row instead of the residual picks a different token. |
| draws exactly on a boundary are strict | The acceptance draw equals the ratio and the residual draw equals a cumulative value, so both comparisons must be strict. |
| zero draft probability, accepted then rejected | One proposal has zero draft probability and positive target probability, and the next has zero for both. |
| float64 inputs, rejection in the middle stops the round | A draw sits just under the ratio in float64, and the proposals after the rejection would have been accepted. |
| rounding leaves the cumulative sum below the draw | The draw is the largest float64 below 1 and the last token has no residual, so the fallback to the last positive residual is needed. |
| probability rows are transposed views | The two probability tensors are not contiguous in memory, so a call to `view` on them raises an error. |

## Ideas you need

- The acceptance test keeps a proposal with probability `min(1, p / q)`, which emits token `v` directly with probability `min(p(v), q(v))`.
- The residual distribution holds the probability mass that the acceptance test leaves out, so the two parts together reproduce the target distribution.
- Inverse CDF sampling turns one uniform value into a token by searching the cumulative sum.
- Every proposal after a rejection was conditioned on a token that is no longer in the sequence.

<details><summary>Hint</summary>

`torch.searchsorted` with `right=True` returns the first position whose value is strictly greater than the query. Converting the two probability tensors with `.double()` at the start keeps every later step in float64.

</details>

## Check it

```bash
python3 check.py 45
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Exact speculative sampling](https://www.tensortonic.com/problems/cs336-l10-speculative-sampling). For the background, read [Speculative Decoding in LLMs Explained](https://www.tensortonic.com/llm-internals/speculative-decoding).
