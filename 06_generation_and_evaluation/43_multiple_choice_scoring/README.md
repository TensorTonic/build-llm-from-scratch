# 43. Multiple-choice scoring by likelihood

A language model can answer a multiple-choice question without generating any text. Each answer option is appended to the question, the model scores the tokens of that option, and the option with the highest total log likelihood is taken as the model's answer. This function does the scoring and the selection for a batch of questions, which is how many benchmark accuracies for language models are computed.

## Task

This exercise uses PyTorch. Fill in `multiple_choice_likelihood(logits, token_ids, continuation_mask)` in `exercise.py`.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `logits` | (B, C, T, V) float32 or float64 | Vocabulary scores for question `b`, choice `c` and token position `t` |
| `token_ids` | (B, C, T) int64 | The token of the choice at each position, already aligned with `logits` |
| `continuation_mask` | (B, C, T) bool | `True` where the position belongs to the answer option and counts toward its score |

There is at least one choice and at least one vocabulary entry. Choices have different lengths, and the mask marks the real tokens of each one. The tensors may be non-contiguous views.

Return a Python dict with exactly these two keys.

| Key | Type | Meaning |
| --- | --- | --- |
| `choice_scores` | (B, C) tensor with the dtype of `logits` | The score of every choice |
| `predicted_indices` | (B,) int64 tensor | The index of the best choice for every question |

The rules are as follows.

- The log probability of a token is the log-softmax of the logits over the vocabulary axis, read at the token id. The logarithm is the natural logarithm.
- The score of a choice is the sum of the log probabilities at its selected positions. The sum is not divided by the number of tokens.
- Positions where the mask is `False` add exactly zero, whatever their logits and token ids are.
- A choice with no selected position has a score of 0. Every log probability is at most 0, so an empty choice is never beaten.
- Each question is ranked on its own. When several choices share the highest score, the lowest choice index wins.
- Do not change the inputs.

## Example

```
logits            = [[[[1, 0], [0, 2]],
                      [[0, 0], [5, 0]]]]
token_ids         = [[[0, 1],
                      [1, 1]]]
continuation_mask = [[[True, True],
                      [True, False]]]
```

There is one question with two choices of up to two tokens. Choice 0 has log probabilities -0.3133 and -0.1269, which sum to -0.4402. Choice 1 has -0.6931 at its only selected position, and its second position is masked out even though the token there would have scored -5.0067.

```
{"choice_scores": tensor([[-0.4402, -0.6931]]), "predicted_indices": tensor([0])}
```

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one choice with one token | The smallest input has a single choice, so the prediction is index 0. |
| a long likely choice loses to a short one because scores are sums | Four fairly likely tokens add up to a lower score than one token at probability 0.5, and an average per token reverses the ranking. |
| every continuation is empty | All scores are exactly 0 and the tie goes to index 0 for both questions. |
| tied best choices and an empty choice that wins | Choices 1 and 2 of the first question are identical and best, and the second question has an empty choice whose score of 0 beats three confident ones. |
| masked positions hold junk and each question has its own winner | The masked positions carry arbitrary logits, and the two questions pick different choices. |
| float64 logits stored as non-contiguous views | The scores must come back as float64, and `view` raises an error on these tensors. |

## Ideas you need

- The log likelihood of a continuation is the sum of the log probabilities of its tokens given everything before them.
- Log-softmax followed by a gather along the vocabulary axis reads one log probability per position.
- A mask can zero out padded positions before the sum over the token axis.
- A summed score favors shorter continuations, which is the convention this exercise follows.

<details><summary>Hint</summary>

`torch.where` with a tensor of zeros removes the masked positions without changing the dtype. `torch.argmax` returns the first index among equal maximum values.

</details>

## Check it

```bash
python3 check.py 43
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Multiple-choice scoring by likelihood](https://www.tensortonic.com/problems/cs336-l12-multiple-choice-likelihood).
