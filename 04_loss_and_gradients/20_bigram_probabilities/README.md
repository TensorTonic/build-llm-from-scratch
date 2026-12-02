# 20. Bigram probabilities with add-one smoothing

A bigram model predicts the next token from the current token alone, using nothing more than a table of how often each pair of neighbors appeared in the training text. This function builds that table from a token list and turns each row into a probability distribution with add-one smoothing. It is a complete language model in a few lines, and it is the usual baseline that a neural model is compared against.

## Task

This exercise uses NumPy.

Fill in `bigram_probabilities(tokens)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `tokens` | list of str, at least one item | the corpus as a sequence of tokens, in reading order |

Return a dict with exactly these three keys.

| Key | Value |
| --- | --- |
| `"vocab"` | a Python list of the distinct tokens, sorted with Python's default string ordering |
| `"counts"` | an integer NumPy array of shape (V, V), where V is the vocabulary size |
| `"probabilities"` | a floating-point NumPy array of shape (V, V) |

The rules are as follows.

- Row `i` stands for the context token `vocab[i]` and column `j` stands for the next token `vocab[j]`.
- `counts[i, j]` is the number of positions in `tokens` where `vocab[i]` is immediately followed by `vocab[j]`. A list of n tokens contains n - 1 such pairs, and the last token is not paired with the first one.
- `probabilities[i, j]` equals `(counts[i, j] + 1) / (row_total + V)`, where `row_total` is the sum of row `i` of `counts`. Every row is smoothed on its own, so every row of `probabilities` sums to 1.
- A token that never appears as a context has a row of zeros in `counts` and a uniform row in `probabilities`.
- Python's default ordering compares strings character by character, so punctuation and capital letters come before lowercase letters.
- Do not round anything.

## Example

Take `tokens = ["to", "be", "or", "not", "to", "be"]`. The sorted vocabulary is `["be", "not", "or", "to"]`, so V is 4. The five neighboring pairs are to-be, be-or, or-not, not-to and to-be again.

```
counts = [[0, 0, 1, 0],
          [0, 0, 0, 1],
          [0, 1, 0, 0],
          [2, 0, 0, 0]]
```

The first three rows each hold one observed pair, so their denominator is 1 + 4 = 5. The row for "to" holds two pairs, so its denominator is 6.

```
probabilities = [[0.2, 0.2,    0.4,    0.2   ],
                 [0.2, 0.2,    0.2,    0.4   ],
                 [0.2, 0.4,    0.2,    0.2   ],
                 [0.5, 0.1667, 0.1667, 0.1667]]
```

The last row is shown rounded here, and the function returns the unrounded values.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one token and no pairs | The smallest input has a 1 by 1 count matrix of zero, and smoothing alone must give a probability of 1. |
| sorted order differs from first appearance | The rows and columns follow the sorted vocabulary, which is a different order from the one in which the tokens first appear. |
| a token followed by itself | Repeated tokens put counts on the diagonal, and the final token has no outgoing pair, so its row is uniform. |
| capital letters and punctuation in the vocabulary | The ordering is the default string ordering, in which a period and capital letters come before lowercase letters. |
| seven word vocabulary with repeated pairs | A longer sentence has rows with different totals, so each row needs its own denominator. |

## Ideas you need

- A bigram count matrix records transitions from a context token to the token that follows it.
- Add-one (Laplace) smoothing gives every possible pair a pseudo-count of one, so unseen pairs keep a nonzero probability.
- Normalizing each row separately produces a conditional distribution over the next token for each context.
- A fixed ordering of the vocabulary is what ties a row or column index to a token.

<details><summary>Hint</summary>

A dict from token to index makes the counting pass short. `counts.sum(axis=1, keepdims=True)` gives row totals in a shape that broadcasts against the whole matrix.

</details>

## Check it

```bash
python3 check.py 20
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Bigram probabilities with add-one smoothing](https://www.tensortonic.com/problems/bigram-probabilities). For the background, read [GPT pretraining](https://www.tensortonic.com/llm-internals/gpt-pretraining).
