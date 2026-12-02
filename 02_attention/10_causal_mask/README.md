# 10. Causal masking

A language model that predicts the next token must not look at the tokens that come after the position it is predicting. In attention this rule is enforced on the score matrix, where row `i` holds the scores of query position `i` against every key position `j`. This function overwrites the scores of all future positions with a mask value, so that the softmax that follows gives them almost no weight.

## Task

This exercise uses NumPy.

Fill in `apply_causal_mask(scores, mask_value=-1e9)` in `exercise.py`.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `scores` | (T, T) or (..., T, T) float64 NumPy array | attention scores, where the last two axes are query position and key position and any leading axes are batch or head axes |
| `mask_value` | float | the number written into every masked entry, which can be any float including negative infinity |

T is at least 1, and the last two axes always have the same length. The type hint in the starter says `list` because the site uses that hint, and the checker always passes a NumPy array.

Return a new floating-point NumPy array with the same shape as `scores`.

- An entry whose key index `j` is greater than its query index `i` is replaced by `mask_value`.
- Every entry with `j` less than or equal to `i` keeps its score exactly. The main diagonal is kept, because a position may attend to itself.
- The same T by T pattern applies to every matrix along the leading axes.
- Masked entries are set to `mask_value`. The original score is not added to it.
- Do not change `scores` in place. The checker compares the input before and after the call.

## Example

Take `mask_value = -100.0` and

```
scores = [[ 0.5,  1.5, -2.0],
          [ 3.0,  0.0,  4.0],
          [-1.0,  2.5,  6.0]]
```

Row 0 may only see position 0, row 1 may see positions 0 and 1, and row 2 may see everything. The output is

```
[[ 0.5, -100.0, -100.0],
 [ 3.0,    0.0, -100.0],
 [-1.0,    2.5,    6.0]]
```

## What the checker runs

| Case | Why it exists |
| --- | --- |
| a single position has nothing to mask | A 1 by 1 matrix must come back unchanged, which fails when the diagonal is masked. |
| 2 by 2 where the diagonal must survive | The diagonal scores are 0, and the one future entry is the only value that changes. |
| small mask value of -50 replaces instead of adding | Adding the mask value to the score gives a visibly different number when the mask value is small. |
| positive mask value larger than every score | The mask value is an argument, so a hard-coded negative constant fails here. |
| negative infinity as the mask value | Building the result by multiplying with a 0 and 1 pattern turns infinity times zero into NaN. |
| batch of three 2 by 2 matrices | One leading axis has to be handled by broadcasting the same pattern. |
| batch and head axes with T of 5 | Two leading axes and a larger T check the general (..., T, T) case. |

## Ideas you need

- The entries above the main diagonal of the score matrix are exactly the pairs where the key comes after the query.
- A T by T boolean pattern broadcasts against any number of leading axes.
- Selecting between two sources by a boolean condition never does arithmetic on the values that are thrown away.
- An operation that builds a new array leaves the caller's array untouched.

<details><summary>Hint</summary>

`np.triu` with `k=1` keeps the strict upper triangle of a matrix of ones. `np.where` picks between the mask value and the scores entry by entry and returns a new array.

</details>

## Check it

```bash
python3 check.py 10
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Causal masking](https://www.tensortonic.com/problems/causal-masking). For the background, read [GPT pretraining](https://www.tensortonic.com/llm-internals/gpt-pretraining).
