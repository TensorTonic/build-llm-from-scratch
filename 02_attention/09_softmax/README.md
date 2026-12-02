# 09. Numerically stable softmax

Softmax turns a vector of real-valued logits into probabilities that are positive and sum to 1. A language model uses it twice in every forward pass, once to turn attention scores into attention weights and once to turn the final logits into a distribution over the vocabulary. The textbook formula overflows for large logits, so this function computes the same probabilities in a way that stays finite.

## Task

This exercise uses NumPy.

Fill in `softmax(x)` in `exercise.py`.

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `x` | Python list of numbers, or a list of equally long lists of numbers | the logits, either one vector of length n or m rows of length n |

The values are finite ints or floats and can be far outside the range where `exp` is safe, such as 1000 or -1000. There is at least one value, and every row has at least one value.

Return a NumPy array of floats with the same shape as the input, which is (n,) for a flat list and (m, n) for a nested list. Do not round the result.

- For a flat list, the probability of entry `i` is `exp(x[i])` divided by the sum of `exp` over the whole list.
- For a nested list, each row is normalized on its own, so every row of the output sums to 1.
- The result must be finite for every finite input. Subtracting the largest logit of a vector from all of its entries before exponentiating leaves the probabilities unchanged and keeps every exponent at or below zero.
- A nested list with a single row returns shape (1, n). It is not flattened.
- The return value has to be a NumPy array. A Python list is rejected.
- Values are compared with an absolute and relative tolerance of 1e-6.

## Example

For `x = [[1, 3], [2, 2]]` the first row has the maximum 3. After subtracting it the row is `[-2, 0]`, the exponentials are 0.1353 and 1, and dividing by their sum 1.1353 gives 0.1192 and 0.8808. The second row holds two equal logits, so each one gets half of the probability.

The output is `array([[0.1192, 0.8808], [0.5, 0.5]])`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| a single logit | A vector of length one must return exactly 1 whatever the logit is. |
| integer logits with a tie | Integer input has to become floats, and equal logits must get equal probabilities. |
| logits near 1000 overflow a plain exponential | `exp(1000)` is infinite in float64, and infinity divided by infinity is NaN. |
| logits near -1000 underflow to zero over zero | `exp(-1000)` rounds to 0, so the plain formula divides zero by zero. |
| rows on very different scales in a 2 by 3 input | One maximum taken over the whole input wipes out the row with small logits, and normalizing down the columns gives different numbers. |
| one row keeps its two-dimensional shape | A (1, 5) input has to return (1, 5) and must be normalized along the row. |
| one column gives a probability of one per row | With one entry per row, every row is its own distribution and every output is 1. |

## Ideas you need

- Adding the same constant to every logit of a vector does not change its softmax.
- Floating-point `exp` overflows to infinity a little above 709 and underflows to zero a little below -745.
- A reduction that keeps the reduced axis as size one broadcasts back against the original array.
- The last axis is the vector axis for both the flat input and the nested input.

<details><summary>Hint</summary>

The functions `np.max` and `np.sum` both accept `axis=-1` and `keepdims=True`. With those two arguments, the same three lines handle the flat case and the nested case.

</details>

## Check it

```bash
python3 check.py 09
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Numerically stable softmax](https://www.tensortonic.com/problems/softmax-function).
