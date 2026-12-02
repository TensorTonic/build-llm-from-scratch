# 41. Perplexity

Perplexity is the standard score for how well a language model predicts a piece of text. It turns the average log probability the model gave to the tokens that really occurred into a single number, where 1 means the model was certain every time and larger values mean it was more surprised. This function computes it for one sequence, and it is the number most training runs report on held-out text.

## Task

This exercise uses plain Python and the standard `math` module. Fill in `perplexity(prob_distributions, actual_tokens)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `prob_distributions` | list of N lists of numbers | Entry `i` is the probability the model gave to each vocabulary token at position `i` |
| `actual_tokens` | list of N ints | Entry `i` is the index of the token that really occurred at position `i` |

N is at least 1. Each inner list sums to 1, and the inner lists may have different lengths. The probability of every actual token is greater than 0. A probability can be written as an integer such as `1` or `0`.

Return one Python float.

- For each position, take the probability of the actual token and nothing else from that row.
- The cross-entropy is the negative mean of the natural logarithms of those N probabilities.
- The perplexity is `e` raised to the cross-entropy.
- Round the result to 4 decimal places. The checker accepts any value within 0.001 of the expected one.

## Example

Take `prob_distributions = [[0.5, 0.25, 0.25], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]]` and `actual_tokens = [1, 1, 0]`.

The actual tokens received probabilities 0.25, 0.8 and 0.2. Their natural logarithms are -1.3863, -0.2231 and -1.6094, which average to -1.0730. The cross-entropy is 1.0730 and the perplexity is `exp(1.0730)`.

The output is `2.924`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one position | With a single token the perplexity is the reciprocal of its probability. |
| the actual token is never the most likely one | Reading the largest probability of each row gives a different answer. |
| five positions with uneven probabilities | A sum of logarithms that is never divided by N shows up here. |
| a certain model with integer probabilities | Every actual token has probability 1, written as the integer `1`, and the result is exactly 1.0. |
| each position has a different vocabulary size | The rows cannot be stacked into a rectangular array. |
| ninety unlikely tokens underflow a direct product | Multiplying ninety probabilities of 0.0001 gives 0.0 in floating point, while the sum of logarithms stays exact enough. |

## Ideas you need

- The log probability of a sequence is the sum of the log probabilities of its tokens.
- Cross-entropy is the average number of nats the model needs per token.
- Exponentiating an average of logarithms gives a geometric mean, so perplexity is the reciprocal of the geometric mean probability.
- A model that spreads its probability evenly over k tokens has a perplexity of k.

<details><summary>Hint</summary>

Work with logarithms from the start. A product of many small probabilities reaches zero long before the sum of their logarithms loses accuracy.

</details>

## Check it

```bash
python3 check.py 41
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Perplexity](https://www.tensortonic.com/problems/perplexity-computation). For the background, read [Perplexity](https://www.tensortonic.com/ml-math/information-theory/perplexity).
