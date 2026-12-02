# 21. Cross-entropy loss

Cross-entropy measures how much probability a model placed on the correct answer, averaged over a batch. A language model is trained by minimizing exactly this number, with the vocabulary as the set of classes and the true next token as the label. This function computes it from predicted probabilities and integer labels.

## Task

This exercise uses NumPy.

Fill in `cross_entropy_loss(y_true, y_pred)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `y_true` | list of N ints | the correct class index of each sample, between 0 and K - 1 |
| `y_pred` | list of N lists of K floats | row `i` holds the predicted probability of every class for sample `i` |

Both arguments arrive as plain Python lists. N is at least 1 and K is at least 2. Every probability is positive and every row sums to 1, so `y_pred` holds probabilities and no softmax is needed.

Return the mean loss as one Python `float`. A NumPy `float64` scalar also passes, while a `float32` scalar or an array does not. The rules are as follows.

- The loss of sample `i` is the negative natural logarithm of the probability that row `i` gives to class `y_true[i]`. The other entries of the row do not enter the loss.
- The result is the average of the N sample losses.
- Select the correct-class probabilities with NumPy indexing and avoid a Python loop over the samples.
- Do not clip, add an epsilon, or round.
- A NumPy array, even one with a single element, is not accepted as the return value.

## Example

Take `y_true = [1, 2, 0]` and `y_pred = [[0.2, 0.5, 0.3], [0.1, 0.1, 0.8], [0.25, 0.5, 0.25]]`.

The probabilities of the correct classes are 0.5, 0.8 and 0.25. Their negative logarithms are 0.693147, 0.223144 and 1.386294, which add up to 2.302585. Dividing by the three samples gives the output `0.767528`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one sample | With N equal to 1 the mean is the single loss, and the result still has to be a float. |
| more samples than classes | A sum in place of a mean, or indexing that mixes up rows and columns, changes the value when N is larger than K. |
| more classes than samples | The label values exceed the number of rows, so indexing rows by label fails here. |
| every label is the same class | All samples read the same column, and each one reads it from its own row. |
| as many samples as classes with shuffled labels | A square input still runs with rows and columns swapped, and the value is then wrong. |
| one confident wrong prediction | A correct-class probability of 0.004 dominates the mean, which shows how strongly the loss punishes confident mistakes. |

## Ideas you need

- Cross-entropy against a one-hot target reduces to the negative log probability of the correct class.
- Integer array indexing with a row index array and a column index array picks one element per row.
- The natural logarithm of a probability is negative or zero, so the loss is never negative.
- Averaging over the batch keeps the loss comparable across batch sizes.

<details><summary>Hint</summary>

After converting `y_pred` to an array, `array[np.arange(N), y_true]` returns the N correct-class probabilities in one step. `float(...)` turns a NumPy scalar into a Python float.

</details>

## Check it

```bash
python3 check.py 21
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Cross-entropy loss](https://www.tensortonic.com/problems/cross-entropy-loss). For the background, read [Cross-entropy](https://www.tensortonic.com/ml-math/information-theory/cross-entropy).
