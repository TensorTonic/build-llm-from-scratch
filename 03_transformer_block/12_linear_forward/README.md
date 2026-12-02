# 12. Linear layer forward pass

A linear layer multiplies each input row by a weight matrix and adds a bias vector. Every projection inside a transformer block is this operation, including the query, key and value maps in attention and both halves of the feed-forward network. This function computes it in plain Python so that the indexing is fully visible.

## Task

This exercise uses plain Python with no imports.

Fill in `linear_layer_forward(X, W, b)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `X` | list of `n` rows, each a list of `d_in` numbers | one input row per sample |
| `W` | list of `d_in` rows, each a list of `d_out` numbers | `W[k][j]` is the weight from input feature `k` to output `j` |
| `b` | list of `d_out` numbers | one bias per output |

There is at least one sample, one input feature and one output. The shapes always agree. The numbers can be floats or ints.

Return a list of `n` rows, where each row is a Python list of `d_out` numbers. Entry `[i][j]` is the sum over `k` of `X[i][k] * W[k][j]`, plus `b[j]`. The same bias vector is added to every row. Do not round anything. Values are compared with an absolute tolerance of 1e-4.

The outer value and every row must be a Python list, so a NumPy array is rejected. Each entry is a Python float, and a Python int is also accepted where the value is a whole number, which is what plain integer arithmetic gives when every input is an int. The arguments must be left unchanged.

## Example

Take `X = [[2.0, 1.0, -1.0], [0.0, 3.0, 0.5]]`, `W = [[1.0, -2.0], [0.5, 4.0], [3.0, 1.0]]` and `b = [0.5, -1.0]`.

The first output of the first sample is `2.0 * 1.0 + 1.0 * 0.5 + (-1.0) * 3.0 + 0.5`, which is 0.0. Its second output is `2.0 * (-2.0) + 1.0 * 4.0 + (-1.0) * 1.0 - 1.0`, which is -2.0.

The output is `[[0.0, -2.0], [3.5, 11.5]]`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one sample, one input, one output | The smallest layer still has to come back as a list inside a list. |
| square weights that are not symmetric | Reading `W[j][k]` in place of `W[k][j]` goes unnoticed on a symmetric matrix and shows up here. |
| more outputs than inputs | The number of columns in the result comes from `W`, and the bias has four different entries. |
| fewer outputs than inputs | A layer that narrows to one output catches loops that run over the wrong dimension. |
| zero inputs leave only the bias | Every row must equal the bias vector, which fails when the bias is dropped. |
| three samples with a different bias per output | Large biases of mixed sign show whether the bias is indexed by output or by sample. |
| whole-number int inputs | Every input is an int, and the results pass as ints or as floats. |

## Ideas you need

- A matrix product pairs row `i` of the left matrix with column `j` of the right matrix.
- The number of columns of `X` equals the number of rows of `W`, and the result has the rows of `X` and the columns of `W`.
- Broadcasting a bias means the same vector is added to every sample.
- An affine map is a linear map followed by a shift.

<details><summary>Hint</summary>

`zip(*W)` yields the columns of `W`. If the inner sum pairs a row of `X` with a column of `W`, the indices take care of themselves.

</details>

## Check it

```bash
python3 check.py 12
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Linear layer forward pass](https://www.tensortonic.com/problems/linear-layer-forward).
