# 06. Sinusoidal positional encoding

Attention treats its input as a set, so a transformer needs extra information to know where each token sits in the sequence. The original transformer adds a fixed matrix to the token embeddings, in which every position gets a pattern of sine and cosine values at wavelengths that grow from column to column. This function builds that matrix.

## Task

This exercise uses NumPy.

Fill in `positional_encoding(seq_len, d_model, base=10000.0)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `seq_len` | int, at least 1 | the number of positions, which are 0, 1, and so on up to `seq_len - 1` |
| `d_model` | int, at least 1, even or odd | the number of columns |
| `base` | positive float or int | the constant that sets how fast the wavelengths grow |

Return a NumPy array of shape (`seq_len`, `d_model`) with dtype `float64`. Row `pos` and column `j` hold the following value, where `i = j // 2` is the index of the frequency that the column uses.

```
angle(pos, j) = pos / base ** (2 * i / d_model)

PE[pos, j] = sin(angle(pos, j))   when j is even
PE[pos, j] = cos(angle(pos, j))   when j is odd
```

- Columns 0 and 1 share the frequency index 0, columns 2 and 3 share the index 1, and so on.
- The exponent always divides by `d_model` itself, for even and odd widths alike.
- When `d_model` is odd, the last column is a sine column and its cosine partner does not exist.
- Use array operations in place of Python loops over positions or columns.
- Values are compared with an absolute tolerance of 1e-7, so compute in `float64` and do not round.

## Example

Take `seq_len = 3`, `d_model = 3` and `base = 100.0`.

Columns 0 and 1 use the frequency index 0, where the divisor is 1 and the angle is the position itself. Column 2 uses the index 1, where the divisor is 100 to the power 2/3, about 21.544. Position 1 therefore holds `sin(1)`, `cos(1)` and `sin(1 / 21.544)`.

The output, shown to four decimals, is `array([[0, 1, 0], [0.8415, 0.5403, 0.0464], [0.9093, -0.4161, 0.0927]])`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one position with an odd width | Position 0 gives 0 in every sine column and 1 in every cosine column, so the row shows the column layout. |
| a single column holds the sine of the position | The smallest width has one sine column and no cosine column. |
| even width with three frequencies | Each sine and cosine pair has to share one frequency, and the exponent has to carry the factor 2. |
| odd width ends on a sine column | The exponent divides by 9, and a formula that rounds the width up or down to an even number gives other values. |
| small base passed as an int | The wavelengths depend on `base`, which arrives here as the int 50. |
| longer sequence where the fastest sine wraps several times | Twenty-four positions take the first column through several full periods. |

## Ideas you need

- Each pair of columns is a point on a circle that turns at its own speed as the position grows.
- The wavelengths form a geometric progression from 2π up to nearly 2π times `base`.
- Broadcasting a column of positions against a row of divisors gives every angle at once.
- Integer division of the column index by 2 maps both columns of a pair to the same frequency.

<details><summary>Hint</summary>

A positions array of shape (`seq_len`, 1) divided by a divisors array of shape (`d_model`,) broadcasts to the full matrix of angles. Slices such as `[:, 0::2]` and `[:, 1::2]` address the sine and cosine columns.

</details>

## Check it

```bash
python3 check.py 06
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Sinusoidal positional encoding](https://www.tensortonic.com/problems/positional-encoding).
