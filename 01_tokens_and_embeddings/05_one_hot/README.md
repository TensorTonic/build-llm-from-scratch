# 05. One-hot encoding

A token ID is a label, and its size as a number means nothing. One-hot encoding writes each ID as a vector that is 1 at the position of the ID and 0 everywhere else, which is the form in which a language model's targets enter the cross-entropy loss. Multiplying a one-hot row by an embedding matrix picks one row of that matrix, which is why an embedding layer is described as a lookup.

## Task

This exercise uses NumPy.

Fill in `one_hot(y, num_classes=None)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `y` | nonempty list of N nonnegative ints | the class label, or token ID, of each sample |
| `num_classes` | `None` or an int larger than every label | the number of classes K |

Return a NumPy array of shape (N, K) with a floating-point dtype.

- When `num_classes` is `None`, K is the largest label plus one. Otherwise K is `num_classes`.
- Row `i` has the value 1.0 in column `y[i]` and 0.0 in every other column.
- Rows keep the order of `y`. Equal labels give equal rows.
- A class that no sample uses still has its column, and that column is all zeros.
- A returned integer or boolean array is rejected, and so is a returned nested Python list.

## Example

For `y = [2, 0, 2]` and `num_classes = None`, the largest label is 2, so K is 3.

The output is `array([[0., 0., 1.], [1., 0., 0.], [0., 0., 1.]])`.

With `num_classes = 4` the same labels give one more column of zeros on the right, and the shape is (3, 4).

## What the checker runs

| Case | Why it exists |
| --- | --- |
| one label of class 0 gives a 1 by 1 matrix | The smallest input still returns a two-dimensional array. |
| class count inferred when the largest label is not last | K comes from the maximum of the labels, wherever it sits in the list. |
| labels that skip classes leave empty columns | Counting the distinct labels gives too few columns. |
| explicit class count far above the largest label | An explicit `num_classes` overrides the count inferred from the labels. |
| explicit class count equal to the largest label plus one | Repeated labels give repeated rows, and each row holds a single 1. |
| a single sample with more classes than samples | One row with eight columns shows whether rows and columns are swapped. |

## Ideas you need

- The number of columns is a property of the label set, and the labels in one batch may not use all of it.
- Each row needs one write, at a column given by the label.
- NumPy can index with a pair of integer arrays, one for rows and one for columns, to address one cell per row.
- Loss functions expect floating-point targets, so the dtype matters.

<details><summary>Hint</summary>

Start from `np.zeros((N, K))`. Indexing it with `np.arange(N)` for the rows and the label array for the columns selects one cell per row.

</details>

## Check it

```bash
python3 check.py 05
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [One-hot encoding](https://www.tensortonic.com/problems/one-hot-encoding).
