# 04. Pad sequences into a batch

Tokenized sentences have different lengths, and a model reads a batch as one rectangular array. This function brings every sequence of token IDs to the same length by adding a padding ID at the end or by cutting the end off, and it stacks the rows into a matrix. Every training loop and every batched inference call does this before the embedding lookup.

## Task

This exercise uses NumPy.

Fill in `pad_sequences(seqs, pad_value=0, max_len=None)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `seqs` | list of N lists of ints | the token ID sequences, where N is at most 10,000, each sequence has at most 1,000 IDs and any sequence can be empty |
| `pad_value` | int | the ID written into the unused positions, which can be negative |
| `max_len` | `None` or a positive int | the row length L of the result |

Return a NumPy array of shape (N, L) with an integer dtype. Any NumPy integer dtype is accepted, and a float array is rejected.

- When `max_len` is `None`, L is the length of the longest sequence. Otherwise L is `max_len`, even when every sequence is shorter or longer than that.
- A sequence shorter than L keeps its IDs at the start of the row, and the rest of the row holds `pad_value`.
- A sequence longer than L keeps its first L IDs and loses the rest.
- Row `i` of the result belongs to `seqs[i]`.
- When `seqs` is an empty list, the result has shape (0, 0), whatever `max_len` is.
- When `max_len` is `None` and every sequence is empty, the result has shape (N, 0).
- IDs inside a sequence are copied as they are, including IDs equal to 0 or to `pad_value`.
- Leave `seqs` and its inner lists unchanged.

## Example

Take `seqs = [[5, 1, 4], [8], [2, 7, 7, 3]]` and `pad_value = 9`.

With `max_len = None` the longest sequence has four IDs, so L is 4 and the output is `array([[5, 1, 4, 9], [8, 9, 9, 9], [2, 7, 7, 3]])`.

With `max_len = 2` the first and third rows are cut and the second row is padded, so the output is `array([[5, 1], [8, 9], [2, 7]])`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| no sequences, even when max_len is given | An empty batch has shape (0, 0), and building it from `max_len` gives (0, 4). |
| ragged lengths, an empty sequence and a negative pad value | Rows of length 5, 0, 2 and 1 are padded with -100, and one row consists of the ID 0. |
| max_len cuts long rows and pads short ones in the same batch | Cutting has to keep the start of a row, and one row already has exactly the target length. |
| max_len longer than every sequence | The row length comes from `max_len` and is not capped at the longest sequence. |
| every sequence is empty | The result has two rows and no columns. |
| token ID 0 inside the sequences while the pad value is 1 | Real zeros have to survive, which fails when padding is written by replacing zeros afterward. |

## Ideas you need

- A batch is a rectangular array, so the row length has to be fixed before any row is written.
- Padding and truncation both act on the end of a sequence, which keeps the first token of every row in column 0.
- The padding ID is a value like any other, so the positions of real tokens have to come from the sequence lengths.
- An array can have a dimension of size 0, and its shape still carries meaning.

<details><summary>Hint</summary>

`np.full((rows, columns), pad_value, dtype=int)` creates the padded batch in one call, and a slice assignment copies each sequence into the start of its row.

</details>

## Check it

```bash
python3 check.py 04
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Pad sequences into a batch](https://www.tensortonic.com/problems/pad-sequences).
