# 30. Shuffled mini-batch generator

Training with stochastic gradient descent visits the data in small batches, and the order is reshuffled so that each batch is a fresh random sample. This function shuffles a set of features and labels once with a seeded random number generator and hands out consecutive mini-batches one at a time. A training loop calls it once per epoch, with a different seed each time, and runs one optimizer step per batch.

## Task

This exercise uses NumPy.

Fill in `batch_generator(X, y, batch_size, seed, drop_last)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `X` | list with `n >= 1` samples, each a number or a nested list | the features |
| `y` | list of `n` labels | the label of each sample |
| `batch_size` | int, at least 1 | number of samples per batch |
| `seed` | int, default 42 | seed for the shuffle |
| `drop_last` | bool, default `False` | whether to leave out a final batch that is smaller than `batch_size` |

The function must be a Python generator. Each value it yields is a tuple `(X_batch, y_batch)` of two NumPy arrays that hold the features and the labels of the same samples in the same order.

The stored answers depend on the exact shuffle, so the order must be produced this way.

- Create the random number generator with `rng = np.random.default_rng(seed)`.
- Build the index array `np.arange(n)` and shuffle it in place with `rng.shuffle`. Calling `rng.permutation(n)` gives the same order.
- Use that single shuffled index array for both `X` and `y`, so every sample stays next to its label.

Batch number `k` (counting from 0) takes the shuffled positions from `k * batch_size` up to, but not including, `(k + 1) * batch_size`. The last batch holds whatever is left and can be shorter than `batch_size`.

- With `drop_last=False` the short last batch is yielded like any other.
- With `drop_last=True` a short last batch is left out. A last batch with exactly `batch_size` samples is always yielded.
- When `batch_size` is larger than `n` and `drop_last=True`, the generator yields nothing.
- `X_batch` keeps the trailing dimensions of `X`. For example, 3 samples of 2 features each give an array of shape `(3, 2)`.
- `X` and `y` must be left unchanged.

The checker turns the generator into a list and compares every batch exactly.

## Example

Take `X = [[10, 11], [20, 21], [30, 31], [40, 41], [50, 51]]`, `y = [100, 200, 300, 400, 500]`, `batch_size = 2` and `seed = 3`.

Shuffling `np.arange(5)` with `np.random.default_rng(3)` gives the order `[4, 2, 1, 3, 0]`.

With `drop_last=False` the generator yields three batches.

| Batch | `X_batch` | `y_batch` |
| --- | --- | --- |
| 0 | `[[50, 51], [30, 31]]` | `[500, 300]` |
| 1 | `[[20, 21], [40, 41]]` | `[200, 400]` |
| 2 | `[[10, 11]]` | `[100]` |

With `drop_last=True` only batches 0 and 1 are yielded.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| short last batch is kept | Eight samples in batches of 3 leave a batch of 2, which must be yielded when `drop_last` is off. The features are two-dimensional and the labels differ from the features. |
| short last batch is dropped | The same input with `drop_last` on must stop after two full batches. |
| full last batch survives drop_last | Six samples in batches of 2 divide evenly, so dropping the last batch unconditionally is wrong. |
| defaults for seed and drop_last | The call leaves out `seed` and `drop_last`, so the defaults of 42 and `False` must be in effect. |
| batch size of 1 with text labels | Every sample is its own batch, each batch is still an array with one entry, and the labels are strings. |
| batch larger than the data with drop_last yields nothing | Three samples with a batch size of 5 and `drop_last` on leave no full batch at all. |

## Ideas you need

- A function that contains `yield` returns a generator, which produces its values lazily when a loop asks for them.
- Shuffling one array of indices and indexing both arrays with it keeps features and labels aligned.
- Indexing a NumPy array with an integer array picks rows in the given order and returns a new array.
- A slice that runs past the end of an array returns the elements that exist, without an error.

<details><summary>Hint</summary>

Convert `X` and `y` with `np.asarray` so that an index array can select from them. The length of a slice of the shuffled indices tells you whether a batch is full.

</details>

## Check it

```bash
python3 check.py 30
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Shuffled mini-batch generator](https://www.tensortonic.com/problems/batch-generator). For background on mini-batch training, read [SGD variants](https://www.tensortonic.com/ml-math/optimization/sgd-variants).
