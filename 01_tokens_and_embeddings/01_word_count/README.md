# 01. Word count dictionary

A tokenizer or a simple language model starts from one question about its training text, which is how often each token occurs. This function counts every token in a small corpus that has already been split into sentences and tokens, and it returns the totals in one dictionary. The same counting step sits at the start of vocabulary building, BPE training and n-gram models.

## Task

This exercise uses plain Python.

Fill in `word_count_dict(sentences)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `sentences` | list of lists of strings | each inner list is one sentence, already split into tokens |

The outer list can be empty, and any sentence inside it can be empty.

Return a Python dict that maps every distinct token to the number of times it occurs across all sentences. Every value is a Python int.

- A token that occurs several times in one sentence is counted every time.
- Counts add up across sentences, so the result describes the whole corpus.
- Tokens are compared as exact strings. `"The"`, `"the"` and `"the."` are three different tokens, and a token is never split, trimmed or lowercased.
- Only tokens that occur get a key. An input with no tokens returns `{}`.
- The order of the keys does not matter.
- Leave `sentences` and its inner lists unchanged.

## Example

Take `sentences = [["red", "fish", "blue", "fish"], [], ["one", "fish"]]`.

The token `"fish"` occurs twice in the first sentence and once in the third, so its count is 3. The empty sentence adds nothing.

The output is `{"red": 1, "fish": 3, "blue": 1, "one": 1}`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| a single empty sentence | The outer list has one item and there is still no token, so the result is an empty dict. |
| one token between empty sentences | The smallest corpus with a token gives one key with the count 1, and the empty sentences add nothing. |
| one token several times inside one sentence | Counting each sentence's distinct tokens once gives numbers that are too small. |
| counts carry across sentences with an empty one between | A dictionary that is rebuilt for every sentence loses the earlier counts. |
| tokens that differ only by case or punctuation stay separate | Lowercasing or stripping punctuation merges keys that must stay apart. |
| a token with a space inside and number-like tokens | Joining the tokens into one string and splitting it again breaks `"new york"` in two, and `"1"` and `"01"` are different strings. |

## Ideas you need

- A corpus has tokens, which are occurrences, and types, which are distinct strings. The dictionary has one key per type and its values add up to the number of tokens.
- A dictionary lookup needs a starting value for a key that has not been seen yet.
- The input is nested, so every token sits two levels deep.
- String equality is exact, including case, punctuation and spaces.

<details><summary>Hint</summary>

`counts.get(token, 0)` returns the current count of a token, or 0 when the token has no key yet.

</details>

## Check it

```bash
python3 check.py 01
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Word count dictionary](https://www.tensortonic.com/problems/word-count-dict).
