# 03. Apply ranked BPE merges

A trained BPE tokenizer is a list of merge rules in the order they were learned. Encoding replays those rules on the bytes of new text to produce token IDs, and decoding looks up the bytes of each token ID and turns them back into text. These two functions are the tokenizer that sits in front of a language model and behind its output.

## Task

This exercise uses plain Python.

Fill in `encode(text, merges)` and `decode(ids, vocab)` in `exercise.py`.

`encode` takes these arguments.

| Argument | Type | Meaning |
| --- | --- | --- |
| `text` | string, possibly empty | the text to tokenize |
| `merges` | list of `[left_id, right_id, new_id]` lists of nonnegative ints, possibly empty | the merge rules in rank order, with the earliest rule first |

`decode` takes these arguments.

| Argument | Type | Meaning |
| --- | --- | --- |
| `ids` | list of nonnegative ints, possibly empty | token IDs to turn back into text |
| `vocab` | dict from int token ID to a list of byte values from 0 to 255 | the bytes of each token, where a list can be empty and every ID in `ids` has an entry |

`encode` returns a Python list of ints. It begins with the UTF-8 bytes of `text` as a list of integers below 256 and applies the rules under these conventions.

- Each rule is applied exactly once, in list order. One application is a single pass over the current sequence from left to right that replaces every occurrence of `left_id` followed by `right_id` with `new_id`.
- Matches inside one pass do not overlap. With the rule `[x, x, n]`, the sequence `x x x` becomes `n x`.
- A token written during a pass is not matched again in the same pass, even when `new_id` is equal to `left_id` or `right_id`.
- A later rule can use tokens that an earlier rule produced. A rule that comes before the rule that produces its tokens finds nothing and is not tried again.
- A rule whose pair does not occur changes nothing. `new_id` can be any nonnegative int.
- Empty text returns `[]`.

`decode` returns a Python string. It concatenates the byte lists of the tokens in the order of `ids` and decodes the complete byte sequence as UTF-8. A single token can hold part of a multi-byte character, so only the full sequence is guaranteed to be valid UTF-8. Empty `ids` returns `""`.

Leave `merges`, `ids` and `vocab` unchanged.

## Example

Take `text = "papaya"` and `merges = [[112, 97, 256], [256, 256, 257], [97, 121, 258]]`. The bytes are `[112, 97, 112, 97, 121, 97]`.

The first rule replaces both occurrences of `112, 97` and gives `[256, 256, 121, 97]`. The second rule joins the two new tokens and gives `[257, 121, 97]`. The third rule looks for `97, 121`, which no longer occurs because the first rule merged the 97 in front of the 121 into token 256.

`encode` returns `[257, 121, 97]`.

For `ids = [257, 33]` and `vocab = {33: [33], 257: [112, 97, 112, 97]}`, the bytes are `[112, 97, 112, 97, 33]` and `decode` returns `"papa!"`.

## What the checker runs

The checker calls `encode` with the first six cases below and `decode` with the five cases whose names start with `decode`.

| Case | Why it exists |
| --- | --- |
| empty text with rules present | The smallest input has no bytes, and the rules have nothing to match. |
| no rules returns the UTF-8 bytes of non-ASCII text | Characters outside ASCII take two or three bytes each, and character codes give the wrong IDs. |
| a run of equal bytes merges left to right without overlap | Seven equal bytes give three merged tokens and one leftover, which the second rule then uses. |
| a rule listed before the rule that creates its token never fires | Picking the best-ranked pair again and again, or looping until nothing changes, applies the first rule after all. |
| later rules build on tokens made by earlier rules | A three-step chain crosses a two-byte character, and one rule in the list matches nothing. |
| a new ID can be any number, even one that is already a byte value | Replacing inside the list while scanning lets a freshly written token match again in the same pass. |
| decode with empty IDs gives an empty string | The smallest input has no tokens, and the result is still a string. |
| decode with a repeated ID and a two-byte token | The same token can appear more than once, and a token can hold several bytes. |
| decode with whole multi-byte characters inside single tokens | Turning each byte into a character on its own gives the wrong text outside ASCII. |
| decode with two-byte characters split across neighboring tokens | Decoding each token separately fails, because one token ends in the middle of a character. |
| decode with a four-byte character split in half around an empty token | A token with no bytes adds nothing, and the vocabulary order is unrelated to the order of `ids`. |

## Ideas you need

- Rank order matters, because encoding replays training and each rule expects the sequence that the earlier rules left behind.
- Scanning left to right and skipping past a replaced pair is what makes matches non-overlapping.
- Token boundaries and character boundaries are unrelated, since tokens are made of bytes.
- Decoding is a lookup followed by one UTF-8 decode of all the bytes together.

<details><summary>Hint</summary>

Building a new list for every rule is simpler and safer than editing the list while scanning it. For `decode`, a `bytes` or `bytearray` object has a `decode("utf-8")` method.

</details>

## Check it

```bash
python3 check.py 03
```

## Next

Submit the same two functions on TensorTonic, where they run against hidden tests: [Apply ranked BPE merges](https://www.tensortonic.com/problems/cs336-l01-apply-bpe-merge-ranks).
