# 02. Train a BPE tokenizer

Byte-pair encoding builds a vocabulary by repeatedly gluing the most frequent pair of neighboring tokens into one new token. It starts from the 256 possible byte values, so any text can be encoded, and it grows the vocabulary one merge at a time until it reaches a target size. This function runs that training loop on a small corpus and returns the learned tokens and the merge rules that a tokenizer later replays on new text.

## Task

This exercise uses plain Python.

Fill in `train_bpe(corpus, vocab_size)` in `exercise.py`.

| Argument | Type | Meaning |
| --- | --- | --- |
| `corpus` | list of 0 to 50 strings, each at most 200 characters | the training text, where every string is trained on as its own sequence |
| `vocab_size` | int from 0 to 2000 | the target number of tokens, counting the 256 single-byte tokens |

Every string is represented by its UTF-8 bytes. Each byte value from 0 to 255 is a token whose ID is the byte value, so a string starts out as a list of integers below 256. Training runs merge rounds until the vocabulary holds `vocab_size` tokens or until no string contains two neighboring tokens anymore, whichever happens sooner. A `vocab_size` of 256 or less runs no rounds.

Each merge round follows these rules.

- Every adjacent pair of tokens in every string is counted. Overlapping occurrences all count, so three equal tokens in a row contain their pair twice. A pair never reaches across two strings.
- The pair with the highest count is merged.
- When several pairs share the highest count, the pair whose left token has the greater byte string wins. If those byte strings are equal, the pair whose right token has the greater byte string wins. Byte strings are compared the way Python compares `bytes` objects, which goes byte by byte and treats a prefix as smaller than a longer string that starts with it. Token IDs are never compared, so token 256 with the bytes of `ab` loses against the single byte of `z`.
- The new token gets the next free ID. IDs start at 256 and go up by one per round. Its bytes are the bytes of the left token followed by the bytes of the right token.
- In every string, each occurrence of the pair is replaced by the new token, scanning from left to right without overlap. Three equal tokens `x x x` with the pair `(x, x)` become the new token followed by one `x`.

Return a Python dict with exactly the two keys `"vocab"` and `"merges"`.

- `"vocab"` is a list with one entry `[token_id, byte_values]` per learned token, in ID order. `byte_values` is the list of the token's bytes as ints from 0 to 255. The 256 single-byte tokens are left out.
- `"merges"` is a list with one entry `[left_id, right_id, new_id]` per round, in the order the merges were made.
- Every container is a Python list and every number is a Python int. A tuple in place of a list is rejected.
- When no round runs, both lists are empty.
- Leave `corpus` unchanged.

## Example

Take `corpus = ["hug", "pug", "hugs"]` and `vocab_size = 259`. The bytes are `[104, 117, 103]`, `[112, 117, 103]` and `[104, 117, 103, 115]`.

In the first round the pair `(117, 103)` occurs three times, more than any other pair, and becomes token 256. The strings are now `[104, 256]`, `[112, 256]` and `[104, 256, 115]`. In the second round `(104, 256)` occurs twice and becomes token 257, which leaves `[257]`, `[112, 256]` and `[257, 115]`. In the third round `(112, 256)` and `(257, 115)` both occur once. The left byte strings are `p` and `hug`, and `p` is greater, so `(112, 256)` becomes token 258 even though 257 is the larger ID.

The output is `{"vocab": [[256, [117, 103]], [257, [104, 117, 103]], [258, [112, 117, 103]]], "merges": [[117, 103, 256], [104, 256, 257], [112, 256, 258]]}`.

## What the checker runs

| Case | Why it exists |
| --- | --- |
| a target of 256 learns nothing | The vocabulary already has 256 tokens, so both lists come back empty. |
| pairs stay inside each string and training stops when none is left | Gluing the strings together invents pairs at the seams, and a target of 300 cannot be reached, so the loop has to end on its own. |
| overlapping pairs are all counted | Five equal bytes hold their pair four times, which beats a pair that occurs twice. Skipping overlaps while counting picks the wrong pair. |
| a tie goes to the greater left bytes, then the greater right bytes | Four pairs occur once each, and two of them share the greatest left byte. |
| ties compare token bytes and never token IDs | A merged token has a large ID and bytes that sort below a later letter, so comparing IDs picks the wrong pair. |
| text outside ASCII is split into UTF-8 bytes | Accented letters take two bytes each, and working on characters gives IDs that are not bytes. |

## Ideas you need

- UTF-8 turns any string into a sequence of values from 0 to 255, which gives a base vocabulary that covers all text.
- Pair statistics are recomputed after every merge, because a merge changes which tokens are neighbors.
- A deterministic tie-break makes the learned vocabulary reproducible.
- Each learned token is the concatenation of two existing tokens, so its bytes can be built from theirs.

<details><summary>Hint</summary>

Keep a dict from token ID to a `bytes` object. Python's `max` with a key that returns the tuple `(count, left_bytes, right_bytes)` applies the whole selection rule in one call.

</details>

## Check it

```bash
python3 check.py 02
```

## Next

Submit the same function on TensorTonic, where it runs against hidden tests: [Train a BPE tokenizer](https://www.tensortonic.com/problems/cs336-l01-train-byte-pair-encoding).
