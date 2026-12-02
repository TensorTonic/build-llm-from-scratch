def encode(text: str, merges: list[list[int]]) -> list[int]:
    ids = list(text.encode("utf-8"))
    for left, right, new_id in merges:
        merged = []
        index = 0
        while index < len(ids):
            if index + 1 < len(ids) and ids[index] == left and ids[index + 1] == right:
                merged.append(new_id)
                index += 2
            else:
                merged.append(ids[index])
                index += 1
        ids = merged
    return ids


def decode(ids: list[int], vocab: dict[int, list[int]]) -> str:
    raw = bytearray()
    for token_id in ids:
        raw.extend(vocab[token_id])
    return raw.decode("utf-8")
