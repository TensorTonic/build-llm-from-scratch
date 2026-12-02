def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    token_bytes = {token_id: bytes([token_id]) for token_id in range(256)}
    sequences = [list(text.encode("utf-8")) for text in corpus]
    merges = []
    next_id = 256
    while next_id < vocab_size:
        counts = {}
        for sequence in sequences:
            for pair in zip(sequence, sequence[1:]):
                counts[pair] = counts.get(pair, 0) + 1
        if not counts:
            break
        left, right = max(counts, key=lambda pair: (counts[pair], token_bytes[pair[0]], token_bytes[pair[1]]))
        token_bytes[next_id] = token_bytes[left] + token_bytes[right]
        merges.append([left, right, next_id])
        sequences = [replace_pair(sequence, left, right, next_id) for sequence in sequences]
        next_id += 1
    vocab = [[token_id, list(token_bytes[token_id])] for token_id in range(256, next_id)]
    return {"vocab": vocab, "merges": merges}


def replace_pair(sequence, left, right, new_id):
    merged = []
    index = 0
    while index < len(sequence):
        if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
            merged.append(new_id)
            index += 2
        else:
            merged.append(sequence[index])
            index += 1
    return merged
