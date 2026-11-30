def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    vocab = {token_id: bytes([token_id]) for token_id in range(256)}
    sequences = [list(text.encode("utf-8")) for text in corpus]
    merges = []

    while len(vocab) < vocab_size:
        pair_counts = {}
        for seq in sequences:
            for left, right in zip(seq, seq[1:]):
                pair = (left, right)
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

        if not pair_counts:
            break

        left, right = max(
            pair_counts, 
            key=lambda pair: (
                pair_counts[pair], 
                vocab[pair[0]], 
                vocab[pair[1]]
            )
        )

        new_id = len(vocab)
        vocab[new_id] = vocab[left] + vocab[right]
        merges.append([left, right, new_id])

        new_sequences = []
        for seq in sequences:
            merged = []
            idx = 0
            while idx < len(seq):
                if idx + 1 < len(seq) and seq[idx] == left and seq[idx+1] == right:
                    merged.append(new_id)
                    idx += 2
                else:
                    merged.append(seq[idx])
                    idx += 1
                    
            new_sequences.append(merged)
            
        sequences = new_sequences
        
    learned_vocab = [
        [token_id, list(vocab[token_id])]
        for token_id in range(256, len(vocab))
    ]
    
    return {"vocab": learned_vocab, "merges": merges}