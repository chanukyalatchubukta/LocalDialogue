"""Inspect greedy byte-pair merges on a few words before training the production tokenizer."""
from collections import Counter


def learn(words, steps):
    sequences = [list(word.encode()) for word in words]
    rules = []
    for token in range(256, 256 + steps):
        counts = Counter(pair for seq in sequences for pair in zip(seq, seq[1:]))
        if not counts:
            break
        pair = max(counts, key=counts.get)
        rules.append((pair, token))
        for n, seq in enumerate(sequences):
            merged = []
            i = 0
            while i < len(seq):
                if tuple(seq[i:i+2]) == pair:
                    merged.append(token)
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            sequences[n] = merged
    return rules, sequences


if __name__ == "__main__":
    rules, encoded = learn(["low", "lower", "lowest", "slow"], 5)
    print("Learned pair to token rules", rules)
    print("Encoded words", encoded)
