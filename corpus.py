import hashlib
from pathlib import Path
import json
import random
import re
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "shakespeare.txt"
SPECIAL = ["<pad>", "<user>", "<assistant>", "<end>"]


def splits():
    raw = DATA.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed":
        raise ValueError("Corpus checksum mismatch")
    turns = list(dict.fromkeys(raw.decode().strip().split("\n\n")))
    n = len(turns)
    groups = [turns[:n*8//10], turns[n*8//10:n*9//10], turns[n*9//10:]]
    seen = set(turns)
    for part, group in zip(("train", "validation", "test"), groups):
        table = pq.read_table(DATA.parent / f"wiki-{part}.parquet", columns=["text"])
        for row in table["text"].to_pylist():
            row = row.strip()
            if len(row) > 80 and row not in seen:
                seen.add(row)
                group.append(row)
    return groups


def instruction_splits():
    groups = [[], [], []]
    seen = set()
    with (DATA.parent / "dolly.jsonl").open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            prompt = row["instruction"].strip()
            if row["context"].strip():
                prompt += "\n" + row["context"].strip()
            if prompt in seen:
                continue
            seen.add(prompt)
            partition = int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:2], "big") % 10
            groups[0 if partition < 8 else partition-7].append((prompt, row["response"].strip()))
    return groups


def tokenizer(train, path):
    if path.exists():
        return Tokenizer.from_file(str(path))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=2048, special_tokens=SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(train, trainer)
    tok.save(str(path))
    return tok


def stream(turns, tok):
    end = tok.token_to_id("<end>")
    return torch.tensor([i for row in tok.encode_batch(turns) for i in [*row.ids, end]])


def examples(turns):
    rows = []
    for turn in turns:
        name, sep, speech = turn.partition(":\n")
        if not sep or len(name) > 40:
            continue
        line = speech.splitlines()[0].strip()
        if not line or len(line) > 100:
            continue
        rows.append((f"Who speaks?\n{name}: {line}", name))
        if line.endswith(("?", ".", "!")):
            rows.append((f"Is this a question?\n{line}", "yes" if line.endswith("?") else "no"))
    return rows


def prompt_ids(tok, prompt):
    return [tok.token_to_id("<user>"), *tok.encode(prompt).ids, tok.token_to_id("<assistant>")]


def speaker_practice(train):
    """Teach copying with varied labels so a name need not be memorized from the plays."""
    rng = random.Random(730)
    words = sorted({word for row in train for word in re.findall(r"\b[A-Za-z]{3,10}\b", row)})
    lines = [q.split(": ", 1)[1] for q, _ in examples(train) if q.startswith("Who speaks?")]
    rows = []
    for _ in range(16000):
        label = " ".join(rng.choices(words, k=rng.choice((1, 1, 2))))
        label = label.upper() if rng.random() < 0.65 else label.title()
        rows.append((f"Who speaks?\n{label}: {rng.choice(lines)}", label))
    return rows


def supervised(rows, tok, context):
    result = []
    for prompt, answer in rows:
        p = prompt_ids(tok, prompt)
        a = [*tok.encode(answer).ids, tok.token_to_id("<end>")]
        if len(p) + len(a) <= context + 1:
            result.append((p + a[:-1], [-100] * (len(p)-1) + a))
    return result


def batch(data, mode, rng, size, context, device):
    if mode == "base":
        starts = torch.tensor([rng.randrange(len(data)-context) for _ in range(size)])
        fields = data[starts[:, None] + torch.arange(context+1)]
        x, y = fields[:, :-1], fields[:, 1:]
    else:
        rows = rng.choices(data, k=size)
        width = max(len(x) for x, _ in rows)
        x = torch.tensor([a + [0]*(width-len(a)) for a, _ in rows])
        y = torch.tensor([b + [-100]*(width-len(b)) for _, b in rows])
    return x.to(device), y.to(device)
