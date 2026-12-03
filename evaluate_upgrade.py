"""Compare the old and upgraded chat checkpoints on the same held-out examples."""
import json
import math
import random
import re

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from corpus import ROOT, prompt_ids, splits, stream
from inference import Session


def normalized(text):
    return re.sub(r"[^\w ]", "", text.casefold()).strip()


@torch.inference_mode()
def evaluate(run):
    session = Session(run, "chat")
    tok, net = session.tok, session.model
    device = session.device
    science = pq.read_table(ROOT/"data/sciq-test.parquet").to_pylist()
    questions = random.Random(249).sample(science, 100)
    exact = raw_loss = tokens = 0
    choice_correct = 0
    for row in questions:
        q, a = row["question"], row["correct_answer"]
        p, ref = prompt_ids(tok, q), tok.encode(a).ids + [tok.token_to_id("<end>")]
        if len(p)+len(ref)>256:
            raise ValueError("Comparison prompt exceeds shared context")
        x = torch.tensor([p+ref[:-1]], device=device)
        pred = net(x)[0,len(p)-1:]
        raw_loss += F.cross_entropy(pred, torch.tensor(ref, device=device), reduction="sum").item()
        tokens += len(ref)
        exact += normalized(session.answer(q, 20)) == normalized(a)
        options = [a] + [row[f"distractor{i}"] for i in (1, 2, 3)]
        scores = []
        for option in options:
            ids = tok.encode(option).ids + [tok.token_to_id("<end>")]
            x = torch.tensor([p+ids[:-1]], device=device)
            scores.append(F.cross_entropy(net(x)[0,len(p)-1:], torch.tensor(ids,device=device)).item())
        choice_correct += scores[0] < min(scores[1:])
    text = stream(splits()[2], tok)
    rng = random.Random(207)
    offsets = torch.tensor([rng.randrange(len(text)-128) for _ in range(128)])
    total = 0
    for group in offsets.split(4):
        window = text[group[:,None]+torch.arange(129)].to(device)
        total += F.cross_entropy(net(window[:,:-1]).flatten(0,1), window[:,1:].flatten(), reduction="sum").item()
    examples = {}
    for q in ["What is the capital of France?", "Explain what a Python for loop does.",
              "What do plants take in from the air during photosynthesis?", "Hello, my name is Anika."]:
        examples[q] = session.answer(q, 48)
    examples["What is my name?"] = session.answer("What is my name?", 24, [
        ("Hello, my name is Anika.",examples["Hello, my name is Anika."])])
    return dict(parameters=sum(p.numel() for p in net.parameters()), context=net.cfg.context,
                science_tested=len(questions), science_exact=exact, science_choice_correct=choice_correct,
                science_loss=raw_loss/tokens,
                text_perplexity=math.exp(total/(128*128)), text_tokens=128*128, examples=examples)


if __name__ == "__main__":
    dest = ROOT/"run/upgrade-150m"
    result = {}
    for label, directory in [("before",ROOT/"backups/chat-11m"),("after",dest)]:
        result[label] = evaluate(directory)
        print(label, result[label], flush=True)
    (dest/"comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
