import argparse
import json
import math
from pathlib import Path
import random
import torch
from torch.nn import functional as F
from corpus import ROOT, examples, splits, stream, instruction_splits, supervised
from inference import Session


def main(run):
    train, _, test = splits()
    base = Session(run, "base")
    train_ids, test_ids = [stream(part, base.tok) for part in (train, test)]
    vocab = base.tok.get_vocab_size()
    pairs = train_ids[:-1]*vocab + train_ids[1:]
    counts = torch.bincount(pairs, minlength=vocab*vocab).reshape(vocab, vocab)
    totals = counts.sum(1)
    width = base.model.cfg.context
    windows = test_ids.unfold(0, width+1, width)
    nll = bigram = total = 0
    with torch.inference_mode():
        for row in windows.split(16):
            x, y = row[:, :-1], row[:, 1:]
            logits = base.model(x.to(base.device))
            nll += F.cross_entropy(logits.flatten(0, 1), y.to(base.device).flatten(), reduction="sum").item()
            probs = (counts[x, y]+0.1)/(totals[x]+0.1*vocab)
            bigram -= probs.log().sum().item()
            total += y.numel()
    sft = Session(run, "sft")
    rows = examples(test)
    results = {}
    for name, subset in [("speaker", [(q,a) for q,a in rows if q.startswith("Who")]),
                         ("question_yes", [(q,a) for q,a in rows if a=="yes"]),
                         ("question_no", [(q,a) for q,a in rows if a=="no"])]:
        sample = random.Random(81).sample(subset, min(50,len(subset)))
        correct = sum(sft.answer(q, 12).strip()==a for q,a in sample)
        results[name] = dict(correct=correct, tested=len(sample))
    dolly = supervised(instruction_splits()[2], sft.tok, width)
    examples_checked = random.Random(43).sample(dolly, min(128, len(dolly)))
    losses = []
    with torch.inference_mode():
        for model in (base.model, sft.model):
            nll_sum = token_count = 0
            for x, y in examples_checked:
                target = torch.tensor(y, device=sft.device)
                logits = model(torch.tensor([x], device=sft.device))[0]
                nll_sum += F.cross_entropy(logits, target, reduction="sum").item()
                token_count += sum(i != -100 for i in y)
            losses.append(nll_sum/token_count)
    report = dict(parameters=sum(p.numel() for p in base.model.parameters()), test_tokens=total,
                  dolly_examples=len(examples_checked), dolly_base_answer_loss=losses[0],
                  dolly_sft_answer_loss=losses[1],
                  base_perplexity=math.exp(nll/total), bigram_perplexity=math.exp(bigram/total),
                  instruction_exact_match=results)
    print(json.dumps(report, indent=2))
    (run / "evaluation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT/"run")
    main(parser.parse_args().run)
