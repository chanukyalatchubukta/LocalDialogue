"""Expand the existing chat weights, then continue supervised training locally."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import random
import time

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
from corpus import ROOT, batch, instruction_splits, supervised
from dialogue import training_examples
from model import Config, GPT
from train import loss


@torch.no_grad()
def grow(old):
    cfg = old.cfg
    if (cfg.width, cfg.layers, cfg.heads, cfg.rotary) != (384, 6, 6, True):
        raise ValueError("This conversion expects the 11.4M rotary chat checkpoint")
    new = GPT(Config(cfg.vocab, 768, 12, 21, 512))
    new.embed.weight.copy_(old.embed.weight.repeat(1, 2))
    for original, larger in zip(old.blocks, new.blocks):
        qkv = torch.cat([m.repeat(2, 2) / 2 for m in original.qkv.weight.chunk(3)])
        larger.qkv.weight.copy_(qkv)
        for src, dst in [(original.out, larger.out), (original.ff[0], larger.ff[0]),
                         (original.ff[2], larger.ff[2])]:
            dst.weight.copy_(src.weight.repeat(2, 2) / 2)
            if src.bias is not None:
                dst.bias.copy_(src.bias.repeat(2))
        for src, dst in [(original.norm1, larger.norm1), (original.norm2, larger.norm2)]:
            dst.weight.copy_(src.weight.repeat(2))
            dst.bias.copy_(src.bias.repeat(2))
    for block in new.blocks[cfg.layers:]:
        block.out.weight.zero_()
        block.ff[2].weight.zero_()
        block.ff[2].bias.zero_()
    new.norm.weight.copy_(old.norm.weight.repeat(2) / 2)
    new.norm.bias.copy_(old.norm.bias.repeat(2) / 2)
    return new


def science(tok, width, part):
    rows = pq.read_table(ROOT / "data" / f"sciq-{part}.parquet").to_pylist()
    pairs = []
    for row in rows:
        question, answer = row["question"], row["correct_answer"]
        pairs.append((question, answer))
        if row["support"].strip():
            pairs.append((row["support"].strip() + "\n" + question, answer))
    return supervised(pairs, tok, width)


def sets(tok, part):
    split = 0 if part == "train" else 1
    return [science(tok, 512, part), supervised(instruction_splits()[split], tok, 512),
            training_examples(tok, 512, "train" if part == "train" else "test")]


def measure(net, groups, device):
    rng = random.Random(895)
    scores = []
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        for group in groups:
            total = tokens = 0
            for _ in range(12):
                x, y = batch(group, "chat", rng, 4, 512, device)
                count = int((y != -100).sum())
                total += loss(net, x, y).item() * count
                tokens += count
            scores.append(round(total / tokens, 4))
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(41)
    torch.set_num_threads(4)
    rng = random.Random(41)
    source = ROOT / "backups/chat-11m"
    dest = ROOT / "run/upgrade-150m"
    dest.mkdir(exist_ok=True)
    path = dest / "chat.pt"
    if path.exists() and not args.resume:
        parser.error("Upgrade checkpoint exists. Use --resume.")
    tok_path = source / "tokenizer.json"
    tokenizer_hash = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    tok = Tokenizer.from_file(str(tok_path))
    state = torch.load(path if args.resume else source / "chat.pt", map_location="cpu", weights_only=True, mmap=True)
    if state["tokenizer"] != tokenizer_hash:
        raise ValueError("Tokenizer mismatch")
    (dest / "tokenizer.json").write_bytes(tok_path.read_bytes())
    net = GPT(Config(**state["cfg"]))
    net.load_state_dict(state["model"])
    if not args.resume:
        old = net
        net = grow(old)
        probe = torch.randint(0, tok.get_vocab_size(), (2, 256))
        with torch.no_grad():
            a, b = old(probe), net(probe)
            torch.testing.assert_close(a, b, atol=0.0003, rtol=0.0001)
            print("Maximum starting logit difference", (a-b).abs().max().item(), flush=True)
        del old
    net.cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00007, fused=True)
    start = 0
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        start = state["step"]
    del state
    train, valid = sets(tok, "train"), sets(tok, "validation")
    params = sum(p.numel() for p in net.parameters())
    print(params, "parameters; usable training examples", [len(x) for x in train], flush=True)
    print("Starting validation", measure(net, valid, "cuda"), flush=True)
    t0 = time.monotonic()
    for step in range(start+1, args.steps+1):
        group = rng.choices(train, weights=[0.45, 0.30, 0.25])[0]
        x, y = batch(group, "chat", rng, args.batch, 512, "cuda")
        if step == 1:
            padding = 512-x.size(1)
            x = torch.nn.functional.pad(x, (0, padding))
            y = torch.nn.functional.pad(y, (0, padding), value=-100)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = loss(net, x, y)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        for group in optimizer.param_groups:
            group["lr"] = 0.00007 * min(step/40, 1) * (0.3+0.7*(1+math.cos(math.pi*step/args.steps))/2)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            report = dict(step=step, params=params, seconds=round(time.monotonic()-t0, 1),
                          peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
                          validation=measure(net, valid, "cuda"))
            print(report, flush=True)
            with (dest/"history.jsonl").open("a") as f:
                f.write(json.dumps(report)+"\n")
        if step % 400 == 0 or step == args.steps:
            tmp = path.with_suffix(".tmp")
            torch.save(dict(cfg=asdict(net.cfg), model=net.state_dict(), optimizer=optimizer.state_dict(),
                            step=step, rng=rng.getstate(), tokenizer=tokenizer_hash), tmp)
            tmp.replace(path)


if __name__ == "__main__":
    main()
