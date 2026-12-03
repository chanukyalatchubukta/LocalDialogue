import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time
import torch
from torch.nn import functional as F
from corpus import ROOT, splits, tokenizer, stream, examples, supervised, batch, instruction_splits, speaker_practice
from model import Config, GPT


def loss(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["base", "sft", "chat"])
    cli.add_argument("--run", type=Path, default=ROOT / "run")
    cli.add_argument("--steps", type=int, default=400)
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--accumulate", type=int, default=1)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--speaker-practice", action="store_true", help="Mix generated speaker-copy exercises into SFT")
    cli.add_argument("--smalltalk", action="store_true", help="Mix short greeting exchanges into chat training")
    cli.add_argument("--mini", action="store_true", help="Use the 4-layer, width-192 starter GPT")
    a = cli.parse_args()
    if min(a.steps, a.batch, a.accumulate) < 1:
        cli.error("Steps, batch and accumulation must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(17)
    rng = random.Random(17)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a.run.mkdir(parents=True, exist_ok=True)
    path = a.run / (a.stage + ".pt")
    if path.exists() and not a.resume:
        cli.error(f"{path} already exists. Use --resume or a new --run directory.")
    train, val, _ = splits()
    tok_path = a.run / "tokenizer.json"
    tok = tokenizer(train, tok_path)
    signature = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    cfg = Config(tok.get_vocab_size())
    if a.mini:
        cfg = Config(cfg.vocab, 192, 4, 4, 128, rotary=False)
    initial = path if a.resume else a.run / "base.pt" if a.stage == "sft" else None
    if a.stage == "chat" and not a.resume:
        initial = a.run / "sft.pt"
    state = torch.load(initial, map_location="cpu", weights_only=True) if initial else None
    if state:
        if state["tokenizer"] != signature:
            raise ValueError("Checkpoint and tokenizer differ")
        cfg = Config(**state["cfg"])
        if a.stage == "chat" and cfg.rotary:
            cfg.context = max(256, cfg.context)
    model = GPT(cfg).to(device)
    if state:
        model.load_state_dict(state["model"])
    lr = 0.00055 if a.stage == "base" else 0.0003
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    start = 0
    if a.resume:
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        start = state["step"]
    if a.stage == "base":
        train, val = [stream(s, tok) for s in (train, val)]
    elif a.stage == "chat":
        from dialogue import training_examples
        train, val = [training_examples(tok, cfg.context, split, a.smalltalk) for split in ("train", "test")]
    else:
        dolly_train, dolly_val, _ = instruction_splits()
        if a.speaker_practice:
            dolly_train.extend(speaker_practice(train))
        train, val = [supervised(examples(s) + extra, tok, cfg.context)
                      for s, extra in ((train, dolly_train), (val, dolly_val))]
    params = sum(p.numel() for p in model.parameters())
    print(device, params, "parameters", flush=True)
    start_time = time.monotonic()
    amp = device == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
    if a.resume and "scaler" in state:
        scaler.load_state_dict(state["scaler"])
    precision = lambda: torch.autocast(device, dtype=dtype, enabled=amp)
    for step in range(start+1, a.steps+1):
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accumulate):
            x, y = batch(train, a.stage, rng, a.batch, cfg.context, device)
            with precision():
                value = loss(model, x, y) / a.accumulate
            scaler.scale(value).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for group in opt.param_groups:
            group["lr"] = lr * min(step/15, 1) * (0.25 + 0.75*(1+math.cos(math.pi*step/a.steps))/2)
        scaler.step(opt)
        scaler.update()
        if step % 50 == 0 or step == a.steps or step == 1:
            vrng = random.Random(91)
            with torch.no_grad(), precision():
                values = [loss(model, *batch(val, a.stage, vrng, a.batch, cfg.context, device)).item() for _ in range(8)]
            report = dict(stage=a.stage, step=step, validation_loss=sum(values)/len(values),
                          elapsed_seconds=round(time.monotonic()-start_time, 2))
            print(report, flush=True)
            with (a.run / "history.jsonl").open("a") as f:
                f.write(json.dumps(report)+"\n")
            tmp = path.with_suffix(".tmp")
            torch.save(dict(cfg=asdict(cfg), model=model.state_dict(), optimizer=opt.state_dict(),
                            scaler=scaler.state_dict(), step=step, rng=rng.getstate(), tokenizer=signature), tmp)
            tmp.replace(path)


if __name__ == "__main__":
    main()
