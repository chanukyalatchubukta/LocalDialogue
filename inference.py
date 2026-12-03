import argparse
import hashlib
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config, GPT
from corpus import ROOT, prompt_ids


class Session:
    def __init__(self, run, stage):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        state = torch.load(run / (stage + ".pt"), map_location="cpu", weights_only=True, mmap=True)
        path = run / "tokenizer.json"
        if state["tokenizer"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Checkpoint/tokenizer mismatch")
        self.tok = Tokenizer.from_file(str(path))
        self.model = GPT(Config(**state["cfg"])).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.stage = stage
        self.device = device

    def answer(self, prompt, limit=32, history=()):
        if self.stage == "chat":
            from dialogue import context_ids
            from local_chat import introduced_name
            name = introduced_name(prompt)
            if name:
                return f"Hi, {name}! How can I help?"
            if prompt.strip().casefold().rstrip(" .!?,") in {"hi", "hello", "hey", "hi there", "hello there"}:
                return "Hi! How can I help?"
            ids = context_ids(self.tok, prompt, history, self.model.cfg.context)
        else:
            ids = prompt_ids(self.tok, prompt) if self.stage == "sft" else self.tok.encode(prompt).ids
        if not ids or len(ids) > self.model.cfg.context:
            raise ValueError(f"Enter a prompt within {self.model.cfg.context} tokens")
        x = torch.tensor([ids], device=self.device)
        out = self.model.generate(x, limit, 0.8 if self.stage == "base" else 0, self.tok.token_to_id("<end>"),
                                  stop_loops=self.stage == "chat")
        return self.tok.decode(out[0, len(ids):].tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("prompt")
    cli.add_argument("--run", type=Path, default=ROOT / "weights")
    a = cli.parse_args()
    print(Session(a.run, "chat").answer(a.prompt))
