"""Continue the custom chat checkpoint on short definitions and explanatory answers."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import random
import re
import time

import torch
from tokenizers import Tokenizer
from corpus import ROOT, batch, instruction_splits
from dialogue import context_ids
from model import Config, GPT
from train import loss

DATA = ROOT / "data"
DEST = ROOT / "run/everyday-150m"
HELD = {"pear","lemon","kiwi","stapler","dolphin","scarf","cactus","lizard","toaster","igloo"}
EXCLUDE = re.compile(r"\b(?:"+"|".join(sorted(HELD))+r")\b", re.I)


def pairs(filename):
    return [line.split("|",1) for line in (DATA/filename).read_text(encoding="utf8").splitlines() if line]


def definitions(term):
    word = re.sub(r"^(a|an|the) ", "", term, flags=re.I)
    return [f"What is {term}?", f"Explain {term} in simple terms.", f"What does {word} mean?",
            f"Tell me about {term}.", f"Define {word}.", f"what's {term}", f"Can you explain {word}?",
            f"I don't know what {term} is.", f"What exactly is {term}?", f"{word}?"]


def groups(tok, variants=False):
    rng = random.Random(192)
    words, explanations = [], []
    for term, answer in pairs("everyday-concepts.txt"):
        words.extend((q,answer) for q in definitions(term) if q.lower() != "what is an apple?")
    for q, a in pairs("everyday-explanations.txt"):
        explanations.extend([(q,a), ("In simple terms, "+q[0].lower()+q[1:],a),
                             (q.lower().rstrip("?"),a), ("I'm curious. "+q,a)])
    if variants:
        originals=pairs("everyday-explanations.txt")
        for line in (DATA/"explanation-variants.txt").read_text(encoding="utf8").splitlines():
            key,*prompts=line.split("|")
            answer,=[a for q,a in originals if key.casefold() in q.casefold()]
            explanations.extend((p,answer) for p in prompts)
        for term,answer in pairs("everyday-concepts.txt"):
            word=re.sub(r"^(a|an|the) ", "", term)
            words.extend((p,answer) for p in [f"For a school project, describe {term} to me.",
                         f"What are people referring to when they say {word}?",f"Give a child a description of {term}."])
    glossary = []
    for line in (DATA/"wordnet-everyday.jsonl").read_text(encoding="utf8").splitlines():
        item=json.loads(line)
        word,gloss=item["word"],item["definition"]
        answer=gloss[0].upper()+gloss[1:].rstrip(".")+"."
        glossary.extend((q, answer) for q in rng.sample(definitions(word),3))
    general = [(q,a) for q,a in instruction_splits()[0] if len(a.split())<=50]
    histories = [[("Hello, my name is Mina.","Hi, Mina! How can I help?")],
                 [("What is my name?","Your name is Ravi.")],
                 [("How are you today?","I'm here to help.")]]
    def encode(rows, add_history=False):
        result = []
        for q,a in rows:
            if EXCLUDE.search(q+" "+a):
                continue
            response = tok.encode(a).ids + [tok.token_to_id("<end>")]
            if len(response)+len(tok.encode(q).ids)+2 > 128:
                continue
            history = rng.choice(histories) if add_history and rng.random()<0.35 else []
            p = context_ids(tok,q,history,128-len(response))
            result.append((p + response[:-1], [-100]*(len(p)-1)+response))
        return result
    return [encode(words,True),encode(explanations,True),encode(glossary),encode(general)]


def situations(tok):
    rows = []
    history = [("What is a bat?", "A bat is a flying mammal.")]
    for line in (DATA / "situation-examples.txt").read_text().splitlines():
        *phrases, answer = line.split("|")
        response = tok.encode(answer).ids + [tok.token_to_id("<end>")]
        for phrase in phrases:
            for template in ("I'm {}", "i am {} right now", "Today I'm {}.", "I'm currently {}", "hey, i'm {}", "{} at the moment"):
                for turns in ([], history):
                    prompt = context_ids(tok, template.format(phrase), turns, 128-len(response))
                    rows.append((prompt + response[:-1], [-100]*(len(prompt)-1) + response))
    return rows


def activities(tok, filename="activity-examples.txt"):
    rows = []
    histories = [[], [("hi my name is Mira", "Hi, Mira! How can I help?")],
                 [("What is a banana?", "A banana is a fruit.")]]
    for line in (DATA / filename).read_text().splitlines():
        *verbs, objects, answer = line.split("|")
        target = tok.encode(answer).ids + [tok.token_to_id("<end>")]
        for verb in verbs:
            for obj in objects.split(","):
                for pattern in ("i am {}", "I'm {}.", "Today I'm {}", "Right now I am {}", "just {}"):
                    message = pattern.format(f"{verb} {obj}")
                    if filename == "game-examples.txt" and message == "i am playing cricket":
                        continue
                    for history in histories:
                        prefix = context_ids(tok, message, history, 128 - len(target))
                        rows.append((prefix + target[:-1], [-100]*(len(prefix)-1) + target))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--variants", action="store_true")
    parser.add_argument("--situations", action="store_true")
    parser.add_argument("--activities", action="store_true")
    parser.add_argument("--games", action="store_true")
    args=parser.parse_args()
    if args.games:
        args.activities = True
    if args.activities:
        args.situations = True
    runs = ROOT / "run"
    if args.games:
        src, dest = runs / "activities-150m", runs / "games-150m"
        weights = (0.10,0.09,0.03,0.03,0.12,0.20,0.43)
    elif args.activities:
        src, dest = runs / "situations-150m", runs / "activities-150m"
        weights = (0.19,0.12,0.035,0.025,0.18,0.45)
    elif args.situations:
        src, dest = DEST, runs / "situations-150m"
        weights = (0.13,0.15,0.045,0.025,0.65)
    else:
        src, dest = runs / "upgrade-150m", DEST
        weights = (0.35,0.40,0.15,0.10) if args.variants else (0.50,0.15,0.25,0.10)
    dest.mkdir(exist_ok=True)
    ckpt=dest/"chat.pt"
    if ckpt.exists() and not args.resume:
        parser.error("Checkpoint exists; use --resume")
    token_bytes=(src/"tokenizer.json").read_bytes()
    signature=hashlib.sha256(token_bytes).hexdigest()
    (dest/"tokenizer.json").write_bytes(token_bytes)
    tok=Tokenizer.from_file(str(dest/"tokenizer.json"))
    state=torch.load(ckpt if args.resume else src/"chat.pt",mmap=True,map_location="cpu",weights_only=True)
    if state["tokenizer"]!=signature:
        raise ValueError("Tokenizer mismatch")
    torch.set_num_threads(4)
    torch.manual_seed(72)
    rng=random.Random(72)
    net=GPT(Config(**state["cfg"])).cuda()
    net.load_state_dict(state["model"])
    opt=torch.optim.AdamW(net.parameters(),lr=0.0001,fused=True)
    start=0
    if args.resume:
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        start=state["step"]
    del state
    sets=groups(tok,args.variants)
    if args.situations:
        sets.append(situations(tok))
    if args.activities:
        sets.append(activities(tok))
    if args.games:
        sets.append(activities(tok, "game-examples.txt"))
    print("Examples per group:",[len(s) for s in sets],flush=True)
    started=time.monotonic()
    for step in range(start+1,args.steps+1):
        replay_weights = (0.08,0.08,0.02,0.02,0.10,0.45,0.25) if args.games and step > 420 else weights
        group=rng.choices(sets,weights=replay_weights)[0]
        x,y=batch(group,"chat",rng,args.batch,128,"cuda")
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            value=loss(net,x,y)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
        for g in opt.param_groups:
            g["lr"]=0.00012*min(step/40,1)*(0.25+0.75*(1+math.cos(math.pi*step/args.steps))/2)
        opt.step()
        if step%100==0 or step==1:
            print(step,round(value.item(),3),round(time.monotonic()-started,1),flush=True)
        if step%500==0 or step==args.steps:
            tmp=ckpt.with_suffix(".tmp")
            torch.save(dict(cfg=asdict(net.cfg),model=net.state_dict(),optimizer=opt.state_dict(),
                            tokenizer=signature,step=step,rng=rng.getstate()),tmp)
            tmp.replace(ckpt)


if __name__=="__main__":
    main()

