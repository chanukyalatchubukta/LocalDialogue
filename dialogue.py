"""Role-tagged conversation examples and the context builder used at inference."""
import random
import re
import pyarrow.parquet as pq
from corpus import DATA, prompt_ids


def context_ids(tok, prompt, history, budget):
    current = prompt_ids(tok, prompt)
    if len(current) > budget:
        raise ValueError(f"Message is too long for the {budget}-token input budget")
    for question, reply in reversed(history):
        turn = prompt_ids(tok, question) + tok.encode(reply).ids + [tok.token_to_id("<end>")]
        if len(turn) + len(current) > budget:
            break
        current = turn + current
    return current


def training_examples(tok, width, split, smalltalk=False):
    rows = []
    def add(prompt, answer, history):
        ids = tok.encode(answer).ids + [tok.token_to_id("<end>")]
        if len(ids) > 80 or len(prompt_ids(tok, prompt)) + len(ids) > width:
            return
        context = context_ids(tok, prompt, history, width-len(ids))
        rows.append((context + ids[:-1], [-100]*(len(context)-1) + ids))

    dialogues = pq.read_table(DATA.parent / f"everyday-{split}.parquet", columns=["messages"])
    for messages in dialogues["messages"].to_pylist():
        history = []
        for question, answer in zip(messages[::2], messages[1::2]):
            if question["role"] == "user" and answer["role"] == "assistant":
                q, a = question["content"], answer["content"]
                add(q, a, history)
                history.append((q, a))
    if split == "train":
        rng = random.Random(21)
        names = sorted(set(re.findall(r"\b[A-Z][a-z]{2,9}\b", DATA.read_text(encoding="utf8"))))
        for _ in range(4000):
            name = rng.choice(names)
            q = rng.choice(["Hi, I'm {}.", "Hey, my name is {}.", "Call me {}.", "Hello! I'm {}."]).format(name)
            a = f"Hi, {name}! How can I help?"
            add(q, a, [])
            add(rng.choice(["What is my name?", "What should you call me?", "Do you remember my name?"]),
                f"Your name is {name}.", [(q, a)])
        if smalltalk:
            greetings = ["hi", "hello", "hey", "hey there", "hiya", "good morning", "good evening", "hi there"]
            questions = ["how are you", "how are you doing", "how's it going", "what's up", "are you around", "can we talk"]
            for _ in range(3200):
                greeting = rng.choice(greetings)
                if rng.random() < 0.7:
                    greeting += rng.choice([", ", "! ", " "]) + rng.choice(questions)
                if rng.random() < 0.5:
                    greeting = greeting.capitalize()
                add(greeting + rng.choice(["", "!", "?", "."]), "Hi! I'm here. What's on your mind?", [])
    return rows
