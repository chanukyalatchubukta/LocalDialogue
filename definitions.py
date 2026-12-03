"""Look up direct noun-definition questions in the bundled WordNet 3.0 glossary."""
from functools import lru_cache
import json
from pathlib import Path
import re


@lru_cache(maxsize=1)
def nouns():
    path = Path(__file__).parent / "data/wordnet/nouns.json"
    return json.loads(path.read_text(encoding="utf8"))


def lookup(prompt):
    question = " ".join(prompt.casefold().replace("’", "'").split()).rstrip(" ?!.")
    for pattern in (r"(?:what is|what's|define|give me a definition of) (.+)",
                    r"what does (.+) mean"):
        match = re.fullmatch(pattern, question)
        if match:
            term = re.sub(r"^(?:a|an|the) ", "", match[1]).strip("\"'“”")
            definition = nouns().get(term)
            if definition:
                return definition[:1].upper() + definition[1:].rstrip(".") + "."
    return None
