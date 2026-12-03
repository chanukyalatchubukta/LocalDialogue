"""Recognize introductions and recall names from the current conversation."""
import re


def introduced_name(message):
    """Read an explicit standalone introduction, preserving the spelling the user typed."""
    word = r"[^\W\d_]+(?:[-'’][^\W\d_]+)*"
    match = re.fullmatch(
        rf"(?:(?:hello|hi|hey|actually)[\s,.!]+)?(?:(?:my\s+)?name\s+is|(?:please )?call me)\s+"
        rf"({word}(?:[ \t]+{word}){{0,3}})", message.strip().rstrip(" \t\r\n.!?…。！？"), re.I)
    if match and not set(match[1].casefold().split()).intersection(
        {"and", "but", "can", "because", "when", "please", "what", "why", "how"}
    ):
        return match[1]
    return None


def recall_name(prompt, history):
    """Use user messages as evidence when the user directly asks for their name."""
    question = prompt.lower().replace("’", "'").strip().rstrip("?.! ")
    if not re.fullmatch(r"(?:hey[, ]+)?(?:what(?: is|'s|s) my name|do you (?:know|remember) my name|can you remember my name)", question):
        return None
    for message, _ in reversed(history):
        name = introduced_name(message)
        if name:
            return f"Your name is {name}."
    if history:
        first = history[0][0].strip()
        if re.fullmatch(r"[^\W\d_][\w'’-]{0,39}", first) and first.casefold() not in {
            "hi", "hey", "hello", "thanks", "hola", "yo", "help", "ok", "okay", "hiya"
        }:
            return f'You wrote “{first}” earlier. Is that what you’d like me to call you?'
    return None
