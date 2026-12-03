"""Fixed probes for the 150M everyday training run. No lookup or name helper is used."""
import json
import re
import torch
from corpus import ROOT
from dialogue import context_ids
from inference import Session

KNOWN = [
    ("what is an apple?", "fruit"),
    ("If someone mentions an apple, what are they talking about?", "fruit"),
    ("What do people mean by a refrigerator?", "food.*(cold|cool)|cold.*food"),
    ("Could you describe a compass to a beginner?", "direction|north"),
    ("What's a bicycle used for?", "wheel|pedal|ride|transport"),
    ("In plain English, what is evaporation?", "gas|vapou?r"),
    ("Could you tell a child what a telescope does?", "distant|faraway|far away"),
    ("What kind of animal is a whale?", "mammal"),
    ("Give me a short definition of a fraction.", "ratio|part of|parts of"),
    ("How would you describe a seed?", "plant|germinat"),
    ("What does a Python for loop actually do?", "each item|iterate|repeat"),
    ("How would you explain a desert to me?", "dry|little (rain|precipitation)"),
]
WHY = [
    ("Why can I see a flash before I hear the thunder?", "light.*faster.*sound|sound.*slower.*light"),
    ("What makes a dropped ball move toward the ground?", "gravity|gravitational"),
    ("How come a puddle dries up?", "evaporat"),
    ("Why is the far side of Earth dark while it's daytime here?", "rotat|facing away|faces away"),
    ("Where do droplets on the outside of a cold cup come from?", "condens|vapou?r"),
    ("How do I work out the mean of a set of numbers?", "divide|dividing"),
]
UNSEEN = [
    ("What is a pear?", "fruit"),("Tell me what a lemon is.", "fruit|citrus"),
    ("What is a kiwi fruit?", "berry|brown|green flesh"),
    ("What does a stapler do?", "paper|staples"),
    ("Is a dolphin a fish or a mammal?", "mammal"),
    ("Why would someone wear a scarf?", "neck|warm"),("Describe a cactus.", "spines|desert|succulent"),
    ("What sort of animal is a lizard?", "reptile"),("What do you use a toaster for?", "bread|toast bread"),
    ("What is an igloo made of?", "snow"),
]
FRESH = [
    ("A cup of iced tea sits on the counter. Why does its outside get wet?", "condens|water vapou?r"),
    ("When you open your hand, why doesn't the marble stay in the air?", "gravity|gravitational"),
    ("Do fish have to take oxygen from the water, and how?", "gills"),
    ("My square garden is actually a rectangle. What should I multiply to get its area?", "length.*width|width.*length"),
    ("In a thunderstorm I notice the light ahead of the sound. Why is there a gap?", "light.*faster.*sound|sound.*slower"),
    ("Can you explain how the moon can shine at night?", "reflect.*sun"),
]


@torch.inference_mode()
def check(run):
    session=Session(run,"chat")
    results={}
    for label, probes in [("new_wording",KNOWN),("explanations",WHY),("held_out_terms",UNSEEN),
                          ("topic_switch",[KNOWN[0],KNOWN[7],KNOWN[9]]),("fresh_explanations",FRESH)]:
        history=[("hello my name is chanu","Hi, chanu! How can I help?")] if label=="topic_switch" else []
        rows=[]
        for q,pattern in probes:
            p=context_ids(session.tok,q,history,session.model.cfg.context)
            ids=torch.tensor([p],device=session.device)
            out=session.model.generate(ids,64,0,session.tok.token_to_id("<end>"),stop_loops=True)
            reply=session.tok.decode(out[0,len(p):].tolist())
            rows.append(dict(question=q,answer=reply,fact_match=bool(re.search(pattern,reply,re.I))))
        results[label]=dict(matched=sum(r["fact_match"] for r in rows),total=len(rows),replies=rows)
    return results


if __name__=="__main__":
    dest=ROOT/"run/everyday-150m"
    report={}
    for label,run in [("before",ROOT/"run/upgrade-150m"),("after",dest)]:
        report[label]=check(run)
        print(label,{k:v["matched"] for k,v in report[label].items()},flush=True)
    (dest/"evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf8")
