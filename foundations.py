"""Run the small experiments that lead into the Transformer."""
import math
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F


def main():
    torch.manual_seed(5)
    x = torch.linspace(-2, 2, 128).reshape(-1, 1)
    for label, model, target in [("linear", nn.Linear(1, 1), 3*x-2),
                                  ("network", nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1)), x.square())]:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.04)
        for step in range(200):
            loss = F.mse_loss(model(x), target)
            optimizer.zero_grad()
            loss.backward()
            if step == 0:
                print(label, "first gradient", next(model.parameters()).grad.norm().item())
            optimizer.step()
        print(label, "final MSE", loss.item())
    sentence = "a rose is a rose in spring "
    counts = Counter(zip(sentence, sentence[1:]))
    sequence = "a"
    for _ in range(40):
        sequence += max((b for a,b in counts if a == sequence[-1]),
                        key=lambda b: counts[(sequence[-1], b)])
    print("Character bigram:", sequence)
    q, k, v = torch.randn(3, 2, 4, 8, 16)
    mask = torch.ones(8, 8, dtype=torch.bool).tril()
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    manual = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v
    torch.testing.assert_close(manual, F.scaled_dot_product_attention(q,k,v,is_causal=True))
    print("Causal attention agrees with PyTorch for shape", tuple(manual.shape))


if __name__ == "__main__":
    main()
