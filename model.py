from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    vocab: int
    width: int = 384
    heads: int = 6
    layers: int = 6
    context: int = 128
    rotary: bool = True


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        head_dim = cfg.width // cfg.heads
        if cfg.rotary:
            rates = 10000 ** (-torch.arange(0, head_dim, 2).float() / head_dim)
            angles = torch.outer(torch.arange(cfg.context), rates)
            self.register_buffer("cos", angles.cos(), persistent=False)
            self.register_buffer("sin", angles.sin(), persistent=False)
        self.norm1 = nn.LayerNorm(cfg.width)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        self.ff = nn.Sequential(nn.Linear(cfg.width, 4 * cfg.width), nn.GELU(),
                                nn.Linear(4 * cfg.width, cfg.width))

    def rotate(self, x):
        even, odd = x[..., ::2], x[..., 1::2]
        cos = self.cos[:x.size(-2)].to(x.dtype)
        sin = self.sin[:x.size(-2)].to(x.dtype)
        return torch.stack((even*cos - odd*sin, even*sin + odd*cos), -1).flatten(-2)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if hasattr(self, "cos"):
            q, k = self.rotate(q), self.rotate(k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.width)
        self.position = None if cfg.rotary else nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.Sequential(*(Block(cfg) for _ in range(cfg.layers)))
        self.norm = nn.LayerNorm(cfg.width)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.02)

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        h = self.embed(ids)
        if self.position is not None:
            h = h + self.position(positions)
        h = self.blocks(h)
        return F.linear(self.norm(h), self.embed.weight)

    @torch.inference_mode()
    def generate(self, ids, limit, temperature=0, stop=None, stop_loops=False):
        generated = []
        for _ in range(limit):
            scores = self(ids[:, -self.cfg.context:])[:, -1]
            if temperature:
                values, indices = scores.topk(min(40, scores.size(-1)))
                choice = (values / temperature).softmax(-1).multinomial(1)
                token = indices.gather(-1, choice)
            else:
                token = scores.argmax(-1, keepdim=True)
            ids = torch.cat([ids, token], dim=1)
            if stop is not None and token.item() == stop:
                break
            if stop_loops:
                generated.append(token.item())
                for size in range(3, len(generated)//3 + 1):
                    if generated[-size:] == generated[-2*size:-size] == generated[-3*size:-2*size]:
                        return ids[:, :-2*size]
        return ids
