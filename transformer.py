"""A Transformer encoder from scratch, trained to sort digit sequences, with attention maps.

Each output position i must predict the i-th smallest input digit, so the model has to
learn, through attention alone, where the right digit sits in the input.

    python transformer.py --steps 3000          # train, report accuracy, save attention plots
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.h, self.dk = n_heads, d_model // n_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)

    def forward(self, x, causal: bool = False):
        B, T, D = x.shape
        split = lambda t: t.view(B, T, self.h, self.dk).transpose(1, 2)  # noqa: E731
        q, k, v = split(self.wq(x)), split(self.wk(x)), split(self.wv(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)
        if causal:
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            scores = scores.masked_fill(~mask, float("-inf"))
        attn = scores.softmax(-1)  # (B, heads, T, T)
        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        return self.wo(out), attn


class EncoderLayer(nn.Module):
    """Post-norm layer as in "Attention Is All You Need"."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.attn = SelfAttention(d_model, n_heads)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, causal=False):
        a, attn = self.attn(x, causal)
        x = self.n1(x + self.drop(a))
        x = self.n2(x + self.drop(self.ff(x)))
        return x, attn


def sinusoidal_positions(T: int, d: int) -> torch.Tensor:
    pos = torch.arange(T).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class Encoder(nn.Module):
    def __init__(self, vocab, seq_len, d_model=64, n_heads=4, n_layers=2, d_ff=128, n_out=None):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.register_buffer("pe", sinusoidal_positions(seq_len, d_model), persistent=False)
        self.layers = nn.ModuleList(EncoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers))
        self.out = nn.Linear(d_model, n_out or vocab)

    def forward(self, x):
        h = self.emb(x) + self.pe[: x.size(1)]
        maps = []
        for layer in self.layers:
            h, attn = layer(h)
            maps.append(attn)
        return self.out(h), maps


def make_batch(n, seq_len=10, n_digits=10, generator=None):
    x = torch.randint(0, n_digits, (n, seq_len), generator=generator)
    return x, x.sort(dim=1).values


def save_attention(maps, tokens, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L, H = len(maps), maps[0].shape[1]
    fig, axes = plt.subplots(L, H, figsize=(2.6 * H, 2.6 * L), squeeze=False)
    labels = [str(t) for t in tokens]
    for l in range(L):
        for h in range(H):
            ax = axes[l][h]
            ax.imshow(maps[l][0, h].detach().cpu(), cmap="viridis", vmin=0, vmax=1)
            ax.set_xticks(range(len(labels)), labels, fontsize=7)
            ax.set_yticks(range(len(labels)), labels, fontsize=7)
            ax.set_title(f"layer {l} head {h}", fontsize=8)
    fig.suptitle("query (row) attends to key (column)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seq_len", type=int, default=10)
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    torch.manual_seed(0)
    model = Encoder(vocab=10, seq_len=a.seq_len)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(a.steps + 1):
        x, y = make_batch(128, a.seq_len)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 10), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(f"step {step:5d} loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        x, y = make_batch(2000, a.seq_len, generator=torch.Generator().manual_seed(123))
        pred = model(x)[0].argmax(-1)
        print(f"token accuracy {(pred == y).float().mean():.4f} | "
              f"sequence accuracy {(pred == y).all(1).float().mean():.4f}")
        Path(a.out).mkdir(exist_ok=True)
        sample = x[:1]
        save_attention(model(sample)[1], sample[0].tolist(), Path(a.out) / "attention_sorting.png")
        print("saved attention map to", a.out)


if __name__ == "__main__":
    main()
