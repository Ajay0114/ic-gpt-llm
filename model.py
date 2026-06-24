import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------
# Multi-Head Self-Attention
# -----------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, embed, heads, block_size):
        super().__init__()
        self.heads = heads
        self.head_dim = embed // heads
        assert embed % heads == 0

        self.query = nn.Linear(embed, embed)
        self.key = nn.Linear(embed, embed)
        self.value = nn.Linear(embed, embed)

        self.out = nn.Linear(embed, embed)

        # Causal mask (True = keep, False = block)
        mask = torch.tril(torch.ones(block_size, block_size)).bool()
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape

        q = self.query(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)

        att = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)

        # apply causal mask (now boolean)
        causal = self.mask[:T, :T]          # BOOL
        att = att.masked_fill(~causal, float("-inf"))

        att = torch.softmax(att, dim=-1)
        out = att @ v

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(out)


# -----------------------------
# Transformer Block
# -----------------------------
class TransformerBlock(nn.Module):
    def __init__(self, embed, heads, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed)
        self.ln2 = nn.LayerNorm(embed)

        self.attn = MultiHeadAttention(embed, heads, block_size)
        self.ff = nn.Sequential(
            nn.Linear(embed, 4 * embed),
            nn.ReLU(),
            nn.Linear(4 * embed, embed)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


# -----------------------------
# GPT Model
# -----------------------------
class GPT(nn.Module):
    def __init__(self, vocab, embed=512, heads=8, layers=6, block_size=256):
        super().__init__()
        self.block_size = block_size

        self.token_emb = nn.Embedding(vocab, embed)
        self.pos_emb = nn.Embedding(block_size, embed)

        self.layers = nn.ModuleList([
            TransformerBlock(embed, heads, block_size)
        for _ in range(layers)])

        self.ln_f = nn.LayerNorm(embed)
        self.head = nn.Linear(embed, vocab)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError("Sequence too long")

        pos = torch.arange(0, T, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)

        for layer in self.layers:
            x = layer(x)

        logits = self.head(self.ln_f(x))

        if targets is None:
            return logits, None

        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1)
        )
        return logits, loss
