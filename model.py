import math

import torch
import torch.nn as nn


class Embeddings(nn.Module):
    def __init__(self, vocab_size: int, context_size: int, d_model: int, dropout: float, pad_id: int) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(context_size, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        return self.dropout(x)

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)


    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, seq_len, d_model = x.shape

        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split_heads(t):
            return t.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask[:, None, None, :], torch.finfo(scores.dtype).min)

        weights = self.dropout(scores.softmax(dim=-1))
        context = weights @ v

        context = context.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
        return self.out(context)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attention(self.norm1(x), mask))
        x = x + self.dropout(self.feed_forward(self.norm2(x)))
        return x


class SentimentTransformer(nn.Module):
    def __init__(self, vocab_size: int, context_size: int, d_model: int, num_heads: int,
                 num_layers: int, d_ff: int, dropout: float, pad_id: int, num_classes: int = 2) -> None:
        super().__init__()
        self.embeddings = Embeddings(vocab_size, context_size, d_model, dropout, pad_id)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(input_ids)
        for layer in self.layers:
            x = layer(x, mask)
        x = self.final_norm(x)
        cls_vector = x[:, 0, :]
        return self.classifier(cls_vector)


def build_model(config, vocab_size: int, pad_id: int) -> SentimentTransformer:
    return SentimentTransformer(
        vocab_size=vocab_size,
        context_size=config["context_size"],
        d_model=config["d_model"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        d_ff=config["d_ff"],
        dropout=config["dropout"],
        pad_id=pad_id,
    )

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    from config import get_config
    from data import get_dataloaders

    config = get_config()
    train_loader, _, _, tokenizer = get_dataloaders(config)
    model = build_model(config, tokenizer.get_vocab_size(), tokenizer.token_to_id("[PAD]"))

    total = count_parameters(model)
    embedding = model.embeddings.token_embedding.weight.numel()
    print(f"Parameters: {total:,} (token embedding table: {embedding:,} = {embedding / total:.0%})")

    batch = next(iter(train_loader))
    model.eval()
    with torch.no_grad():
        logits = model(batch["input_ids"], batch["mask"])
    print(f"Logits shape: {tuple(logits.shape)}")
    print(f"First 4 rows:\n{logits[:4]}")
    print(f"Predicted classes: {logits.argmax(dim=-1).tolist()[:16]}")

    ids, m = batch["input_ids"][:1], batch["mask"][:1]
    n = int(m.sum())
    short = model(ids[:, :n], m[:, :n])
    print(f"Padding ignored: {torch.allclose(short, logits[:1], atol=1e-5)}")