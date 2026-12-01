"""Reusable cross-section attention and gated residual readout."""
from __future__ import annotations


def normalize_market_attention(params):
    for key in ("attention_heads", "market_tokens"):
        params[key] = int(params[key])
        if params[key] < 1:
            raise ValueError(f"{key} must be positive")
    if params["hidden_size"] % params["attention_heads"]:
        raise ValueError("hidden_size must be divisible by attention_heads")
    return params


def market_token_attention_type(nn):
    import torch

    class MarketTokenAttention(nn.Module):
        def __init__(self, width, heads, tokens):
            super().__init__()
            self.market_tokens = nn.Parameter(torch.empty(tokens, width))
            nn.init.normal_(self.market_tokens, std=width ** -0.5)
            self.market_attention = nn.MultiheadAttention(width, heads, batch_first=True)
            self.stock_attention = nn.MultiheadAttention(width, heads, batch_first=True)

        def forward(self, stocks):
            stocks = stocks.unsqueeze(0)
            market = self.market_attention(self.market_tokens.unsqueeze(0), stocks, stocks, need_weights=False)[0]
            return self.stock_attention(stocks, market, market, need_weights=False)[0].squeeze(0)

    return MarketTokenAttention


def gated_residual_readout_type(nn):
    class GatedResidualReadout(nn.Module):
        def __init__(self, width, expansion, factors):
            super().__init__()
            self.gate = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
            self.ffn = nn.Sequential(nn.Linear(width, width * expansion), nn.ReLU(), nn.Linear(width * expansion, width))
            self.norm = nn.BatchNorm1d(width)
            self.head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, factors))

        def forward(self, history, cross_section):
            mixed = history + self.gate(history).softmax(dim=-1) * cross_section
            features = self.norm(mixed + self.ffn(mixed))
            return self.head(features).mean(dim=-1)

    return GatedResidualReadout
