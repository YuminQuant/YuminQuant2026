"""GSZQ price/reconstruction pretraining followed by a single-stream GRU."""
from __future__ import annotations

import numpy as np

from yq_ml_alpha.models.daily_sequence_model import full_date_ic_loss, soft_cross_section_rank
from yq_ml_alpha.models.price_fingerprint_training import FingerprintAlphaModel, fingerprint_encoder


class PriceFingerprintGRU(FingerprintAlphaModel):
    def build_encoder(self, torch, nn):
        return fingerprint_encoder(torch, nn, self.params, 6, cls_token=False)

    def build_pretraining(self, torch, nn):
        params = self.params
        encoder = self.build_encoder(torch, nn)

        class Pretrain(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = encoder
                width = params["encoder_width"]
                self.price = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))
                self.activity = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))
                self.register_buffer("center", torch.zeros(6))
                self.register_buffer("scale", torch.ones(6))

            def forward(self, x, observed, targets, generator):
                scaled = (x - self.center) / self.scale
                prices = x[:, :, :4]
                hidden, fingerprint = self.encoder(x, observed)
                adjacent = observed[:, :-1] & observed[:, 1:]
                adjacent[:, 119] = False
                price_error = (self.price(hidden[:, :-1]).float() - scaled[:, 1:, :4]).square()
                forward = (price_error.mean(dim=2) * adjacent).sum() / adjacent.sum().clamp_min(1)
                masked = observed & (torch.rand(observed.shape, device=x.device, generator=generator)
                                     < params["mask_probability"])
                activity = x[:, :, 4:].masked_fill(masked.unsqueeze(-1), 0)
                hidden, _ = self.encoder(torch.cat((prices, activity), dim=2), observed, causal=False)
                reconstruct = (self.activity(hidden).float() - scaled[:, :, 4:]).square()
                backward = (reconstruct.mean(dim=2) * masked).sum() / masked.sum().clamp_min(1)

                embedding = fingerprint.float()
                centered = embedding - embedding.mean(dim=0)
                spread = centered.square().mean(dim=0).add(1e-8).sqrt().mean()
                diversity = -(spread + 1e-8).log() * (spread < 0.1)
                unit = nn.functional.normalize(centered, dim=0)
                gram = unit.T @ unit
                identity = torch.eye(gram.size(0), device=x.device)
                orthogonal = (gram - identity).square().mean()
                unit = nn.functional.normalize(embedding, dim=1)
                count = len(embedding)
                similarity = (unit.sum(dim=0).square().sum() - unit.square().sum()) / (count * (count - 1))
                uniformity = similarity * (similarity > 0.5)
                loss = (params["price_weight"] * forward + params["activity_weight"] * backward
                        + params["diversity_weight"] * diversity + params["orthogonal_weight"] * orthogonal
                        + params["uniformity_weight"] * uniformity)
                return loss, embedding

        return Pretrain()

    def prepare_pretraining(self, task, blocks, fit_dates):
        count = 0
        total = np.zeros(6, dtype=np.float64)
        squares = np.zeros_like(total)
        for date in fit_dates:
            block = blocks[date]
            values = block.array()[block.observed]
            count += len(values)
            total += values.sum(axis=0, dtype=np.float64)
            squares += np.square(values).sum(axis=0, dtype=np.float64)
        if count < 2:
            raise ValueError("GSZQ price pretraining requires observed minutes")
        center = total / count
        variance = np.maximum(squares / count - center ** 2, self.params["variance_floor"])
        task.center.copy_(task.center.new_tensor(center))
        task.scale.copy_(task.scale.new_tensor(np.sqrt(variance)))

    def prepare_encoder_update(self, torch, nn, encoder, previous, device):
        for layer in encoder.layers.layers[:self.params["frozen_layers"]]:
            layer.requires_grad_(False)
        return None

    def final_encoder_state(self, state, previous):
        return state

    def build_returns(self, nn):
        params = self.params
        hidden = params["return_hidden"]

        class Returns(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(params["encoder_width"] + 6, hidden, num_layers=2, batch_first=True)
                self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                                          nn.Dropout(params["return_dropout"]), nn.Linear(hidden, 1))

            def forward(self, x):
                return self.head(self.gru(x)[1][-1]).flatten()

        return Returns()

    def return_loss(self, torch, x, y):
        rank = soft_cross_section_rank(torch, self._score(torch, x), self.params["rank_bins"],
                                      self.params["rank_scale"], 1e-8)
        return full_date_ic_loss(rank, y, 1e-8)
