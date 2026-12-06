"""GSZQ behavior pretraining and conditional alpha/beta return decomposition."""
from __future__ import annotations

from yq_ml_alpha.features.price_fingerprint import PUREALPHA_MINUTE_CHANNELS
from yq_ml_alpha.models.price_fingerprint_training import FingerprintAlphaModel, fingerprint_encoder


def _zscore(x, eps):
    center = x - x.mean(dim=0, keepdim=True)
    return center / (center.square().mean(dim=0, keepdim=True) + eps).sqrt()


class PriceFingerprintPureAlpha(FingerprintAlphaModel):
    behavior = True

    def build_encoder(self, torch, nn):
        return fingerprint_encoder(torch, nn, self.params, PUREALPHA_MINUTE_CHANNELS, cls_token=True)

    def build_pretraining(self, torch, nn):
        params = self.params
        encoder = self.build_encoder(torch, nn)
        width, room = params["encoder_width"], params["room_width"]
        activity_low, activity_high = params["activity_thresholds"]

        class Pretrain(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = encoder
                self.rooms = nn.ModuleList(nn.Linear(width, room) for _ in range(3))
                self.activity = nn.Linear(room, 2)
                self.persistence = nn.Linear(room, 3)
                self.volatility = nn.Linear(room, 3)

            def forward(self, x, observed, targets, generator):
                hidden, embedding = self.encoder(x, observed)
                activity, persist, volatility = (room(hidden).float() for room in self.rooms)
                next_amount, mean_activity, vol_class = targets
                valid = observed & next_amount.isfinite()
                params_y = self.activity(activity).float()
                average, raw_scale = params_y.unbind(dim=-1)
                scale = nn.functional.softplus(raw_scale) + 1e-4
                target = torch.where(valid, next_amount, 0)
                nll = scale.log() + 0.5 * ((target - average) / scale).square()
                next_loss = torch.where(valid, nll, 0).sum() / valid.sum().clamp_min(1)
                ratio = mean_activity.expm1()
                classes = (ratio >= activity_low).long() + (ratio > activity_high).long()
                persistent = observed & ratio.isfinite()
                volatile = observed & (vol_class >= 0)
                def classification(logits, labels, selected):
                    losses = nn.functional.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
                    return torch.where(selected, losses, 0).sum() / selected.sum().clamp_min(1)
                persist_loss = classification(self.persistence(persist), classes, persistent)
                vol_loss = classification(self.volatility(volatility), vol_class.long().clamp_min(0), volatile)

                def summary(values, mask):
                    count = mask.sum(dim=1)
                    return torch.where(mask, values, 0).sum(dim=1) / count.clamp_min(1), count > 0
                summaries = (summary(next_amount, valid), summary(mean_activity, persistent),
                             summary(vol_class.float(), volatile))
                behavior, available = (torch.stack(parts, dim=1) for parts in zip(*summaries))
                joint = available[:, None, :] & available[None, :, :]
                shared = joint.sum(dim=-1)
                squared = (behavior[:, None, :] - behavior[None, :, :]).square()
                distance = torch.where(joint, squared, 0).sum(dim=-1) * (len(summaries) / shared.clamp_min(1))
                target_similarity = torch.exp(-distance / params["behavior_bandwidth"])
                unit = nn.functional.normalize(embedding.float(), dim=1)
                errors = (unit @ unit.T - target_similarity).square()
                consistency = torch.where(shared > 0, errors, 0).sum() / (shared > 0).sum().clamp_min(1)
                rooms = [nn.functional.normalize(layer(embedding).float(), dim=1) for layer in self.rooms]
                orthogonal = sum((rooms[i] * rooms[j]).sum(dim=1).abs().mean()
                                 for i, j in ((0, 1), (0, 2), (1, 2))) / 3
                a, b, c = params["behavior_weights"]
                loss = (a * next_loss + b * persist_loss + c * vol_loss
                        + params["consistency_weight"] * consistency + params["orthogonal_weight"] * orthogonal)
                return loss, embedding.float()

        return Pretrain()

    def prepare_pretraining(self, task, blocks, fit_dates):
        # The behavior targets carry their own masks and scales.
        return None

    def prepare_encoder_update(self, torch, nn, encoder, previous, device):
        teacher = self.build_encoder(torch, nn)
        teacher.load_state_dict(previous)
        return teacher.to(device).eval().requires_grad_(False)

    def encoder_distillation(self, torch, embedding, reference):
        x = torch.nn.functional.normalize(embedding.float(), dim=1)
        y = torch.nn.functional.normalize(reference.float(), dim=1)
        logits = (x @ y.T).float() / self.params["distillation_temperature"]
        ids = torch.arange(len(x), device=x.device)
        return self.params["distillation_weight"] * torch.nn.functional.cross_entropy(logits, ids)

    def final_encoder_state(self, state, previous):
        if previous is None:
            return state
        share = self.params["previous_encoder_share"]
        fixed = {"projection", "positions"}
        return {key: old if key in fixed else old * share + state[key] * (1 - share)
                for key, old in previous.items()}

    def build_returns(self, nn):
        params = self.params
        hidden = params["return_hidden"]
        axes = params["beta_axes"]

        def head(outputs):
            return nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden // 2), nn.GELU(),
                                 nn.Linear(hidden // 2, outputs))

        class Returns(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(params["encoder_width"] + 6, hidden, batch_first=True)
                self.alpha, self.beta, self.weights = head(1), head(axes), head(axes)
                nn.init.xavier_uniform_(self.alpha[-1].weight, gain=params["alpha_init_gain"])
                nn.init.zeros_(self.alpha[-1].bias)

            def forward(self, x, *, training_heads=False):
                state = self.gru(x)[1][-1]
                alpha = self.alpha(state).flatten()
                if training_heads:
                    return alpha, self.beta(state), self.weights(state)
                return alpha

        return Returns()

    def return_loss(self, torch, x, y):
        heads = [self.model(part, training_heads=True) for part in x.split(self.params["batch_size"])]
        alpha, beta, logits = (torch.cat(values) for values in zip(*heads))
        weights = torch.softmax(logits, dim=0)
        common = (weights * y[:, None]).sum(dim=0)
        total = alpha + _zscore(beta, 1e-8).matmul(common) / self.params["beta_axes"] ** 0.5
        return (_zscore(total, 1e-8) - y).square().mean()
