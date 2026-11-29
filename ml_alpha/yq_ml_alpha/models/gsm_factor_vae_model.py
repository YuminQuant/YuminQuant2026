"""DBZQ GSM–FactorVAE with full-section risk attention and a label-free prior."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.features.gsm_alpha import GSM_COLUMNS
from yq_ml_alpha.features.gsm_risk import GsmRiskProvider
from yq_ml_alpha.features.neutralization import apply_rust_neutralization
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel, full_date_ic_loss
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


GSM_WIDTH = 2 * len(GSM_COLUMNS)
RISK_WIDTH = 9


def _params(raw):
    params = dict(raw, sequence_length=1)
    for key in ('width', 'num_portfolios', 'num_factors', 'batch_size', 'query_block_size',
                'pair_block_size', 'epochs', 'patience'):
        if type(params[key]) is not int or params[key] < 1:
            raise ValueError(f'GSM FactorVAE {key} must be a positive integer')
    for key in ('lr', 'eps', 'grad_clip', 'min_std', 'negative_slope', 'rank_weight', 'kl_weight'):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f'GSM FactorVAE {key} must be finite and positive')
    if type(params['gradient_checkpointing']) is not bool:
        raise ValueError('GSM FactorVAE gradient_checkpointing must be boolean')
    return params


def _ranking_hinge(torch, score, target, block_size):
    """Exact all-pairs hinge with its score gradient, without retaining pair matrices."""
    with torch.no_grad():
        total = score.new_zeros(())
        gradients = []
        for t, p in zip(target.split(block_size), score.split(block_size)):
            delta = t[:, None] - target
            product = delta * (p[:, None] - score)
            wrong = product < 0
            total -= product.masked_fill(~wrong, 0).sum()
            gradients.append(-2 * delta.masked_fill(~wrong, 0).sum(dim=1))
        count = score.numel() ** 2
        gradient = torch.cat(gradients) / count
    # Each discordant pair contributes to both endpoints. The zero-valued term
    # supplies the exact first derivative of the doubly counted report objective.
    return total / count + ((score - score.detach()) * gradient).sum()


def _network(torch, nn, params):
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint

    width = params['width']
    factors = params['num_factors']
    portfolios = params['num_portfolios']

    def stock_messages(query, key, value):
        logits = F.leaky_relu((query @ key.T) / RISK_WIDTH ** 0.5, params['negative_slope'])
        return logits.softmax(dim=1) @ value

    class FactorVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.extract = nn.Sequential(nn.Linear(GSM_WIDTH, width), nn.LayerNorm(width), nn.GELU())
            self.mix = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
            self.stock_query = nn.Linear(RISK_WIDTH, RISK_WIDTH)
            self.stock_key = nn.Linear(RISK_WIDTH, RISK_WIDTH)
            self.portfolio = nn.Linear(width, portfolios)
            self.posterior_params = nn.Linear(portfolios, 2 * factors)
            self.factor_queries = nn.Parameter(torch.empty(factors, width))
            nn.init.normal_(self.factor_queries, std=width ** -0.5)
            self.factor_key = nn.Linear(width, width)
            self.factor_value = nn.Linear(width, width)
            self.prior_params = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2))
            self.alpha = nn.Linear(width, 1)
            self.beta = nn.Linear(width, factors)

        def encode(self, values):
            gsm, risk = values.split((GSM_WIDTH, RISK_WIDTH), dim=1)
            value = torch.cat([self.extract(block) for block in gsm.split(params['batch_size'])])
            value = value + self.mix(value)
            query, key = self.stock_query(risk), self.stock_key(risk)
            recompute = self.training and params['gradient_checkpointing']
            messages = [checkpoint(stock_messages, block, key, value, use_reentrant=False)
                        if recompute else stock_messages(block, key, value)
                        for block in query.split(params['query_block_size'])]
            return value + torch.cat(messages)

        def gaussian(self, mean, scale):
            return mean, F.softplus(scale) + params['min_std']

        def prior(self, encoded):
            weights = ((self.factor_queries @ self.factor_key(encoded).T) / width ** 0.5).softmax(dim=1)
            mean, scale = self.prior_params(weights @ self.factor_value(encoded)).unbind(dim=1)
            return self.gaussian(mean, scale)

        def posterior(self, observed, target):
            returns = self.portfolio(observed).softmax(dim=0).T @ target
            return self.gaussian(*self.posterior_params(returns).chunk(2))

        def decode(self, encoded, factors):
            return self.alpha(encoded).squeeze(1) + self.beta(encoded) @ factors

        def forward(self, values):
            encoded = self.encode(values)
            return self.decode(encoded, self.prior(encoded)[0])

        def training_loss(self, values, indices, target, weight):
            encoded = self.encode(values)
            observed = encoded.index_select(0, indices)
            prior_mean, prior_sd = self.prior(encoded)
            post_mean, post_sd = self.posterior(observed, target)
            reconstruction = self.decode(observed, post_mean + post_sd * torch.randn_like(post_sd))
            mse = (weight * (reconstruction - target).square()).mean()
            rank = _ranking_hinge(torch, reconstruction, target, params['pair_block_size'])
            kl = (torch.log(prior_sd / post_sd) + 0.5 * ((post_sd / prior_sd).square()
                  + ((post_mean - prior_mean) / prior_sd).square() - 1)).sum()
            return mse + params['rank_weight'] * rank + params['kl_weight'] * kl, mse, rank, kl

    return FactorVAE()


class GsmFactorVAEModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if config.features.type != 'gsm_risk' or config.features.columns != '__all__':
            raise ValueError('GSM FactorVAE requires the dual GSM and Barra inputs')
        _params(config.model.params)
        return GsmRiskProvider(config)

    def _values(self, source, date, frame):
        daily = source.day(date)
        if not np.array_equal(daily.index.to_numpy(copy=False), frame.ts_code.to_numpy(copy=False)):
            raise ValueError(f'GSM FactorVAE requires the full ordered cross-section on {date}')
        return daily.to_numpy(copy=False)

    def _scores(self, torch, bundle, date, frame, device, *, training):
        values = self._values(self._source(bundle), date, frame)
        return self.model(torch.from_numpy(values).to(device))

    def _sections(self, torch, bundle, label):
        source = self._source(bundle)
        residual = apply_rust_neutralization(bundle.frame, bundle.frame[label], self.params['label_neutralize'])
        sections = []
        for date, indices in bundle.frame.groupby('trade_date', sort=True).indices.items():
            y = residual.iloc[indices].to_numpy(dtype=np.float64, na_value=np.nan)
            valid = np.flatnonzero(np.isfinite(y))
            if len(valid) < 2:
                continue
            target = y[valid]
            std = target.std()
            if std <= self.params['eps']:
                continue
            values = self._values(source, date, bundle.frame.iloc[indices])
            ranks = pd.Series(target, copy=False).rank(method='average').to_numpy()
            weights = np.square((ranks - ranks.mean()) / ranks.std())
            arrays = values, valid, ((target - target.mean()) / std).astype(np.float32), weights.astype(np.float32)
            sections.append(tuple(map(torch.from_numpy, arrays)))
        if not sections:
            raise ValueError('GSM FactorVAE split has no usable neutralized sections')
        return sections

    def _training_epoch(self, torch, sections, device, optimizer):
        self.model.train()
        totals = torch.zeros(4, device=device)
        for section in sections:
            optimizer.zero_grad(set_to_none=True)
            losses = self.model.training_loss(*(part.to(device) for part in section))
            losses[0].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params['grad_clip'], error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack([loss.detach() for loss in losses])
        return (totals / len(sections)).tolist()

    def _validation_ic(self, torch, sections, device):
        self.model.eval()
        total = torch.zeros((), device=device)
        with torch.no_grad():
            for values, observed, target, _ in sections:
                score = self.model(values.to(device)).index_select(0, observed.to(device))
                total += 1 - full_date_ic_loss(score, target.to(device), self.params['eps'])
        return float(total / len(sections))

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        params = self.params = _params(context.model_params)
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        if (self.input_dim != GSM_WIDTH + RISK_WIDTH or context.model_search or train.frame.empty
                or valid.frame.empty or train.frame.trade_date.max() >= valid.frame.trade_date.min()):
            raise ValueError('GSM FactorVAE requires fixed parameters and chronological nonempty splits')
        started = perf_counter()
        training = self._sections(torch, train, context.label_column)
        validation = self._sections(torch, valid, context.label_column)
        print(f'gsm-factor-vae prepared train_dates={len(training)} valid_dates={len(validation)} '
              f'elapsed_s={perf_counter() - started:.2f}', flush=True)
        _set_seed(torch, params['seed'])
        device = _device(torch, params['device'])
        self.model = _network(torch, nn, params).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=params['lr'])
        log = _diagnostics(context)['print_epoch']
        best, stale, best_epoch, state = -np.inf, 0, 0, None
        self.loss_history = []
        for epoch in range(1, params['epochs'] + 1):
            order = np.random.default_rng(params['seed'] + epoch).permutation(len(training))
            loss, mse, rank, kl = self._training_epoch(torch, [training[i] for i in order], device, optimizer)
            ic = self._validation_ic(torch, validation, device)
            if not np.isfinite([loss, mse, rank, kl, ic]).all():
                raise ValueError(f'nonfinite GSM FactorVAE metric at epoch {epoch}')
            improved = ic > best
            if improved:
                best, stale, best_epoch, state = ic, 0, epoch, _cpu_state_dict(self.model)
            else:
                stale += 1
            self.loss_history.append(dict(window_id=context.artifact_dir.name, epoch=epoch, train_loss=loss,
                train_weighted_mse=mse, train_rank_hinge=rank, train_kl=kl, valid_ic=ic,
                is_best=improved, stale_epochs=stale, elapsed_seconds=perf_counter() - started))
            if log:
                print(f'gsm-factor-vae epoch={epoch} loss={loss:.6g} mse={mse:.6g} rank={rank:.6g} '
                      f'kl={kl:.6g} valid_ic={ic:.6g} stale={stale}/{params["patience"]}', flush=True)
            if stale >= params['patience']:
                break
        self.model.load_state_dict(state)
        self.model.to('cpu').eval()
        self.model_info = dict(window_id=context.artifact_dir.name, params=params, best_epoch=best_epoch,
                               best_valid_ic=best, train_dates=len(training), valid_dates=len(validation))

    def predict_bundle(self, bundle, context):
        score = super().predict_bundle(bundle, context)
        for indices in bundle.frame.groupby('trade_date', sort=False).indices.values():
            values = score.iloc[indices].to_numpy(dtype=np.float64, copy=True)
            score.iloc[indices] = zscore_observed(values[:, None], mad5=True, fill_value=np.nan)[:, 0]
        return apply_rust_neutralization(bundle.frame, score, self.params['output_neutralize'])

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind='gsm_factor_vae', version=1, params=self.params,
            feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
            model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location='cpu')
        if saved.get('kind') != 'gsm_factor_vae' or saved.get('version') != 1:
            raise ValueError('unsupported GSM FactorVAE checkpoint')
        model = cls()
        model.params = _params(saved['params'])
        model.feature_columns = list(saved['feature_columns'])
        model.input_dim = len(model.feature_columns)
        model.model = _network(torch, nn, model.params)
        model.model.load_state_dict(saved['state_dict'])
        model.model.eval()
        model.model_info, model.loss_history = saved['model_info'], saved['loss_history']
        return model
