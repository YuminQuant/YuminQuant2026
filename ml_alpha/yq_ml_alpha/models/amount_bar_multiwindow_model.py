"""Two-scale gated decomposition of OHLCVA Logsig windows."""
from pathlib import Path
from time import perf_counter

import numpy as np

from yq_ml_alpha.features.amount_bar_multiwindow import AmountBarProvider, COLUMNS, SCALES, WIDTH, WINDOWS
from yq_ml_alpha.features.neutralization import apply_rust_neutralization
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel, full_date_ic_loss
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


def _params(raw):
    params = dict(raw, sequence_length=1)
    for key in ('hidden_size', 'batch_size', 'epochs', 'patience'):
        if type(params[key]) is not int or params[key] < 1:
            raise ValueError(f'amount-bar multiwindow {key} must be a positive integer')
    for key in ('temperature', 'similarity_weight', 'orthogonality_weight', 'lr', 'grad_clip', 'eps'):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f'amount-bar multiwindow {key} must be finite and positive')
    if not 0 <= params['dropout'] < 1:
        raise ValueError('amount-bar multiwindow dropout must be in [0, 1)')
    return params


def _network(torch, nn, params):
    from torch.nn import functional as F

    width = params['hidden_size']

    class ScaleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Linear(WIDTH, width)
            self.encoders = nn.ModuleList(nn.Sequential(nn.GELU(), nn.Dropout(params['dropout']),
                                           nn.Linear(width, width), nn.LayerNorm(width)) for _ in WINDOWS)
            self.mask = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
            self.output = nn.Linear((len(WINDOWS) + 1) * width, 1)
            self.register_buffer('pairs', torch.triu_indices(len(WINDOWS), len(WINDOWS), offset=1), persistent=False)

        def _block(self, x):
            embedded = self.embedding(x)
            encoded = torch.stack([encoder(embedded[:, i]) for i, encoder in enumerate(self.encoders)], dim=1)
            gate = torch.sigmoid(self.mask(encoded) / params['temperature'])
            return encoded * gate, encoded * (1.0 - gate)

        def _cosine_cost(self, values, center):
            a, b = self.pairs
            cosine = F.cosine_similarity(values[:, a], values[:, b], dim=-1, eps=params['eps'])
            return (cosine - center).square().mean(dim=1)

        def forward(self, x, *, regularize=False):
            scores, similar, orthogonal = [], [], []
            for block in x.split(params['batch_size']):
                shared, specific = self._block(block)
                scores.append(self.output(torch.cat((shared.mean(dim=1), specific.flatten(1)), dim=1)).squeeze(1))
                if regularize:
                    similar.append(self._cosine_cost(shared, 1.0))
                    orthogonal.append(self._cosine_cost(specific, 0.0))
            score = torch.cat(scores)
            if regularize:
                return score, torch.cat(similar).mean(), torch.cat(orthogonal).mean()
            return score

    return nn.ModuleDict({str(scale): ScaleModel() for scale in SCALES})


class AmountBarMultiwindowModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if (config.features.type != 'amount_bar_multiwindow' or config.features.columns != '__all__'
                or config.features.params['ram_dtype'] not in ('float16', 'float32')):
            raise ValueError('amount-bar multiwindow requires its two versioned Logsig scales')
        _params(config.model.params)
        return AmountBarProvider(config)

    def _inputs(self, bundle, date, frame):
        return self._source(bundle).inputs(date, frame.ts_code.to_numpy(copy=False))

    def _sections(self, torch, bundle, label):
        neutral = apply_rust_neutralization(bundle.frame, bundle.frame[label], self.params['label_neutralize'])
        sections = []
        for date, indices in bundle.frame.groupby('trade_date', sort=True).indices.items():
            raw = neutral.iloc[indices].to_numpy(dtype=np.float64, na_value=np.nan)
            rows = np.flatnonzero(np.isfinite(raw))
            if len(rows) < 2:
                continue
            target = raw[rows]
            std = target.std()
            if std <= self.params['eps']:
                continue
            matrices = self._inputs(bundle, date, bundle.frame.iloc[indices])
            sections.append((tuple(map(torch.from_numpy, matrices)), torch.from_numpy(rows),
                             torch.from_numpy(((target - target.mean()) / std).astype(np.float32))))
        if not sections:
            raise ValueError('amount-bar multiwindow split has no usable neutralized sections')
        return sections

    def _epoch(self, torch, sections, device, active, optimizers=None):
        training = optimizers is not None
        self.model.train(training)
        stats = {str(scale): torch.zeros(4 if training else 1, device=device) for scale in active}
        with torch.set_grad_enabled(training):
            for inputs, rows, target in sections:
                rows, target = rows.to(device), target.to(device)
                for scale, values in zip(SCALES, inputs):
                    if scale not in active:
                        continue
                    name = str(scale)
                    x = values.to(device=device, dtype=torch.float32)
                    if not training:
                        score = self.model[name](x).index_select(0, rows)
                        stats[name] += 1 - full_date_ic_loss(score, target, self.params['eps'])
                        continue
                    optimizers[name].zero_grad(set_to_none=True)
                    score, similar, specific = self.model[name](x, regularize=True)
                    ic_loss = full_date_ic_loss(score.index_select(0, rows), target, self.params['eps']) - 1
                    loss = ic_loss + self.params['similarity_weight'] * similar + self.params['orthogonality_weight'] * specific
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model[name].parameters(), self.params['grad_clip'], error_if_nonfinite=True)
                    optimizers[name].step()
                    stats[name] += torch.stack((loss.detach(), -ic_loss.detach(), similar.detach(), specific.detach()))
        return {name: (values / len(sections)).tolist() for name, values in stats.items()}

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        self.params = params = _params(context.model_params)
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        if (self.feature_columns != COLUMNS or context.model_search or train.frame.empty or valid.frame.empty
                or train.frame.trade_date.max() >= valid.frame.trade_date.min()):
            raise ValueError('amount-bar multiwindow requires both scales and chronological nonempty splits')
        started = perf_counter()
        training = self._sections(torch, train, context.label_column)
        validation = self._sections(torch, valid, context.label_column)
        print(f'amount-bar-multiwindow prepared train_dates={len(training)} valid_dates={len(validation)} '
              f'elapsed_s={perf_counter() - started:.2f}', flush=True)
        _set_seed(torch, params['seed'])
        device = _device(torch, params['device'])
        self.model = _network(torch, nn, params).to(device)
        optimizers = {name: torch.optim.Adam(model.parameters(), lr=params['lr']) for name, model in self.model.items()}
        best = {name: dict(valid_ic=-np.inf, stale=0, epoch=0) for name in self.model}
        saved = {}
        self.loss_history = []
        log = _diagnostics(context)['print_epoch']
        for epoch in range(1, params['epochs'] + 1):
            active = [scale for scale in SCALES if best[str(scale)]['stale'] < params['patience']]
            if not active:
                break
            order = np.random.default_rng(params['seed'] + epoch).permutation(len(training))
            metrics = self._epoch(torch, [training[i] for i in order], device, active, optimizers)
            checked = self._epoch(torch, validation, device, active)
            for name, (loss, train_ic, similarity, orthogonality) in metrics.items():
                valid_ic, = checked[name]
                if not np.isfinite([loss, train_ic, similarity, orthogonality, valid_ic]).all():
                    raise ValueError(f'nonfinite amount-bar multiwindow metric at epoch {epoch} scale {name}')
                info = best[name]
                improved = valid_ic > info['valid_ic']
                if improved:
                    info.update(valid_ic=valid_ic, stale=0, epoch=epoch)
                    saved[name] = _cpu_state_dict(self.model[name])
                else:
                    info['stale'] += 1
                self.loss_history.append(dict(window_id=context.artifact_dir.name, scale=int(name), epoch=epoch,
                    train_loss=loss, train_ic=train_ic, similarity_loss=similarity, orthogonality_loss=orthogonality,
                    valid_ic=valid_ic, is_best=improved, stale_epochs=info['stale'], elapsed_seconds=perf_counter() - started))
                if log:
                    print(f'amount-bar-multiwindow scale={name} epoch={epoch} train_ic={train_ic:.6g} '
                          f'valid_ic={valid_ic:.6g} similarity={similarity:.6g} orthogonality={orthogonality:.6g} '
                          f'stale={info["stale"]}/{params["patience"]}', flush=True)
        for name, state in saved.items():
            self.model[name].load_state_dict(state)
        self.model.to('cpu').eval()
        self.model_info = dict(window_id=context.artifact_dir.name, params=params, scales=best,
                               train_dates=len(training), valid_dates=len(validation))

    def _scores(self, torch, bundle, date, frame, device, *, training):
        matrices = self._inputs(bundle, date, frame)
        scores = torch.stack([self.model[str(scale)](torch.from_numpy(values).to(device=device, dtype=torch.float32))
                              for scale, values in zip(SCALES, matrices)], dim=1)
        centered = scores - scores.mean(dim=0)
        deviation = centered.square().mean(dim=0).clamp_min(self.params['eps']**2).sqrt()
        return (centered / deviation).mean(dim=1)

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind='amount_bar_multiwindow', version=1, params=self.params,
            feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
            model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location='cpu')
        if saved.get('kind') != 'amount_bar_multiwindow' or saved.get('version') != 1:
            raise ValueError('unsupported amount-bar multiwindow checkpoint')
        model = cls()
        model.params = _params(saved['params'])
        model.feature_columns = list(saved['feature_columns'])
        model.input_dim = len(model.feature_columns)
        model.model = _network(torch, nn, model.params)
        model.model.load_state_dict(saved['state_dict'])
        model.model.eval()
        model.model_info, model.loss_history = saved['model_info'], saved['loss_history']
        return model
