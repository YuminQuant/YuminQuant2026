"""Risk-aware GSM with six market-state specialists and a shared projection."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np

from yq_ml_alpha.features.adaptive_gsm import AdaptiveGsmProvider, STATES, regime_weights
from yq_ml_alpha.features.gsm_alpha import GSM_COLUMNS
from yq_ml_alpha.features.neutralization import apply_rust_neutralization
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel, full_date_ic_loss
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


GSM_WIDTH = 2 * len(GSM_COLUMNS)
RISK_WIDTH = 9


def _params(raw):
    params = dict(raw, sequence_length=1)
    for key in ('projection_width', 'attention_heads', 'batch_size', 'query_block_size', 'epochs',
                'patience', 'sample_stride', 'min_state_train_dates', 'min_state_valid_dates'):
        if type(params[key]) is not int or params[key] < 1:
            raise ValueError(f'adaptive GSM {key} must be a positive integer')
    if params['projection_width'] % params['attention_heads']:
        raise ValueError('adaptive GSM projection_width must be divisible by attention_heads')
    for key in ('lr', 'grad_clip', 'eps'):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f'adaptive GSM {key} must be finite and positive')
    for key in ('gradient_checkpointing', 'allow_validation_backfill'):
        if type(params[key]) is not bool:
            raise ValueError(f'adaptive GSM {key} must be boolean')
    return params


def _network(torch, nn, params):
    from torch.nn.functional import scaled_dot_product_attention
    from torch.utils.checkpoint import checkpoint

    width = params['projection_width']
    heads = params['attention_heads']

    class StockHead(nn.Module):
        def __init__(self):
            super().__init__()
            indicators = width + RISK_WIDTH
            self.indicator_mix = nn.Sequential(nn.LayerNorm(indicators), nn.Linear(indicators, width),
                                               nn.GELU(), nn.Linear(width, indicators))
            self.query_key = nn.Linear(RISK_WIDTH, 2 * width)
            self.value = nn.Linear(indicators, width)
            self.out = nn.Linear(width, indicators)
            self.norm = nn.LayerNorm(indicators)
            self.score = nn.Linear(indicators, 1)

        def forward(self, projected, risk):
            indicators = torch.cat((projected, risk), dim=1)
            indicators = indicators + self.indicator_mix(indicators)
            q, k = self.query_key(risk).reshape(-1, 2, heads, width // heads).permute(1, 2, 0, 3)
            v = self.value(indicators).reshape(-1, heads, width // heads).transpose(0, 1)
            q, k, v = (values.unsqueeze(0).contiguous() for values in (q, k, v))
            recompute = self.training and params['gradient_checkpointing']
            messages = [
                checkpoint(scaled_dot_product_attention, block, k, v, use_reentrant=False)
                if recompute else scaled_dot_product_attention(block, k, v)
                for block in q.split(params['query_block_size'], dim=2)
            ]
            mixed = torch.cat(messages, dim=2)[0].transpose(0, 1).reshape(-1, width)
            return self.score(indicators - self.norm(self.out(mixed))).squeeze(1)

    class AdaptiveGsm(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(GSM_WIDTH, width)
            self.base = StockHead()
            self.specialists = nn.ModuleDict()

        def encode(self, values):
            return torch.cat([self.projection(block) for block in values.split(params['batch_size'])])

    return AdaptiveGsm()


class AdaptiveGsmModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if (config.features.type != 'adaptive_gsm' or config.features.columns != '__all__'
                or config.sample.train_frequency != 'daily' or config.train_scheme.validation_lookback is None
                or config.train_scheme.validation_unit != 'dates' or not config.dates.predict):
            raise ValueError('adaptive GSM requires a daily candidate pool and a separate calendar validation split')
        _params(config.model.params)
        return AdaptiveGsmProvider(config)

    def _values(self, source, date, frame):
        daily = source.day(date)
        if not np.array_equal(daily.index.to_numpy(copy=False), frame.ts_code.to_numpy(copy=False)):
            raise ValueError(f'adaptive GSM requires the full ordered cross-section on {date}')
        return daily.to_numpy(copy=False)

    def _sections(self, torch, bundle, label):
        source = self._source(bundle)
        residual = apply_rust_neutralization(bundle.frame, bundle.frame[label], self.params['label_neutralize'])
        sections = {}
        for date, indices in bundle.frame.groupby('trade_date', sort=True).indices.items():
            y = residual.iloc[indices].to_numpy(dtype=np.float64, na_value=np.nan)
            observed = np.flatnonzero(np.isfinite(y))
            if len(observed) < 2:
                continue
            target = y[observed]
            std = target.std()
            if std <= self.params['eps']:
                continue
            values = self._values(source, date, bundle.frame.iloc[indices])
            sections[date] = (torch.from_numpy(values), torch.from_numpy(observed),
                              torch.from_numpy(((target - target.mean()) / std).astype(np.float32)))
        return sections

    def _epoch(self, torch, head, sections, device, parameters, encode, optimizer=None):
        training = optimizer is not None
        head.train(training)
        loss_sum = torch.zeros((), device=device)
        with torch.set_grad_enabled(training):
            for values, observed, target in sections:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                market, risk = values.to(device).split((values.shape[1] - RISK_WIDTH, RISK_WIDTH), dim=1)
                predictions = head(encode(market), risk).index_select(0, observed.to(device))
                loss = full_date_ic_loss(predictions, target.to(device), self.params['eps']) - 1
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, self.params['grad_clip'], error_if_nonfinite=True)
                    optimizer.step()
                loss_sum += loss.detach()
        return float(loss_sum / len(sections))

    def _fit_head(self, torch, name, head, train, valid, device, context):
        params = self.params
        projection = self.model.projection
        fit_projection = name == 'base'
        parameters = list(head.parameters())
        if fit_projection:
            parameters.extend(projection.parameters())
        encode = self.model.encode if fit_projection else lambda values: values
        optimizer = torch.optim.Adam(parameters, lr=params['lr'])
        started = perf_counter()
        log = _diagnostics(context)['print_epoch']
        best, stale, best_epoch = np.inf, 0, 0
        for epoch in range(1, params['epochs'] + 1):
            order = np.random.default_rng(params['seed'] + epoch).permutation(len(train))
            train_loss = self._epoch(torch, head, [train[i] for i in order], device, parameters, encode, optimizer)
            valid_loss = self._epoch(torch, head, valid, device, parameters, encode)
            if not np.isfinite([train_loss, valid_loss]).all():
                raise ValueError(f'nonfinite adaptive GSM IC for {name} at epoch {epoch}')
            improved = valid_loss < best
            if improved:
                best, stale, best_epoch = valid_loss, 0, epoch
                head_state = _cpu_state_dict(head)
                if fit_projection:
                    projection_state = _cpu_state_dict(projection)
            else:
                stale += 1
            self.loss_history.append(dict(window_id=context.artifact_dir.name, stage=name, epoch=epoch,
                train_loss=train_loss, valid_loss=valid_loss, valid_ic=-valid_loss, is_best=improved,
                stale_epochs=stale, elapsed_seconds=perf_counter() - started))
            if log:
                print(f'adaptive-gsm stage={name} epoch={epoch} train_ic={-train_loss:.6g} '
                      f'valid_ic={-valid_loss:.6g} stale={stale}/{params["patience"]}', flush=True)
            if stale >= params['patience']:
                break
        head.load_state_dict(head_state)
        if fit_projection:
            projection.load_state_dict(projection_state)
        return dict(best_epoch=best_epoch, best_valid_ic=-best, train_dates=len(train), valid_dates=len(valid))

    def _project_sections(self, torch, dates, sections, device):
        with torch.no_grad():
            for date in dates:
                values, observed, target = sections[date]
                market, risk = values.to(device).split((GSM_WIDTH, RISK_WIDTH), dim=1)
                projected = torch.cat((self.model.encode(market), risk), dim=1).cpu()
                yield date, (projected, observed, target)

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        self.params = params = _params(context.model_params)
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        if self.input_dim != GSM_WIDTH + RISK_WIDTH or context.model_search:
            raise ValueError('adaptive GSM requires both GSM inputs and nine risk exposures with fixed parameters')
        source = self._source(train)
        split = source.split
        self._set_geometry(source.geometry)
        train_sections = self._sections(torch, train, context.label_column)
        valid_sections = self._sections(torch, valid, context.label_column)
        base_train = [train_sections[d] for d in split.base_train if d in train_sections]
        base_valid = [valid_sections[d] for d in split.base_valid if d in valid_sections]
        if not base_train or not base_valid:
            raise ValueError('adaptive GSM base needs usable train and validation sections')
        _set_seed(torch, params['seed'])
        device = _device(torch, params['device'])
        self.model = _network(torch, nn, params).to(device)
        self.loss_history = []
        state_info = split.counts
        stages = {'base': self._fit_head(torch, 'base', self.model.base, base_train, base_valid, device, context)}
        self.model.projection.requires_grad_(False)
        sections = {**train_sections, **valid_sections}
        for name, (train_dates, valid_dates) in zip(STATES, split.specialists):
            state_train = [d for d in train_dates if d in sections]
            state_valid = [d for d in valid_dates if d in sections]
            active = (len(state_train) >= params['min_state_train_dates']
                      and len(state_valid) >= params['min_state_valid_dates'])
            info = state_info[name]
            info.update(train_usable=len(state_train), valid_usable=len(state_valid), fallback_to_base=not active)
            print(f'adaptive-gsm state={name} {info}', flush=True)
            if active:
                head = self.model.specialists[name] = deepcopy(self.model.base)
                projected = dict(self._project_sections(torch, [*state_train, *state_valid], sections, device))
                stages[name] = self._fit_head(torch, name, head, [projected[d] for d in state_train],
                                              [projected[d] for d in state_valid], device, context)
        self.model.to('cpu').eval()
        self.model_info = dict(window_id=context.artifact_dir.name, params=params, states=state_info, stages=stages,
                               loss='negative_pearson_ic')

    def _set_geometry(self, geometry):
        self.geometry = geometry
        self.reference = np.asarray(geometry['reference'])
        self.centers = np.asarray([point if point is not None else [np.nan, np.nan]
                                   for point in geometry['centers']])

    def _scores(self, torch, bundle, date, frame, device, *, training):
        source = self._source(bundle)
        values = torch.from_numpy(self._values(source, date, frame)).to(device)
        market, risk = values.split((GSM_WIDTH, RISK_WIDTH), dim=1)
        hidden = self.model.encode(market)
        base = self.model.base(hidden, risk)
        weights = regime_weights(source.market_point(date), self.reference, self.centers)
        score = base * (1 + sum(weight for name, weight in zip(STATES, weights) if name not in self.model.specialists))
        for name, weight in zip(STATES, weights):
            if weight and name in self.model.specialists:
                score = torch.add(score, self.model.specialists[name](hidden, risk), alpha=float(weight))
        return score

    def predict_bundle(self, bundle, context):
        self._source(bundle).prepare_market(bundle.frame.trade_date.unique().tolist())
        score = super().predict_bundle(bundle, context)
        if score.empty:
            return score
        for indices in bundle.frame.groupby('trade_date', sort=False).indices.values():
            values = score.iloc[indices].to_numpy(dtype=np.float64, copy=True)
            score.iloc[indices] = zscore_observed(values[:, None], mad5=True, fill_value=np.nan)[:, 0]
        return apply_rust_neutralization(bundle.frame, score, self.params['output_neutralize'])

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind='adaptive_gsm_alpha', version=1, params=self.params,
            feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
            specialists=list(self.model.specialists), geometry=self.geometry,
            model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location='cpu')
        if saved.get('kind') != 'adaptive_gsm_alpha' or saved.get('version') != 1:
            raise ValueError('unsupported adaptive GSM checkpoint')
        model = cls()
        model.params = _params(saved['params'])
        model.feature_columns = list(saved['feature_columns'])
        model.input_dim = len(model.feature_columns)
        model.model = _network(torch, nn, model.params)
        for name in saved['specialists']:
            model.model.specialists[name] = deepcopy(model.model.base)
        model.model.load_state_dict(saved['state_dict'])
        model.model.eval()
        model._set_geometry(saved['geometry'])
        model.model_info, model.loss_history = saved['model_info'], saved['loss_history']
        return model
