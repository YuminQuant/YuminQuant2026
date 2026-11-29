"""PatchStock DPT encoders for three daily stock input branches."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from yq_ml_alpha.features.neutralization import apply_rust_neutralization
from yq_ml_alpha.features.patchstock_flow import FLOW_COLUMNS, OHLCV, PatchStockProvider
from yq_ml_alpha.features.transforms import zscore_observed
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel, full_date_ic_loss
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


def _params(raw, features):
    params = dict(raw, sequence_length=features['sequence_length'], flow_length=features['flow_length'],
                  barra_width=len(features['barra_columns']))
    for key in ('sequence_length', 'flow_length', 'barra_width', 'width', 'attention_heads', 'feedforward_width',
                'encoder_layers', 'batch_size', 'query_block_size', 'epochs', 'patience'):
        if type(params[key]) is not int or params[key] < 1:
            raise ValueError(f'PatchStock {key} must be a positive integer')
    if params['width'] % params['attention_heads'] or params['flow_length'] > params['sequence_length']:
        raise ValueError('PatchStock requires divisible attention width and a flow window within the daily window')
    for key in ('lr', 'eps', 'grad_clip'):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f'PatchStock {key} must be finite and positive')
    if not 0 <= params['dropout'] < 1 or type(params['gradient_checkpointing']) is not bool:
        raise ValueError('invalid PatchStock dropout or checkpointing')
    return params


def _network(torch, nn, params):
    from torch.nn.functional import scaled_dot_product_attention
    from torch.utils.checkpoint import checkpoint

    width = params['width']
    heads = params['attention_heads']

    def encoder():
        layer = nn.TransformerEncoderLayer(width, heads, params['feedforward_width'], params['dropout'],
                                           activation='gelu', batch_first=True, norm_first=True)
        return nn.TransformerEncoder(layer, params['encoder_layers'], enable_nested_tensor=False)

    class StockAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(width)
            self.qkv = nn.Linear(width, 3 * width)
            self.output = nn.Linear(width, width)
            self.mix = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, params['feedforward_width']),
                                     nn.GELU(), nn.Dropout(params['dropout']),
                                     nn.Linear(params['feedforward_width'], width))

        def forward(self, stocks):
            q, k, v = self.qkv(self.norm(stocks)).reshape(-1, 3, heads, width // heads).permute(1, 2, 0, 3)
            q, k, v = (part.unsqueeze(0).contiguous() for part in (q, k, v))
            recompute = self.training and params['gradient_checkpointing']
            messages = [checkpoint(scaled_dot_product_attention, query, k, v, use_reentrant=False)
                        if recompute else scaled_dot_product_attention(query, k, v)
                        for query in q.split(params['query_block_size'], dim=2)]
            mixed = torch.cat(messages, dim=2)[0].transpose(0, 1).reshape(-1, width)
            stocks = stocks + self.output(mixed)
            return stocks + self.mix(stocks)

    class DPT(nn.Module):
        def __init__(self, length, channels):
            super().__init__()
            self.time_embedding = nn.Linear(channels, width)
            self.position = nn.Parameter(torch.empty(1, length, width))
            nn.init.normal_(self.position, std=0.02)
            self.time_attention = encoder()
            self.variable_embedding = nn.Linear(length, width)
            self.variable_attention = encoder()
            self.restore_time = nn.Linear(width, length)
            self.variable_output = nn.Linear(channels, width)
            self.pool = nn.Sequential(nn.Flatten(1), nn.Linear(length * width, width))
            self.stock_attention = StockAttention()

        def encode(self, values):
            temporal = self.time_attention(self.time_embedding(values) + self.position)
            variables = self.variable_attention(self.variable_embedding(values.transpose(1, 2)))
            variables = self.variable_output(self.restore_time(variables).transpose(1, 2))
            return self.pool(temporal + variables)

        def forward(self, values):
            recompute = self.training and params['gradient_checkpointing']
            encoded = torch.cat([checkpoint(self.encode, part, use_reentrant=False)
                                 if recompute else self.encode(part)
                                 for part in values.split(params['batch_size'])])
            # Query chunks still see the full day's stocks, regardless of encoding block size.
            return self.stock_attention(encoded)

    class PatchStock(nn.Module):
        def __init__(self):
            super().__init__()
            daily = params['sequence_length']
            self.barra = DPT(daily, params['barra_width'])
            self.market = DPT(daily, len(OHLCV))
            self.flow = DPT(params['flow_length'], len(FLOW_COLUMNS))
            self.score = nn.Linear(3 * width, 1)

        def forward(self, barra, market, flow):
            encoded = torch.cat((self.barra(barra), self.market(market), self.flow(flow)), dim=1)
            return self.score(encoded).squeeze(1)

    return PatchStock()


class PatchStockFlowModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if config.features.type != 'patchstock_flow' or config.features.columns != '__all__':
            raise ValueError('PatchStock requires its three daily input branches')
        _params(config.model.params, config.features.params)
        return PatchStockProvider(config)

    @staticmethod
    def adjust_training_window(config, calendar, window):
        features = config.features.params
        warmup = [day for day in calendar.dates if day >= features['history_start_date']]
        if len(warmup) < features['sequence_length']:
            raise ValueError('PatchStock calendar lacks its initial history window')
        first = warmup[features['sequence_length'] - 1]
        train = [day for day in window.train_dates if day >= first]
        valid = [day for day in window.valid_dates if day >= first]
        if not train or not valid or any(day < first for day in window.predict_dates):
            raise ValueError(f'{window.window_id}: insufficient PatchStock history')
        return replace(window, train_dates=train, valid_dates=valid)

    def _scores(self, torch, bundle, date, frame, device, *, training):
        inputs = self._source(bundle).inputs(date, frame.ts_code.tolist())
        return self.model(*(torch.from_numpy(values).to(device) for values in inputs))

    def _sections(self, torch, bundle, label):
        source = self._source(bundle)
        residual = apply_rust_neutralization(bundle.frame, bundle.frame[label], self.params['label_neutralize'])
        sections = []
        for date, indices in bundle.frame.groupby('trade_date', sort=True).indices.items():
            y = residual.iloc[indices].to_numpy(dtype=np.float64, na_value=np.nan)
            observed = np.flatnonzero(np.isfinite(y))
            if len(observed) < 2:
                continue
            target = y[observed]
            std = target.std()
            if std <= self.params['eps']:
                continue
            inputs = source.inputs(date, bundle.frame.ts_code.iloc[indices].tolist())
            sections.append((tuple(map(torch.from_numpy, inputs)), torch.from_numpy(observed),
                             torch.from_numpy(((target - target.mean()) / std).astype(np.float32))))
        if not sections:
            raise ValueError('PatchStock split contains no usable neutralized cross-sections')
        return sections

    def _epoch(self, torch, sections, device, optimizer=None):
        training = optimizer is not None
        self.model.train(training)
        total = torch.zeros((), device=device)
        with torch.set_grad_enabled(training):
            for inputs, observed, target in sections:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                prediction = self.model(*(x.to(device) for x in inputs)).index_select(0, observed.to(device))
                loss = full_date_ic_loss(prediction, target.to(device), self.params['eps']) - 1
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params['grad_clip'],
                                                   error_if_nonfinite=True)
                    optimizer.step()
                total += loss.detach()
        return float(total / len(sections))

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        source = train.tensor_source
        features = {'sequence_length': source.length, 'flow_length': source.flow.length,
                    'barra_columns': source.barra_columns}
        self.params = params = _params(context.model_params, features)
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        if (context.model_search or train.frame.empty or valid.frame.empty
                or train.frame.trade_date.max() >= valid.frame.trade_date.min()):
            raise ValueError('PatchStock requires fixed parameters and chronological nonempty splits')
        started = perf_counter()
        training = self._sections(torch, train, context.label_column)
        validation = self._sections(torch, valid, context.label_column)
        print(f'patchstock-flow prepared train_dates={len(training)} valid_dates={len(validation)} '
              f'elapsed_s={perf_counter() - started:.2f}', flush=True)
        _set_seed(torch, params['seed'])
        device = _device(torch, params['device'])
        self.model = _network(torch, nn, params).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=params['lr'])
        log = _diagnostics(context)['print_epoch']
        best, state, best_epoch, stale = np.inf, None, 0, 0
        self.loss_history = []
        for epoch in range(1, params['epochs'] + 1):
            order = np.random.default_rng(params['seed'] + epoch).permutation(len(training))
            train_loss = self._epoch(torch, [training[i] for i in order], device, optimizer)
            valid_loss = self._epoch(torch, validation, device)
            if not np.isfinite([train_loss, valid_loss]).all():
                raise ValueError(f'nonfinite PatchStock IC at epoch {epoch}')
            improved = valid_loss < best
            if improved:
                best, state, best_epoch, stale = valid_loss, _cpu_state_dict(self.model), epoch, 0
            else:
                stale += 1
            self.loss_history.append(dict(window_id=context.artifact_dir.name, epoch=epoch, train_loss=train_loss,
                valid_loss=valid_loss, valid_ic=-valid_loss, is_best=improved, stale_epochs=stale,
                elapsed_seconds=perf_counter() - started))
            if log:
                print(f'patchstock-flow epoch={epoch} train_ic={-train_loss:.6g} valid_ic={-valid_loss:.6g} '
                      f'stale={stale}/{params["patience"]}', flush=True)
            if stale >= params['patience']:
                break
        self.model.load_state_dict(state)
        self.model.to('cpu').eval()
        self.model_info = dict(window_id=context.artifact_dir.name, params=params, best_epoch=best_epoch,
                               best_valid_ic=-best, train_dates=len(training), valid_dates=len(validation),
                               loss='negative_pearson_ic')

    def predict_bundle(self, bundle, context):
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
        artifact_io.torch_save(dict(kind='patchstock_flow_daily', version=1, params=self.params,
            feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
            model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location='cpu')
        if saved.get('kind') != 'patchstock_flow_daily' or saved.get('version') != 1:
            raise ValueError('unsupported PatchStock checkpoint')
        model = cls()
        model.params = saved['params']
        model.feature_columns = list(saved['feature_columns'])
        model.input_dim = len(model.feature_columns)
        model.model = _network(torch, nn, model.params)
        model.model.load_state_dict(saved['state_dict'])
        model.model.eval()
        model.model_info, model.loss_history = saved['model_info'], saved['loss_history']
        return model
