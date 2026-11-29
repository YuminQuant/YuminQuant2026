"""Two independent Mamba/HeteroGCN experts with equal-score fusion."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from yq_ml_alpha.features.mamba_risk_flow import LOGSIG, MambaRiskFlowProvider, coordinate_degrees
from yq_ml_alpha.features.moneyflow import FLOW_COLUMNS
from yq_ml_alpha.features.neutralization import apply_rust_neutralization
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


LABELS = ('future_vwap_return_5d', 'future_vwap_return_10d')


def _scan(torch, decay, impulse):
    """Inclusive associative scan of state[t] = decay[t] * state[t-1] + impulse[t]."""
    length = impulse.shape[1]
    if length == 1:
        return impulse
    pairs = length // 2
    a0, a1 = decay[:, :2 * pairs:2], decay[:, 1::2]
    x0, x1 = impulse[:, :2 * pairs:2], impulse[:, 1::2]
    odd = _scan(torch, a1 * a0, a1 * x0 + x1)
    even_inputs = impulse[:, ::2]
    previous = torch.cat((torch.zeros_like(odd[:, :1]), odd), dim=1)[:, :even_inputs.shape[1]]
    even = even_inputs + decay[:, ::2] * previous
    interleaved = torch.stack((even[:, :pairs], odd), dim=2).flatten(1, 2)
    return torch.cat((interleaved, even[:, pairs:]), dim=1) if length % 2 else interleaved


def _unit_columns(values, eps):
    centered = values - values.mean(dim=0, keepdim=True)
    return centered / centered.square().sum(dim=0, keepdim=True).clamp_min(eps**2).sqrt()


def _network(torch, nn, params):
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint

    width, state = params['hidden_size'], params['state_size']
    inner = width * params['expansion']
    rank, kernel = params['dt_rank'], params['conv_kernel']

    class MambaBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(width)
            self.in_gate = nn.Linear(width, 2 * inner, bias=False)
            self.conv = nn.Conv1d(inner, inner, kernel, groups=inner, padding=kernel - 1)
            self.select = nn.Linear(inner, rank + 2 * state, bias=False)
            self.dt = nn.Linear(rank, inner)
            self.log_a = nn.Parameter(torch.arange(1, state + 1, dtype=torch.float32).log().repeat(inner, 1))
            self.skip = nn.Parameter(torch.ones(inner))
            self.output = nn.Linear(inner, width, bias=False)
            with torch.no_grad():
                initial = torch.exp(torch.empty(inner).uniform_(np.log(params['dt_min']), np.log(params['dt_max'])))
                self.dt.bias.copy_(initial + torch.log(-torch.expm1(-initial)))

        def forward(self, x):
            length = x.shape[1]
            branch, gate = self.in_gate(self.norm(x)).chunk(2, dim=-1)
            u = F.silu(self.conv(branch.transpose(1, 2))[..., :length].transpose(1, 2))
            step, b, c = self.select(u).split((rank, state, state), dim=-1)
            delta = F.softplus(self.dt(step)).float()
            decay = torch.exp(-delta[..., None] * self.log_a.float().exp())
            impulse = (delta * u.float())[..., None] * b.float()[:, :, None, :]
            states = _scan(torch, decay, impulse)
            selected = (states * c.float()[:, :, None, :]).sum(dim=-1) + u * self.skip
            return x + self.output(selected.to(gate.dtype) * F.silu(gate))

    class RiskLayer(nn.Module):
        def __init__(self, inputs):
            super().__init__()
            risk_width = params['risk_hidden_size']
            self.own = nn.Linear(inputs, risk_width)
            self.industry = nn.Linear(inputs, risk_width, bias=False)
            self.similar = nn.Linear(inputs, risk_width, bias=False)
            self.norm = nn.LayerNorm(risk_width)

        def forward(self, values, groups, degree, similar):
            sums = values.new_zeros((len(degree), values.shape[1])).index_add_(0, groups, values)
            industry = (sums.index_select(0, groups) - values) / degree.index_select(0, groups).clamp_min(1)[:, None]
            industry = torch.where((groups > 0)[:, None], industry, 0.0)
            linked = torch.sparse.mm(similar, values)
            return F.gelu(self.norm(self.own(values) + self.industry(industry) + self.similar(linked)))

    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Linear(len(LOGSIG) + params['flow_width'], width)
            self.mamba = nn.Sequential(*(MambaBlock() for _ in range(params['mamba_layers'])))
            self.alpha_out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
            risk_width = params['risk_hidden_size']
            self.risk_in = nn.Linear(params['risk_width'], risk_width)
            self.risk_graph = nn.ModuleList(RiskLayer(risk_width) for _ in range(params['risk_layers']))
            self.risk_out = nn.Linear(risk_width, 1)

        def alpha(self, block):
            def run(values):
                return self.alpha_out(self.mamba(self.project(values))[:, -1]).squeeze(1)
            if self.training and params['gradient_checkpointing']:
                return checkpoint(run, block, use_reentrant=False)
            return run(block)

        def risk(self, barra, groups, degree, similar):
            values = F.gelu(self.risk_in(barra))
            for layer in self.risk_graph:
                values = values + layer(values, groups, degree, similar)
            return self.risk_out(values).squeeze(1)

    return nn.ModuleDict({label: Expert() for label in LABELS})


def _graph_tensors(torch, graph, device):
    barra = torch.from_numpy(graph.barra).to(device)
    groups = torch.as_tensor(graph.industry, dtype=torch.long, device=device) + 1
    industry_degree = torch.bincount(groups) - 1
    offsets, columns = (torch.from_numpy(part).to(device) for part in graph.neighbors)
    degree = offsets.diff()
    scale = degree.clamp_min(1).to(barra.dtype).rsqrt()
    data = torch.repeat_interleave(scale, degree.long(), output_size=len(columns)) * scale[columns.long()]
    similar = torch.sparse_csr_tensor(offsets, columns, data, size=(len(barra), len(barra)), device=device)
    return barra, groups, industry_degree, similar


def _params(raw, features):
    params = dict(raw, sequence_length=features['sequence_length'], risk_width=len(features['barra_columns']),
                  flow_width=len(FLOW_COLUMNS) if features['include_flow'] else 0)
    for key in ('sequence_length', 'hidden_size', 'state_size', 'expansion', 'dt_rank', 'conv_kernel', 'mamba_layers',
                'risk_hidden_size', 'risk_layers', 'batch_size', 'epochs', 'patience'):
        if type(params[key]) is not int or params[key] < 1:
            raise ValueError(f'Mamba {key} must be a positive integer')
    for key in ('eps', 'lr', 'grad_clip', 'dt_min', 'dt_max', 'risk_penalty'):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f'Mamba {key} must be finite and positive')
    if params['dt_min'] > params['dt_max'] or type(params['gradient_checkpointing']) is not bool:
        raise ValueError('invalid Mamba time step or gradient checkpointing')
    return params


@dataclass
class Section:
    inputs: object
    targets: dict
    graph: object = None


class MambaRiskFlowModel(DailySequenceAlphaModel):
    independent_label_windows = True

    @staticmethod
    def make_feature_provider(config):
        if (config.features.type != 'mamba_risk_flow' or config.features.columns != '__all__'
                or tuple(config.label.columns) != LABELS
                or (config.label.lookahead_days, config.label.auxiliary[0].lookahead_days) != (6, 11)):
            raise ValueError('Mamba requires minute Logsig and the 5/10-day VWAP labels with 6/11-day maturity')
        features = config.features.params
        if (not isinstance(features['include_flow'], bool) or len(set(features['barra_columns'])) != 9
                or len(features['barra_columns']) != 9 or not 0 < features['correlation_threshold'] < 1
                or features['correlation_history'] < 2 or features['correlation_block_size'] < 1):
            raise ValueError('invalid Mamba flow or graph configuration')
        _params(config.model.params, features)
        return MambaRiskFlowProvider(config)

    def _set_axis_degrees(self):
        self.degrees, self.coordinate_index = np.unique(coordinate_degrees(), axis=0, return_inverse=True)
        if len(self.coordinate_index) != len(LOGSIG):
            raise ValueError('Mamba Logsig basis width mismatch')

    def _axis_tensors(self, torch, device):
        price, volume = torch.as_tensor(self.degrees, device=device).unbind(dim=1)
        return price, volume, torch.as_tensor(self.coordinate_index, device=device)

    def _alpha(self, torch, inputs, labels, device, axes):
        scores = {label: [] for label in labels}
        price, volume, coordinate = axes
        for minute, scales, flow in inputs.blocks(self.params['batch_size']):
            values = torch.from_numpy(minute).to(device)
            scales = torch.from_numpy(scales).to(device)
            factors = scales[..., :1].pow(price) * scales[..., 1:].pow(volume)
            values.mul_(factors.index_select(2, coordinate))
            if self.params['flow_width']:
                values = torch.cat((values, torch.from_numpy(flow).to(device)), dim=2)
            for label in labels:
                scores[label].append(self.model[label].alpha(values))
        return {label: torch.cat(predictions) for label, predictions in scores.items()}

    def _neutralized(self, frame, label, spec):
        observed = frame[label].notna()
        if not observed.any():
            return pd.Series(np.nan, index=frame.index, dtype=np.float32)
        scores = apply_rust_neutralization(frame.loc[observed], frame.loc[observed, label], spec)
        return scores.reindex(frame.index)

    def _sections(self, torch, bundle, *, training):
        source = self._source(bundle)
        frame = bundle.frame
        specs = ['label_neutralize'] + (['risk_label_neutralize'] if training else [])
        neutralized = {label: [self._neutralized(frame, label, self.params[spec]) for spec in specs]
                       for label in LABELS}
        sections, symbols_by_date = {}, {}
        for date, indices in frame.groupby('trade_date', sort=True).indices.items():
            targets = {}
            for label, tasks in neutralized.items():
                prepared = []
                for task in tasks:
                    target = task.iloc[indices].to_numpy(dtype=np.float64, na_value=np.nan)
                    rows = np.flatnonzero(np.isfinite(target))
                    if len(rows) < 2 or (std := target[rows].std()) <= self.params['eps']:
                        break
                    target = target[rows]
                    prepared.append((torch.from_numpy(rows), torch.from_numpy(((target - target.mean()) / std).astype(np.float32))))
                if len(prepared) == len(tasks):
                    targets[label] = prepared
            if targets:
                symbols = frame.ts_code.iloc[indices].tolist()
                sections[date] = Section(source.inputs(date, symbols), targets)
                symbols_by_date[date] = symbols
        if training:
            for date, graph in source.risk_inputs(symbols_by_date):
                sections[date].graph = graph
        if any(not any(label in section.targets for section in sections.values()) for label in LABELS):
            raise ValueError('Mamba split has no usable dates for one or more experts')
        return list(sections.values())

    @staticmethod
    def _mse(prediction, target, device):
        rows, values = (part.to(device) for part in target)
        return (prediction[rows] - values).square().mean()

    def _epoch(self, torch, sections, device, active, optimizers=None):
        training = optimizers is not None
        self.model.train(training)
        axes = self._axis_tensors(torch, device)
        totals = {label: torch.zeros(4 if training else 1, device=device) for label in active}
        counts = dict.fromkeys(active, 0)
        with torch.set_grad_enabled(training):
            for section in sections:
                labels = [label for label in active if label in section.targets]
                if not labels:
                    continue
                if training:
                    for label in labels:
                        optimizers[label].zero_grad(set_to_none=True)
                alpha = self._alpha(torch, section.inputs, labels, device, axes)
                graph = _graph_tensors(torch, section.graph, device) if training else None
                for label, values in alpha.items():
                    targets = section.targets[label]
                    mse = self._mse(values, targets[0], device)
                    counts[label] += 1
                    if not training:
                        totals[label] += mse
                        continue
                    risk = self.model[label].risk(*graph)
                    risk_mse = self._mse(risk, targets[1], device)
                    exposures = torch.cat((graph[0], risk[:, None]), dim=1)
                    corr = _unit_columns(values, self.params['eps']) @ _unit_columns(exposures, self.params['eps'])
                    penalty = corr.square().mean()
                    loss = mse + risk_mse + self.params['risk_penalty'] * penalty
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model[label].parameters(), self.params['grad_clip'],
                                                   error_if_nonfinite=True)
                    optimizers[label].step()
                    totals[label] += torch.stack((loss.detach(), mse.detach(), risk_mse.detach(), penalty.detach()))
        return {label: (total / counts[label]).tolist() for label, total in totals.items()}

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        source = train.tensor_source
        self.params = params = _params(context.model_params, {'sequence_length': source.length,
            'barra_columns': source.barra_columns, 'include_flow': source.include_flow})
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        if (tuple(context.label_columns) != LABELS or context.model_search or train.frame.empty or valid.frame.empty
                or train.frame.trade_date.max() >= valid.frame.trade_date.min()):
            raise ValueError('Mamba requires its two fixed-horizon chronological splits')
        self._set_axis_degrees()
        started = perf_counter()
        training = self._sections(torch, train, training=True)
        validation = self._sections(torch, valid, training=False)
        print(f'mamba-risk-flow prepared train_dates={len(training)} valid_dates={len(validation)} '
              f'elapsed_s={perf_counter() - started:.2f}', flush=True)
        _set_seed(torch, params['seed'])
        device = _device(torch, params['device'])
        self.model = _network(torch, nn, params).to(device)
        optimizers = {label: torch.optim.Adam(expert.parameters(), lr=params['lr']) for label, expert in self.model.items()}
        info = {label: dict(best_valid_mse=np.inf, stale=0, best_epoch=0,
                            train_dates=sum(label in s.targets for s in training),
                            valid_dates=sum(label in s.targets for s in validation)) for label in LABELS}
        best_state = {}
        log = _diagnostics(context)['print_epoch']
        self.loss_history = []
        for epoch in range(1, params['epochs'] + 1):
            active = [label for label in LABELS if info[label]['stale'] < params['patience']]
            if not active:
                break
            order = np.random.default_rng(params['seed'] + epoch).permutation(len(training))
            reports = self._epoch(torch, [training[i] for i in order], device, active, optimizers)
            scores = self._epoch(torch, validation, device, active)
            for label in active:
                loss, mse, risk, penalty = reports[label]
                score, = scores[label]
                if not np.isfinite([loss, mse, risk, penalty, score]).all():
                    raise ValueError(f'nonfinite Mamba metric for {label} at epoch {epoch}')
                stats = info[label]
                improved = score < stats['best_valid_mse']
                if improved:
                    best_state[label] = _cpu_state_dict(self.model[label])
                    stats.update(best_valid_mse=score, best_epoch=epoch, stale=0)
                else:
                    stats['stale'] += 1
                self.loss_history.append(dict(window_id=context.artifact_dir.name, label=label, epoch=epoch,
                    train_loss=loss, train_alpha_mse=mse, train_risk_mse=risk, train_risk_penalty=penalty,
                    valid_mse=score, is_best=improved, stale_epochs=stats['stale'], elapsed_seconds=perf_counter() - started))
                if log:
                    print(f'mamba-risk-flow label={label} epoch={epoch} alpha_mse={mse:.6g} risk_mse={risk:.6g} '
                          f'penalty={penalty:.6g} valid_mse={score:.6g} stale={stats["stale"]}/{params["patience"]}', flush=True)
        for label in LABELS:
            self.model[label].load_state_dict(best_state[label])
        self.model.to('cpu').eval()
        self.model_info = dict(window_id=context.artifact_dir.name, params=params, experts=info)

    def _scores(self, torch, bundle, date, frame, device, *, training):
        inputs = self._source(bundle).inputs(date, frame.ts_code.tolist())
        scores = self._alpha(torch, inputs, LABELS, device, self._axis_tensors(torch, device))
        columns = torch.stack(tuple(scores.values()), dim=1)
        centered = columns - columns.mean(dim=0)
        std = centered.square().mean(dim=0).clamp_min(self.params['eps']**2).sqrt()
        return (centered / std).mean(dim=1)

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind='mamba_risk_flow', version=1, params=self.params,
            feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
            model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location='cpu')
        if saved.get('kind') != 'mamba_risk_flow' or saved.get('version') != 1:
            raise ValueError('unsupported Mamba risk-flow checkpoint')
        model = cls()
        model.params = saved['params']
        model.feature_columns = list(saved['feature_columns'])
        model.input_dim = len(model.feature_columns)
        model._set_axis_degrees()
        model.model = _network(torch, nn, model.params)
        model.model.load_state_dict(saved['state_dict'])
        model.model.eval()
        model.model_info, model.loss_history = saved['model_info'], saved['loss_history']
        return model
