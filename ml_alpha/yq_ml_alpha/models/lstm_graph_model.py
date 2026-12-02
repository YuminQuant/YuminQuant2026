"""Daily LSTM over multi-scale candlestick and technical indicator states."""
from pathlib import Path
from time import perf_counter

import numpy as np

from yq_ml_alpha.data.training_sections import labeled_sections
from yq_ml_alpha.features.lstm_graph import LstmGraphProvider, STATE_COLUMNS
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel, full_date_ic_loss
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


def _parameters(raw):
    params = dict(raw)
    integers = ("sequence_length", "input_size", "hidden_size", "num_layers", "attention_heads",
                "batch_size", "epochs", "patience")
    if any(type(params[key]) is not int or params[key] < 1 for key in integers):
        raise ValueError("LSTM graph sizes and training limits must be positive integers")
    if (params["input_size"] != len(STATE_COLUMNS) or params["hidden_size"] % params["attention_heads"]
            or not 0 <= params["dropout"] < 1):
        raise ValueError("invalid LSTM graph input width, attention head size or dropout")
    if any(not np.isfinite(params[key]) or params[key] <= 0 for key in ("lr", "grad_clip", "eps")):
        raise ValueError("LSTM graph learning rate, gradient clip and epsilon must be finite and positive")
    return params


def _network(nn, params):
    class LstmGraph(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = params["hidden_size"]
            layers = params["num_layers"]
            dropout = params["dropout"]
            self.lstm = nn.LSTM(params["input_size"], hidden, layers, batch_first=True,
                                dropout=dropout if layers > 1 else 0.0)
            self.attention = nn.MultiheadAttention(hidden, params["attention_heads"],
                                                   dropout=dropout, batch_first=True)
            self.norm = nn.LayerNorm(hidden)
            self.score = nn.Linear(hidden, 1)

        def forward(self, states):
            hidden, _ = self.lstm(states)
            last = hidden[:, -1:]
            attended, _ = self.attention(last, hidden, hidden, need_weights=False)
            return self.score(self.norm((last + attended).squeeze(1))).squeeze(1)

    return LstmGraph()


class LstmGraphAlphaModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if config.features.type != "lstm_graph_states":
            raise ValueError("LSTM graph requires lstm_graph_states inputs")
        return LstmGraphProvider(config)

    def _forward(self, torch, source, window, count, device):
        batches = source.window_batches(window, count, self.params["batch_size"])
        return torch.cat([self.model(torch.from_numpy(values).to(device)) for values in batches])

    def _scores(self, torch, bundle, date, frame, device, *, training):
        source = self._source(bundle)
        window = source.prepare_window(int(date), frame.ts_code)
        return self._forward(torch, source, window, len(frame), device)

    def _prepare(self, torch, bundle, label):
        source = self._source(bundle)

        def target(frame, column):
            return frame[column].to_numpy(dtype=np.float32, na_value=np.nan)

        sections = []
        for date, (frame, observed, labels) in labeled_sections(bundle, label, target, eps=self.params["eps"]).items():
            window = source.prepare_window(date, frame.ts_code[observed])
            sections.append((window, torch.from_numpy(labels)))
        if not sections:
            raise ValueError("LSTM graph split has no usable labeled dates")
        return sections

    def _epoch(self, torch, source, sections, device, optimizer=None):
        training = optimizer is not None
        self.model.train(training)
        total = torch.zeros((), device=device)
        with torch.set_grad_enabled(training):
            for window, labels in sections:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                score = self._forward(torch, source, window, len(labels), device)
                loss = full_date_ic_loss(score, labels.to(device), self.params["eps"]) - 1
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params["grad_clip"],
                                                   error_if_nonfinite=True)
                    optimizer.step()
                total += loss.detach()
        return float(total / len(sections))

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        self.params = params = _parameters(context.model_params)
        self.feature_columns = list(context.feature_columns)
        self.input_dim = len(self.feature_columns)
        source = self._source(train)
        if (self.feature_columns != STATE_COLUMNS or source is not self._source(valid)
                or train.frame.empty or valid.frame.empty
                or train.frame.trade_date.max() >= valid.frame.trade_date.min() or context.model_search):
            raise ValueError("LSTM graph requires fixed parameters and chronological train and validation sections")
        started = perf_counter()
        training = self._prepare(torch, train, context.label_column)
        validation = self._prepare(torch, valid, context.label_column)
        _set_seed(torch, params["seed"])
        device = _device(torch, params["device"])
        self.model = _network(nn, params).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=params["lr"])
        log = _diagnostics(context)["print_epoch"]
        best, state, best_epoch, stale = np.inf, None, 0, 0
        self.loss_history = []
        for epoch in range(1, params["epochs"] + 1):
            order = np.random.default_rng(params["seed"] + epoch).permutation(len(training))
            train_loss = self._epoch(torch, source, [training[i] for i in order], device, optimizer)
            valid_loss = self._epoch(torch, source, validation, device)
            if not np.isfinite([train_loss, valid_loss]).all():
                raise ValueError(f"nonfinite LSTM graph IC loss at epoch {epoch}")
            improved = valid_loss < best
            if improved:
                best, state, best_epoch, stale = valid_loss, _cpu_state_dict(self.model), epoch, 0
            else:
                stale += 1
            elapsed = perf_counter() - started
            self.loss_history.append(dict(window_id=context.artifact_dir.name, epoch=epoch, train_loss=train_loss,
                valid_loss=valid_loss, train_ic=-train_loss, valid_ic=-valid_loss,
                is_best=improved, stale_epochs=stale, elapsed_seconds=elapsed))
            if log:
                print(f"lstm-graph epoch={epoch} train_ic={-train_loss:.6g} valid_ic={-valid_loss:.6g} "
                      f"stale={stale}/{params['patience']} elapsed_s={elapsed:.1f}", flush=True)
            if stale >= params["patience"]:
                break
        self.model.load_state_dict(state)
        self.model.to("cpu").eval()
        self.model_info = dict(window_id=context.artifact_dir.name, params=params, best_epoch=best_epoch,
                               best_valid_ic=-best, train_dates=len(training), valid_dates=len(validation),
                               loss="negative_datewise_pearson_ic")

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind="lstm_graph", version=1, params=self.params,
            feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
            model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        _, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        if saved.get("kind") != "lstm_graph" or saved.get("version") != 1:
            raise ValueError("unsupported LSTM graph checkpoint")
        model = cls()
        model.params = _parameters(saved["params"])
        model.feature_columns = list(saved["feature_columns"])
        model.input_dim = len(model.feature_columns)
        model.model = _network(nn, model.params)
        model.model.load_state_dict(saved["state_dict"])
        model.model.eval()
        model.model_info, model.loss_history = saved["model_info"], saved["loss_history"]
        return model
