"""Title-only adaptation of the DFZQ ASAS Transformer-CNN."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from yq_ml_alpha.data.report_events import clean_report_titles, revision_quantiles
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.pipelines.report_sentiment import ReportTitleAlphaModel


def _network(torch, nn, params, vocabulary_size):
    width, length = params["embedding_width"], params["max_title_chars"]

    class TitleEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocabulary_size, width, padding_idx=0)
            self.position = nn.Embedding(length, width)
            self.encoder = nn.ModuleList([
                nn.TransformerEncoderLayer(width, params["attention_heads"], params["feedforward_width"],
                                           dropout=params["dropout"], batch_first=True)
                for _ in range(2)
            ])
            channels, kernel = params["conv_channels"], params["kernel_size"]
            self.conv = nn.Conv1d(width, channels, kernel, padding=kernel // 2)
            self.output = nn.Sequential(nn.Dropout(params["dropout"]), nn.Linear(2 * channels, 1),
                                        nn.Tanh() if params["output_activation"] == "tanh" else nn.Identity())
            self.register_buffer("positions", torch.arange(length), persistent=False)

        def forward(self, tokens):
            padding = tokens.eq(0)
            hidden = self.embedding(tokens) + self.position(self.positions[:tokens.shape[1]])
            for layer in self.encoder:
                hidden = layer(hidden, src_key_padding_mask=padding)
            mask = padding.unsqueeze(1)
            local = self.conv(hidden.masked_fill(padding.unsqueeze(-1), 0).transpose(1, 2)).relu()
            average = local.masked_fill(mask, 0).sum(dim=2) / (~mask).sum(dim=2)
            maximum = local.masked_fill(mask, -torch.inf).amax(dim=2)
            return self.output(torch.cat((average, maximum), dim=1)).squeeze(1)

    return TitleEncoder()


class ReportASASTitleAlphaModel(ReportTitleAlphaModel):
    @classmethod
    def check_dependencies(cls):
        _torch_modules()
        from importlib.util import find_spec

        if find_spec("scipy") is None:
            raise ImportError("ASAS requires scipy for the report revision label transform")

    def _encode(self, titles):
        length = self.params["max_title_chars"]
        result = np.zeros((len(titles), length), dtype=np.int32)
        for row, title in enumerate(titles):
            ids = [self.vocabulary.get(char, 1) for char in title[:length]]
            result[row, :len(ids)] = ids
        return result

    def _split(self, frame, label):
        titles = list(clean_report_titles(frame))
        target = frame[label].to_numpy(dtype=np.float64, na_value=np.nan)
        keep = np.isfinite(target) & np.asarray([bool(title) for title in titles], dtype=bool)
        if keep.sum() < 2:
            raise ValueError("ASAS requires at least two usable labeled titles in each split")
        return [title for title, selected in zip(titles, keep) if selected], target[keep]

    def fit(self, train_data, valid_data, context):
        from scipy.special import ndtri

        if context.model_search:
            raise ValueError("ASAS requires fixed parameters")
        torch, nn = _torch_modules()
        self.params = params = dict(context.model_params)
        if params.setdefault("output_activation", "tanh") != "tanh":
            raise ValueError("ASAS training requires a tanh sentiment head")
        length, width, heads, kernel = (params[key] for key in
                                        ("max_title_chars", "embedding_width", "attention_heads", "kernel_size"))
        if min(length, width, heads, kernel, params["batch_size"], params["epochs"]) <= 0 or width % heads or kernel % 2 == 0:
            raise ValueError("ASAS requires positive dimensions, embedding width divisible by heads, and an odd kernel")
        train_titles, train_target = self._split(train_data, context.label_column)
        valid_titles, valid_target = self._split(valid_data, context.label_column)
        counts = Counter(char for title in train_titles for char in title[:length])
        self.vocabulary = {char: index for index, char in enumerate(
            sorted(counts, key=lambda char: (-counts[char], char)), start=2)}
        values, quantiles = revision_quantiles(train_target)
        train_x = torch.from_numpy(self._encode(train_titles))
        valid_x = torch.from_numpy(self._encode(valid_titles))
        train_y = torch.from_numpy(ndtri(np.interp(train_target, values, quantiles)).astype(np.float32))
        valid_y = torch.from_numpy(ndtri(np.interp(valid_target, values, quantiles)).astype(np.float32))
        del train_titles, valid_titles
        _set_seed(torch, params["seed"])
        device = _device(torch, params["device"])
        self.model = _network(torch, nn, params, len(self.vocabulary) + 2).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=params["lr"])
        rng = torch.Generator().manual_seed(params["seed"])
        batch_size = params["batch_size"]
        diagnostics = _diagnostics(context)
        self.loss_history = []
        best_loss, best_epoch, stale, state = float("inf"), 0, 0, None
        for epoch in range(1, params["epochs"] + 1):
            self.model.train()
            total = torch.zeros((), device=device)
            for rows in torch.randperm(len(train_x), generator=rng).split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = (self.model(train_x[rows].to(device)) - train_y[rows].to(device)).square().mean()
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(rows)
            train_loss = float(total / len(train_x))
            self.model.eval()
            total = torch.zeros((), device=device)
            with torch.inference_mode():
                for x, y in zip(valid_x.split(batch_size), valid_y.split(batch_size)):
                    total += (self.model(x.to(device)) - y.to(device)).square().sum()
            valid_loss = float(total / len(valid_x))
            if not np.isfinite([train_loss, valid_loss]).all():
                raise ValueError(f"Nonfinite ASAS loss at epoch {epoch}")
            improved = valid_loss < best_loss
            if improved:
                best_loss, best_epoch, stale, state = valid_loss, epoch, 0, _cpu_state_dict(self.model)
            else:
                stale += 1
            self.loss_history.append(dict(epoch=epoch, train_mse=train_loss, valid_mse=valid_loss,
                                          is_best=improved, stale_epochs=stale))
            if diagnostics["enabled"] and diagnostics["print_epoch"]:
                print(f"ml-alpha asas window={context.artifact_dir.name} epoch={epoch} "
                      f"train_mse={train_loss:.6g} valid_mse={valid_loss:.6g} "
                      f"patience={stale}/{params['patience']}", flush=True)
            if params["patience"] > 0 and stale >= params["patience"]:
                break
        self.model.load_state_dict(state)
        self.model.to("cpu").eval()
        self.info = dict(train_reports=len(train_x), valid_reports=len(valid_x), vocabulary_size=len(self.vocabulary),
                         epochs_run=len(self.loss_history), best_epoch=best_epoch, best_valid_mse=best_loss,
                         device=str(device), params=params)

    def predict(self, data, context):
        torch, _ = _torch_modules()
        titles = list(clean_report_titles(data))
        rows = [row for row, title in enumerate(titles) if title]
        result = np.full(len(data), np.nan, dtype=np.float32)
        if not rows:
            return pd.Series(result, index=data.index)
        device = _device(torch, self.params["device"])
        self.model.to(device).eval()
        batch = self.params["prediction_batch_size"]
        try:
            with torch.inference_mode():
                for start in range(0, len(rows), batch):
                    selected = rows[start:start + batch]
                    x = torch.from_numpy(self._encode([titles[row] for row in selected])).to(device)
                    result[selected] = self.model(x).cpu().numpy()
        finally:
            self.model.to("cpu")
        return pd.Series(result, index=data.index)

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(params=self.params, vocabulary=self.vocabulary,
                                    state_dict=_cpu_state_dict(self.model)), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        model = cls()
        model.params, model.vocabulary = saved["params"], saved["vocabulary"]
        # Legacy checkpoints used an unbounded linear sentiment score.
        model.params.setdefault("output_activation", "linear")
        model.model = _network(torch, nn, model.params, len(model.vocabulary) + 2)
        model.model.load_state_dict(saved["state_dict"])
        return model

    def write_diagnostics(self, context):
        info = context.artifact_dir / "model_info.json"
        history = context.artifact_dir / "loss_history.parquet"
        artifact_io.write_text(info, json.dumps(self.info, ensure_ascii=False, indent=2), encoding="utf-8")
        artifact_io.write_parquet(pd.DataFrame(self.loss_history), history, index=False)
        return [info, history]
