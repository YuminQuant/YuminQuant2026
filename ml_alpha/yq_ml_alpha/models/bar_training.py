"""Date-batched training and validation for bar-panel networks."""
from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext
from typing import Any

import numpy as np
import pandas as pd

from yq_ml_alpha.models.bar_panel_model import (
    BarPanelAlphaModel, _bar_tensor_batch, _date_batches, _date_groups,
    _negative_ic_loss, normalize_bar_params,
)
from yq_ml_alpha.models.base import ModelContext
from yq_ml_alpha.models.torch_support import (
    _cpu_state_dict, _device, _diagnostics, _release_torch_memory, _set_seed, _torch_modules,
)


class _BarBatchTimings:
    """Accumulate host assembly time and device stream intervals for one split."""

    def __init__(self, torch, device):
        self.stream = torch.cuda.current_stream(device) if torch.device(device).type == "cuda" else None
        self.event = torch.cuda.Event if self.stream is not None else None
        self.seconds = dict(assembly_s=0.0, transfer_s=0.0, compute_s=0.0)
        self.events = []

    @contextmanager
    def measure(self, stage):
        if self.event is not None and stage != "assembly_s":
            start = self.event(enable_timing=True)
            end = self.event(enable_timing=True)
            start.record(self.stream)
            try:
                yield
            finally:
                end.record(self.stream)
                self.events.append((stage, start, end))
        elif stage == "transfer_s":
            yield
        else:
            start = time.perf_counter()
            try:
                yield
            finally:
                self.seconds[stage] += time.perf_counter() - start

    def report(self, split):
        if self.events:
            self.events[-1][2].synchronize()
        for stage, start, end in self.events:
            self.seconds[stage] += start.elapsed_time(end) / 1000
        self.events.clear()
        return {f"{split}_{stage}": seconds for stage, seconds in self.seconds.items()}


def _without_timing(_stage):
    return nullcontext()


class DatewiseICBarAlphaModel(BarPanelAlphaModel):
    """Bar panel estimator trained and selected by negative date-wise Pearson IC."""

    require_valid_loss = False
    chronological_training = False

    def _normalize_params(self, raw: dict[str, Any]) -> dict[str, Any]:
        return normalize_bar_params(raw)

    def _training_loss(self, torch, inputs, target):
        return _negative_ic_loss(torch, self.model(inputs), target)

    def _fit(
        self,
        train_data: pd.DataFrame,
        valid_data: pd.DataFrame,
        context: ModelContext,
        *,
        train_tensor: np.ndarray | None,
        valid_tensor: np.ndarray | None,
    ) -> None:
        fit_bar_panel(
            self, train_data, valid_data, context,
            train_tensor=train_tensor, valid_tensor=valid_tensor,
            validation_loss=_negative_ic_loss, loss_name="negative_datewise_pearson_ic",
            train_loss_log_key="bar_gru_train_loss",
            missing_loss_error="Bar panel model could not compute any finite train or validation IC loss",
            require_valid_loss=self.require_valid_loss,
            min_delta=float(context.model_params.get("min_delta", 1e-12)),
            chronological_training=self.chronological_training,
        )


def fit_bar_panel(
    alpha, train_data, valid_data, context, *,
    train_tensor, valid_tensor, validation_loss, loss_name, train_loss_log_key,
    missing_loss_error, validation_forward=None, train_full_date=False, require_valid_loss=False,
    min_delta=1e-12, chronological_training=False, profile_batches=False,
    target_columns=None, start_epoch=None, first_selection_epoch=1, prepared_inputs=False,
    validation_loss_on_device=False, epoch_observer=None, pointwise_loss=False,
):
    torch, nn = _torch_modules()
    alpha.params = alpha._normalize_params(context.model_params)
    diagnostics = _diagnostics(context)
    _set_seed(torch, int(alpha.params["seed"]))
    device = _device(torch, str(alpha.params["device"]))
    window_id = context.artifact_dir.name

    if train_data.empty:
        raise ValueError(f"{alpha.__class__.__name__} requires non-empty train_data")

    alpha.model = alpha._build_regressor(nn).to(device)
    if getattr(alpha, "_panel_inputs_normalized", False):
        alpha.model.panel_inputs_normalized = True
    optimizer = torch.optim.Adam(
        alpha.model.parameters(),
        lr=float(alpha.params["lr"]),
        weight_decay=float(alpha.params["weight_decay"]),
    )

    train_groups = _date_groups(train_data)
    valid_groups = _date_groups(valid_data) if not valid_data.empty else {}
    train_index = train_data.index
    positional_index = np.array_equal(train_index, np.arange(len(train_index)))
    min_rows = 1 if pointwise_loss else 2
    target_columns = context.label_column if target_columns is None else target_columns
    train_labels = train_data[target_columns].to_numpy(dtype="float32", na_value=np.nan, copy=True)
    valid_labels = {date: valid_data.loc[rows, target_columns].to_numpy(
                        dtype="float32", na_value=np.nan, copy=True)
                    for date, rows in valid_groups.items()}
    epochs = int(alpha.params["epochs"])
    patience = int(alpha.params["patience"])
    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    alpha.loss_history = []
    started_at = time.perf_counter()
    chronological_rng = np.random.default_rng(int(alpha.params["seed"])) if chronological_training else None

    for epoch in range(1, epochs + 1):
        if start_epoch is not None:
            start_epoch(epoch)
        train_timings = _BarBatchTimings(torch, device) if profile_batches else None
        valid_timings = _BarBatchTimings(torch, device) if profile_batches else None
        measure = train_timings.measure if train_timings is not None else _without_timing
        alpha.model.train()
        date_order = list(train_groups)
        rng = np.random.default_rng(int(alpha.params["seed"]) + epoch)
        if not chronological_training:
            rng.shuffle(date_order)
        train_loss_sum = 0.0
        train_count = 0

        for trade_date in date_order:
            rows = train_groups[trade_date]
            if len(rows) < min_rows:
                continue
            batch_size = int(alpha.params["batch_size"])
            if train_full_date:
                batches = (rows,)
            elif pointwise_loss:
                batches = (rows[start:start + batch_size] for start in range(0, len(rows), batch_size))
            elif chronological_rng is not None:
                shuffled = chronological_rng.permutation(rows)
                batches = (shuffled[start:start + batch_size] for start in range(0, len(shuffled), batch_size))
            else:
                batches = _date_batches(rows, batch_size, rng)
            for batch_rows in batches:
                if len(batch_rows) < min_rows:
                    continue
                x_tensor = y_tensor = loss = None
                try:
                    with measure("assembly_s"):
                        x_np = _training_bar_rows(train_data, context.feature_columns, batch_rows,
                                                  alpha.params, train_tensor, prepared_inputs)
                        label_rows = batch_rows if positional_index else train_index.get_indexer_for(batch_rows)
                        y_np = train_labels[label_rows]
                    with measure("transfer_s"):
                        x_tensor = torch.from_numpy(x_np).to(device)
                        y_tensor = torch.from_numpy(y_np).to(device)
                    with measure("compute_s"):
                        optimizer.zero_grad()
                        loss = alpha._backward_batch(torch, x_tensor, y_tensor)
                        if loss is None:
                            continue
                        optimizer.step()
                    batch_count = int(len(batch_rows))
                    with measure("transfer_s"):
                        train_loss_sum += float(loss.detach().cpu().item()) * batch_count
                    train_count += batch_count
                finally:
                    del x_tensor, y_tensor, loss

        train_loss = train_loss_sum / train_count if train_count else None
        valid_loss = evaluate_bar_panel(
            torch,
            alpha.model,
            valid_data,
            valid_groups,
            context,
            alpha.params,
            device,
            tensor=valid_tensor,
            loss_fn=validation_loss,
            forward=validation_forward,
            timings=valid_timings,
            labels=valid_labels,
            prepared_inputs=prepared_inputs,
            loss_on_device=validation_loss_on_device,
            min_rows=min_rows,
        )
        if require_valid_loss and valid_loss is None:
            raise ValueError(missing_loss_error)
        score_loss = valid_loss if valid_loss is not None else train_loss
        if score_loss is None:
            raise ValueError(missing_loss_error)
        if epoch_observer is not None:
            epoch_observer(epoch, score_loss, alpha.model)

        eligible = epoch >= first_selection_epoch
        is_best = eligible and score_loss + min_delta < best_loss
        if is_best:
            best_loss = float(score_loss)
            best_epoch = epoch
            best_state = _cpu_state_dict(alpha.model)
            stale_epochs = 0
        elif eligible and valid_groups:
            stale_epochs += 1

        timings = {}
        if profile_batches:
            timings.update(train_timings.report("train"))
            timings.update(valid_timings.report("valid"))
        row = {
            "window_id": window_id,
            "epoch": epoch,
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "best_loss": best_loss,
            "is_best": is_best,
            "stale_epochs": stale_epochs,
            "elapsed_seconds": time.perf_counter() - started_at,
            "device": str(device),
            "model_class": alpha.__class__.__name__,
            **timings,
        }
        alpha.loss_history.append(row)

        if diagnostics["enabled"] and diagnostics["print_epoch"]:
            train_text = "nan" if train_loss is None else f"{train_loss:.6g}"
            valid_text = "nan" if valid_loss is None else f"{valid_loss:.6g}"
            timing_text = "".join(f" {name}={value:.3f}" for name, value in timings.items())
            print(
                f"window={window_id} epoch={epoch} {train_loss_log_key}={train_text} "
                f"valid_loss={valid_text} best={best_loss:.6g} patience={stale_epochs}/{patience}{timing_text}",
                flush=True,
            )

        if eligible and valid_groups and patience > 0 and stale_epochs >= patience:
            break

    if best_state is not None:
        alpha.model.load_state_dict(best_state)
    alpha.model.to("cpu")
    _release_torch_memory(torch)
    alpha.model_info = {
        "window_id": window_id,
        "model_class": alpha.__class__.__name__,
        "alpha_id": context.alpha_id,
        "feature_count": len(context.feature_columns),
        "train_rows": int(len(train_data)),
        "valid_rows": int(len(valid_data)),
        "train_dates": int(len(train_groups)),
        "valid_dates": int(len(valid_groups)),
        "epochs_run": len(alpha.loss_history),
        "best_epoch": best_epoch,
        "best_loss": None if best_loss == float("inf") else best_loss,
        "device": str(device),
        "sequence_length": int(alpha.params["sequence_length"]),
        "input_size": int(alpha.params["input_size"]),
        "hidden_size": int(alpha.params["hidden_size"]),
        "num_layers": int(alpha.params["num_layers"]),
        "batch_size": int(alpha.params["batch_size"]),
        "epochs": int(alpha.params["epochs"]),
        "patience": int(alpha.params["patience"]),
        "lr": float(alpha.params["lr"]),
        "weight_decay": float(alpha.params["weight_decay"]),
        "loss": loss_name,
    }


def evaluate_bar_panel(
    torch, model, frame, groups, context, params, device, tensor: np.ndarray | None = None, *, loss_fn, forward=None,
    timings=None, labels=None, prepared_inputs=False, loss_on_device=False, min_rows=2,
) -> float | None:
    predict = model if forward is None else forward(model)
    measure = timings.measure if timings is not None else _without_timing

    def predict_rows(rows):
        with measure("assembly_s"):
            x_np = _training_bar_rows(frame, context.feature_columns, rows, params, tensor, prepared_inputs)
        with measure("transfer_s"):
            x_tensor = torch.from_numpy(x_np).to(device)
        with measure("compute_s"):
            return predict(x_tensor)

    return evaluate_date_batches(torch, model, frame, groups, context, params, predict_rows, loss_fn=loss_fn,
                                 timings=timings, labels=labels, loss_on_device=loss_on_device, min_rows=min_rows)


def _training_bar_rows(frame, columns, rows, params, tensor, prepared):
    if prepared:
        if rows[-1] - rows[0] + 1 == len(rows) and np.all(np.diff(rows) == 1):
            return tensor[rows[0]:rows[-1] + 1]
        return tensor[rows]
    return _bar_tensor_batch(frame, columns, rows, params, tensor)


def evaluate_date_batches(torch, model, frame, groups, context, params, predict_rows, *, loss_fn,
                          timings=None, labels=None, loss_on_device=False, min_rows=2) -> float | None:
    """Bound forward-pass memory while evaluating each full date."""
    if frame.empty or not groups:
        return None
    was_training = model.training
    model.eval()
    losses = []
    measure = timings.measure if timings is not None else _without_timing
    try:
        with torch.no_grad():
            for date, rows in groups.items():
                if len(rows) < min_rows:
                    continue
                predictions = []
                for start in range(0, len(rows), int(params["batch_size"])):
                    batch_rows = rows[start : start + int(params["batch_size"])]
                    scores = predict_rows(batch_rows)
                    with measure("transfer_s"):
                        predictions.append(scores.detach() if loss_on_device else scores.detach().cpu())
                pred = torch.cat(predictions)
                y_np = (frame.loc[rows, context.label_column].astype("float32").to_numpy()
                        if labels is None else labels[date])
                truth = torch.from_numpy(y_np)
                if loss_on_device:
                    truth = truth.to(pred.device)
                loss = loss_fn(torch, pred, truth)
                if loss is not None:
                    losses.append(float(loss.item()))
    finally:
        model.train(was_training)
    if not losses:
        return None
    return float(np.mean(losses))


def evaluate_datewise_ic(torch, model, frame, groups, context, params, predict_rows) -> float | None:
    return evaluate_date_batches(torch, model, frame, groups, context, params, predict_rows,
                                 loss_fn=_negative_ic_loss)
