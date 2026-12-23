"""Rendering and GPU inference for the two frozen SigLIP views."""
from __future__ import annotations

from collections import deque
from contextlib import closing
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from yq_ml_alpha.calendar import TradingCalendar
from yq_ml_alpha.data.stores import daily_path, read_keyed_daily
from yq_ml_alpha.features.bar_panel import BAR_FEATURES
from yq_ml_alpha.features.rawbar import RawBarProvider
from yq_ml_alpha.features.siglip_embeddings import DATASETS, MODEL_ID, MODEL_REVISION, WIDTH, embedding_schema
from yq_ml_alpha.output import artifact_io
from yq_ml_alpha.output.file_lock import daily_file_lock


SIZE = 384
CHIP_COLUMNS = [f"chip_age_{age}_{price:02d}" for age in range(6) for price in range(32)]
WEEK_COLUMNS = ["open", "high", "low", "close", "volume"]
CHIP_COLORS = ("#470072", "#a11a78", "#ec562d", "#f57b25", "#ffc259", "#fff09c")
X_DAILY = np.linspace(7, 377, 60).round().astype(int)
X_WEEKLY = np.linspace(6, 257, 104).round().astype(int)


def stage_siglip_weights(output):
    output = Path(output).resolve()
    if output.drive.lower() == "c:":
        raise ValueError("SigLIP weights are not allowed on C:")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL_ID, revision=MODEL_REVISION, local_dir=output, cache_dir=output / ".cache",
        allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"], token=False,
    )
    marker = output / "yq_checkpoint.json"
    marker.write_text(json.dumps({"revision": MODEL_REVISION}) + "\n", encoding="utf-8")
    return marker


def _y_coordinates(prices, bottom):
    low, high = np.nanmin(prices), np.nanmax(prices)
    span = high - low
    fraction = (high - prices) / span if span > 0 else np.full_like(prices, 0.5)
    return 8 + (bottom - 8) * fraction


def _candles(draw, positions, prices, y, half_width):
    for x, bar, points in zip(positions, prices, y):
        if not np.isfinite(bar).all():
            continue
        o, h, l, c = points.tolist()
        color = "#bf2932" if bar[3] >= bar[0] else "#009759"
        draw.line((int(x), h, int(x), l), fill=color)
        draw.rectangle((int(x) - half_width, min(o, c), int(x) + half_width, max(o, c)), fill=color)


def render_r0(values):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (SIZE, SIZE), "white")
    draw = ImageDraw.Draw(image)
    bars = values[-60:]
    ma20 = np.lib.stride_tricks.sliding_window_view(values[:, 3], 20).mean(axis=1)
    y = _y_coordinates(np.column_stack((bars[:, :4], ma20)), 299)
    _candles(draw, X_DAILY, bars[:, :4], y[:, :4], 2)
    draw.line(list(zip(X_DAILY.tolist(), y[:, 4].tolist())), fill="#275883", width=2)
    volume = bars[:, 5]
    peak = volume.max()
    if peak > 0:
        for x, bar, height in zip(X_DAILY, bars, volume / peak * 61):
            color = "#bf2932" if bar[3] >= bar[0] else "#009759"
            draw.rectangle((int(x) - 2, 375 - float(height), int(x) + 2, 375), fill=color)
    return np.asarray(image)


def render_chip(weeks, masses, close):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (SIZE, SIZE), "white")
    draw = ImageDraw.Draw(image)
    relative_edges = np.linspace(-0.7, 0.7, 33)
    edges = close * np.exp(relative_edges)
    visible = np.flatnonzero(masses.sum(axis=0) > 0)
    if not len(visible):
        return np.asarray(image)
    prices = weeks[:, :4]
    low_bin, high_bin = int(visible[0]), int(visible[-1])
    levels = np.r_[prices.ravel(), edges[low_bin:high_bin + 2], close]
    coordinates = _y_coordinates(levels, 375)
    _candles(draw, X_WEEKLY, prices, coordinates[:prices.size].reshape(-1, 4), 1)
    chip_y, now_y = coordinates[prices.size:-1], coordinates[-1]
    draw.line((5, now_y, 378, now_y), fill="#b2b8c2")
    draw.line((263, 8, 263, 375), fill="#d0d0d0")
    bar_scale = 113 / masses.sum(axis=0).max()
    for price in visible:
        top, bottom = sorted(chip_y[price - low_bin:price - low_bin + 2])
        x = 264.0
        for color, mass in zip(CHIP_COLORS, masses[:, price]):
            if mass > 0:
                end = x + mass * bar_scale
                draw.rectangle((x, top, end, max(top, bottom - 1)), fill=color)
                x = end
    return np.asarray(image)


def _load_encoder(weights, device):
    import torch
    from transformers import SiglipVisionModel

    # Mount the pinned Hugging Face snapshot as an immutable release on the worker.
    model, loading = SiglipVisionModel.from_pretrained(
        str(weights), local_files_only=True, use_safetensors=True, attn_implementation="sdpa",
        torch_dtype=torch.bfloat16, output_loading_info=True,
    )
    cfg = model.config
    if (cfg.image_size, cfg.patch_size, cfg.hidden_size, cfg.num_hidden_layers) != (384, 14, WIDTH, 27):
        raise ValueError("Unexpected vision checkpoint, expected google/siglip-so400m-patch14-384")
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"Incomplete SigLIP vision checkpoint: {loading}")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("The SigLIP v1 GPU embedding release requires BF16 support")
    return model.eval().requires_grad_(False).to(device=device)


def _encode(model, device, images):
    import torch

    pixels = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2)
    pixels = pixels.to(dtype=model.dtype).mul_(2 / 255).sub_(1)
    with torch.inference_mode():
        return model(pixel_values=pixels).pooler_output.float().cpu().numpy()


def _write_embeddings(root, view, date, symbols, values, overwrite):
    path = daily_path(root, date)
    artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
    if values.shape != (len(symbols), WIDTH) or not np.isfinite(values).all():
        raise ValueError(f"Invalid SigLIP output on {date}: {values.shape}")
    schema = embedding_schema(view)
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), type=schema.field("embedding").type)
    table = pa.Table.from_arrays([pa.array(np.full(len(symbols), date, np.int32)), pa.array(symbols, type=pa.string()),
                                 vectors], schema=schema)
    with daily_file_lock(path):
        if not overwrite and artifact_io.exists(path):
            return
        destination = path if artifact_io.backend(path) else path.with_suffix(".tmp")
        with artifact_io.open_file(destination, "wb") as stream:
            pq.write_table(table, stream, compression="zstd")
        if destination != path:
            artifact_io.replace(destination, path)


def _r0_samples(raw, date, dates):
    result = raw.load_window_tensor(date, dates)
    return result.frame.ts_code.tolist(), result.tensors["bar"]


def _week_frame(days):
    frame = pd.concat(days, ignore_index=True)
    return frame.groupby("ts_code", sort=False).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"),
    )


def _chip_week_start(week, first):
    # Count completed trading weeks, skipping entire weeks with no session.
    ends = np.flatnonzero(week[:-1] != week[1:])
    completed = ends.searchsorted(first, side="right")
    return int(ends[completed - 105]) + 1 if completed > 104 else 0


def _chip_samples(raw, all_days, targets, chip_root):
    week = pd.PeriodIndex(pd.to_datetime(np.asarray(all_days).astype(str), format="%Y%m%d"), freq="W-FRI")
    start = _chip_week_start(week, all_days.index(min(targets)))
    stop = all_days.index(max(targets)) + 1
    dates = all_days[start:stop]
    completed = deque(maxlen=104)
    current_week = []
    aligned_weeks = None
    with closing(artifact_io.ordered_io_map(raw._read_prepared_session, dates, root=raw.root)) as reads:
        for i, (date, frame) in enumerate(zip(dates, reads), start):
            frame = frame.rename(columns={f"{name}__b000": name for name in BAR_FEATURES})
            current_week.append(frame[["ts_code", *WEEK_COLUMNS]])
            if i + 1 < len(week) and week[i] != week[i + 1]:
                completed.append(_week_frame(current_week))
                current_week.clear()
                aligned_weeks = None
            if date not in targets:
                continue
            chip = read_keyed_daily(chip_root, date, CHIP_COLUMNS).set_index("ts_code")
            current_close = frame.set_index("ts_code")["close"].reindex(chip.index).to_numpy(np.float32)
            if len(completed) < 104:
                yield date, [], ()
                continue
            if aligned_weeks is None:
                aligned_weeks = pd.concat(list(completed), axis=1)
            weekly = aligned_weeks.reindex(chip.index).to_numpy(np.float32).reshape(-1, 104, 5)
            masses = chip[CHIP_COLUMNS].to_numpy(np.float32).reshape(-1, 6, 32)
            keep = np.isfinite(current_close) & (current_close > 0) & np.isfinite(masses).all(axis=(1, 2))
            keep &= np.isfinite(weekly[:, :, :4]).all(axis=-1).sum(axis=1) == 104
            yield date, chip.index[keep].tolist(), zip(weekly[keep], masses[keep], current_close[keep])


def derive_siglip_views(data_root, start, end, view, weights, batch_size, *, device="cuda", overwrite=False,
                        output_root=None):
    import torch

    data_root = Path(data_root)
    output_root = Path(output_root) if output_root else data_root / "derived/stock" / DATASETS[view]
    if output_root.resolve().drive.lower() == "c:":
        raise ValueError("SigLIP output is not allowed on C:")
    if batch_size < 1 or start > end:
        raise ValueError("Expected a positive image batch size and an ordered date range")
    dates = TradingCalendar.load(data_root).dates
    targets = [i for i, date in enumerate(dates) if start <= date <= end and
               (overwrite or not artifact_io.exists(daily_path(output_root, date)))]
    if not targets:
        return
    weights = Path(weights)
    identity = json.loads((weights / "yq_checkpoint.json").read_text(encoding="utf-8"))
    if identity.get("revision") != MODEL_REVISION:
        raise ValueError(f"Expected the pinned SigLIP snapshot {MODEL_REVISION}")
    device = torch.device(device)
    model = _load_encoder(weights, device)
    raw = RawBarProvider(data_root / "chn_stock_data/daily/pv", list(BAR_FEATURES), {"lookback_sessions": 79})
    if view == "chip":
        inputs = _chip_samples(raw, dates, {dates[i] for i in targets}, data_root / "derived/stock/siglip_chip_age_v1")
    else:
        def r0_inputs():
            required = sorted({pos for i in targets for pos in range(max(0, i - 78), i + 1)})
            wanted = set(targets)
            active = deque()
            with closing(artifact_io.ordered_io_map(raw._read_prepared_session,
                                                    (dates[i] for i in required), root=raw.root)) as reads:
                for i, frame in zip(required, reads):
                    active.append(i)
                    raw._cache_put(dates[i], frame)
                    while active[0] < i - 78:
                        raw._session_cache.pop(dates[active.popleft()], None)
                    if i in wanted:
                        symbols, values = _r0_samples(raw, dates[i], dates[max(0, i - 78):i + 1])
                        yield dates[i], symbols, ((row,) for row in values)
        inputs = r0_inputs()
    render = render_chip if view == "chip" else render_r0
    for date, symbols, rows in inputs:
        started = perf_counter()
        output = np.empty((len(symbols), WIDTH), dtype=np.float32)
        images = []
        begin = 0
        for row in rows:
            images.append(render(*row))
            if len(images) == batch_size:
                output[begin:begin + len(images)] = _encode(model, device, images)
                begin += len(images)
                images.clear()
        if images:
            output[begin:] = _encode(model, device, images)
        _write_embeddings(output_root, view, date, symbols, output, overwrite)
        print(f"derive-siglip-embeddings view={view} date={date} rows={len(symbols)} "
              f"elapsed_s={perf_counter() - started:.2f}", flush=True)
        yield daily_path(output_root, date)
