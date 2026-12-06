"""Versioned visual embeddings shared by the SigLIP workflows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from yq_ml_alpha.data.stores import daily_path
from yq_ml_alpha.data.daily_tensor_sequence import shared_prediction_day
from yq_ml_alpha.features.base import FeatureProvider
from yq_ml_alpha.output import artifact_io


MODEL_ID = "google/siglip-so400m-patch14-384"
MODEL_REVISION = "9fdffc58afc957d1a03a25b10dba0329ab15c2a3"
WIDTH = 1152
VISUAL_COLUMNS = tuple(f"visual_{i:04d}" for i in range(WIDTH))
DATASETS = {"kline": "siglip_kline_r0_v1", "chip": "siglip_kline_chip_v1"}
KEYS = ["trade_date", "ts_code"]


def embedding_schema(view):
    return pa.schema(
        [("trade_date", pa.int32()), ("ts_code", pa.string()),
         ("embedding", pa.list_(pa.field("element", pa.float32()), WIDTH))],
        metadata={b"dataset": DATASETS[view].encode(), b"encoder": MODEL_ID.encode(),
                  b"revision": MODEL_REVISION.encode(), b"encoder_dtype": b"bfloat16"},
    )


def read_embedding(root, date, view):
    path = daily_path(root, date)
    with artifact_io.open_parquet(path) as reader:
        schema = reader.schema_arrow
        expected = embedding_schema(view)
        if not schema.equals(expected, check_metadata=True):
            raise ValueError(f"Unexpected SigLIP embedding schema or revision: {path}")
        table = reader.read(columns=[*KEYS, "embedding"])
    vectors = table["embedding"].combine_chunks()
    keys = table.select(KEYS).to_pandas()
    values = vectors.values.to_numpy(zero_copy_only=False).reshape(-1, WIDTH)
    if keys.ts_code.duplicated().any() or not (keys.trade_date == date).all() or not np.isfinite(values).all():
        raise ValueError(f"Invalid SigLIP embedding rows: {path}")
    return keys, values


class SiglipEmbeddingProvider(FeatureProvider):
    def __init__(self, config):
        self.root = Path(config.features.root)
        self.view = config.features.params["view"]
        self.feature_columns = list(VISUAL_COLUMNS)

    def dataset_identity(self):
        return {"dataset": DATASETS[self.view], "encoder": MODEL_ID, "revision": MODEL_REVISION}

    def load(self, trade_date):
        keys, values = shared_prediction_day(
            ("siglip_embedding", self.root, self.view, trade_date),
            lambda: read_embedding(self.root, trade_date, self.view),
        )
        return pd.concat([keys, pd.DataFrame(values, columns=self.feature_columns)], axis=1, copy=False)
