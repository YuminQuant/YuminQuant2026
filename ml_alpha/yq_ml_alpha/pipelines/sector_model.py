"""Route futures predictions to independently fitted sector models."""
from yq_ml_alpha.pipelines.sector_horizon import routed_config
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import re

import pandas as pd

from yq_ml_alpha.data.future_pool import future_products
from yq_ml_alpha.output.artifacts import validate_manifest, window_artifact_path


def sector_id(sector):
    name = re.sub(r"[^a-z0-9]+", "_", sector.lower()).strip("_")
    if not name:
        raise ValueError(f"invalid sector name: {sector}")
    return name


def sector_names(mapping):
    names = list(dict.fromkeys(mapping.values()))
    if not names or len({sector_id(name) for name in names}) != len(names):
        raise ValueError("missing or conflicting sector directories")
    return names


class SectorModel:
    def __init__(self, config, window, dataset, model_class):
        self.mapping = dataset.sectors
        self.models = {}
        for name in sector_names(self.mapping):
            path = window_artifact_path(config.model.artifact_dir, window.window_id)
            path = path.parent / sector_id(name) / path.name
            sector = routed_config(replace(config, train_sector=name), window)
            validate_manifest(path, sector, window, dataset)
            self.models[name] = model_class.load(path)

    @contextmanager
    def prediction_session(self):
        with ExitStack() as stack:
            for model in self.models.values():
                stack.enter_context(model.prediction_session())
            yield

    def predict(self, data, context):
        products = future_products(data["ts_code"])
        groups = products.map(self.mapping)
        if groups.isna().any():
            raise ValueError(f"unmapped futures products: {products[groups.isna()].unique()}")
        scores = pd.Series(index=data.index, dtype="float32")
        for name, positions in data.groupby(groups, sort=False).indices.items():
            part = data.iloc[positions]
            result = self.models[name].predict(part, context)
            if not result.index.equals(part.index):
                raise ValueError(f"misaligned sector scores: {name}")
            scores.iloc[positions] = result.to_numpy()
        return scores
