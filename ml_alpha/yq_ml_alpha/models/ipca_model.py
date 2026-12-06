"""CPU instrumented principal component regression and risk momentum."""
import json

import numpy as np
import pandas as pd

from yq_ml_alpha.models.base import AlphaModel
from yq_ml_alpha.output import artifact_io


def _cross_sections(frame, context):
    for _, day in frame.groupby("trade_date", sort=True):
        z = day[context.feature_columns].to_numpy(dtype=np.float64)
        target = day[context.label_column].to_numpy(dtype=np.float64, na_value=np.nan)
        keep = np.isfinite(target)
        if keep.any():
            yield z[keep], target[keep]


def _statistics(frame, context, components):
    grams, moments, target_squares, counts = [], [], [], []
    for z, target in _cross_sections(frame, context):
        if len(z) < components:
            continue
        grams.append(z.T @ z)
        moments.append(z.T @ target)
        target_squares.append(target @ target)
        counts.append(len(z))
    if len(counts) < components:
        raise ValueError("IPCA needs at least as many training cross-sections as latent factors")
    return np.stack(grams), np.stack(moments), np.array(target_squares), np.array(counts)


def _solve(matrix, vector, ridge):
    # A small relative ridge makes constant, missing or collinear instruments solvable.
    width = matrix.shape[-1]
    scale = np.maximum(np.trace(matrix, axis1=-2, axis2=-1) / width, np.finfo(np.float64).eps)
    regularized = matrix + ridge * scale[..., None, None] * np.eye(width)
    return np.linalg.solve(regularized, vector[..., None])[..., 0]


def _estimate_factor_returns(gamma, grams, moments, ridge):
    covariance = gamma.T @ grams @ gamma
    return _solve(covariance, moments @ gamma, ridge)


def _estimate_loadings(factors, grams, moments, ridge):
    _, width, _ = grams.shape
    components = factors.shape[1]
    outer = (factors[:, :, None] * factors[:, None, :]).reshape(len(factors), -1)
    normal = (outer.T @ grams.reshape(len(factors), -1)).reshape(components, components, width, width)
    normal = normal.transpose(2, 0, 3, 1).reshape(width * components, width * components)
    cross = moments.T @ factors
    loadings = _solve(normal, cross.reshape(-1), ridge).reshape(width, components)
    # Reproject returns after this basis change so the fitted values stay in the same coordinates.
    return np.linalg.qr(loadings, mode="reduced")[0]


def _predictive_metrics(frame, context, coefficient):
    count, squares, baseline, rank_ics = 0, 0.0, 0.0, []
    for z, target in _cross_sections(frame, context):
        score = z @ coefficient
        residual = score - target
        count += len(score)
        squares += residual @ residual
        baseline += target @ target
        ranks = pd.DataFrame({"score": score, "target": target}).rank().to_numpy(copy=True)
        ranks -= ranks.mean(axis=0)
        scale = np.linalg.norm(ranks[:, 0]) * np.linalg.norm(ranks[:, 1])
        if scale > 0:
            rank_ics.append(float(ranks[:, 0] @ ranks[:, 1] / scale))
    if not count:
        raise ValueError("IPCA validation has no finite labels")
    return dict(
        valid_rows=count, valid_mse=float(squares / count),
        valid_predictive_r2=float(1 - squares / baseline) if baseline else None,
        valid_rank_ic=float(np.mean(rank_ics)) if rank_ics else None,
    )


class IPCADailyModel(AlphaModel):
    prediction_inputs_readonly = True
    prediction_replay_safe = True
    prediction_cpu_parallel = True

    @staticmethod
    def make_feature_provider(config):
        from yq_ml_alpha.features.ipca_daily import IPCADailyProvider

        if config.features.type != "ipca_daily":
            raise ValueError("IPCADailyModel requires ipca_daily instruments")
        return IPCADailyProvider(config)

    def fit(self, train_data, valid_data, context):
        params = context.model_params
        components = int(params["latent_factors"])
        iterations = int(params["max_iterations"])
        tolerance = float(params["tolerance"])
        ridge = float(params["ridge"])
        width = len(context.feature_columns)
        if not (0 < components <= width and iterations > 0 and tolerance > 0 and ridge > 0):
            raise ValueError("invalid IPCA ALS settings")
        grams, moments, target_squares, counts = _statistics(train_data, context, components)
        portfolios = moments / counts[:, None]
        centered = portfolios - portfolios.mean(axis=0)
        _, vectors = np.linalg.eigh(centered.T @ centered)
        gamma = vectors[:, -components:][:, ::-1]
        factors = _estimate_factor_returns(gamma, grams, moments, ridge)
        loss_history = []
        previous = np.inf
        rows = int(counts.sum())
        for iteration in range(1, iterations + 1):
            gamma = _estimate_loadings(factors, grams, moments, ridge)
            factors = _estimate_factor_returns(gamma, grams, moments, ridge)
            fitted = factors @ gamma.T
            residual = target_squares - 2 * np.einsum("ti,ti->t", fitted, moments)
            residual += np.einsum("ti,tij,tj->t", fitted, grams, fitted, optimize=True)
            mse = max(0.0, float(residual.sum() / rows))
            loss_history.append({"iteration": iteration, "train_reconstruction_mse": mse})
            if context.diagnostics.get("print_epoch"):
                print(f"ipca iteration={iteration} train_reconstruction_mse={mse:.8g}", flush=True)
            if np.isfinite(previous) and abs(previous - mse) <= tolerance * max(previous, np.finfo(float).eps):
                break
            previous = mse
        self.gamma = gamma
        self.premia = factors.mean(axis=0)
        self.coefficient = self.gamma @ self.premia
        self.feature_columns = tuple(context.feature_columns)
        self.loss_history = loss_history
        self.metrics = {
            "window_id": context.artifact_dir.name,
            "latent_factors": components,
            "train_rows": rows,
            "train_dates": len(counts),
            "iterations": iteration,
            **_predictive_metrics(valid_data, context, self.coefficient),
        }
        print(f"ipca validation {json.dumps(self.metrics)}", flush=True)

    def predict(self, data, context):
        if tuple(context.feature_columns) != self.feature_columns:
            raise ValueError("IPCA input column order differs from the checkpoint")
        score = data[context.feature_columns].to_numpy(dtype=np.float64) @ self.coefficient
        return pd.Series(score, index=data.index, dtype=np.float32)

    def write_diagnostics(self, context):
        paths = []
        for flag, filename, payload in (
            ("write_model_info", "model_info.json", self.metrics),
            ("write_loss_history", "loss_history.json", self.loss_history),
        ):
            if context.diagnostics.get(flag):
                path = context.artifact_dir / filename
                artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
                with artifact_io.open_file(path, "w", encoding="utf-8") as output:
                    json.dump(payload, output, indent=2)
                paths.append(path)
        return paths
