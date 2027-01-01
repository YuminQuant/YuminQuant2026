from __future__ import annotations
from yq_ml_alpha.output import artifact_io as data_io
from yq_ml_alpha.data.stores import KEY_COLUMNS, MINUTE_KEY_COLUMNS
from yq_ml_alpha.factor_registry import FactorRegistration, factor_registration

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Optional, Tuple

try:
    import tomllib as _tomllib

    _TOML_BINARY_LOAD = True
except ModuleNotFoundError:  # pragma: no cover
    try:
        import tomli as _tomllib

        _TOML_BINARY_LOAD = True
    except ModuleNotFoundError:
        import toml as _tomllib

        _TOML_BINARY_LOAD = False


DateRange = Tuple[int, int]
OptionalDateRange = Optional[DateRange]
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DatesConfig:
    train: DateRange
    valid: OptionalDateRange = None
    predict: OptionalDateRange = None


@dataclass(frozen=True)
class SampleConfig:
    train_frequency: str
    predict_frequency: str | None = None


@dataclass(frozen=True)
class TrainSchemeConfig:
    type: str = "static"
    refit_frequency: str = "monthly"
    min_train_days: int = 756
    valid_days: int = 252
    validation_lookback: str | None = None
    train_lookback: str | None = None
    train_sample_count: int = 0
    validation_sample_count: int = 0
    validation_ratio: float | None = None
    validation_unit: str = "dates"
    prediction_activation: str = "purge"
    start_from_features: bool = False


@dataclass(frozen=True)
class PreprocessConfig:
    cross_section_transform: str = "none"
    feature_fill_value: float = 0.0
    future_sector_ic_align: bool = False
    future_sector_ic_summary_root: str = "backtest/future/minute_1m"
    future_sector_map: str | None = None


@dataclass(frozen=True)
class PostprocessConfig:
    pass


@dataclass(frozen=True)
class AuxiliaryLabelConfig:
    id: str
    lookahead_days: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("auxiliary label.id must be a nonempty string")
        horizon = self.lookahead_days
        if horizon is not None and (isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 0):
            raise ValueError("auxiliary label.lookahead_days must be a non-negative integer")


@dataclass(frozen=True)
class LabelConfig:
    id: str
    root: Path = Path("data/label/stock/daily")
    lookahead_days: int | None = None
    auxiliary: tuple[AuxiliaryLabelConfig, ...] = ()
    neutralize: str = "none"

    def __post_init__(self) -> None:
        if not isinstance(self.auxiliary, tuple) or any(
            not isinstance(label, AuxiliaryLabelConfig) for label in self.auxiliary
        ):
            raise ValueError("label.auxiliary must contain AuxiliaryLabelConfig entries")
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("primary and auxiliary label IDs must be unique")

    @property
    def columns(self) -> list[str]:
        return [self.id, *(label.id for label in self.auxiliary)]


@dataclass(frozen=True)
class UniverseConfig:
    id: str = "mkt_all"


@dataclass(frozen=True)
class FiltersConfig:
    exclude_limit: bool = True
    exclude_st: bool = True
    exclude_bj: bool = True
    future_liquidity_enabled: bool = False
    future_pool_id: str = "liquidity_001"
    exclude_new_listings: bool = False


@dataclass(frozen=True)
class FeaturesConfig:
    type: str
    root: Path
    columns: list[str] | str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MaterializeConfig:
    cache_dir: Path = Path("data/model_workspace/cache")
    predict_batch_size: int = 20
    tensor_storage: str = "memory"
    prediction_lookback_sessions: int = 60


@dataclass(frozen=True)
class DiagnosticsConfig:
    enabled: bool = False
    print_epoch: bool = False
    write_loss_history: bool = False
    write_model_info: bool = False
    write_window_summary: bool = False


@dataclass(frozen=True)
class ModelConfig:
    name: str
    class_path: str
    artifact_dir: Path
    params: dict[str, Any] = field(default_factory=dict)
    search: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OutputConfig:
    kind: str = "signal"
    id: str = ""
    root: Path = Path("data/models")
    asset: str = "stock"
    frequency: str = "daily"
    base_root: Path | None = Path("data/chn_stock_data/daily/pv")
    write_metadata: bool = True


@dataclass(frozen=True)
class MlAlphaConfig:
    run_id: str
    alpha_id: str
    dates: DatesConfig
    sample: SampleConfig
    train_scheme: TrainSchemeConfig
    label: LabelConfig
    universe: UniverseConfig
    filters: FiltersConfig
    preprocess: PreprocessConfig
    postprocess: PostprocessConfig
    features: FeaturesConfig
    materialize: MaterializeConfig
    diagnostics: DiagnosticsConfig
    model: ModelConfig
    output: OutputConfig
    factor_id: str | None = None
    registration: FactorRegistration | None = None
    data_root: Path = Path("data")
    output_root: Path = Path("data/models")
    data_version: str = "unversioned"
    calendar_exchange: str = "SSE"
    train_group: str = "all"
    train_sector: str | None = None

    @property
    def key_columns(self) -> list[str]:
        return MINUTE_KEY_COLUMNS if self.features.type == "minute_factor_frame" else KEY_COLUMNS

    @property
    def tags(self) -> tuple[str, ...]:
        return self.registration.tags if self.registration is not None else ()


def _read_toml(config_path: Path):
    if _TOML_BINARY_LOAD:
        with data_io.open_file(config_path, "rb") as file:
            return _tomllib.load(file)
    return _tomllib.loads(data_io.read_text(config_path, encoding="utf-8"))


def load_config(path: str | Path) -> MlAlphaConfig:
    config_path = Path(path)
    raw = _read_toml(config_path)
    data_root = _project_path(raw.get("data_root", "data"))
    factor_id = raw.get("factor_id")
    output = raw.get("output", {})
    output_kind = str(output.get("kind", "factor" if factor_id else "signal")).strip().lower()
    output_id = str(output.get("id", factor_id or raw.get("alpha_id", ""))).strip()
    run_id = str(raw.get("run_id", factor_id or "")).strip()
    alpha_id = str(raw.get("alpha_id", output_id)).strip()
    if not run_id:
        run_id = _required(raw, "run_id")
    if not alpha_id:
        alpha_id = _required(raw, "alpha_id")
    if not output_id:
        output_id = alpha_id
    if factor_id is not None:
        factor_id = str(factor_id).strip()
        if not factor_id:
            raise ValueError("factor_id cannot be empty")
        if output_id != factor_id:
            raise ValueError("factor output.id must match factor_id")
        if run_id.startswith("mdl_") or alpha_id.startswith("mdl_"):
            raise ValueError("factor configs must not use mdl_* run_id or alpha_id")
        if factor_id.startswith("e2e_fct_"):
            raise ValueError("factor configs must use semantic factor_id, not e2e_fct_*")
    default_output_root = "data/factors" if output_kind == "factor" else "data/models"
    output_root = _project_path(output.get("root", raw.get("output_root", default_output_root)))

    dates = raw.get("dates", {})
    label = raw.get("label", {})
    universe = raw.get("universe", {})
    filters = raw.get("filters", {})
    preprocess = raw.get("preprocess", {})
    postprocess = raw.get("postprocess", {})
    features = raw.get("features", {})
    materialize = raw.get("materialize", {})
    if "cache_samples" in materialize:
        raise ValueError("materialize.cache_samples has been removed; delete this setting")
    diagnostics = raw.get("diagnostics", {})
    model = raw.get("model", {})

    model_params = dict(model.get("params", {}))
    legacy_search = model_params.pop("search", {})
    model_search = dict(model.get("search", legacy_search))
    feature_type = _required(features, "type", "features.type")
    minute_frame = feature_type == "minute_factor_frame"
    stock_signal = output_kind == "signal" and output.get("asset", "stock") == "stock" and not minute_frame
    exclude_new = filters.get("exclude_new_listings", stock_signal)
    if not isinstance(exclude_new, bool) or (exclude_new and not stock_signal):
        raise ValueError("filters.exclude_new_listings is a boolean stock model option")
    neutralize = label.get("neutralize", "none")
    if neutralize != "none" and (not stock_signal or feature_type != "factor_frame"
                                 or label.get("auxiliary") or preprocess.get("cross_section_transform", "none")
                                 not in {"none", "zscore_fill_rank_gauss_raw_label"}):
        raise ValueError("label.neutralize requires a stock factor_frame and one untransformed label")
    future_liquidity_enabled = filters.get("future_liquidity_enabled", minute_frame)
    future_sector_ic_align = preprocess.get("future_sector_ic_align", False)
    if not isinstance(future_liquidity_enabled, bool) or not isinstance(future_sector_ic_align, bool):
        raise ValueError("future_liquidity_enabled and future_sector_ic_align must be boolean")
    if not minute_frame and (future_liquidity_enabled or future_sector_ic_align):
        raise ValueError("futures liquidity and sector IC settings require minute_factor_frame")
    future_pool_id = filters.get("future_pool_id", "liquidity_001")
    if not isinstance(future_pool_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", future_pool_id):
        raise ValueError("filters.future_pool_id must be a nonempty pool ID")
    if minute_frame and (output_kind != "signal" or output.get("frequency") != "minute_1m"):
        raise ValueError("minute_factor_frame requires a signal output with frequency='minute_1m'")
    if minute_frame and "base_root" in output:
        raise ValueError("minute_factor_frame uses prediction keys for coverage; omit output.base_root")
    if minute_frame:
        _required(label, "root", "label.root")
    train_scheme = TrainSchemeConfig(**{**TrainSchemeConfig().__dict__, **raw.get("train_scheme", {})})
    _validate_train_scheme(train_scheme)

    group = raw.get("train_group", {})
    mode = group.get("mode", "all")
    sector = group.get("sector")
    if mode not in ("all", "future_sector") or (mode == "future_sector" and
            (not minute_frame or future_sector_ic_align)):
        raise ValueError("future_sector requires minute factors without sector IC alignment")
    if sector is not None and (mode != "future_sector" or not isinstance(sector, str) or not sector):
        raise ValueError("train_group.sector requires future_sector mode and a sector name")

    return MlAlphaConfig(
        train_group=mode,
        train_sector=sector,
        data_version=str(raw.get("data_version", "unversioned")),
        calendar_exchange=str(raw.get("calendar_exchange", "SHFE" if minute_frame else "SSE")).strip().upper(),
        run_id=run_id,
        alpha_id=alpha_id,
        dates=DatesConfig(
            train=_required_date_pair(dates, "train"),
            valid=_optional_date_pair(dates, "valid"),
            predict=_optional_date_pair(dates, "predict"),
        ),
        sample=_sample_config(raw.get("sample", {})),
        train_scheme=train_scheme,
        label=LabelConfig(
            id=_required(label, "id", "label.id"),
            root=_project_path(label.get("root", data_root / "label" / "stock" / "daily")),
            lookahead_days=label.get("lookahead_days"),
            auxiliary=_auxiliary_labels(label.get("auxiliary", [])),
            neutralize=neutralize,
        ),
        universe=UniverseConfig(id=universe.get("id", "mkt_all")),
        filters=FiltersConfig(
            exclude_limit=bool(filters.get("exclude_limit", True)),
            exclude_st=bool(filters.get("exclude_st", True)),
            exclude_bj=bool(filters.get("exclude_bj", True)),
            future_liquidity_enabled=future_liquidity_enabled,
            future_pool_id=future_pool_id,
            exclude_new_listings=exclude_new,
        ),
        preprocess=PreprocessConfig(
            cross_section_transform=preprocess.get("cross_section_transform", "none"),
            feature_fill_value=float(preprocess.get("feature_fill_value", 0.0)),
            future_sector_ic_align=future_sector_ic_align,
            future_sector_ic_summary_root=_relative_data_path(
                preprocess.get("future_sector_ic_summary_root", "backtest/future/minute_1m"),
                "preprocess.future_sector_ic_summary_root",
            ),
            future_sector_map=(
                _relative_data_path(preprocess["future_sector_map"], "preprocess.future_sector_map")
                if "future_sector_map" in preprocess else None
            ),
        ),
        postprocess=_postprocess_config(postprocess, data_root),
        features=parse_features_config(features, data_root),
        materialize=MaterializeConfig(
            cache_dir=_project_path(materialize.get("cache_dir", data_root / "model_workspace" / run_id / "cache")),
            predict_batch_size=max(1, int(materialize.get("predict_batch_size", 20))),
            tensor_storage=str(materialize.get("tensor_storage", "memory")),
            prediction_lookback_sessions=int(materialize.get("prediction_lookback_sessions", 60)),
        ),
        diagnostics=DiagnosticsConfig(
            enabled=bool(diagnostics.get("enabled", False)),
            print_epoch=bool(diagnostics.get("print_epoch", False)),
            write_loss_history=bool(diagnostics.get("write_loss_history", False)),
            write_model_info=bool(diagnostics.get("write_model_info", False)),
            write_window_summary=bool(diagnostics.get("write_window_summary", False)),
        ),
        model=ModelConfig(
            name=_required(model, "name", "model.name"),
            class_path=_required(model, "class", "model.class"),
            artifact_dir=_project_path(model.get("artifact_dir", data_root / "model_workspace" / run_id / "artifacts")),
            params=model_params,
            search=model_search,
        ),
        output=OutputConfig(
            kind=output_kind,
            id=output_id,
            root=output_root,
            asset=str(output.get("asset", "stock")).strip().lower(),
            frequency=str(output.get("frequency", "daily")).strip().lower(),
            base_root=None if minute_frame else _project_path(
                output.get("base_root", data_root / "chn_stock_data" / "daily" / "pv")
            ),
            write_metadata=bool(output.get("write_metadata", True)),
        ),
        factor_id=factor_id,
        registration=factor_registration(factor_id, config_path) if factor_id is not None else None,
        data_root=data_root,
        output_root=output_root,
    )


def _auxiliary_labels(raw: Any) -> tuple[AuxiliaryLabelConfig, ...]:
    if not isinstance(raw, list):
        raise ValueError("label.auxiliary must be an array of tables")
    output = []
    for entry in raw:
        if not isinstance(entry, dict) or set(entry).difference({"id", "lookahead_days"}):
            raise ValueError("auxiliary labels support only id and lookahead_days, sharing label.root")
        output.append(AuxiliaryLabelConfig(
            id=_required(entry, "id", "label.auxiliary.id"),
            lookahead_days=entry.get("lookahead_days"),
        ))
    return tuple(output)


def _validate_train_scheme(section: TrainSchemeConfig) -> None:
    scheme = section.type.lower()
    ratio = section.validation_ratio
    if section.validation_lookback is not None:
        value = section.validation_lookback
        if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]*m", value):
            raise ValueError("validation_lookback must be positive calendar months, e.g. '3m'")
        calendar_refits = {
            "yearly", "yearly_end", "annual", "semiannual", "semiannual_end",
            "halfyear", "halfyear_end", "quarterly", "quarterly_end",
        }
        if (scheme != "rolling" or section.refit_frequency not in calendar_refits
                or section.train_lookback is None or ratio is not None
                or section.train_sample_count or section.validation_sample_count
                or section.prediction_activation != "purge"):
            raise ValueError("calendar validation requires annual, semiannual or quarterly rolling lookback "
                             "with purge and no sample-count/ratio split")
    if section.validation_unit not in {"dates", "rows"}:
        raise ValueError("validation_unit must be dates or rows")
    if section.validation_unit == "rows" and ratio is None:
        raise ValueError("row validation requires validation_ratio")
    if section.prediction_activation not in {"purge", "after_label_maturity"}:
        raise ValueError("prediction_activation must be purge or after_label_maturity")
    if section.prediction_activation == "after_label_maturity":
        if scheme not in {"rolling", "expanding"} or ratio is None:
            raise ValueError("after_label_maturity requires rolling/expanding with validation_ratio")
        if section.refit_frequency not in {"quarterly", "quarterly_end", "monthly", "monthly_end"}:
            raise ValueError("after_label_maturity requires monthly or quarterly refits")
    if section.start_from_features and section.prediction_activation != "after_label_maturity":
        raise ValueError("start_from_features requires after_label_maturity")
    if scheme == "static" and section.train_lookback is not None:
        raise ValueError("train_scheme.train_lookback is not supported for static")
    if scheme == "static" and ratio is not None:
        raise ValueError("train_scheme.validation_ratio is not supported for static")
    if section.train_lookback is not None:
        value = section.train_lookback
        if not isinstance(value, str) or not (
            (value.lower().endswith("y") and value[:-1].isdigit())
            or (value.lower().endswith("d") and value[:-1].isdigit())
            or (value.lower().endswith("m") and value[:-1].isdigit())
        ):
            raise ValueError("train_scheme.train_lookback must use 'Ny', 'Nm' or 'Nd', for example '24m'")
    if scheme == "rolling" and ratio is not None and section.train_lookback is None:
        raise ValueError("train_scheme.validation_ratio requires train_lookback for rolling")
    if ratio is not None and not 0.0 < float(ratio) < 1.0:
        raise ValueError("train_scheme.validation_ratio must be in (0, 1)")
    if ratio is not None and scheme not in {"rolling", "expanding"}:
        raise ValueError("train_scheme.validation_ratio is only supported for rolling/expanding")
    if ratio is not None and int(section.validation_sample_count) > 0:
        raise ValueError("train_scheme.validation_ratio cannot be used with validation_sample_count")
    if ratio is not None and int(section.train_sample_count) > 0:
        raise ValueError("train_scheme.validation_ratio cannot be used with train_sample_count")
    if section.train_lookback is not None and int(section.train_sample_count) > 0:
        raise ValueError("train_scheme.train_lookback cannot be used with train_sample_count")


def _sample_config(section: dict[str, Any]) -> SampleConfig:
    train_frequency = section.get("train_frequency")
    if not train_frequency:
        raise ValueError("missing required config value: sample.train_frequency")
    return SampleConfig(
        train_frequency=str(train_frequency),
        predict_frequency=section.get("predict_frequency"),
    )


def _postprocess_config(section: dict[str, Any], data_root: Path) -> PostprocessConfig:
    _ = data_root
    legacy_keys = {"neutralize", "neutralize_rust_binary", "neutralize_temp_root"} & set(section)
    if legacy_keys:
        keys = ", ".join(sorted(f"postprocess.{key}" for key in legacy_keys))
        raise ValueError(
            f"{keys} is no longer supported; move neutralization to "
            "model.params.neutralize so the model owns the Rust import call"
        )
    return PostprocessConfig()


def _relative_data_path(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a path relative to data_root")
    path = Path(value)
    if path.anchor or ".." in path.parts or path == Path("."):
        raise ValueError(f"{name} must be a path relative to data_root")
    return path.as_posix()


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _required(mapping: dict[str, Any], key: str, label: str | None = None) -> Any:
    if key not in mapping:
        raise ValueError(f"missing required config value: {label or key}")
    return mapping[key]


def _required_date_pair(section: dict[str, Any], key: str) -> DateRange:
    value = _required(section, key, f"dates.{key}")
    parsed = _parse_date_pair(value, f"dates.{key}", allow_empty=False)
    assert parsed is not None
    return parsed


def _optional_date_pair(section: dict[str, Any], key: str) -> OptionalDateRange:
    if key not in section:
        return None
    return _parse_date_pair(section[key], f"dates.{key}", allow_empty=True)


def _parse_date_pair(value: Any, label: str, allow_empty: bool) -> OptionalDateRange:
    if allow_empty and value == []:
        return None
    if not isinstance(value, list) or len(value) != 2:
        suffix = " or []" if allow_empty else ""
        raise ValueError(f"{label} must be [YYYYMMDD, YYYYMMDD]{suffix}")
    start, end = int(value[0]), int(value[1])
    if start > end:
        raise ValueError(f"{label} start must be <= end")
    return start, end


def parse_features_config(features: dict[str, Any], data_root: Path) -> FeaturesConfig:
    feature_type = _required(features, "type", "features.type")
    raw_params = features.get("params", {})
    params = dict(raw_params) if isinstance(raw_params, dict) else {}
    params.update(
        {key: value for key, value in features.items() if key not in {"type", "root", "columns", "params"}}
    )
    return FeaturesConfig(
        type=feature_type,
        root=_feature_root(features, feature_type, data_root),
        columns=_feature_columns(features.get("columns", [])),
        params=_normalize_feature_params(params),
    )


def _feature_columns(value: Any) -> list[str] | str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return [str(item) for item in value]
    raise ValueError("features.columns must be a list of column names or the string '__all__'")


def _feature_root(features: dict[str, Any], feature_type: str, data_root: Path) -> Path:
    if "root" in features:
        return _project_path(features["root"])
    if feature_type == "multi_bar_panel":
        return data_root
    raise ValueError("missing required config value: features.root")


def _normalize_feature_params(params: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(params)
    if "feature_cache_dir" in normalized:
        normalized["feature_cache_dir"] = _project_path(normalized["feature_cache_dir"])
    if "daily_root" in normalized:
        normalized["daily_root"] = _project_path(normalized["daily_root"])
    if "daily_basic_root" in normalized:
        normalized["daily_basic_root"] = _project_path(normalized["daily_basic_root"])
    if "coverage_root" in normalized:
        normalized["coverage_root"] = _project_path(normalized["coverage_root"])
    panels = normalized.get("panels")
    if isinstance(panels, dict):
        normalized_panels: dict[str, dict[str, Any]] = {}
        for name, raw_panel in panels.items():
            if not isinstance(raw_panel, dict):
                normalized_panels[name] = raw_panel
                continue
            panel = dict(raw_panel)
            if "root" in panel:
                panel["root"] = _project_path(panel["root"])
            normalized_panels[name] = panel
        normalized["panels"] = normalized_panels
    return normalized
