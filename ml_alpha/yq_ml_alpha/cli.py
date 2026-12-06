from __future__ import annotations

import argparse
import json
from pathlib import Path

from yq_ml_alpha.pipelines import factor, model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="yq-ml-alpha")
    subparsers = parser.add_subparsers(dest="command", required=True)
    config_commands = [
        "model-train",
        "model-predict",
        "model-run",
        "factor-train",
        "factor-predict",
        "factor-run",
    ]
    for name in config_commands:
        command = subparsers.add_parser(name)
        if name in {"model-train", "factor-train", "model-predict", "factor-predict"}:
            command.add_argument("--config", required=True, type=Path, action="append",
                                 help="repeat for multiple models; operational scheduling stays separate")
            command.add_argument("--execution-config", type=Path, help="optional [execution] TOML; defaults are serial")
            command.add_argument("--list-tasks", action="store_true", help="plan model/window or date-owned tasks without computation")
            command.add_argument("--task-id", help="execute one planned task without changing model configs")
        else:
            command.add_argument("--config", required=True, type=Path)
        if name in {"factor-run", "factor-train"}:
            command.add_argument("--resume", action="store_true", help="resume factor windows from existing outputs/artifacts")
        if name in {"model-train", "factor-train"}:
            command.add_argument("--window-id", action="append", help="train only this existing window; repeatable")
            command.add_argument("--list-windows", action="store_true", help="print the training plan without loading samples or models")
            command.add_argument("--aggregate-diagnostics-only", action="store_true", help="merge diagnostics after all window tasks succeed; do not train")
    factor_metadata = subparsers.add_parser("factor-metadata")
    factor_metadata.add_argument("--config", action="append", type=Path, help="refresh one factor config; may be repeated")
    factor_metadata.add_argument("--config-dir", type=Path, help="refresh all *.toml factor configs in this directory")
    factor_metadata_all = subparsers.add_parser("factor-metadata-all")
    factor_metadata_all.add_argument("--config", action="append", type=Path, help="refresh one ml_alpha factor config after Rust metadata; may be repeated")
    factor_metadata_all.add_argument("--config-dir", type=Path, help="refresh all ml_alpha *.toml factor configs in this directory after Rust metadata")
    factor_metadata_all.add_argument("--rust-manifest", type=Path, help="path to factor_engine Cargo.toml")
    financial_pit = subparsers.add_parser("derive-financial-pit", help="build source-year PIT financial events")
    financial_pit.add_argument("--data-root", type=Path, default=Path("data"))
    financial_pit.add_argument("--start-year", type=int, required=True)
    financial_pit.add_argument("--end-year", type=int, required=True)
    siglip = subparsers.add_parser("derive-siglip-embeddings", help="encode day-owned stock charts with frozen SigLIP")
    siglip.add_argument("--view", choices=["kline", "chip"], required=True)
    siglip.add_argument("--data-root", type=Path, default=Path("data"))
    siglip.add_argument("--output-root", type=Path)
    siglip.add_argument("--weights", type=Path, required=True, help="locally staged pinned SigLIP snapshot")
    siglip.add_argument("--start-date", type=int, required=True)
    siglip.add_argument("--end-date", type=int, required=True)
    siglip.add_argument("--batch-size", type=int, default=32, help="images per GPU forward pass")
    siglip.add_argument("--device", default="cuda")
    siglip.add_argument("--overwrite", action="store_true")
    siglip_weights = subparsers.add_parser("stage-siglip-weights", help="stage the pinned public checkpoint once")
    siglip_weights.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command in {"model-train", "factor-train", "model-predict", "factor-predict"}:
        if args.list_tasks and args.task_id:
            parser.error('--list-tasks and --task-id are mutually exclusive')
        if args.execution_config or args.list_tasks or args.task_id or len(args.config) > 1:
            if getattr(args, 'aggregate_diagnostics_only', False) and not (args.list_tasks or args.task_id):
                from yq_ml_alpha.pipelines.task_plan import load_configs
                from yq_ml_alpha.pipelines.runtime import _aggregate_diagnostics
                for config in load_configs(args.config, args.command.split('-')[0]):
                    for path in _aggregate_diagnostics(config):
                        print(path)
                return
            if getattr(args, 'window_id', None) or getattr(args, 'list_windows', False) or getattr(args, 'aggregate_diagnostics_only', False):
                parser.error('Use --list-tasks/--task-id for multi-model execution; legacy window flags require one config')
            from yq_ml_alpha.pipelines.execution import load_execution
            from yq_ml_alpha.pipelines.task_plan import load_configs, plan_tasks
            from yq_ml_alpha.pipelines.multi_model import execute_plan
            kind, action = args.command.split('-')
            configs = load_configs(args.config, kind)
            options = load_execution(args.execution_config)
            if args.list_tasks:
                print(json.dumps(plan_tasks(configs, action, options), indent=2))
                return
            for path in execute_plan(configs, action, options, task_id=args.task_id,
                    config_paths=args.config, execution_path=args.execution_config,
                    command=args.command, resume=getattr(args, 'resume', False)):
                print(path)
            return
        if args.command != 'factor-predict':
            args.config = args.config[0]

    if args.command in {"model-train", "factor-train"}:
        if args.aggregate_diagnostics_only and (args.list_windows or args.window_id):
            parser.error("Diagnostics aggregation cannot be combined with window selection/planning")
        if args.list_windows or args.aggregate_diagnostics_only:
            pipeline = factor if args.command == "factor-train" else model
            loader = pipeline._load_factor_config if pipeline is factor else pipeline._load_model_config
            config = loader(args.config)
            if args.list_windows:
                from yq_ml_alpha.pipelines.training_tasks import training_plan
                print(json.dumps(training_plan(config, args.window_id), indent=2))
            else:
                from yq_ml_alpha.pipelines.runtime import _aggregate_diagnostics
                for path in _aggregate_diagnostics(config):
                    print(path)
            return

    if args.command == "model-train":
        paths = model.train_only(args.config, window_ids=args.window_id)
    elif args.command == "model-predict":
        paths = model.predict_only(args.config)
    elif args.command == "model-run":
        paths = model.run(args.config)
    elif args.command == "factor-train":
        paths = factor.train_only(args.config, resume=args.resume, window_ids=args.window_id)
    elif args.command == "factor-predict":
        if len(args.config) == 1:
            paths = factor.predict_only(args.config[0])
        else:
            from yq_ml_alpha.pipelines.grouped_predict import predict_many
            paths = predict_many(args.config)
    elif args.command == "factor-run":
        paths = factor.run(args.config, resume=args.resume)
    elif args.command == "factor-metadata":
        paths = factor.metadata_only(args.config, args.config_dir)
    elif args.command == "factor-metadata-all":
        paths = factor.all_metadata(args.config, args.config_dir, args.rust_manifest)
    elif args.command == "derive-financial-pit":
        from yq_ml_alpha.data.quarterly_financial import derive_quarterly_financial
        paths = derive_quarterly_financial(args.data_root, args.start_year, args.end_year)
    elif args.command == "stage-siglip-weights":
        from yq_ml_alpha.features.siglip_charts import stage_siglip_weights
        paths = [stage_siglip_weights(args.output)]
    elif args.command == "derive-siglip-embeddings":
        import os
        from yq_ml_alpha.features.siglip_charts import derive_siglip_views
        from yq_ml_alpha.features.siglip_embeddings import DATASETS

        settings = os.environ.get("YQ_PATH_SETTINGS")
        if settings:
            from yq_cluster.artifacts import register_python
            register_python()
            deployment = json.loads(settings)
            args.data_root = Path(deployment["input_data_root"])
            if args.output_root is None:
                args.output_root = (Path(deployment["output_project_root"]) / deployment["outputs"]["derived"]
                                    / "stock" / DATASETS[args.view])
        paths = derive_siglip_views(
            args.data_root, args.start_date, args.end_date, args.view, args.weights, args.batch_size,
            device=args.device, overwrite=args.overwrite, output_root=args.output_root,
        )
    else:  # pragma: no cover
        raise ValueError(args.command)

    for path in paths:
        print(path)
