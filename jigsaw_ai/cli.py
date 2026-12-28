from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path

from .config import AppConfig, load_config
from .data import load_manifest, make_split_manifest
from .dataset_download import download_oxford_pets
from .evaluation import evaluate_checkpoint
from .model import JigsawModel
from .training import (
    build_datasets,
    build_loaders,
    device_report,
    fit,
    run_smoke_test,
    seed_everything,
    select_device,
)


def _model(config: AppConfig, *, pretrained: bool | None = None) -> JigsawModel:
    return JigsawModel(
        config.model.backbone,
        pretrained=config.model.pretrained if pretrained is None else pretrained,
        tile_size=config.model.tile_size,
        d_model=config.model.d_model,
        heads=config.model.heads,
        layers=config.model.layers,
        feedforward_dim=config.model.feedforward_dim,
        dropout=config.model.dropout,
    )


def _config(args: argparse.Namespace) -> AppConfig:
    return load_config(args.config, getattr(args, "set", None))


def _prepare_manifest(config: AppConfig) -> dict:
    path = Path(config.data.manifest)
    if path.is_file():
        return load_manifest(path)
    return make_split_manifest(
        config.data.root,
        path,
        fractions=(
            config.data.train_fraction,
            config.data.validation_fraction,
            config.data.test_fraction,
        ),
        seed=config.data.split_seed,
    )


def _limit_dataset(dataset, limit: int | None):
    if limit is None:
        return dataset
    if limit < 1:
        raise ValueError("image limit must be positive")
    dataset.records = dataset.records[:limit]
    return dataset


def command_prepare_data(args: argparse.Namespace) -> None:
    config = _config(args)
    manifest = make_split_manifest(
        args.data_root or config.data.root,
        args.manifest or config.data.manifest,
        fractions=(
            config.data.train_fraction,
            config.data.validation_fraction,
            config.data.test_fraction,
        ),
        seed=args.seed if args.seed is not None else config.data.split_seed,
    )
    print(json.dumps({key: manifest[key] for key in ("counts", "manifest_sha256", "rejected")}, indent=2))


def command_download(args: argparse.Namespace) -> None:
    image_dir = download_oxford_pets(args.destination)
    print(f"Oxford-IIIT Pet images extracted to: {image_dir}")


def command_debug(args: argparse.Namespace) -> None:
    config = _config(args)
    manifest_path = Path(config.data.manifest)
    dataset_root = Path(config.data.root)
    manifest = load_manifest(manifest_path) if manifest_path.is_file() else None
    report = {
        "config_valid": True,
        "dataset_root_exists": dataset_root.is_dir(),
        "manifest_present": manifest is not None,
        "manifest_sha256": manifest.get("manifest_sha256") if manifest else None,
        "counts": manifest["counts"] if manifest else None,
        "device": device_report(select_device()),
        "model": vars(config.model),
    }
    print(json.dumps(report, indent=2))


def _load_model_data(config: AppConfig):
    seed_everything(config.seed)
    model = _model(config)
    datasets, manifest = build_datasets(config, model)
    loaders = build_loaders(datasets, config)
    return model, datasets, loaders, manifest


def command_smoke(args: argparse.Namespace) -> None:
    config = _config(args)
    _prepare_manifest(config)
    model, datasets, loaders, manifest = _load_model_data(config)
    batch = next(iter(loaders["train"]))
    output_path = Path(config.training.output_dir) / "smoke-checkpoint.pt"
    result = run_smoke_test(
        model, batch, config=config, output_path=output_path, device=select_device()
    )
    print(json.dumps({"smoke_test": result, "manifest_sha256": manifest.get("manifest_sha256")}, indent=2))


def command_train(args: argparse.Namespace) -> None:
    config = _config(args)
    _prepare_manifest(config)
    model, datasets, loaders, manifest = _load_model_data(config)
    if args.tiny_overfit:
        if args.tiny_overfit < 1:
            raise ValueError("--tiny-overfit must be positive")
        _limit_dataset(datasets["train"], args.tiny_overfit)
        _limit_dataset(datasets["validation"], min(args.tiny_overfit, len(datasets["validation"])))
        config = replace(
            config,
            training=replace(
                config.training,
                output_dir=config.training.output_dir.rstrip("/\\") + "-tiny-overfit",
            ),
        )
    start_batch = next(iter(loaders["train"]))
    run_smoke_test(
        model,
        start_batch,
        config=config,
        output_path=Path(config.training.output_dir) / "smoke-checkpoint.pt",
        device=select_device(),
    )
    result = fit(
        model,
        loaders,
        config=config,
        manifest=manifest,
        resume_path=args.resume,
    )
    print(json.dumps(result, indent=2))


def command_evaluate(args: argparse.Namespace) -> None:
    config = _config(args)
    _prepare_manifest(config)
    report = evaluate_checkpoint(
        config,
        args.checkpoint,
        split=args.split,
        final_selected=args.final_selected,
    )
    print(json.dumps(report, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jigsaw-ai")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_config_options(subparser):
        subparser.add_argument("--config", default="configs/default.yaml")
        subparser.add_argument(
            "--set",
            action="append",
            help="Override a config value, e.g. --set model.backbone=resnet18.a1_in1k",
            default=[],
        )

    prepare = subparsers.add_parser("prepare-data", help="scan images and create source-level splits")
    add_config_options(prepare)
    prepare.add_argument("--data-root")
    prepare.add_argument("--manifest")
    prepare.add_argument("--seed", type=int)
    prepare.set_defaults(function=command_prepare_data)

    download = subparsers.add_parser("download-oxford-pets", help="download the official Oxford-IIIT Pet images")
    download.add_argument("--destination", default="data/raw/oxford-iiit-pet")
    download.set_defaults(function=command_download)

    debug = subparsers.add_parser("debug", help="validate configuration, data manifest, and runtime")
    add_config_options(debug)
    debug.set_defaults(function=command_debug)

    smoke = subparsers.add_parser("smoke", help="run a forward/backward/update/checkpoint smoke test")
    add_config_options(smoke)
    smoke.set_defaults(function=command_smoke)

    train = subparsers.add_parser("train", help="run smoke test and train with validation-based stopping")
    add_config_options(train)
    train.add_argument("--resume")
    train.add_argument("--tiny-overfit", type=int)
    train.set_defaults(function=command_train)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a checkpoint")
    add_config_options(evaluate)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluate.add_argument(
        "--final-selected",
        action="store_true",
        help="Required explicit confirmation that model selection is complete before test evaluation",
    )
    evaluate.set_defaults(function=command_evaluate)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.function(args)
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        raise
