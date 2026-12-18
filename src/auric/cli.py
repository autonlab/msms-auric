"""Construct AURIC from molecular collections and two spectrum simulators."""

import argparse
import logging
import os
from pathlib import Path


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="auric", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-mine", help="Retrieve MINE structures from the public API")
    fetch.add_argument("destination", type=Path)
    prepare = commands.add_parser("prepare", help="Select and deduplicate molecular structures")
    screen = commands.add_parser("screen", help="Screen candidate graphs against MassSpecGym")
    for command in (prepare, screen):
        command.add_argument("work", type=Path)
        command.add_argument("--workers", type=positive, default=1)
    prepare.add_argument("--config", type=Path, default=Path("config.toml"))
    index = commands.add_parser("index", help="Group training molecules by simulator input")
    predict = commands.add_parser("predict", help="Simulate spectra for training molecules")
    for command in (index, predict):
        command.add_argument("work", type=Path)
        command.add_argument("model", choices=["GLACIER", "FraGNNet"])
    predict.add_argument("--shard", type=int, help="Limit inference to one zero-based input shard")
    predict.add_argument("--config", type=Path, help="TOML file with simulator checkpoint paths")
    predict.add_argument("--checkpoint", type=Path, help="Override the model checkpoint path")
    predict.add_argument("--checkout", type=Path, help="Path to the FraGNNet checkout")
    predict.add_argument("--batch-size", type=positive)
    predict.add_argument("--device", default="cuda:0")
    assemble = commands.add_parser("assemble", help="Write all Hugging Face configurations")
    assemble.add_argument("work", type=Path)
    assemble.add_argument("output", type=Path)
    return root


def run(args: argparse.Namespace) -> None:
    if args.command in {"prepare", "screen"}:
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            os.environ[name] = "1"
    match args.command:
        case "fetch-mine":
            from .fetch import fetch_mine

            fetch_mine(args.destination)
        case "prepare":
            from .screen.prepare import prepare
            from .screen.sources import source_paths

            prepare(source_paths(args.config), args.work, args.workers)
        case "screen":
            from .screen.pipeline import screen

            screen(args.work, args.workers)
        case "index":
            from .simulate.inputs import index

            index(args.work, args.model)
        case "predict":
            from .simulate.config import model_files
            from .simulate.predict import predict

            config = args.config
            if config is None and args.checkpoint is None:
                config = Path("config.toml")
            files = model_files(args.model, config, args.checkpoint, args.checkout)
            predict(args.work, args.model, args.shard, files, args.device, args.batch_size)
        case "assemble":
            from .release import assemble

            assemble(args.work, args.output)


def main() -> None:
    logging.basicConfig(format="%(message)s", level=logging.INFO)
    cli = parser()
    args = cli.parse_args()
    try:
        run(args)
    except (ValueError, OSError) as error:
        cli.error(str(error))
    logging.info("Completed %s", args.command)
