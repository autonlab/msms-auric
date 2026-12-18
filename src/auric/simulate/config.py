"""Locate the files for a single simulator without importing its ML stack."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelFiles:
    checkpoint: Path
    checkout: Path | None = None


def model_files(
    model: str,
    config: Path | None = None,
    checkpoint: Path | None = None,
    checkout: Path | None = None,
) -> ModelFiles:
    paths = {}
    if config is not None:
        with config.open("rb") as stream:
            section = tomllib.load(stream).get(model, {})
        if not isinstance(section, dict):
            raise ValueError(f"Expected a [{model}] table in {config}")
        allowed = {"checkpoint", "checkout"} if model == "FraGNNet" else {"checkpoint"}
        for name, value in section.items():
            if name not in allowed or not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid [{model}] setting {name!r} in {config}")
            paths[name] = config.parent / Path(value).expanduser()

    checkpoint = checkpoint or paths.get("checkpoint")
    checkout = checkout or paths.get("checkout")
    if checkpoint is None:
        raise ValueError(f"Set [{model}] checkpoint in --config or pass --checkpoint")
    if not checkpoint.is_file():
        raise ValueError(f"{model} checkpoint not found: {checkpoint}")
    if model == "FraGNNet":
        if checkout is None:
            raise ValueError("Set [FraGNNet] checkout in --config or pass --checkout")
        if not (checkout / "preproc_scripts/inference").is_dir():
            raise ValueError(f"Missing FraGNNet preprocessing scripts in {checkout}")
    return ModelFiles(checkpoint, checkout)
