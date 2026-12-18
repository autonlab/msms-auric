import shutil
import sys
from pathlib import Path

import pytest

from auric.cli import main
from auric.simulate.config import ModelFiles, model_files


@pytest.fixture
def config(tmp_path):
    location = tmp_path / "settings"
    location.mkdir()
    config = location / "config.toml"
    shutil.copyfile(Path(__file__).parents[1] / "config.example.toml", config)
    (location / "inputs/checkpoints").mkdir(parents=True)
    return config


def test_config_paths_resolve_beside_file(config, monkeypatch, tmp_path):
    checkpoint = config.parent / "inputs/checkpoints/glacier.ckpt"
    checkpoint.touch()
    monkeypatch.chdir(tmp_path)
    assert model_files("GLACIER", config) == ModelFiles(checkpoint)


def test_fragnnet_and_overrides(config, tmp_path):
    weights = config.parent / "inputs/checkpoints/FraGNNet/model.safetensors"
    weights.parent.mkdir()
    weights.touch()
    checkout = config.parent / "inputs/fragnnet"
    (checkout / "preproc_scripts/inference").mkdir(parents=True)
    assert model_files("FraGNNet", config) == ModelFiles(weights, checkout)
    override = tmp_path / "other.ckpt"
    override.touch()
    assert model_files("FraGNNet", config, checkpoint=override) == ModelFiles(override, checkout)
    assert model_files("GLACIER", checkpoint=override) == ModelFiles(override)


def test_missing_or_malformed_paths(config):
    with pytest.raises(ValueError, match="checkpoint not found"):
        model_files("GLACIER", config)
    with pytest.raises(ValueError, match="--checkpoint"):
        model_files("FraGNNet")
    config.write_text("[GLACIER]\ncheckpoint=123\n")
    with pytest.raises(ValueError, match="Invalid"):
        model_files("GLACIER", config)


@pytest.mark.parametrize("model", ["GLACIER", "FraGNNet"])
def test_cli_rejects_wrong_weights_before_loading_models(model, config, monkeypatch, capsys):
    import tomllib

    monkeypatch.setitem(sys.modules, "rdkit", None)
    path = config.parent / tomllib.loads(config.read_text())[model]["checkpoint"]
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"wrong")
    (config.parent / "inputs/fragnnet/preproc_scripts/inference").mkdir(parents=True)
    monkeypatch.setattr(
        sys, "argv", ["auric", "predict", "work", model, "--shard", "0", "--config", str(config)]
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "SHA-256" in capsys.readouterr().err
