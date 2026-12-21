# AURIC

[Zenodo](https://doi.org/10.5281/zenodo.24797608) | [Hugging Face](https://huggingface.co/datasets/kmusieli/AURIC)

**Auton Lab Reference Corpus of In Silico Mass Spectra with Constrained Structural Proximity**

Rebuild the Hugging Face dataset from [*One Bond Away*](https://arxiv.org/abs/2612.31335)
using the original molecular sources. The release contains 16,794,327 training structures,
536,670 held-out analogs and 254,511,216 simulated spectra.

Both simulators were trained exclusively on the training split of MassSpecGym 1.5.

| Simulator checkpoint | Files used for AURIC | Source code |
|---|---|---|
| [GLACIER](https://www.dropbox.com/scl/fo/ta99j0mp1w7qzek5zvy3w/AFCLQNO8W2EP7ZDMOj9nxWI?rlkey=563zxtyvvhwfu1uyz6n10n2ui&dl=0) | Non-contrastive `best.ckpt`, epoch 23 | [ms-pred](https://github.com/coleygroup/ms-pred/tree/c35bf82c506fd087af022adcf2a609cc44871e92#glacier) |
| [FraGNNet](https://huggingface.co/kmusieli/FraGNNet-MassSpecGym) | `model.safetensors` and `config.json`, epoch 163 | [FraGNNet](https://github.com/FraGNNet/fragnnet/tree/1ebbe0fadc93483c2ae2e10f26e699e98e5eccfb) |

## Build AURIC

Run from the repository root on a high-memory Linux machine with
[uv](https://docs.astral.sh/uv/). Start with empty `work` and `release` directories.

~~~bash
uv sync --locked --extra screen
cp config.example.toml config.toml
~~~

### 1. Screen molecules

Obtain the [molecular sources](docs/construction.md#molecular-sources) and
set their paths in `config.toml`. The first command downloads MINE.

~~~bash
.venv/bin/auric fetch-mine inputs/mine.jsonl.gz
.venv/bin/auric prepare work --workers 8
.venv/bin/auric screen work --workers 8
~~~

Training molecules must be at least ten MCES edits from every MassSpecGym
test graph. The [screen](docs/construction.md#selection-and-screening) places
closer analogs in the test split without spectra.

### 2. Simulate spectra

Follow the [simulator setup](docs/construction.md#simulators). Run each
command pair in its model's environment.

~~~bash
# GLACIER
auric index work GLACIER
auric predict work GLACIER --device cuda:0

# FraGNNet
export FRAGNNET_JOBLIB_N_JOBS=1
auric index work FraGNNet
auric predict work FraGNNet --device cuda:0
~~~

For parallel prediction, pass a distinct zero-based `--shard N` to each worker.
See `parts` in `work/<model>/index.json`. Reruns verify and skip completed shards.

### 3. Assemble and verify

~~~bash
.venv/bin/auric assemble work release
(cd release && sha256sum --check SHA256SUMS)
~~~

The [dataset card](src/auric/reference/card.md) explains how to join molecules
and spectra. Source revisions, fragmentation timeouts and numerical differences
can affect counts. Compare runs by structure, simulator and energy.

Run `uv run --locked --extra screen pytest` to test without model weights.

## Citation and licensing

If you use AURIC, please cite [arXiv:2612.31335](https://arxiv.org/abs/2612.31335).
See [Citations](src/auric/reference/CITATIONS.md) for BibTeX, simulator references,
and source data citations.

- **Code.** The original AURIC code is available under the [MIT License](LICENSE).
- **Data.** AutonLab's original dataset contributions are available under
  [CC BY-NC 4.0](src/auric/reference/dataset-license.md).
- **Third-party materials** retain their own terms, including the
  [FraGNNet license](patches/FraGNNet-LICENSE) and the
  [source data notices](src/auric/reference/dataset-license.md).
