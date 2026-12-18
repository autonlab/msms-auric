"""FraGNNet prediction from neutral fragmentation graphs."""

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from fragnnet.dataset import SpecMolFragDataset
from fragnnet.frag.compute_frags import MAX_NUM_NODES
from fragnnet.pl_model import FraGNNetPL
from fragnnet.runner import init_dataloader
from fragnnet.utils import frag_utils
from fragnnet.utils.script_utils import apply_inference_config
from safetensors.torch import load_file

from .. import ADDUCT, ENERGIES
from . import Molecule, Spectrum, select_peaks


def fragmentation_graphs(molecules, directory: str) -> set[int]:
    ready = set()
    for row in molecules.itertuples():
        key, graph = frag_utils.timed_get_dags(
            row.mol,
            row.mol_id,
            max_depth=4,
            h_prior=True,
            max_h_transfer=4,
            max_time=150,
            isotopes=False,
            nb_isomorphic=False,
            wl_max_iterations=3,
        )
        if graph:
            frag_utils.save_frag_d(graph, key, directory, True)
            ready.add(row.mol_id)
    return ready


class FraGNNet:
    def __init__(self, checkpoint: Path, device: str, batch_size: int, checkout: Path):
        scripts = checkout / "preproc_scripts" / "inference"
        self.make_molecules = run_path(str(scripts / "01_inf_prepare_mol_df.py"))["create_mol_df"]
        self.energy_script = run_path(str(scripts / "02_inf_prepare_spec_df.py"))
        self.checkpoint = checkpoint
        self.settings = json.loads(checkpoint.with_name("config.json").read_text())
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.model = None

    def energy_table(self, molecules, directory: str):
        config = self.energy_script["get_config"](
            prec_types=[ADDUCT],
            qtof_ces=[],
            ft_ces=[f"{n}NCE" for n in ENERGIES],
            inst_types=["FT"],
            output_dir=directory,
            merged_spectra=False,
        )
        spectra = self.energy_script["create_spec_df"](molecules, config)
        spectra["ace"] = spectra["nce"] * spectra["prec_mz"] / 500
        return spectra

    def predict_batch(self, batch: dict):
        ids = batch["spec_unique_id"].reshape(-1).tolist()
        batch = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in batch.items()}
        with torch.inference_mode():
            out = self.model.predict_step(**batch)
            mz = out["pred_mzs"].float().cpu().numpy()
            intensity = out["pred_logprobs"].float().exp().cpu().numpy()
            indices = out["pred_batch_idxs"].cpu().numpy()
        for row, uid in enumerate(ids):
            selected = indices == row
            peaks = select_peaks(mz[selected], intensity[selected], sparse=True)
            if not len(peaks[0]):
                raise ValueError(f"Empty FraGNNet prediction {uid}")
            yield uid, peaks

    def simulate(self, inputs: list[Molecule]) -> Iterator[list[Spectrum] | str]:
        with TemporaryDirectory() as directory:
            smiles = [m.canonical_smiles for m in inputs]
            molecules = self.make_molecules(smiles, None, MAX_NUM_NODES)
            outcomes = ["fragnnet_preprocessing"] * len(inputs)
            for row in molecules.itertuples():
                i = int(row.input_mol_id)
                if row.smiles != smiles[i] or abs(row.exact_mw - inputs[i].exact_mass) > 1e-6:
                    raise ValueError("FraGNNet changed the model input")
                outcomes[i] = "fragmentation_failed"
            ready = fragmentation_graphs(molecules, directory)
            if ready:
                kept = molecules[molecules.mol_id.isin(ready)].reset_index(drop=True)
                for row, output in zip(
                    kept.itertuples(), self.predict_chunk(kept, directory), strict=True
                ):
                    outcomes[int(row.input_mol_id)] = output
            yield from outcomes

    def predict_chunk(self, molecules, directory: str):
        spectra = self.energy_table(molecules, directory)
        config = apply_inference_config(
            copy.deepcopy(self.settings),
            disable_preproc=True,
            num_workers=0,
            eval_batch_size=self.batch_size,
            train_batch_size=self.batch_size,
            mol_src=molecules,
            spec_src=spectra,
        )
        config.update(
            frag_dp=directory,
            accelerator="gpu" if self.device.type == "cuda" else "cpu",
            pin_memory=self.device.type == "cuda",
            auxiliary_scores=[],
            skip_extra_losses=True,
        )
        dataset = SpecMolFragDataset(split="predict_only", **config)
        loader = init_dataloader(dataset, config)
        if self.model is None:
            self.model = FraGNNetPL(**config)
            self.model.load_state_dict(load_file(self.checkpoint), strict=True)
            self.model.to(self.device).eval()
        predictions = {}
        for batch in loader:
            for uid, peaks in self.predict_batch(batch):
                if uid in predictions:
                    raise ValueError(f"Duplicate prediction {uid}")
                predictions[uid] = peaks
        ordered = spectra.sort_values(["mol_id", "nce"])
        if not np.array_equal(ordered.nce, np.tile(ENERGIES, len(molecules))):
            raise ValueError("Unexpected FraGNNet collision energies")
        for _, group in ordered.groupby("mol_id", sort=False):
            yield [Spectrum(row.ace, *predictions.pop(row.spec_id)) for row in group.itertuples()]
        if predictions:
            raise ValueError("Unexpected FraGNNet spectrum IDs")
