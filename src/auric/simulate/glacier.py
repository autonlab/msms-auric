"""GLACIER inference with the non-contrastive MassSpecGym checkpoint."""

from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from ms_pred import common
from ms_pred.glacier.dataset import IntenDataset, TreeProcessor
from ms_pred.glacier.joint_model import JointModel

from .. import ADDUCT, ENERGIES
from . import PROTON_MASS, Molecule, Spectrum, select_peaks


class Glacier:
    def __init__(self, checkpoint: Path, device: str, batch_size: int):
        self.device = torch.device(device)
        self.batch_size = batch_size
        model = JointModel.load_from_checkpoint(str(checkpoint), map_location="cpu")
        model.eval()
        model.freeze()
        attention = [
            m
            for m in model.modules()
            if type(m).__module__ == "ms_pred.graphormer.multihead_attention"
        ]
        if not attention:
            raise RuntimeError("Unexpected Graphormer implementation")
        # This revision passes dropout directly to attention even in evaluation mode.
        for module in attention:
            module.dropout = 0.0
        self.model = model.to(self.device)
        self.processor = TreeProcessor(
            pe_embed_k=model.pe_embed_k,
            root_encode="graphormer",
            embed_elem_group=model.embed_elem_group,
            multi_hop_max_dist=model.multi_hop_max_dist,
        )

    def features(self, smiles: list[str], masses: np.ndarray) -> Iterator[dict]:
        for index, (structure, mass) in enumerate(zip(smiles, masses, strict=True)):
            base = self.processor.featurize_tree(
                {
                    "root_canonical_smiles": structure,
                    "adduct": ADDUCT,
                    "collision_energy": ENERGIES[0],
                },
                include_inten_targs=False,
                include_frag_targs=False,
            )
            precursor = float(mass) + PROTON_MASS
            base.update(
                name=str(index),
                precursor=precursor,
                adduct_mass_shift=np.array([common.ion2mass[ADDUCT], -common.ELECTRON_MASS]),
                adduct=common.ion2onehot_pos[ADDUCT],
                instrument=common.instrument2onehot_pos["Orbitrap"],
            )
            for nce in ENERGIES:
                yield dict(base, collision_energy=nce * precursor / 500)

    @torch.inference_mode()
    def top_peaks(self, items: list[dict]):
        inputs = IntenDataset.collate_fn(items)
        for key, value in inputs.items():
            if torch.is_tensor(value):
                inputs[key] = value.to(self.device)
        graph = {k: v.to(self.device) for k, v in inputs["graphormer_input"].items()}
        prediction = self.model.forward(
            graph,
            inputs["num_atoms"],
            inputs["adducts"],
            inputs["collision_engs"],
            root_form_vecs=inputs["root_form_vecs"],
            masses=inputs["masses"],
            adduct_mass_shifts=inputs["adduct_mass_shifts"],
            atom_form_vecs=inputs["atom_form_vecs"],
            adj_matrices=inputs["adj_matrices"],
            atom_hs=inputs["atom_hs"],
            total_hs=inputs["total_hs"],
            instruments=inputs["instruments"] if self.model.embed_instrument else None,
        )
        peaks = prediction["inten_pred_end_to_end"]["output"]
        fragments = prediction["frags_pred"]["fragment_count"]
        valid = fragments * inputs["adduct_mass_shifts"].shape[1] * self.model.output_size
        padding = torch.arange(peaks.shape[1], device=self.device)[None, :] >= valid[:, None]
        intensity = peaks[:, :, 1].masked_fill(padding, -torch.inf)
        values, indices = torch.topk(intensity, min(100, peaks.shape[1]), dim=1)
        mz = torch.gather(peaks[:, :, 0], 1, indices)
        return mz.float().cpu().numpy(), values.float().cpu().numpy()

    def simulate(self, inputs: list[Molecule]) -> Iterator[list[Spectrum]]:
        stream = self.features(
            [m.canonical_smiles for m in inputs], np.array([m.exact_mass for m in inputs])
        )
        spectra = []
        while items := list(islice(stream, self.batch_size)):
            masses_out, intensities = self.top_peaks(items)
            for item, mz, intensity in zip(items, masses_out, intensities, strict=True):
                spectra.append(
                    Spectrum(item["collision_energy"], *select_peaks(mz, intensity, sparse=False))
                )
                if len(spectra) == len(ENERGIES):
                    yield spectra
                    spectra = []
        if spectra:
            raise ValueError("Incomplete GLACIER predictions")
