"""Simulator adapters, each run in its own upstream model environment."""

from typing import NamedTuple

import numpy as np

PROTON_MASS = 1.007825032 - 0.00054858


class Molecule(NamedTuple):
    canonical_smiles: str
    inchikey: str
    formula: str
    exact_mass: float
    heavy_atoms: int


class Spectrum(NamedTuple):
    energy_ev: float
    mz: np.ndarray
    intensity: np.ndarray


def select_peaks(
    mz: np.ndarray, intensity: np.ndarray, *, sparse: bool
) -> tuple[np.ndarray, np.ndarray]:
    keep = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    mz, intensity = mz[keep], intensity[keep]
    if sparse and len(mz) > 100:
        top = np.argpartition(intensity, -100)[-100:]
        mz, intensity = mz[top], intensity[top]
    if len(mz):
        intensity = intensity / max(float(intensity.max()), 1e-12 if sparse else 0.0)
    if sparse and len(mz) > 5:
        keep = intensity >= 0.01
        if keep.sum() < 5:
            keep = np.argsort(intensity)[-5:]
        mz, intensity = mz[keep], intensity[keep]
    order = np.argsort(mz, kind="stable")
    return mz[order].astype(np.float32), intensity[order].astype(np.float32)
