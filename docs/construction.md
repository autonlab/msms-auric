# Constructing AURIC

[Build commands](../README.md#build-auric) | [Example configuration](../config.example.toml)

## Molecular sources

Set `[sources]` in `config.toml`. Paths are relative to that file.
Preserve record order within each source.

| Key | Source and format |
|---|---|
| `massspecgym` | [MassSpecGym 1.5](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/tree/29f9ee1934d952a788cc09300a74940dd1a54ea1/data), experimental TSV with `smiles` and `fold`. |
| `moses` | [MOSES CSV](https://media.githubusercontent.com/media/molecularsets/moses/master/data/dataset_v1.csv), header and SMILES in column one. |
| `coconut` | [COCONUT September 2026 CSV ZIP](https://coconut.s3.uni-jena.de/prod/downloads/2026-09/coconut_csv-09-2026.zip), with `canonical_smiles` and `identifier`. |
| `dsstox` | [EPA DSSTox](https://doi.org/10.23645/epacomptox.5588566), December 9, 2025 CCD dump ZIP. Numbered CSV files contain `SMILES` and `DTXSID`. |
| `hmdb` | [HMDB metabolite download](https://hmdb.ca/downloads), ZIP containing `hmdb_metabolites.xml`. Obtain it from HMDB under its access terms. |
| `msg4m` | [MassSpecGym four-million-molecule TSV](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/tree/29f9ee1934d952a788cc09300a74940dd1a54ea1/data/molecules), header and SMILES in column one. |
| `msg2p5m` | MassSpecGym 1.5 2.5-million-molecule pretraining text file from the same directory. Column one contains space-separated SMILES tokens. |
| `chembl` | Extract `chembl_37.db` from the [ChEMBL 37 SQLite distribution](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_sqlite.tar.gz). |
| `mine` | [MINE](https://minedatabase.ci.northwestern.edu/) KEGG, EcoCyc and YMDB expansions, retrieved with `auric fetch-mine`. |
| `chebi` | [ChEBI release 254 structures](https://ftp.ebi.ac.uk/pub/databases/chebi/archive/rel254/flat_files/structures.tsv.gz), gzip-compressed TSV. |
| `csu` | [CSU-MS2-DB SQLite](https://huggingface.co/datasets/Tingxie/CSU-MS2-DB/tree/404ea72964e58dc5bcfd74f956ec4f777f797706), `csu_ms2_db.db`. |

Download the Hugging Face inputs under their default filenames.

~~~bash
mkdir -p inputs
msg=https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/29f9ee1934d952a788cc09300a74940dd1a54ea1/data
curl -fL "$msg/MassSpecGym1.5.tsv" -o inputs/MassSpecGym1.5.tsv
for file in MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv MassSpecGym1.5_pretraining_molecules_2.5M_tani070.txt
do
    curl -fL "$msg/molecules/$file" -o "inputs/$file"
done
curl -fL https://huggingface.co/datasets/Tingxie/CSU-MS2-DB/resolve/404ea72964e58dc5bcfd74f956ec4f777f797706/csu_ms2_db.db -o inputs/csu_ms2_db.db
~~~

The [MassSpecGym checksum](../src/auric/reference/inputs.sha256) must match.
Other source differences trigger warnings where checksums are available.
The [paper](https://arxiv.org/abs/2612.31335) used September 2026 API snapshots.
The public ChEMBL and ChEBI releases and live MINE records may differ.

## Selection and screening

RDKit 2026.03.3 merges identical isomeric SMILES across the first six
collections, from MOSES through the two MassSpecGym molecule sets.
ChEMBL, MINE and ChEBI, then the 23 CSU collections, add one
[representative](../src/auric/screen/selection.py) per new connectivity.
A match on either the first InChIKey block or stereo-free canonical SMILES
defines shared connectivity.

[Eligibility checks](../src/auric/screen/chemistry.py) exclude experimental
MassSpecGym connectivities, exact test fingerprint matches (4,096-bit ECFP4
or RDKit path) and [implausible structures](../src/auric/screen/plausibility.py).

The [MCES screen](../src/auric/screen/distance.py) compares each distinct
graph with 2,997 test graphs. The [three bounds in Appendix B](../src/auric/screen/bounds.py)
use surplus bonds, bond-order mismatches and weighted degrees. Remaining
pairs pass through the atom-neighborhood bound before CBC runs with time
limits of 60, 900 and 7,200 seconds. A feasible map below ten edits proves
an analog. A timeout alone cannot certify separation.

## Simulators

Both models were trained exclusively on the training split of MassSpecGym 1.5.
Run each setup from the repository root in a separate shell. The commands
assume Linux, CUDA and a C/C++ compiler.

### GLACIER

Save the [non-contrastive checkpoint](https://www.dropbox.com/scl/fo/ta99j0mp1w7qzek5zvy3w/AFCLQNO8W2EP7ZDMOj9nxWI?rlkey=563zxtyvvhwfu1uyz6n10n2ui&dl=0)
(`best.ckpt`, epoch 23) as `inputs/checkpoints/glacier.ckpt` or set
`[GLACIER].checkpoint` to its location.

~~~bash
git clone https://github.com/coleygroup/ms-pred.git inputs/ms-pred
git -C inputs/ms-pred checkout c35bf82c506fd087af022adcf2a609cc44871e92
(cd inputs/ms-pred && uv sync --python 3.12 --extra cu124)
source inputs/ms-pred/.venv/bin/activate
uv pip install .
~~~

### FraGNNet

Download the [AURIC checkpoint](https://huggingface.co/kmusieli/FraGNNet-MassSpecGym)
and keep `config.json` beside `model.safetensors`.

~~~bash
uvx --from huggingface_hub hf download kmusieli/FraGNNet-MassSpecGym model.safetensors config.json SHA256SUMS \
    --revision f3aef15867b8512c6cecd5e1c5a7edf4109ad8cf \
    --local-dir inputs/checkpoints/FraGNNet
(cd inputs/checkpoints/FraGNNet && sha256sum --check SHA256SUMS)
~~~

The [patch](../patches/fragnnet-imports.patch) removes imports for unused
model classes. If paths change, update `[FraGNNet].checkout` (source directory)
and `[FraGNNet].checkpoint` (weights file).

~~~bash
git clone https://github.com/FraGNNet/fragnnet.git inputs/fragnnet
git -C inputs/fragnnet checkout 1ebbe0fadc93483c2ae2e10f26e699e98e5eccfb
git -C inputs/fragnnet apply "$PWD/patches/fragnnet-imports.patch"
uv venv inputs/fragnnet/.venv --python 3.11 --seed
source inputs/fragnnet/.venv/bin/activate
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
python -m pip install -e inputs/fragnnet
python -m pip install .
~~~

### Prediction

Use the same environment for indexing and prediction within each model.
GLACIER preserves stereochemistry. FraGNNet groups stereo-free SMILES.
Both predict [M+H]+ spectra at normalized collision energies 14, 25, 34, 45,
61, 77, 99 and 165, retaining up to 100 peaks per spectrum.
