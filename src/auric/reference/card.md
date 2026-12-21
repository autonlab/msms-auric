# AURIC

**AutonLab Reference Corpus of In Silico Mass Spectra with Constrained Structural Proximity**

AURIC was introduced in [*One Bond Away*](https://arxiv.org/abs/2612.31335).
The training split contains structures at MCES distance at least ten from every
MassSpecGym 1.5 test graph. The test split contains the excluded analogs without
spectra. See the [manifest](https://huggingface.co/datasets/kmusieli/AURIC/blob/main/manifest.json) for the counts and model details of
this run and [source hashes](https://huggingface.co/datasets/kmusieli/AURIC/blob/main/provenance/source_snapshots.json) for its inputs.

The spectra come from the [GLACIER non-contrastive checkpoint](https://www.dropbox.com/scl/fo/ta99j0mp1w7qzek5zvy3w/AFCLQNO8W2EP7ZDMOj9nxWI?rlkey=563zxtyvvhwfu1uyz6n10n2ui&dl=0)
and the [FraGNNet checkpoint for AURIC](https://huggingface.co/kmusieli/FraGNNet-MassSpecGym).
Both simulators were trained exclusively on the training split of MassSpecGym 1.5.

Use `molecule_id` to join the molecule tables to source accessions and simulator
exclusions. Match `glacier_index` or `fragnnet_index` to `prediction_index` in the
corresponding spectrum table. A shared index indicates a shared model input.
A value of -1 means the simulator skipped that training molecule. Test indices
are null. Each model input has eight [M+H]+ spectra, in order of increasing
normalized collision energy.

[Sources](SOURCES.tsv) | [Citations](CITATIONS.md) | [Terms](dataset-license.md)
