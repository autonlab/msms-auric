# Citing AURIC

If you use AURIC, please cite the following preprint.

Karol Musielinski, Fanurs Chi-En Teh, and Artur Dubrawski (2026).
*One Bond Away: In Silico Training Spectra Turn De Novo Structure Elucidation Into Analog Recall*.
[arXiv:2612.31335](https://arxiv.org/abs/2612.31335).

```bibtex
@misc{musielinski2026onebondaway,
  title         = {One Bond Away: In Silico Training Spectra Turn De Novo Structure Elucidation Into Analog Recall},
  author        = {Musielinski, Karol and Teh, Fanurs Chi-En and Dubrawski, Artur},
  year          = {2026},
  eprint        = {2612.31335},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.31335}
}
```

## Spectrum generators

Both simulators were trained exclusively on the training split of MassSpecGym 1.5.

- **GLACIER.** Rui-Xi Wang, Runzhong Wang, and Connor W. Coley. [*GLACIER: Rethinking Mass Spectrum Prediction as an Object Detection Problem*](https://arxiv.org/abs/2606.29161). AURIC used the authors' [non-contrastive checkpoint](https://www.dropbox.com/scl/fo/ta99j0mp1w7qzek5zvy3w/AFCLQNO8W2EP7ZDMOj9nxWI?rlkey=563zxtyvvhwfu1uyz6n10n2ui&dl=0) (`best.ckpt`, epoch 23).
- **FraGNNet.** Adamo Young, Fei Wang, David S. Wishart, Bo Wang, Russell Greiner, and Hannes Roest. [*FraGNNet: A Deep Probabilistic Model for Tandem Mass Spectrum Prediction*](https://arxiv.org/abs/2404.02360). [AURIC checkpoint](https://huggingface.co/kmusieli/FraGNNet-MassSpecGym).

## Reference data

See [SOURCES.tsv](SOURCES.tsv) for the source names and citations. Additional references include [CANOPUS](https://doi.org/10.1038/s41587-020-0740-8), [ZINC](https://doi.org/10.1021/acs.jcim.5b00559), [ChEMBL](https://doi.org/10.1093/nar/gkad1004), and [the original MINE databases](https://doi.org/10.1186/s13321-015-0087-1).
