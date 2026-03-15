# Two-stage and Self-supervised Voice Conversion for Zero-Shot Dysarthric Speech Reconstruction

This repository provides the code and release materials for the two-stage voice conversion pipeline described in:

- **Two-stage and Self-supervised Voice Conversion for Zero-Shot Dysarthric Speech Reconstruction**

## Model Architecture

![Model Architecture](assets/figure.png)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

Or install by requirements:

```bash
pip install -r requirements.txt
```

## Checkpoints

Place checkpoints under:

```text
checkpoints/
```

Checkpoint files can be downloaded from:

- https://huggingface.co/RaydonLiu/TSSVC_DSR

Detailed layout:

- `checkpoints/README.md`

## Matching Set (`--reference-root`)

The KNN-VC matching set used by Stage 1 should be placed under:

```text
data/
```

Default matching set file:

- `data/stage1_ref_bundle.pt`

Matching set files can be downloaded from:

- https://huggingface.co/RaydonLiu/TSSVC_DSR

## Sample Inputs

Sample source audio:

- `samples/source/DF0028/*.wav`

Sample asset used in this repository:

- Stage 2 speaker embedding: `samples/spk/DF0028.spk.npy`

Details:

- `samples/README.md`

## Build Speaker Embedding From WAV

```bash
python -m tssvc_dsr.cli build-spk \
  --input samples/source/DF0028 \
  --output samples/spk/DF0028.spk.npy
```

You can pass multiple wav files or directories to `--input`; embeddings are averaged into one output `.spk.npy`.

## Single-Speaker Batch Inference (Shared `--spk-file`)

This command batch-processes all audio files under one source directory tree and uses one shared speaker embedding for every file.

```bash
python -m tssvc_dsr.cli pipeline \
  --source-root samples/source/DF0028 \
  --reference-root data/stage1_ref_bundle.pt \
  --spk-file samples/spk/DF0028.spk.npy \
  --stage1-output-root outputs/stage1_df0028 \
  --final-output-root outputs/stage2_df0028 \
  --device cuda
```

## Multi-Speaker Batch Inference (Per-Speaker `--spk-root`)

This command batch-processes all audio files under a multi-speaker source root. Speaker embeddings are resolved as `<spk-root>/<speaker>.spk.npy` using the first-level folder name under `--source-root`.

```bash
python -m tssvc_dsr.cli pipeline \
  --source-root samples/source \
  --reference-root data/stage1_ref_bundle.pt \
  --spk-root samples/spk \
  --stage1-output-root outputs/stage1_batch \
  --final-output-root outputs/stage2_batch \
  --device cuda
```

## CLI Entry Points

```bash
# stage1 only
python -m tssvc_dsr.cli stage1 --help

# stage2 only
python -m tssvc_dsr.cli stage2 --help

# two-stage pipeline
python -m tssvc_dsr.cli pipeline --help

# build stage1 reference bundle (.pt)
python -m tssvc_dsr.cli build-ref-bundle --help

# build stage2 speaker embedding (.spk.npy)
python -m tssvc_dsr.cli build-spk --help
```

## Project Structure

```text
.
├── README.md
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── pyproject.toml
├── requirements.txt
├── assets/
│   └── figure.png
├── checkpoints/
├── configs/
│   ├── pipeline/
│   ├── stage1/
│   └── stage2/
├── data/
├── docs/
├── samples/
└── src/tssvc_dsr/
    ├── cli.py
    ├── inference/
    ├── models/
    └── utils/
```

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{liu2024two,
  title={Two-stage and self-supervised voice conversion for zero-shot dysarthric speech reconstruction},
  author={Liu, Dong and Lin, Yueqian and Bu, Hui and Li, Ming},
  booktitle={2024 International Conference on Asian Language Processing (IALP)},
  pages={423--427},
  year={2024},
  organization={IEEE}
}
```

## License and Third-Party Notice

This project is released under the MIT License. See `LICENSE`.

This project uses and adapts third-party code/models. See `THIRD_PARTY_NOTICES.md` for a short notice and source links.
