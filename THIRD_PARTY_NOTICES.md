# Third-Party Notices

This inference-only release contains adapted third-party code and references third-party model checkpoints.

This file is a high-level legal notice.
For detailed per-checkpoint attribution/citation guidance, see `docs/model_attribution.md`.

## 1) Code Components

1. bshall / knn-vc
- Source path in this release: `src/tssvc_dsr/models/stage1_knnvc`
- Upstream: https://github.com/bshall/knn-vc
- Local license file: `src/tssvc_dsr/models/stage1_knnvc/LICENSE`

2. PlayVoice / so-vits-svc-5.0 (adapted components)
- Source path in this release: `src/tssvc_dsr/models/stage2_sovits`
- Upstream: https://github.com/PlayVoice/so-vits-svc-5.0
- Local license files:
  - `src/tssvc_dsr/models/stage2_sovits/vits/LICENSE`
  - `src/tssvc_dsr/models/stage2_sovits/vits_decoder/LICENSE.txt`

3. Additional third-party subcomponents under stage2_sovits
- Whisper: `src/tssvc_dsr/models/stage2_sovits/whisper/LICENSE`
- HuBERT utilities: `src/tssvc_dsr/models/stage2_sovits/hubert/LICENSE.txt`
- CREPE assets/code: `src/tssvc_dsr/models/stage2_sovits/crepe/LICENSE.txt`

## 2) Model Components (High-Level)

Model files are expected under `checkpoints/`.
`ckpts/` is only a legacy compatibility fallback in code.

Main upstream model/checkpoint sources used by this release:

1. kNN-VC release assets (WavLM/HiFiGAN checkpoints)
- https://github.com/bshall/knn-vc/releases/tag/v0.1

2. Whisper large-v2
- https://openaipublic.azureedge.net/main/whisper/models/81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524/large-v2.pt

3. HuBERT Soft
- https://github.com/bshall/hubert/releases/tag/v0.1

4. CREPE `full.pth`
- https://github.com/maxrmorrison/torchcrepe

5. Speaker encoder checkpoint reference
- https://drive.google.com/drive/folders/15oeBYf6Qn1edONkVLXe82MzdIi3O_9m3

6. so-vits-svc-5.0 release assets (optional pretrain references)
- https://github.com/PlayVoice/so-vits-svc-5.0/releases/tag/5.0

Detailed file-level mapping is maintained in:

- `docs/model_attribution.md`
- `checkpoints/README.md`

## 3) Important Notes

1. Redistribution rights for checkpoints vary by source and license/terms.
2. If you redistribute any weights, keep original source links and license/terms.
3. For custom-trained checkpoints, disclose data provenance, permissions, and usage constraints.
4. This document is engineering guidance, not legal advice.
