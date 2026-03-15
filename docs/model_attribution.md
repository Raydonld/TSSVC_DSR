# Model Attribution And Citation

This file is the canonical, file-level attribution list for model checkpoints used by this repository.

Related docs:
- High-level legal notice: `THIRD_PARTY_NOTICES.md`
- Checkpoint directory layout: `checkpoints/README.md`

Before publishing a release, verify license/terms for each checkpoint and keep source links.

## Stage 1 (kNN-VC)

1. `checkpoints/stage1_knnvc/wavlm/WavLM-Large.pt`
- Source: https://github.com/bshall/knn-vc/releases/tag/v0.1
- Upstream model family: WavLM (Microsoft)
- Suggested citation:
  - WavLM: https://arxiv.org/abs/2110.13900

2. `checkpoints/stage1_knnvc/hifigan/g_00125000.pt` (optional custom checkpoint)
- Source: trained by this project
- You must provide:
  - training data provenance and permission
  - training config/checkpoint metadata
  - usage limitations and known risks

## Stage 2 (so-vits-svc)

1. `checkpoints/stage2_sovits/chkpt/sovits5.0_all_nocross/*.pt`
- Source: trained by this project
- You must provide the same disclosure items as custom Stage 1 checkpoints.

2. `checkpoints/stage2_sovits/whisper_pretrain/large-v2.pt`
- Source: OpenAI Whisper official weights
- Link: https://openaipublic.azureedge.net/main/whisper/models/
- Suggested citation:
  - Whisper: https://arxiv.org/abs/2212.04356

3. `checkpoints/stage2_sovits/hubert_pretrain/hubert-soft-0d54a1f4.pt`
- Source: https://github.com/bshall/hubert/releases/tag/v0.1
- Suggested citation:
  - HuBERT: https://arxiv.org/abs/2106.07447

4. `checkpoints/stage2_sovits/crepe/assets/full.pth`
- Source: https://github.com/maxrmorrison/torchcrepe
- Suggested citation:
  - CREPE: https://arxiv.org/abs/1802.06182

5. `checkpoints/stage2_sovits/speaker_pretrain/best_model.pth.tar`
- Source: speaker encoder release used by upstream so-vits-svc-5.0 docs
- Link: https://drive.google.com/drive/folders/15oeBYf6Qn1edONkVLXe82MzdIi3O_9m3
- Check redistribution rights before re-hosting.

6. `checkpoints/stage2_sovits/vits_pretrain/sovits5.0.pretrain.pth` (optional)
- Source: so-vits-svc-5.0 release assets
- Link: https://github.com/PlayVoice/so-vits-svc-5.0/releases/tag/5.0

## Publication Checklist

For every redistributed checkpoint, include:

1. Original source URL and download date.
2. License (or terms of use) and whether redistribution is allowed.
3. Citation entry in your paper/report/doc.
4. Data compliance statement (especially for custom checkpoints).

This document is engineering guidance, not legal advice.
