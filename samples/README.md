# Samples Input Layout

Current status:

- `samples/source/DF0028/*.wav` is populated from `MOS_eval/S0/DF0028`.
- `samples/spk/DF0028.spk.npy` is ready for stage2.
- Stage1 reference uses the existing bundle file directly:
  - `data/stage1_ref_bundle.pt`

If you only have wav files and need to generate a new speaker embedding:

```bash
python -m tssvc_dsr.cli build-spk \
  --input path/to/target_speaker_wavs \
  --output samples/spk/your_speaker.spk.npy
```

Recommended sample command:

```bash
python -m tssvc_dsr.cli pipeline \
  --source-root samples/source/DF0028 \
  --reference-root data/stage1_ref_bundle.pt \
  --spk-file samples/spk/DF0028.spk.npy \
  --stage1-output-root outputs/stage1_df0028 \
  --final-output-root outputs/stage2_df0028
```
