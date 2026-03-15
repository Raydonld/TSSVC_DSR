from __future__ import annotations

from pathlib import Path

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

from tssvc_dsr.models.stage1_knnvc.hubconf import knn_vc
from tssvc_dsr.utils.checkpoints import resolve_stage1_checkpoints, validate_checkpoint_exists
from tssvc_dsr.utils.reference_bundle import (
    build_matching_sets_from_pt_files,
    build_matching_sets_from_wav_files,
    collect_audio_files,
    infer_gender_token,
    load_reference_bundle,
    resolve_reference_input,
    save_reference_bundle,
)

TOPK = 4


def run_stage1_batch(
    input_root: Path,
    reference_root: Path,
    output_root: Path,
    cross: bool = False,
    device: str = "cuda",
) -> int:
    import torch
    import torchaudio

    if not input_root.is_dir():
        raise FileNotFoundError(f"input root not found: {input_root}")
    if not reference_root.exists():
        raise FileNotFoundError(f"reference root not found: {reference_root}")

    hifigan_model, wavlm_model, hifigan_candidates, wavlm_candidates = resolve_stage1_checkpoints()
    validate_checkpoint_exists(hifigan_model, hifigan_candidates, "hifigan")
    validate_checkpoint_exists(wavlm_model, wavlm_candidates, "wavlm")

    source_files = collect_audio_files(input_root)
    if not source_files:
        raise RuntimeError(f"no source wav found under: {input_root}")

    reference_kind, reference_files = resolve_reference_input(reference_root)

    if device == "cuda" and not torch.cuda.is_available():
        print("[stage1] cuda not available, fallback to cpu")
        device = "cpu"

    model = knn_vc(
        pretrained=True,
        prematched=True,
        device=device,
        hifigan_checkpoint=str(hifigan_model),
        wavlm_checkpoint=str(wavlm_model),
    )

    if reference_kind == "pt_bundle":
        matching_set = load_reference_bundle(reference_files[0])
    elif reference_kind == "pt_files":
        matching_set = build_matching_sets_from_pt_files(reference_files)
    else:
        matching_set = build_matching_sets_from_wav_files(model, reference_files, vad_trigger_level=7)

    if cross and (matching_set["M"] is None or matching_set["F"] is None):
        print("[stage1] warning: M/F reference pool incomplete, --cross will fallback to ALL for some files")

    output_root.mkdir(parents=True, exist_ok=True)
    for src_path in tqdm(source_files, desc="stage1 kNN-VC"):
        query_seq = model.get_features(str(src_path))
        src_sex_type = infer_gender_token(src_path)

        selected_matching_set = matching_set["ALL"]
        if src_sex_type in {"M", "F"} and matching_set["M"] is not None and matching_set["F"] is not None:
            if cross:
                target = "M" if src_sex_type == "F" else "F"
            else:
                target = src_sex_type
            selected_matching_set = matching_set[target]
        out_wav = model.match(query_seq, selected_matching_set, topk=TOPK)

        out_path = output_root / src_path.parent.name / src_path.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(out_path), out_wav.unsqueeze(0), 16000)

    print(f"[stage1] done: {len(source_files)} files -> {output_root}")
    return len(source_files)


def build_stage1_reference_bundle(
    reference_root: Path,
    bundle_out: Path,
    device: str = "cuda",
    vad_trigger_level: int = 7,
) -> None:
    if not reference_root.exists():
        raise FileNotFoundError(f"reference root not found: {reference_root}")
    if bundle_out.suffix.lower() != ".pt":
        raise ValueError(f"--bundle-out must end with .pt: {bundle_out}")

    reference_kind, reference_files = resolve_reference_input(reference_root)

    if reference_kind == "pt_bundle":
        matching_set = load_reference_bundle(reference_files[0])
    elif reference_kind == "pt_files":
        matching_set = build_matching_sets_from_pt_files(reference_files)
    else:
        import torch

        hifigan_model, wavlm_model, hifigan_candidates, wavlm_candidates = resolve_stage1_checkpoints()
        validate_checkpoint_exists(hifigan_model, hifigan_candidates, "hifigan")
        validate_checkpoint_exists(wavlm_model, wavlm_candidates, "wavlm")

        if device == "cuda" and not torch.cuda.is_available():
            print("[stage1 bundle] cuda not available, fallback to cpu")
            device = "cpu"

        model = knn_vc(
            pretrained=True,
            prematched=True,
            device=device,
            hifigan_checkpoint=str(hifigan_model),
            wavlm_checkpoint=str(wavlm_model),
        )
        matching_set = build_matching_sets_from_wav_files(
            model,
            reference_files,
            vad_trigger_level=vad_trigger_level,
        )

    save_reference_bundle(bundle_out, matching_set)
    print(f"[stage1 bundle] saved: {bundle_out}")
