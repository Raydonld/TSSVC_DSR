from __future__ import annotations

from pathlib import Path

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


AUDIO_EXTENSIONS = {".wav"}


def collect_audio_files(root: Path) -> list[Path]:
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS]
    return sorted(files)


def collect_pt_files(root: Path) -> list[Path]:
    files = [p for p in root.rglob("*.pt") if p.is_file()]
    return sorted(files)


def infer_gender_token(path: Path) -> str | None:
    candidates = [path.parent.name.upper(), path.stem.upper()]
    for token in candidates:
        if token.startswith(("CM", "DM", "M")):
            return "M"
        if token.startswith(("CF", "DF", "F")):
            return "F"
        if len(token) >= 2 and token[1] in {"M", "F"}:
            return token[1]
    return None


def resolve_reference_input(reference_root: Path) -> tuple[str, list[Path]]:
    if reference_root.is_file():
        if reference_root.suffix.lower() != ".pt":
            raise RuntimeError(f"reference file must be a .pt bundle: {reference_root}")
        return "pt_bundle", [reference_root]

    if reference_root.is_dir():
        reference_pt_files = collect_pt_files(reference_root)
        reference_wav_files = collect_audio_files(reference_root) if not reference_pt_files else []
        if reference_pt_files:
            return "pt_files", reference_pt_files
        if reference_wav_files:
            return "wav", reference_wav_files
        raise RuntimeError(f"no reference wav/pt files found under: {reference_root}")

    raise RuntimeError(f"unsupported reference root: {reference_root}")


def _first_present_value(payload: dict[str, object], keys: tuple[str, ...]) -> object | None:
    for key in keys:
        if key in payload:
            return payload[key]
    return None


def _as_cpu_float_tensor(value: object | None, name: str):
    import torch

    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} in reference bundle must be a torch.Tensor, got {type(value)!r}")
    return value.float().cpu()


def load_reference_bundle(bundle_path: Path):
    import torch

    payload = torch.load(str(bundle_path), map_location="cpu")
    if isinstance(payload, torch.Tensor):
        return {"ALL": payload.float().cpu(), "M": None, "F": None}

    if not isinstance(payload, dict):
        raise TypeError(f"unsupported reference bundle format in {bundle_path}: {type(payload)!r}")

    all_feats = _as_cpu_float_tensor(
        _first_present_value(payload, ("ALL", "all", "matching_all", "features")),
        "ALL",
    )
    male_feats = _as_cpu_float_tensor(
        _first_present_value(payload, ("M", "male", "matching_male")),
        "M",
    )
    female_feats = _as_cpu_float_tensor(
        _first_present_value(payload, ("F", "female", "matching_female")),
        "F",
    )
    if all_feats is None:
        raise ValueError(f"reference bundle {bundle_path} missing ALL feature tensor")
    return {"ALL": all_feats, "M": male_feats, "F": female_feats}


def save_reference_bundle(bundle_path: Path, matching_set) -> None:
    import torch

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "stage1_knnvc_reference_bundle_v1",
        "ALL": matching_set["ALL"],
        "M": matching_set["M"],
        "F": matching_set["F"],
    }
    torch.save(payload, str(bundle_path))


def build_matching_sets_from_pt_files(reference_files: list[Path]):
    import torch

    all_feats: list[torch.Tensor] = []
    male_feats: list[torch.Tensor] = []
    female_feats: list[torch.Tensor] = []

    for path in tqdm(reference_files, desc="stage1 refs(pt)", leave=False):
        feats = torch.load(str(path), map_location="cpu").float()
        all_feats.append(feats)
        gender = infer_gender_token(path)
        if gender == "M":
            male_feats.append(feats)
        elif gender == "F":
            female_feats.append(feats)

    if not all_feats:
        raise RuntimeError("no valid pt reference features found")

    return {
        "ALL": torch.concat(all_feats, dim=0).cpu(),
        "M": torch.concat(male_feats, dim=0).cpu() if male_feats else None,
        "F": torch.concat(female_feats, dim=0).cpu() if female_feats else None,
    }


def build_matching_sets_from_wav_files(model, reference_files: list[Path], vad_trigger_level: int = 7):
    import torch

    all_feats: list[torch.Tensor] = []
    male_feats: list[torch.Tensor] = []
    female_feats: list[torch.Tensor] = []

    for path in tqdm(reference_files, desc="stage1 refs(wav)", leave=False):
        feats = model.get_features(str(path), vad_trigger_level=vad_trigger_level).cpu()
        all_feats.append(feats)
        gender = infer_gender_token(path)
        if gender == "M":
            male_feats.append(feats)
        elif gender == "F":
            female_feats.append(feats)

    if not all_feats:
        raise RuntimeError("no valid wav reference features found")

    return {
        "ALL": torch.concat(all_feats, dim=0).cpu(),
        "M": torch.concat(male_feats, dim=0).cpu() if male_feats else None,
        "F": torch.concat(female_feats, dim=0).cpu() if female_feats else None,
    }
