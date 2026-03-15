from __future__ import annotations

from pathlib import Path

from tssvc_dsr.inference.stage1 import run_stage1_batch
from tssvc_dsr.inference.stage2 import run_stage2_batch


def run_two_stage_pipeline(
    source_root: Path,
    reference_root: Path,
    stage1_output_root: Path,
    final_output_root: Path,
    spk_file: Path | None = None,
    spk_root: Path | None = None,
    shift: int = 0,
    device: str = "cuda",
    cross: bool = False,
    stage2_model: Path | None = None,
    stage2_config: Path | None = None,
    skip_stage1: bool = False,
) -> None:
    if not skip_stage1:
        run_stage1_batch(
            input_root=source_root,
            reference_root=reference_root,
            output_root=stage1_output_root,
            cross=cross,
            device=device,
        )

    run_stage2_batch(
        input_root=stage1_output_root,
        output_root=final_output_root,
        spk_file=spk_file,
        spk_root=spk_root,
        shift=shift,
        cross=cross,
        config=stage2_config,
        model=stage2_model,
    )
