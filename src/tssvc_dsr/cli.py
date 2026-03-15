from __future__ import annotations

import argparse
from pathlib import Path

from tssvc_dsr.inference.pipeline import run_two_stage_pipeline
from tssvc_dsr.inference.speaker import run_build_spk
from tssvc_dsr.inference.stage1 import build_stage1_reference_bundle, run_stage1_batch
from tssvc_dsr.inference.stage2 import run_stage2_batch


def _add_stage1_parser(subparsers) -> None:
    parser = subparsers.add_parser("stage1", help="Run stage1 kNN-VC batch inference")
    parser.add_argument("--input-root", type=Path, required=True, help="Input root containing source wav files")
    parser.add_argument(
        "--reference-root",
        type=Path,
        required=True,
        help="Reference directory (wav/*.pt) or a bundled *.pt feature file",
    )
    parser.add_argument("--output-root", type=Path, required=True, help="Output root for stage1 wav results")
    parser.add_argument("--cross", action="store_true", help="Use opposite-gender reference pool")
    parser.add_argument("--device", type=str, default="cuda", help="Device, e.g. cuda or cpu")



def _add_stage2_parser(subparsers) -> None:
    parser = subparsers.add_parser("stage2", help="Run stage2 so-vits-svc batch inference")
    parser.add_argument("--input-root", type=Path, required=True, help="Input root from stage1 outputs")
    parser.add_argument("--output-root", type=Path, required=True, help="Output root for final converted wav files")
    parser.add_argument("--spk-file", type=Path, default=None, help="Single speaker embedding .npy for all files")
    parser.add_argument("--spk-root", type=Path, default=None, help="Speaker embedding root (<spk-root>/<speaker>.spk.npy)")
    parser.add_argument("--cross", action="store_true", help="Use cross-mode default config/model")
    parser.add_argument("--shift", type=int, default=0, help="Pitch shift in semitones")
    parser.add_argument("--config", type=Path, default=None, help="Stage2 config yaml path")
    parser.add_argument("--model", type=Path, default=None, help="Stage2 model checkpoint path")



def _add_pipeline_parser(subparsers) -> None:
    parser = subparsers.add_parser("pipeline", help="Run full two-stage voice conversion pipeline")
    parser.add_argument("--source-root", type=Path, required=True, help="Source audio root")
    parser.add_argument("--reference-root", type=Path, required=True, help="Reference root for stage1")
    parser.add_argument("--spk-file", type=Path, default=None, help="Single stage2 speaker embedding .npy")
    parser.add_argument("--spk-root", type=Path, default=None, help="Stage2 speaker embedding root")
    parser.add_argument("--stage1-output-root", type=Path, default=Path("outputs/stage1_knnvc"))
    parser.add_argument("--final-output-root", type=Path, default=Path("outputs/stage2_sovits"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--shift", type=int, default=0)
    parser.add_argument("--skip-stage1", action="store_true", help="Skip stage1 and directly run stage2")
    parser.add_argument("--cross", action="store_true", help="Enable cross mode")
    parser.add_argument("--stage2-model", type=Path, default=None, help="Override stage2 model path")
    parser.add_argument("--stage2-config", type=Path, default=None, help="Override stage2 config path")



def _add_bundle_parser(subparsers) -> None:
    parser = subparsers.add_parser("build-ref-bundle", help="Build stage1 reference feature bundle (*.pt)")
    parser.add_argument("--reference-root", type=Path, required=True, help="Reference directory or existing bundle")
    parser.add_argument("--bundle-out", type=Path, required=True, help="Output bundled reference feature file (*.pt)")
    parser.add_argument("--device", type=str, default="cuda", help="Device for wav feature extraction")
    parser.add_argument("--vad-trigger-level", type=int, default=7, help="VAD trigger level for wav extraction")



def _add_build_spk_parser(subparsers) -> None:
    parser = subparsers.add_parser("build-spk", help="Build stage2 speaker embedding (.spk.npy) from wav files")
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="One or more wav files and/or directories for one target speaker",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output speaker embedding path (recommended: *.spk.npy)")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Speaker encoder checkpoint path (default: checkpoints/stage2_sovits/speaker_pretrain/best_model.pth.tar)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Speaker encoder config json path (default: configs/stage2/speaker_encoder.json)",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device, e.g. cuda, cuda:0, or cpu")
    parser.add_argument("--num-frames", type=int, default=250, help="Frame window for each embedding sample")
    parser.add_argument("--num-eval", type=int, default=10, help="Number of sampled windows per wav")



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="tssvc_dsr unified CLI for inference-only voice conversion")
    subparsers = parser.add_subparsers(dest="command", required=True)

    _add_stage1_parser(subparsers)
    _add_stage2_parser(subparsers)
    _add_pipeline_parser(subparsers)
    _add_bundle_parser(subparsers)
    _add_build_spk_parser(subparsers)
    return parser



def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "stage1":
        run_stage1_batch(
            input_root=args.input_root,
            reference_root=args.reference_root,
            output_root=args.output_root,
            cross=args.cross,
            device=args.device,
        )
        return

    if args.command == "stage2":
        run_stage2_batch(
            input_root=args.input_root,
            output_root=args.output_root,
            spk_file=args.spk_file,
            spk_root=args.spk_root,
            shift=args.shift,
            cross=args.cross,
            config=args.config,
            model=args.model,
        )
        return

    if args.command == "pipeline":
        run_two_stage_pipeline(
            source_root=args.source_root,
            reference_root=args.reference_root,
            stage1_output_root=args.stage1_output_root,
            final_output_root=args.final_output_root,
            spk_file=args.spk_file,
            spk_root=args.spk_root,
            shift=args.shift,
            device=args.device,
            cross=args.cross,
            stage2_model=args.stage2_model,
            stage2_config=args.stage2_config,
            skip_stage1=args.skip_stage1,
        )
        return

    if args.command == "build-ref-bundle":
        build_stage1_reference_bundle(
            reference_root=args.reference_root,
            bundle_out=args.bundle_out,
            device=args.device,
            vad_trigger_level=args.vad_trigger_level,
        )
        return

    if args.command == "build-spk":
        run_build_spk(
            inputs=args.input,
            output_file=args.output,
            checkpoint=args.checkpoint,
            config=args.config,
            device=args.device,
            num_frames=args.num_frames,
            num_eval=args.num_eval,
        )
        return

    raise RuntimeError(f"unsupported command: {args.command}")


if __name__ == "__main__":
    main()
