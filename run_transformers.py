#!/usr/bin/env python3
"""Synthesise one piece of text with Audio8 TTS, optionally cloning a reference voice."""

from __future__ import annotations

import argparse
from pathlib import Path

from tts_common import (
    TTSEngine,
    add_model_args,
    add_sampling_args,
    configure_stdio,
    output_dir,
    print_dry_run,
    print_result,
    require_existing_file,
    seed_or_none,
)

DEFAULT_TEXT = "Hello from the Speech Synthesis Benchmarks test run. This is a test without voice cloning."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--text", default=DEFAULT_TEXT, help="text to synthesise")
    parser.add_argument(
        "--output",
        default=None,
        help="output WAV path (default: <output-dir>/test_clone.wav when cloning, else test_no_clone.wav)",
    )
    parser.add_argument("--reference-audio", default=None, help="reference WAV to clone; requires --reference-text")
    parser.add_argument("--reference-text", default=None, help="exact transcript of --reference-audio")
    add_sampling_args(parser, default_max_new_tokens=256)
    add_model_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    if bool(args.reference_audio) != bool(args.reference_text):
        parser.error("--reference-audio and --reference-text must be given together")
    reference_audio: Path | None = None
    if args.reference_audio:
        reference_audio = require_existing_file(args.reference_audio, "--reference-audio")

    out_root = output_dir(args.output_dir)
    if args.output:
        out_path = Path(args.output).expanduser().resolve()
    else:
        out_path = out_root / ("test_clone.wav" if reference_audio else "test_no_clone.wav")

    seed = seed_or_none(args.seed)
    plan = {
        "task": "voice-cloning" if reference_audio else "no-clone",
        "model": args.model,
        "revision": args.revision or "main",
        "device": args.device,
        "dtype": args.dtype,
        "text": args.text,
        "reference_audio": str(reference_audio) if reference_audio else "none",
        "max_new_tokens": args.max_new_tokens,
        "seed": "disabled" if seed is None else seed,
        "output": str(out_path),
    }
    if args.dry_run:
        print_dry_run("run_transformers", plan)
        return 0

    engine = TTSEngine(args.model, device=args.device, dtype=args.dtype, revision=args.revision)
    result = engine.synthesize(
        args.text,
        reference_audio=reference_audio,
        reference_text=args.reference_text if reference_audio else None,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=seed,
        name="clone" if reference_audio else "no_clone",
        save_path=out_path,
    )
    print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
