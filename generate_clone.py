#!/usr/bin/env python3
"""Voice-cloning test for Audio8 TTS (plus an optional Chinese no-clone sample).

By default the reference clip is synthesised on the fly from the medium_22w sample
and then cloned, so the script is self-contained. Pass --reference-wav and
--reference-text to clone a real recording instead.
"""

from __future__ import annotations

import argparse
import time

from tts_common import (
    DEFAULT_MAX_NEW_TOKENS,
    SAMPLE_TEXTS_BY_NAME,
    TTSEngine,
    add_model_args,
    add_sampling_args,
    collect_env_info,
    configure_stdio,
    output_dir,
    print_dry_run,
    print_result,
    require_existing_file,
    seed_or_none,
    write_json,
)

AUTO_REFERENCE_SAMPLE = "medium_22w"
DEFAULT_TARGET_TEXT = (
    "This is a voice cloning test. The model should preserve the timbre from the reference "
    "audio while speaking this new sentence clearly."
)
DEFAULT_ZH_TEXT = "这是一个语音合成测试，看看零样本声音克隆效果怎么样。"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--reference-wav", default=None, help="reference recording to clone; requires --reference-text")
    parser.add_argument("--reference-text", default=None, help="exact transcript of --reference-wav")
    parser.add_argument("--target-text", default=DEFAULT_TARGET_TEXT, help="text to speak in the cloned voice")
    parser.add_argument(
        "--zh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also synthesise the Chinese no-clone sample",
    )
    parser.add_argument("--zh-text", default=DEFAULT_ZH_TEXT, help="text for the Chinese sample")
    add_sampling_args(parser, default_max_new_tokens=DEFAULT_MAX_NEW_TOKENS)
    add_model_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    out_root = output_dir(args.output_dir)
    if args.reference_wav:
        if not args.reference_text:
            parser.error("--reference-wav requires --reference-text (transcript must match the recording exactly)")
        reference_wav = require_existing_file(args.reference_wav, "--reference-wav")
        reference_text = args.reference_text
        auto_reference = False
    else:
        if args.reference_text:
            parser.error("--reference-text is only valid together with --reference-wav")
        auto_reference = True
        reference_wav = out_root / f"reference_{AUTO_REFERENCE_SAMPLE}.wav"
        reference_text = SAMPLE_TEXTS_BY_NAME[AUTO_REFERENCE_SAMPLE]

    seed = seed_or_none(args.seed)
    outputs = ["clone_test.wav"]
    if auto_reference:
        outputs.insert(0, reference_wav.name)
    if args.zh:
        outputs.append("zh_test.wav")
    outputs.append("clone_results.json")

    plan = {
        "model": args.model,
        "revision": args.revision or "main",
        "device": args.device,
        "dtype": args.dtype,
        "reference": "synthesised on the fly from the medium_22w sample" if auto_reference else str(reference_wav),
        "reference_text": reference_text,
        "target_text": args.target_text,
        "chinese_sample": args.zh_text if args.zh else "skipped",
        "max_new_tokens": args.max_new_tokens,
        "seed": "disabled" if seed is None else seed,
        "output_dir": str(out_root),
        "files": ", ".join(outputs),
    }
    if args.dry_run:
        print_dry_run("generate_clone", plan)
        return 0

    engine = TTSEngine(args.model, device=args.device, dtype=args.dtype, revision=args.revision)

    records = []
    if auto_reference:
        print(f"[reference] synthesising reference clip ({AUTO_REFERENCE_SAMPLE}) -> {reference_wav}")
        ref_result = engine.synthesize(
            reference_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=seed,
            name="auto_reference",
            save_path=reference_wav,
        )
        print_result(ref_result)
        records.append(ref_result.record())

    print(f"[clone] reference: {reference_wav}")
    print(f"[clone] target: {args.target_text}")
    clone_result = engine.synthesize(
        args.target_text,
        reference_audio=reference_wav,
        reference_text=reference_text,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=seed,
        name="clone_test",
        save_path=out_root / "clone_test.wav",
    )
    print_result(clone_result)
    records.append(clone_result.record())

    if args.zh:
        zh_result = engine.synthesize(
            args.zh_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=seed,
            name="zh_test",
            save_path=out_root / "zh_test.wav",
        )
        print_result(zh_result)
        records.append(zh_result.record())

    payload = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "revision": args.revision or "main",
        "device": engine.device,
        "dtype": engine.dtype_name,
        "seed": seed,
        "max_new_tokens": args.max_new_tokens,
        "reference": {
            "wav": str(reference_wav),
            "text": reference_text,
            "auto_generated": auto_reference,
        },
        "env": collect_env_info(),
        "results": records,
    }
    json_path = write_json(out_root / "clone_results.json", payload)
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
