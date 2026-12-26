#!/usr/bin/env python3
"""Generate the fixed sample suite with Audio8 TTS and save WAV files plus a results table."""

from __future__ import annotations

import argparse
import time

from tts_common import (
    DEFAULT_MAX_NEW_TOKENS,
    WARMUP_TEXT,
    TTSEngine,
    add_model_args,
    add_sampling_args,
    collect_env_info,
    configure_stdio,
    markdown_table,
    output_dir,
    parse_sample_names,
    print_dry_run,
    print_result,
    print_results,
    seed_or_none,
    write_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--samples",
        default="all",
        help="'all' or a comma-separated subset of: short_6w, medium_22w, long_52w, xlong_102w",
    )
    parser.add_argument(
        "--warmup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run one short warmup generation before the timed samples",
    )
    parser.add_argument("--warmup-tokens", type=int, default=32, help="max_new_tokens for the warmup call")
    add_sampling_args(parser, default_max_new_tokens=DEFAULT_MAX_NEW_TOKENS)
    add_model_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    samples = parse_sample_names(args.samples)
    out_root = output_dir(args.output_dir)
    seed = seed_or_none(args.seed)

    plan = {
        "model": args.model,
        "revision": args.revision or "main",
        "device": args.device,
        "dtype": args.dtype,
        "samples": ", ".join(name for name, _ in samples),
        "warmup": f"{'yes' if args.warmup else 'no'} ({args.warmup_tokens} tokens)",
        "max_new_tokens": args.max_new_tokens,
        "seed": "disabled" if seed is None else seed,
        "output_dir": str(out_root),
        "files": ", ".join([f"{name}.wav" for name, _ in samples] + ["results.md", "results.json"]),
    }
    if args.dry_run:
        print_dry_run("generate_sample", plan)
        return 0

    engine = TTSEngine(args.model, device=args.device, dtype=args.dtype, revision=args.revision)

    if args.warmup:
        warm = engine.synthesize(
            WARMUP_TEXT,
            max_new_tokens=args.warmup_tokens,
            seed=seed,
            name="warmup",
        )
        print(f"[warmup] done in {warm.gen_seconds:.1f}s")

    results = []
    for name, text in samples:
        print(f"\n=== {name} ({len(text.split())} words, {len(text)} chars) ===")
        print(text[:120] + ("..." if len(text) > 120 else ""))
        result = engine.synthesize(
            text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=seed,
            name=name,
            save_path=out_root / f"{name}.wav",
        )
        print_result(result)
        results.append(result)

    print_results(results)

    table = markdown_table(results)
    md_path = out_root / "results.md"
    md_path.write_text(table, encoding="utf-8")
    payload = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "revision": args.revision or "main",
        "device": engine.device,
        "dtype": engine.dtype_name,
        "seed": seed,
        "warmup_tokens": args.warmup_tokens if args.warmup else None,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "env": collect_env_info(),
        "results": [r.record() for r in results],
    }
    json_path = write_json(out_root / "results.json", payload)
    print(f"\nwrote {md_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
