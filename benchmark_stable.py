#!/usr/bin/env python3
"""Warm benchmark of Audio8 TTS on the fixed sample suite: latency, RTF and throughput."""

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
    print_results,
    resolve_output_file,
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
        help="run one warmup generation first; without it the first sample is a cold run",
    )
    parser.add_argument("--warmup-tokens", type=int, default=64, help="max_new_tokens for the warmup call")
    parser.add_argument(
        "--save-audio",
        action="store_true",
        help="also write each generated sample to <output-dir>/<sample>.wav",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="benchmark record path (default: <output-dir>/benchmark_stable.json; use 'none' to skip)",
    )
    parser.add_argument(
        "--md-out",
        default=None,
        help="markdown table path (default: <output-dir>/benchmark_stable.md; use 'none' to skip)",
    )
    add_sampling_args(parser, default_max_new_tokens=DEFAULT_MAX_NEW_TOKENS)
    add_model_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    samples = parse_sample_names(args.samples)
    out_root = output_dir(args.output_dir)
    json_path = resolve_output_file(args.json_out, out_root, "benchmark_stable.json")
    md_path = resolve_output_file(args.md_out, out_root, "benchmark_stable.md")
    seed = seed_or_none(args.seed)

    plan = {
        "model": args.model,
        "revision": args.revision or "main",
        "device": args.device,
        "dtype": args.dtype,
        "samples": ", ".join(name for name, _ in samples),
        "warmup": f"{'yes' if args.warmup else 'no'} ({args.warmup_tokens} tokens)",
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": "disabled" if seed is None else seed,
        "save_audio": "yes" if args.save_audio else "no",
        "json_out": str(json_path) if json_path else "disabled",
        "md_out": str(md_path) if md_path else "disabled",
    }
    if args.dry_run:
        print_dry_run("benchmark_stable", plan)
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
    else:
        print("[warmup] skipped: the first sample includes cold-start overhead")

    results = []
    for name, text in samples:
        result = engine.synthesize(
            text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=seed,
            name=name,
            save_path=out_root / f"{name}.wav" if args.save_audio else None,
        )
        print(result.line())
        results.append(result)

    print_results(results)

    table = markdown_table(results)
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
    if json_path:
        write_json(json_path, payload)
        print(f"\nwrote {json_path}")
    if md_path:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(table, encoding="utf-8")
        print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
