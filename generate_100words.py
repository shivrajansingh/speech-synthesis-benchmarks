#!/usr/bin/env python3
"""Long-form scaling test: synthesise a ~100-word story and report RTF and throughput.

Use --runs 2 to synthesise the story twice back-to-back and compare the first and
second run (this replaces the former generate_100words_x2.py script).
"""

from __future__ import annotations

import argparse
import statistics
import time

from tts_common import (
    WARMUP_TEXT,
    TTSEngine,
    add_model_args,
    add_sampling_args,
    collect_env_info,
    configure_stdio,
    output_dir,
    print_dry_run,
    print_result,
    seed_or_none,
    write_json,
)

STORY_100WORDS = (
    "Once upon a time in a quiet village nestled between misty mountains, a curious girl named "
    "Maya discovered an old brass key hidden inside a hollow oak tree. The key hummed softly, as "
    "if whispering secrets of a forgotten kingdom beyond the forest. That night, guided by "
    "moonlight and courage, she followed a silver river to a stone door covered in ivy. When she "
    "turned the key, the door opened to a garden of glowing flowers, where lanterns floated, soft "
    "music played, and time stood still while dreams took flight forever across endless starlit "
    "skies beyond tomorrow night so bright"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--runs", type=int, default=1, help="number of back-to-back timed runs of the story")
    parser.add_argument(
        "--warmup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run one short warmup generation before the timed runs",
    )
    parser.add_argument("--warmup-tokens", type=int, default=32, help="max_new_tokens for the warmup call")
    add_sampling_args(parser, default_max_new_tokens=1024)
    add_model_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    out_root = output_dir(args.output_dir)
    seed = seed_or_none(args.seed)
    words = len(STORY_100WORDS.split())
    chars = len(STORY_100WORDS)

    plan = {
        "model": args.model,
        "revision": args.revision or "main",
        "device": args.device,
        "dtype": args.dtype,
        "story": f"{words} words, {chars} chars",
        "runs": args.runs,
        "warmup": f"{'yes' if args.warmup else 'no'} ({args.warmup_tokens} tokens)",
        "max_new_tokens": args.max_new_tokens,
        "seed": "disabled" if seed is None else seed,
        "output_dir": str(out_root),
        "files": ", ".join([f"story_100words_run{i}.wav" for i in range(1, args.runs + 1)] + ["story_100words.json"]),
    }
    if args.dry_run:
        print_dry_run("generate_100words", plan)
        return 0

    engine = TTSEngine(args.model, device=args.device, dtype=args.dtype, revision=args.revision)

    if args.warmup:
        warm = engine.synthesize(WARMUP_TEXT, max_new_tokens=args.warmup_tokens, seed=seed, name="warmup")
        print(f"[warmup] done in {warm.gen_seconds:.1f}s")

    results = []
    for run in range(1, args.runs + 1):
        print(f"\n=== run {run}/{args.runs}: {words} words, {chars} chars ===")
        result = engine.synthesize(
            STORY_100WORDS,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=seed,
            name=f"story_run{run}",
            save_path=out_root / f"story_100words_run{run}.wav",
        )
        print_result(result)
        results.append(result)

    if len(results) > 1:
        mean_gen = statistics.fmean(r.gen_seconds for r in results)
        mean_rtf = statistics.fmean(r.rtf for r in results)
        print(f"\nmean over {len(results)} runs: gen={mean_gen:.2f}s RTF={mean_rtf:.3f}")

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
        "story": STORY_100WORDS,
        "story_words": words,
        "story_chars": chars,
        "env": collect_env_info(),
        "results": [r.record() for r in results],
    }
    json_path = write_json(out_root / "story_100words.json", payload)
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
