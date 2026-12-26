"""Smoke tests for the CLI scripts and pure helpers.

These tests run without torch/transformers installed: every script must support
``--help`` and ``--dry-run`` using only the standard library.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tts_common  # noqa: E402

SCRIPTS = (
    "run_transformers.py",
    "generate_sample.py",
    "benchmark_stable.py",
    "generate_clone.py",
    "generate_100words.py",
)


def run_script(script: str, *args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        [sys.executable, "-B", str(REPO_ROOT / script), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )


class _FakeCuda:
    def __init__(self, available: bool = True, bf16: bool = True) -> None:
        self._available = available
        self._bf16 = bf16

    def is_available(self) -> bool:
        return self._available

    def is_bf16_supported(self) -> bool:
        return self._bf16


class _FakeTorch:
    def __init__(self, available: bool = True, bf16: bool = True) -> None:
        self.cuda = _FakeCuda(available, bf16)


class CliSmokeTests(unittest.TestCase):
    def test_help_for_every_script(self) -> None:
        for script in SCRIPTS:
            with self.subTest(script=script):
                proc = run_script(script, "--help")
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("usage:", proc.stdout.lower())
                self.assertIn("--dry-run", proc.stdout)

    def test_dry_run_for_every_script_creates_no_files(self) -> None:
        for script in SCRIPTS:
            with self.subTest(script=script), tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "out"
                proc = run_script(script, "--dry-run", "--output-dir", str(out_dir))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("[dry-run]", proc.stdout)
                self.assertIn("model not loaded", proc.stdout)
                self.assertFalse(out_dir.exists(), "dry run must not create output files")

    def test_dry_run_reports_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = run_script(
                "benchmark_stable.py",
                "--dry-run",
                "--samples",
                "short_6w,long_52w",
                "--max-new-tokens",
                "64",
                "--no-warmup",
                "--save-audio",
                "--json-out",
                "none",
                "--output-dir",
                tmp,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("samples: short_6w, long_52w", proc.stdout)
        self.assertIn("max_new_tokens: 64", proc.stdout)
        self.assertIn("warmup: no", proc.stdout)
        self.assertIn("json_out: disabled", proc.stdout)

    def test_generate_100words_runs_replace_x2_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = run_script("generate_100words.py", "--dry-run", "--runs", "2", "--output-dir", tmp)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("runs: 2", proc.stdout)
        self.assertIn("story_100words_run2.wav", proc.stdout)

    def test_generate_clone_defaults_to_auto_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = run_script("generate_clone.py", "--dry-run", "--output-dir", tmp)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("synthesised on the fly", proc.stdout)
        self.assertIn("reference_medium_22w.wav", proc.stdout)


class CliValidationTests(unittest.TestCase):
    def test_reference_audio_requires_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "reference.wav"
            wav.write_bytes(b"RIFF")
            proc = run_script("run_transformers.py", "--dry-run", "--reference-audio", str(wav))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--reference-text", proc.stderr)

    def test_missing_reference_file_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.wav"
            proc = run_script(
                "run_transformers.py",
                "--dry-run",
                "--reference-audio",
                str(missing),
                "--reference-text",
                "hello",
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("file not found", proc.stderr)

    def test_clone_reference_wav_requires_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "reference.wav"
            wav.write_bytes(b"RIFF")
            proc = run_script("generate_clone.py", "--dry-run", "--reference-wav", str(wav))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--reference-text", proc.stderr)

    def test_clone_accepts_explicit_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "reference.wav"
            wav.write_bytes(b"RIFF")
            proc = run_script(
                "generate_clone.py",
                "--dry-run",
                "--no-zh",
                "--reference-wav",
                str(wav),
                "--reference-text",
                "A short reference sentence.",
                "--output-dir",
                tmp,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("reference_text: A short reference sentence.", proc.stdout)
        self.assertIn("chinese_sample: skipped", proc.stdout)

    def test_unknown_sample_is_rejected(self) -> None:
        proc = run_script("generate_sample.py", "--dry-run", "--samples", "nope")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("unknown sample", proc.stderr)

    def test_zero_runs_is_rejected(self) -> None:
        proc = run_script("generate_100words.py", "--dry-run", "--runs", "0")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--runs", proc.stderr)


class HelperTests(unittest.TestCase):
    def test_summarize(self) -> None:
        result = tts_common.summarize(
            "short_6w",
            "Hello world, this is a test.",
            frames=42,
            audio_seconds=2.0,
            gen_seconds=4.0,
            sample_rate=44100,
            output="out.wav",
        )
        self.assertEqual(result.words, 6)
        self.assertEqual(result.chars, 28)
        self.assertAlmostEqual(result.rtf, 2.0)
        self.assertAlmostEqual(result.words_per_second, 1.5)
        self.assertAlmostEqual(result.frames_per_second, 10.5)
        record = result.record()
        self.assertEqual(record["output"], "out.wav")
        self.assertNotIn("wav", record)

    def test_summarize_handles_zero_durations(self) -> None:
        result = tts_common.summarize("x", "one two", frames=0, audio_seconds=0.0, gen_seconds=0.0, sample_rate=0)
        self.assertEqual(result.rtf, 0.0)
        self.assertEqual(result.words_per_second, 0.0)
        self.assertEqual(result.frames_per_second, 0.0)

    def test_parse_sample_names(self) -> None:
        self.assertEqual(
            [name for name, _ in tts_common.parse_sample_names("all")],
            ["short_6w", "medium_22w", "long_52w", "xlong_102w"],
        )
        self.assertEqual(
            [name for name, _ in tts_common.parse_sample_names("short_6w, long_52w")], ["short_6w", "long_52w"]
        )
        with self.assertRaises(SystemExit):
            tts_common.parse_sample_names("unknown")
        with self.assertRaises(SystemExit):
            tts_common.parse_sample_names(" , ")

    def test_resolve_device_cpu_only_machine(self) -> None:
        fake = _FakeTorch(available=False)
        self.assertEqual(tts_common.resolve_device("auto", "auto", fake), ("cpu", "float32"))
        self.assertEqual(tts_common.resolve_device("cpu", "float16", fake), ("cpu", "float16"))
        with self.assertRaises(SystemExit):
            tts_common.resolve_device("cuda", "auto", fake)

    def test_resolve_device_cuda_machine(self) -> None:
        fake_bf16 = _FakeTorch(available=True, bf16=True)
        self.assertEqual(tts_common.resolve_device("auto", "auto", fake_bf16), ("cuda", "bfloat16"))
        self.assertEqual(tts_common.resolve_device("cpu", "auto", fake_bf16), ("cpu", "float32"))
        fake_no_bf16 = _FakeTorch(available=True, bf16=False)
        self.assertEqual(tts_common.resolve_device("auto", "auto", fake_no_bf16), ("cuda", "float16"))

    def test_seed_or_none(self) -> None:
        self.assertEqual(tts_common.seed_or_none(0), 0)
        self.assertEqual(tts_common.seed_or_none(42), 42)
        self.assertIsNone(tts_common.seed_or_none(-1))
        self.assertIsNone(tts_common.seed_or_none(None))

    def test_resolve_output_file(self) -> None:
        base = Path("C:/example/out")
        self.assertEqual(tts_common.resolve_output_file(None, base, "x.json"), base / "x.json")
        self.assertIsNone(tts_common.resolve_output_file("none", base, "x.json"))
        self.assertEqual(tts_common.resolve_output_file("C:/tmp/y.md", base, "x.md"), Path("C:/tmp/y.md"))

    def test_markdown_table(self) -> None:
        result = tts_common.summarize("s", "a b", frames=1, audio_seconds=1.0, gen_seconds=2.0, sample_rate=44100)
        table = tts_common.markdown_table([result])
        self.assertIn("| sample | words | chars | frames | audio (s) | gen (s) | RTF | words/s |", table)
        self.assertIn("| s | 2 | 3 | 1 | 1.00 | 2.00 | 2.000 | 1.00 |", table)


if __name__ == "__main__":
    unittest.main()
