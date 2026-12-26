"""Shared helpers for the Speech Synthesis Benchmarks scripts.

Heavy dependencies (torch, transformers, numpy, soundfile) are imported lazily
so that ``--help``, ``--dry-run`` and the unit tests work before they are
installed.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import platform
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
OUTPUT_DIRNAME = "outputs"

DEFAULT_MODEL_ID = "Edge0/Audio8-TTS-Preview-0.1b"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_TOP_K = 50
DEFAULT_MAX_NEW_TOKENS = 512

WARMUP_TEXT = "Hello world, warmup."

SAMPLE_TEXTS: list[tuple[str, str]] = [
    ("short_6w", "Hello world, this is a test."),
    (
        "medium_22w",
        "Welcome to Audio8 TTS preview zero point one billion parameters. This small model can "
        "clone voices with surprising quality and runs on a laptop.",
    ),
    (
        "long_52w",
        "The future of text to speech is surprisingly compact. Audio8 TTS preview packs a Falcon "
        "hybrid backbone with Mamba state space layers and a fast acoustic decoder into just one "
        "hundred seventy million parameters, yet it handles both English and Chinese with decent "
        "similarity and low error rates compared to much larger models.",
    ),
    (
        "xlong_102w",
        "Imagine a small language model that can speak any sentence you give it, in a voice it has "
        "only heard once. You provide a short reference clip and its transcript, and the model "
        "captures the timbre, prosody, and rhythm to synthesize new content. This zero shot voice "
        "cloning used to require billions of parameters and a GPU cluster, but Audio8 shows it can "
        "be done with a fraction of the size. We test here how generation time scales with text "
        "length, from six words to more than one hundred words, measuring latency and real time "
        "factor on a laptop CPU with eight gigabytes of memory using pure CPU inference.",
    ),
]
SAMPLE_TEXTS_BY_NAME = dict(SAMPLE_TEXTS)

REQUIRED_PACKAGES = ("torch", "transformers", "numpy", "soundfile")


@dataclass
class GenResult:
    """Timing and shape record for one synthesis call."""

    name: str
    text: str
    words: int
    chars: int
    frames: int
    audio_seconds: float
    gen_seconds: float
    rtf: float
    words_per_second: float
    frames_per_second: float
    sample_rate: int
    output: str | None = None
    wav: Any = field(default=None, repr=False, compare=False)

    def record(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "text": self.text,
            "words": self.words,
            "chars": self.chars,
            "frames": self.frames,
            "audio_seconds": round(self.audio_seconds, 3),
            "gen_seconds": round(self.gen_seconds, 3),
            "rtf": round(self.rtf, 3),
            "words_per_second": round(self.words_per_second, 3),
            "frames_per_second": round(self.frames_per_second, 2),
            "sample_rate": self.sample_rate,
            "output": self.output,
        }

    def line(self) -> str:
        saved = f" saved={self.output}" if self.output else ""
        return (
            f"{self.name:12} words={self.words:3} chars={self.chars:4} frames={self.frames:4} "
            f"audio={self.audio_seconds:6.2f}s gen={self.gen_seconds:6.1f}s "
            f"RTF={self.rtf:5.2f} w/s={self.words_per_second:5.2f}{saved}"
        )


def configure_stdio() -> None:
    """Use UTF-8 with replacement on stdout/stderr so non-ASCII text never crashes a run."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError, OSError):
            stream.reconfigure(encoding="utf-8", errors="replace")


def load_env() -> None:
    """Load ``<repo>/.env`` if python-dotenv is installed. Existing variables win."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(REPO_ROOT / ".env", override=False)


def deps_available() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in REQUIRED_PACKAGES)


def require_runtime() -> None:
    missing = [name for name in REQUIRED_PACKAGES if importlib.util.find_spec(name) is None]
    if missing:
        raise SystemExit(
            "Missing Python package(s): "
            + ", ".join(missing)
            + ".\nInstall the PyTorch path first:  python -m pip install -r requirements.txt\n"
            "Python 3.11+ is recommended. See README.md for details."
        )
    if sys.version_info < (3, 11):
        print(
            f"[warn] Python 3.11+ is recommended for the PyTorch path; running on {platform.python_version()}.",
            file=sys.stderr,
        )


def output_dir(path: str | Path | None) -> Path:
    if path:
        return Path(path).expanduser().resolve()
    return (REPO_ROOT / OUTPUT_DIRNAME).resolve()


def resolve_output_file(path: str | None, default_dir: Path, default_name: str) -> Path | None:
    """Resolve ``--output``. The literal value ``none`` disables writing the file."""
    if path is None:
        return default_dir / default_name
    if path.strip().lower() in {"none", "off", "-"}:
        return None
    return Path(path).expanduser().resolve()


def require_existing_file(value: str, flag: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"{flag}: file not found: {path}")
    return path


def seed_or_none(value: int | None) -> int | None:
    return None if value is None or value < 0 else int(value)


def parse_sample_names(spec: str) -> list[tuple[str, str]]:
    if spec.strip().lower() == "all":
        return list(SAMPLE_TEXTS)
    wanted = [part.strip() for part in spec.split(",") if part.strip()]
    if not wanted:
        raise SystemExit("--samples: give 'all' or a comma-separated list of sample names")
    unknown = [name for name in wanted if name not in SAMPLE_TEXTS_BY_NAME]
    if unknown:
        choices = ", ".join(SAMPLE_TEXTS_BY_NAME)
        raise SystemExit(f"--samples: unknown sample(s) {', '.join(unknown)}; choose from: {choices}")
    return [(name, SAMPLE_TEXTS_BY_NAME[name]) for name in wanted]


def summarize(
    name: str,
    text: str,
    *,
    frames: int,
    audio_seconds: float,
    gen_seconds: float,
    sample_rate: int,
    output: str | None = None,
) -> GenResult:
    words = len(text.split())
    chars = len(text)
    rtf = gen_seconds / audio_seconds if audio_seconds > 0 else 0.0
    words_per_second = words / gen_seconds if gen_seconds > 0 else 0.0
    frames_per_second = frames / gen_seconds if gen_seconds > 0 else 0.0
    return GenResult(
        name=name,
        text=text,
        words=words,
        chars=chars,
        frames=frames,
        audio_seconds=audio_seconds,
        gen_seconds=gen_seconds,
        rtf=rtf,
        words_per_second=words_per_second,
        frames_per_second=frames_per_second,
        sample_rate=sample_rate,
        output=output,
    )


def markdown_table(results: Sequence[GenResult]) -> str:
    lines = [
        "| sample | words | chars | frames | audio (s) | gen (s) | RTF | words/s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.words} | {r.chars} | {r.frames} | {r.audio_seconds:.2f} | "
            f"{r.gen_seconds:.2f} | {r.rtf:.3f} | {r.words_per_second:.2f} |"
        )
    return "\n".join(lines) + "\n"


def print_result(result: GenResult) -> None:
    print(result.line())


def print_results(results: Iterable[GenResult]) -> None:
    results = list(results)
    print("\n=== SUMMARY ===")
    for r in results:
        print(r.line())


def save_wav(path: Path, wav: Any, sample_rate: int) -> Path:
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, int(sample_rate))
    return path


def write_json(path: Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def collect_env_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": platform.python_version()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["cuda_device"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # pragma: no cover - depends on installed packages
        info["torch"] = f"not available ({type(exc).__name__})"
        info["cuda_available"] = False
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception as exc:  # pragma: no cover - depends on installed packages
        info["transformers"] = f"not available ({type(exc).__name__})"
    return info


def print_dry_run(title: str, plan: dict[str, Any]) -> None:
    print(f"[dry-run] {title}: arguments validated, model not loaded")
    for key, value in plan.items():
        print(f"[dry-run] {key}: {value}")
    env = collect_env_info()
    print("[dry-run] runtime: " + ", ".join(f"{key}={value}" for key, value in env.items()))
    if not deps_available():
        print(
            "[dry-run] note: ML dependencies are not installed; a real run needs "
            "`python -m pip install -r requirements.txt`."
        )


def add_model_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("model and runtime")
    group.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face model id or local directory")
    group.add_argument(
        "--revision",
        default=None,
        help="model revision (branch, tag or commit hash) to pin; default uses the model's main revision",
    )
    group.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="auto picks CUDA when available, otherwise CPU (Apple MPS is intentionally not used)",
    )
    group.add_argument(
        "--dtype",
        choices=("auto", "float32", "bfloat16", "float16"),
        default="auto",
        help="auto uses bfloat16/float16 on CUDA (whichever the GPU supports) and float32 on CPU",
    )
    group.add_argument("--seed", type=int, default=0, help="random seed for sampling; -1 disables seeding")
    group.add_argument(
        "--output-dir",
        default=None,
        help="directory for generated WAV/JSON files (default: <repo>/outputs)",
    )
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="validate arguments and print the plan without loading the model or writing files",
    )


def add_sampling_args(parser: argparse.ArgumentParser, default_max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS) -> None:
    group = parser.add_argument_group("generation")
    group.add_argument(
        "--max-new-tokens",
        type=int,
        default=default_max_new_tokens,
        help="upper bound on generated codec frames (one frame is 2048 samples, about 46 ms at 44.1 kHz)",
    )
    group.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="sampling temperature")
    group.add_argument("--top-p", type=float, default=DEFAULT_TOP_P, help="nucleus sampling probability")
    group.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="top-k sampling cutoff")


def resolve_device(requested_device: str, requested_dtype: str, torch_module: Any) -> tuple[str, str]:
    """Return (device, dtype_name) for the requested options using ``torch_module``."""
    if requested_device == "auto":
        device = "cuda" if torch_module.cuda.is_available() else "cpu"
    elif requested_device == "cuda":
        if not torch_module.cuda.is_available():
            raise SystemExit(
                "--device cuda requested, but torch.cuda.is_available() is False; use --device cpu or auto"
            )
        device = "cuda"
    elif requested_device == "cpu":
        device = "cpu"
    else:
        raise SystemExit(f"unsupported device: {requested_device!r}")

    if requested_dtype == "auto":
        if device == "cuda":
            dtype_name = "bfloat16" if torch_module.cuda.is_bf16_supported() else "float16"
        else:
            dtype_name = "float32"
    elif requested_dtype in {"float32", "bfloat16", "float16"}:
        dtype_name = requested_dtype
    else:
        raise SystemExit(f"unsupported dtype: {requested_dtype!r}")
    return device, dtype_name


class TTSEngine:
    """Lazy wrapper around the Hugging Face Audio8 TTS model and processor."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        device: str = "auto",
        dtype: str = "auto",
        revision: str | None = None,
    ) -> None:
        require_runtime()
        load_env()

        import torch
        import transformers
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.model_id = model_id
        self.revision = revision
        self.device, self.dtype_name = resolve_device(device, dtype, torch)
        self.torch_dtype = getattr(torch, self.dtype_name)

        revision_label = revision or "main"
        print(
            f"[load] model={model_id}@{revision_label} device={self.device} dtype={self.dtype_name} "
            f"torch={torch.__version__} transformers={transformers.__version__}"
        )
        print("[load] trust_remote_code=True: custom modeling code from the model repository will be executed")

        extra: dict[str, Any] = {"revision": revision} if revision else {}

        start = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, **extra)
        after_processor = time.perf_counter()
        self.model = (
            AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=self.torch_dtype, **extra)
            .eval()
            .to(self.device)
        )
        after_model = time.perf_counter()
        try:
            params_m = sum(p.numel() for p in self.model.parameters()) / 1e6
            params_note = f", params~{params_m:.1f}M"
        except Exception:
            params_note = ""
        print(
            f"[load] processor {after_processor - start:.1f}s, model {after_model - after_processor:.1f}s{params_note}"
        )

    @property
    def sample_rate(self) -> int:
        return int(self.model.config.codec_sample_rate)

    def synthesize(
        self,
        text: str,
        *,
        reference_audio: str | Path | None = None,
        reference_text: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        top_k: int = DEFAULT_TOP_K,
        seed: int | None = 0,
        name: str = "",
        save_path: str | Path | None = None,
    ) -> GenResult:
        text = text.strip()
        if not text:
            raise ValueError("text must not be empty")
        if (reference_audio is None) != (reference_text is None):
            raise ValueError("reference_audio and reference_text must be provided together")

        processor_kwargs: dict[str, Any] = {"text": [text], "return_tensors": "pt"}
        if reference_audio is not None:
            ref_path = Path(reference_audio).expanduser().resolve()
            if not ref_path.is_file():
                raise FileNotFoundError(f"reference audio not found: {ref_path}")
            processor_kwargs["reference_audio"] = [str(ref_path)]
            processor_kwargs["reference_text"] = [reference_text]

        if seed is not None:
            self.torch.manual_seed(seed)
            if self.device == "cuda":
                self.torch.cuda.manual_seed_all(seed)

        inputs = self.processor(**processor_kwargs)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        start = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=True,
                return_dict_in_generate=True,
            )
            waveforms, lengths = self.model.decode_audio(output.codes)
        elapsed = time.perf_counter() - start

        sample_rate = self.sample_rate
        wav = waveforms[0, : int(lengths[0])].float().cpu().numpy()
        frames = int(output.codes.shape[-1])

        saved_to: str | None = None
        if save_path is not None:
            saved = save_wav(Path(save_path), wav, sample_rate)
            saved_to = str(saved)

        result = summarize(
            name,
            text,
            frames=frames,
            audio_seconds=len(wav) / sample_rate if sample_rate else 0.0,
            gen_seconds=elapsed,
            sample_rate=sample_rate,
            output=saved_to,
        )
        result.wav = wav
        return result
