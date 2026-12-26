# Speech Synthesis Benchmarks

CPU-first research and benchmarking scripts for **Audio8 TTS Preview 0.1B**, a compact zero-shot
text-to-speech model (~170M-parameter main model plus a ~120M-parameter neural codec decoder,
44.1 kHz output). The scripts measure how generation time, real-time factor (RTF) and throughput
scale with text length on the Hugging Face Transformers path, exercise zero-shot voice cloning
and a Chinese sample, and record every run as WAV + Markdown + JSON.

Research notes in [RESEARCH.md](RESEARCH.md) cover the two upstream alternatives: the ONNX INT8
CPU runtime and SGLang Omni GPU serving. Recorded measurements live in
[docs/BENCHMARK.md](docs/BENCHMARK.md).

> This is a local model/GPU benchmarking repository. It is meant to be cloned and run on your own
> machine; it is not a hosted service and has no web deployment.

## What is benchmarked

| | |
|---|---|
| Model | [Edge0/Audio8-TTS-Preview-0.1b](https://huggingface.co/Edge0/Audio8-TTS-Preview-0.1b) (formerly `Audio8/Audio8-TTS-Preview-0.1b`, ~1.7 GB) |
| Architecture | Falcon-H1 hybrid slow backbone (24 layers, Mamba-2 SSM + attention) + 4-layer fast AR branch + bundled codec (`codec.pth`) |
| Output | 44.1 kHz mono WAV, 2048 samples per codec frame (~21.5 frames/s) |
| Sampling | `temperature=0.7`, `top_p=0.9`, `top_k=50`, `do_sample=True`, `max_new_tokens=512` by default; fixed seed `0` |
| Weights license | [Audio8 Community License v1.0](https://huggingface.co/Edge0/Audio8-TTS-Preview-0.1b/blob/main/LICENSE) (revenue-capped, not MIT) |

Fixed sample suite (labels match the original experiment names):

| Sample | Words | Chars | Purpose |
|---|---|---|---|
| `short_6w` | 6 | 28 | short sentence, lower bound on latency |
| `medium_22w` | 24 | 144 | medium sentence, also used as the auto-generated clone reference |
| `long_52w` | 53 | 326 | long sentence, approaches the default frame budget |
| `xlong_102w` | 109 | 608 | very long text; usually hits the `max_new_tokens` cap |

Additional tests:

- **Clone test** (`generate_clone.py`): synthesises the `medium_22w` clip, then clones it to speak
  a new sentence; optionally also synthesises a Chinese sample.
- **Story test** (`generate_100words.py`): a ~100-word story with `max_new_tokens=1024`, repeatable
  with `--runs N` (for example `--runs 2` for back-to-back warm runs).
- **Single text** (`run_transformers.py`): quick synthesis of any text, with or without a
  reference recording for cloning.

Metrics: audio duration, frames, generation time (generate + decode, excluding load and warmup),
RTF = generation time / audio duration, words/s, frames/s.

## Features

- Every script supports `--help` and `--dry-run`; both work before any ML package is installed.
- Shared `tts_common.py` engine: device/dtype selection (`auto` picks CUDA when present, else CPU;
  Apple MPS is intentionally not used), fixed seeding, load and generation timings, UTF-8-safe output.
- Benchmarks run a warmup generation by default so cold-start compilation does not skew results.
- Machine-readable records (`*.json`) include model, revision, device, dtype, seed, sampling
  parameters and environment versions.
- Self-contained clone test: no pre-existing reference clip is required unless you pass one.
- Dependency-checked startup with an actionable install hint; no secrets or tokens are logged.
- Unit/smoke tests that need only the Python standard library.

## Repository structure

```
speech-synthesis-benchmarks/
├── README.md                  this file
├── RESEARCH.md                model notes and the three ways to run Audio8 TTS
├── docs/BENCHMARK.md          recorded benchmark tables and methodology
├── tts_common.py              shared engine, CLI helpers, sample texts, metrics
├── run_transformers.py        synthesise one text (no-clone or clone)
├── generate_sample.py         fixed sample suite -> WAV + results.md/json
├── benchmark_stable.py        warm benchmark -> console table + JSON/Markdown
├── generate_clone.py          cloning test + optional Chinese sample
├── generate_100words.py       ~100-word story scaling test (--runs replaces the old x2 script)
├── tests/test_cli.py          stdlib smoke tests
├── requirements.txt           PyTorch/Transformers path
├── requirements-onnx.txt      optional client packages for the upstream ONNX runtime
├── .env.example               optional Hugging Face token placeholders
├── .gitignore                 ignores outputs, weights, caches and .env
└── LICENSE                    MIT for this repository's code and docs
```

Generated files go to `outputs/` (git-ignored): WAV clips, `results.md`, `results.json`,
`benchmark_stable.json/.md`, `clone_results.json`, `story_100words.json`.

## Prerequisites

- **Python 3.11+** (3.12 tested) for the PyTorch path. The ONNX runtime documents Python 3.10+.
- **Disk:** about 1.7 GB for the model download (Hugging Face cache) plus the PyTorch environment
  (several GB), and a few MB per generated run in `outputs/`.
- **Memory:**

  | Setup | dtype | Notes |
  |---|---|---|
  | CPU-only, 8 GB RAM or more | `float32` | ~2–3 GB RAM after loading; slower than real time; verified on an 8 GB laptop |
  | NVIDIA GPU (Ampere or newer recommended, 6 GB+ VRAM as a starting point) | `bfloat16` (or `float16` on older GPUs) | expected to be much faster; no CUDA numbers are recorded in this repository |
  | Apple Silicon | CPU `float32` | MPS is not used; see the M2 table in `docs/BENCHMARK.md` |

- **Network on first run:** weights are downloaded from Hugging Face. The model is public; a token
  is optional (see [Configuration](#configuration)).
- No Node.js, Docker or database is needed.

## Install

Windows PowerShell:

```powershell
git clone https://github.com/<your-account>/speech-synthesis-benchmarks.git
cd speech-synthesis-benchmarks
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
git clone https://github.com/<your-account>/speech-synthesis-benchmarks.git
cd speech-synthesis-benchmarks
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` installs the default PyTorch wheel for your platform. For a specific CUDA
version, install the matching `torch` and `torchaudio` builds from the PyTorch index first, then
install the remaining packages from `requirements.txt`. Two pins matter:

- `transformers>=4.57,<5`: 5.x can emit all-zero codes with this checkpoint.
- `torch>=2.5,<2.16`: torch 2.16 removed `torch.jit.script`, which the model's codec module
  (`modeling_arktts_codec.py`) uses at import time. Verified: torch 2.16.0 fails with
  `AttributeError: module 'torch.jit' has no attribute 'script'`; torch 2.15.0 works with
  transformers 4.57.6 on Python 3.12 (CPU).

Before installing anything you can already validate a checkout:

```bash
python -m unittest discover -s tests -v
python run_transformers.py --dry-run
```

## Quick start

```bash
# 1. Optional: check the plan without loading the model
python run_transformers.py --text "Hello from Audio8 TTS." --max-new-tokens 64 --dry-run

# 2. One synthesis (first real run downloads ~1.7 GB of weights)
python run_transformers.py --text "Hello from Audio8 TTS. This is a test without voice cloning." --max-new-tokens 64
# -> outputs/test_no_clone.wav

# 3. Voice cloning from your own recording (transcript must match the audio exactly)
python run_transformers.py --reference-audio reference.wav --reference-text "Exact transcript of the clip." \
  --text "This sentence is spoken in the reference voice." --output outputs/clone.wav

# 4. Fixed sample suite -> outputs/short_6w.wav, ..., results.md, results.json
python generate_sample.py

# 5. Warm benchmark -> outputs/benchmark_stable.json and .md
python benchmark_stable.py --samples short_6w,medium_22w

# 6. Clone test (auto-synthesises its reference clip) + Chinese sample
python generate_clone.py

# 7. ~100-word story, two back-to-back runs
python generate_100words.py --runs 2
```

Useful options shared by all scripts: `--device auto|cpu|cuda`, `--dtype auto|float32|bfloat16|float16`,
`--seed N` (`-1` disables seeding), `--model ID`, `--revision REF`, `--output-dir DIR`, `--dry-run`.
Run any script with `--help` for the full list.

### Script reference

| Script | What it does | Main options | Default outputs in `outputs/` |
|---|---|---|---|
| `run_transformers.py` | One text, no-clone or clone | `--text`, `--output`, `--reference-audio`, `--reference-text`, `--max-new-tokens` (256) | `test_no_clone.wav` or `test_clone.wav` |
| `generate_sample.py` | Runs the fixed sample suite and saves audio + table | `--samples`, `--warmup/--no-warmup`, `--max-new-tokens` (512) | `<sample>.wav`, `results.md`, `results.json` |
| `benchmark_stable.py` | Warm benchmark with JSON/Markdown record | `--samples`, `--warmup-tokens` (64), `--save-audio`, `--json-out`, `--md-out` | `benchmark_stable.json`, `benchmark_stable.md` (plus `<sample>.wav` with `--save-audio`) |
| `generate_clone.py` | Clone test + optional Chinese sample | `--reference-wav`, `--reference-text`, `--target-text`, `--zh/--no-zh`, `--zh-text` | `reference_medium_22w.wav` (auto reference), `clone_test.wav`, `zh_test.wav`, `clone_results.json` |
| `generate_100words.py` | Long-form scaling test | `--runs` (1), `--warmup-tokens` (32), `--max-new-tokens` (1024) | `story_100words_run<N>.wav`, `story_100words.json` |

`clone_results.json`, `results.json` and the other records include the text that was synthesised,
the sampling parameters and timings; nothing is uploaded anywhere.

## Example output

Dry run (works before dependencies are installed):

```text
> python run_transformers.py --text "Hello from Audio8 TTS." --max-new-tokens 64 --dry-run
[dry-run] run_transformers: arguments validated, model not loaded
[dry-run] task: no-clone
[dry-run] model: Edge0/Audio8-TTS-Preview-0.1b
[dry-run] revision: main
[dry-run] device: auto
[dry-run] dtype: auto
[dry-run] text: Hello from Audio8 TTS.
[dry-run] reference_audio: none
[dry-run] max_new_tokens: 64
[dry-run] seed: 0
[dry-run] output: .../outputs/test_no_clone.wav
[dry-run] runtime: python=3.12.x, torch=not available (ModuleNotFoundError), ...
[dry-run] note: ML dependencies are not installed; a real run needs `python -m pip install -r requirements.txt`.
```

Real warmed run on a CPU-only Windows laptop (run from the repository root; `saved=` shortened to
`<repo>/outputs/...`):

```text
> python run_transformers.py --text "Hello from Audio8 TTS." --max-new-tokens 32
[load] model=Edge0/Audio8-TTS-Preview-0.1b@main device=cpu dtype=float32 torch=2.15.0+cpu transformers=4.57.6
[load] trust_remote_code=True: custom modeling code from the model repository will be executed
[load] processor 5.6s, model 6.7s, params~169.8M
no_clone     words=  4 chars=  22 frames=  32 audio=  1.49s gen=  34.0s RTF=22.90 w/s= 0.12 saved=<repo>/outputs/test_no_clone.wav
```

`benchmark_stable.py --samples short_6w,medium_22w --warmup-tokens 32 --save-audio` on the same
laptop (after a 30.8 s warmup; also writes `benchmark_stable.json` and `benchmark_stable.md`):

```text
short_6w     words=  6 chars=  28 frames=  41 audio=  1.90s gen=  20.8s RTF=10.93 w/s= 0.29 saved=<repo>/outputs/short_6w.wav
medium_22w   words= 24 chars= 144 frames= 218 audio= 10.12s gen= 105.6s RTF=10.43 w/s= 0.23 saved=<repo>/outputs/medium_22w.wav
```

## Measured results

Recorded on an Apple M2 with 8 GB unified memory, CPU `float32`, Python 3.12, after a 64-token
warmup ([docs/BENCHMARK.md](docs/BENCHMARK.md) has the full tables, cloning and Chinese results):

| sample | words | chars | frames | audio (s) | gen (s) | RTF | words/s |
|---|---|---|---|---|---|---|---|
| short_6w | 6 | 28 | 42 | 1.95 | 4.7 | 2.40 | 1.28 |
| medium_22w | 24 | 144 | 224 | 10.40 | 24.0 | 2.31 | 1.00 |
| long_52w | 53 | 326 | 507 | 23.55 | 56.9 | 2.41 | 0.93 |
| xlong_102w | 109 | 608 | 512 | 23.78 | 62.9 | 2.65 | 1.73 |

## Hardware, VRAM and runtime expectations

- **CPU `float32`:** expect slower-than-real-time synthesis. On the M2 above, RTF was ~2.3–2.6
  (about 2.4 s of compute per second of speech) after warmup; a cold first call took minutes.
  Plan for roughly 2–3 GB of RAM and a warmup call before measuring. The scripts do this for you.
- **CUDA `bfloat16`:** roughly 1.7 GB of weights plus activations and KV/recurrent state; exact
  VRAM grows with `--max-new-tokens` and reference length, so a GPU with 6 GB+ VRAM is a sensible
  starting point. bf16-capable GPUs (Ampere or newer) use `bfloat16`; older CUDA GPUs fall back
  to `float16`. This path is implemented and unit-tested for device/dtype selection but was not
  benchmarked here (the verification machine has no CUDA GPU).
- **Apple Silicon:** use `--device cpu` (the default on Macs); MPS is not supported by this model.
- **`mamba-ssm` / `causal-conv1d`:** without them the CPU path prints a warning and uses the naive
  Mamba fallback. They need a CUDA build and compiler toolchain and are optional.
- **Model load:** tens of seconds on CPU (processor + model + codec); cached weights load faster
  than the first download.
- **Warmup:** the first generation triggers lazy kernel compilation. Benchmark scripts run one
  warmup call by default; pass `--no-warmup` only if you explicitly want a cold-start number.
- **Upstream options:** the ONNX INT8 runtime is the leaner CPU path (~0.4–0.6 GiB resident, no
  torch); SGLang Omni targets H20/H100-class GPUs. Both are maintained upstream, see
  [RESEARCH.md](RESEARCH.md).

## Verification run (Windows CPU)

Executed on 2026-12-26 in a temporary virtualenv with `pip install -r requirements.txt` (after
applying the `torch<2.16` pin):

| Component | Value |
|---|---|
| CPU | Intel Core i7-8650U, 4 cores / 8 threads (ULV laptop CPU from 2017) |
| GPU | Intel UHD Graphics 620, no CUDA |
| RAM | 15.8 GB |
| OS / Python | Windows, Python 3.12.10 |
| Packages | torch 2.15.0+cpu, transformers 4.57.6, numpy 2.5.5, soundfile 0.14.0 |
| Settings | `--device cpu`, `float32`, seed 0, 4 CPU threads (torch default) |
| Model | `Edge0/Audio8-TTS-Preview-0.1b` @ `8b82353`, 169.8M reported parameters |

| Check | Result |
|---|---|
| `python -B -m unittest discover -s tests -v` | 19 tests pass (no ML packages installed) |
| `run_transformers.py --text "Hello from the Speech Synthesis Benchmarks test run. This is a test without voice cloning." --max-new-tokens 64` | exit 0; load processor 5.6 s + model 9.5 s (cached); 64 frames, 2.97 s audio, gen 350.3 s (includes the one-time ~1.35 GB `codec.pth` download); WAV 44.1 kHz mono 16-bit, peak 0.62 |
| `run_transformers.py --text "Hello from Audio8 TTS." --max-new-tokens 32` (warmed) | exit 0; load 5.6 s + 6.7 s; 32 frames, 1.49 s audio, gen 34.0 s, RTF 22.9 |
| `benchmark_stable.py --samples short_6w,medium_22w --warmup-tokens 32 --save-audio` | exit 0; warmup 30.8 s; `short_6w` 20.8 s, RTF 10.93; `medium_22w` 105.6 s (10.12 s audio), RTF 10.43; peak process RAM ≈ 3.3 GB; WAV + `benchmark_stable.json` + `benchmark_stable.md` written |
| `generate_sample.py --samples short_6w --max-new-tokens 48 --warmup-tokens 16` | exit 0; warmup 18.4 s; `short_6w` 18.6 s, RTF 9.77; WAV + `results.md` + `results.json` written |
| `generate_clone.py --no-zh --reference-wav outputs/short_6w.wav --reference-text "Hello world, this is a test." --target-text "This is a voice cloning test." --max-new-tokens 32` | exit 0; clone generation 30.1 s for 32 frames (1.49 s audio), RTF 20.3; `clone_test.wav` + `clone_results.json` written |
| `generate_100words.py --runs 2 --max-new-tokens 32 --warmup-tokens 16` | exit 0; warmup 17.5 s; run 1 = 17.6 s, run 2 = 17.5 s (frames capped at 32 for this smoke run); both WAVs identical with seed 0 |

Every generated WAV was checked as 44.1 kHz, mono, 16-bit PCM with non-zero RMS, and every JSON
record parsed.

Not covered by this verification run (left for a machine with a GPU and more time):

- CUDA (`bfloat16`/`float16`) timings and VRAM use.
- Full-length, uncapped runs of `generate_clone.py` (including the auto-generated reference and
  the Chinese sample) and the 100-word story with its default 1024-token budget. With RTF ≈ 10–12
  on this CPU, a full 100-word run is expected to take roughly 6–10 minutes per run.
- The upstream ONNX INT8 runtime and SGLang Omni serving paths.

A full `generate_sample.py` run of all four samples on this laptop would take roughly 15–20
minutes at the measured RTF; the Apple M2 reference table above took about 2.5 minutes total.

## Tests and smoke checks

```bash
# Standard-library tests: --help, --dry-run, argument validation, metric helpers (no torch needed)
python -m unittest discover -s tests -v

# Syntax/import check
python -m compileall -q tts_common.py run_transformers.py generate_sample.py benchmark_stable.py generate_clone.py generate_100words.py tests

# Every script exposes help and a no-side-effect dry run
python benchmark_stable.py --help
python generate_clone.py --dry-run
python generate_100words.py --dry-run --runs 2

# Real end-to-end check (needs requirements.txt and downloads the model)
python run_transformers.py --text "Hello from Audio8 TTS." --max-new-tokens 64
```

## Limitations

- Single-model scope: only Audio8 TTS Preview 0.1B is scripted here; the ONNX/SGLang paths are
  documented from upstream, not benchmarked by these scripts.
- Speed only: no WER/CER or speaker-similarity scoring is implemented, and generated audio is not
  checked for intelligibility automatically.
- Results are single-machine observations; RTF varies with CPU/GPU, thread count, library
  versions and sampling. `xlong_102w` is usually truncated at the `max_new_tokens` cap.
- `xlong_102w` previously named a specific laptop in its spoken text; the wording is now
  hardware-neutral (109 words / 608 chars), so its char count differs by one from the historical
  M2 table.
- Preview-model quality: primary languages are Chinese and English; other languages are
  experimental and weaker. Long, noisy or badly transcribed reference clips degrade cloning.
- `trust_remote_code=True` is required: the model repository's custom Python code is downloaded
  and executed. Pin `--revision <commit>` for reproducible or audited runs.
- No Apple MPS support, no Windows-specific acceleration beyond the default CPU/CUDA PyTorch
  wheels, and no CI workflow is included.
- Very new PyTorch releases can break the model's custom code: torch 2.16 removed
  `torch.jit.script` and fails while importing the codec module, hence the `torch<2.16` pin.
  Re-check that pin before upgrading PyTorch.
- On Windows without Developer Mode, Hugging Face cannot create symlinks in its cache and stores
  duplicate copies of weight files (a disk-space warning, not a functional problem).
- The Hugging Face `pipeline("text-to-speech", ...)` shorthand is not used (it is not verified
  for this custom-code model).

## Configuration

`HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` are optional. Copy `.env.example` to `.env`, fill them in
only if you need them, and never commit `.env`. The scripts load `<repo>/.env` via
`python-dotenv` without overriding existing environment variables, and tokens are never printed
or written to output files. `.gitignore` excludes `.env`, virtualenvs, caches, model weights and
`outputs/`.

## Security and responsible use

- Only pass model ids or revisions you trust: `trust_remote_code=True` executes the modeling code
  shipped in the model repository.
- Reference audio and transcripts are used only locally and are sent to the model on your machine.
- Obtain consent before cloning a voice, and disclose synthetic audio where required by law or
  platform policy.

## Deployment

GitHub public repository only. Clone it and run the scripts locally; there is nothing to deploy
to Vercel, Cloudflare or any other host, no server process and no telemetry. Generated audio and
JSON records stay in `outputs/` on your machine and are git-ignored.

## License and attribution

- **This repository's scripts and documentation:** MIT, see [LICENSE](LICENSE).
- **Audio8 TTS Preview 0.1B weights and custom modeling code:** © the Audio8 / Edge0 authors,
  under the [Audio8 Community License v1.0](https://huggingface.co/Edge0/Audio8-TTS-Preview-0.1b/blob/main/LICENSE)
  (free for non-commercial use and for commercial use below US$2M annual revenue; otherwise a
  separate license is required). It is not covered by this repository's MIT license.
- **Upstream runtimes** (`onnx_runtime_0_1b_int8/`, `sglang_omni/` in
  [Edge0-AI/Audio8_TTS](https://github.com/Edge0-AI/Audio8_TTS)): Apache License 2.0.
- Third-party names (Audio8, Edge0, Falcon-H1, Mamba, ONNX Runtime, PyTorch, Transformers,
  Hugging Face, SGLang, Apple, NVIDIA) are trademarks of their respective owners and are used
  only for identification and attribution.
