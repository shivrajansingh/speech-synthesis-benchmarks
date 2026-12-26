# Benchmark notes

All timings below are single-machine observations for **Audio8 TTS Preview 0.1B** through the
PyTorch/Transformers path. They are useful as an order of magnitude and as a before/after
reference, not as portable hardware ratings: absolute numbers depend on CPU, GPU, thread count,
software versions and the sampling seed.

Metrics used by the scripts:

- **RTF (real-time factor)** = generation time / audio duration. RTF > 1 is slower than real time.
- **words/s** and **frames/s** = throughput. One codec frame is 2048 samples, about 46.4 ms at
  44.1 kHz; `max_new_tokens` caps the number of frames and therefore the audio length.
- **gen (s)** covers one `model.generate(...)` call plus `model.decode_audio(...)`, excluding
  model load and warmup.

## Recorded reference run: Apple M2, 8 GB unified memory, CPU float32

Environment: Python 3.12 virtualenv, `torch` float32 on CPU, no CUDA, no `mamba-ssm` (the model
falls back to its naive Mamba path). Warmup: one 64-token generation to trigger lazy kernel
fallback compilation. Reproduce with `python benchmark_stable.py`.

| sample | words | chars | frames | audio (s) | gen (s) | RTF | words/s |
|---|---|---|---|---|---|---|---|
| short_6w | 6 | 28 | 42 | 1.95 | 4.7 | 2.40 | 1.28 |
| medium_22w | 24 | 144 | 224 | 10.40 | 24.0 | 2.31 | 1.00 |
| long_52w | 53 | 326 | 507 | 23.55 | 56.9 | 2.41 | 0.93 |
| xlong_102w | 109 | 607 | 512 | 23.78 | 62.9 | 2.65 | 1.73 |

`xlong_102w` hit the `max_new_tokens=512` cap, so its audio is truncated at ~23.8 s and its
words/s figure reflects the cap rather than the full text. The sample text has since replaced
the hardware-specific phrase in its last sentence with "a laptop CPU", which changes its length
to 109 words / 608 chars; the timings above were recorded with the earlier wording.

A cold run (first invocation, no warmup) produced a large outlier: `short_6w` took 318 s
(RTF ≈ 129), while `medium_22w`, `long_52w` and `xlong_102w` took 29.9 s, 45.9 s and 68.5 s.
Subsequent runs stabilised at RTF ≈ 2.3–2.6. This is why every benchmark script runs a warmup
generation by default.

## Cloning and Chinese (extra, same machine)

Reproduce with `python generate_clone.py` (the reference clip is synthesised from the
`medium_22w` sample, then cloned).

| sample | text | chars / words | audio (s) | gen (s) | RTF |
|---|---|---|---|---|---|
| clone_test | en, reference = auto-generated `medium_22w` clip | 133 chars / 22 words | 8.73 | 28.22 | 3.23 |
| zh_test | 这是一个语音合成测试，看看零样本声音克隆效果怎么样。 | 26 chars | 4.92 | 10.69 | 2.17 |

## Reproducibility check: Windows x86 CPU (i7-8650U)

Environment: Windows, Python 3.12.10, torch 2.15.0+cpu (4 threads), transformers 4.57.6,
numpy 2.5.5, float32, seed 0, Intel Core i7-8650U (4 cores / 8 threads, no CUDA), 15.8 GB RAM.

| command / sample | frames | audio (s) | gen (s) | RTF | words/s | notes |
|---|---|---|---|---|---|---|
| `benchmark_stable.py` warmup (32 tokens) | 32 | 1.49 | 30.8 | 20.7 | – | warmup call |
| `short_6w` | 41 | 1.90 | 20.8 | 10.93 | 0.29 | default `max_new_tokens=512` |
| `medium_22w` | 218 | 10.12 | 105.6 | 10.43 | 0.23 | default `max_new_tokens=512` |
| `run_transformers.py --text "Hello from Audio8 TTS." --max-new-tokens 32` | 32 | 1.49 | 34.0 | 22.90 | 0.12 | 4-word prompt; warmed load |
| `generate_clone.py` explicit 1.9 s reference, `--max-new-tokens 32` | 32 | 1.49 | 30.1 | 20.26 | 0.20 | clone path only |
| `generate_100words.py --runs 2 --max-new-tokens 32` | 32 | 1.49 | 17.6 / 17.5 | 11.86 / 11.80 | – | smoke run, frames capped |

- Cached model load on this machine: processor 5.0–5.6 s, model 5.8–9.5 s (main model reports
  169.8M parameters). Peak process RAM was about 3.3 GB during the `medium_22w` run.
- The very first end-to-end call included the one-time `codec.pth` download (~1.35 GB) inside
  its 350 s "gen" time, so it is not comparable to the warm numbers above.
- `long_52w`, `xlong_102w`, the auto-referenced clone test, the Chinese sample and the full
  100-word story were not run to completion on this machine; at RTF ≈ 10–12 they are expected to
  take several minutes each. CUDA was not available.
- torch 2.16.0 fails on this model at codec import (`torch.jit.script` was removed); the pin
  `torch>=2.5.0,<2.16` in `requirements.txt` was required for the runs above.

## Notes

- Model load in the Apple M2 run: processor ≈ 9.3 s, model ≈ 67.0 s (~170M parameters in the main model,
  plus the bundled codec) on CPU before warmup.
- Device `cpu`, `float32`. Torch warns that the fast path is unavailable and falls back to the
  naive implementation. Installing `mamba-ssm` + `causal-conv1d` requires a CUDA build and a
  compiler toolchain; it was not used for these numbers.
- All outputs are 44.1 kHz mono WAV files written to `outputs/`; the first run also downloads
  about 1.7 GB of weights into the Hugging Face cache.
- `max_new_tokens=512` caps a sample at 512 frames ≈ 23.8 s of audio; raise it for longer text
  (limited by the model's `max_seq_len=2048`). The 100-word story script uses a default of 1024.
- For GPU expectations see `RESEARCH.md`: the upstream ONNX README reports RTF 2.96 on a Jetson
  AGX Thor (14 Arm cores, 8 threads) for the INT8 runtime; this repository has no recorded CUDA
  numbers.
