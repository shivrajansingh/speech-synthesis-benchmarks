# Audio8 TTS Preview 0.1B – Research Notes

Part of **Speech Synthesis Benchmarks**. These notes explain what the Audio8 TTS Preview 0.1B
checkpoint is and the three practical ways to run it. All model weights, modeling code and
runtimes below are third-party work by the Audio8 / Edge0 authors; see
[License and attribution](#8-license-and-attribution).

| Resource | Link | Size |
|---|---|---|
| Transformers checkpoint (canonical) | [Edge0/Audio8-TTS-Preview-0.1b](https://huggingface.co/Edge0/Audio8-TTS-Preview-0.1b) | ~1.7 GB |
| ONNX CPU INT8 variant | [Edge0/audio8-TTS-0.1B-ONNX-INT8](https://huggingface.co/Edge0/audio8-TTS-0.1B-ONNX-INT8) | ~1.0 GB |
| Upstream code and runtimes | [Edge0-AI/Audio8_TTS](https://github.com/Edge0-AI/Audio8_TTS) (Apache-2.0) | – |

> **Naming note:** the upstream project was renamed from `Audio8` / `Audio8-AI` to
> `Edge0` / `Edge0-AI`. The scripts in this repository use the canonical `Edge0/...` model id;
> the older `Audio8/...` model ids and `Audio8-AI/Audio8_TTS` GitHub URLs still redirect at the
> time of writing.

## 1. What it is

- **~170M-parameter main model** (Falcon-H1 hybrid slow backbone: 24 layers, width 512,
  Mamba-2 SSM + attention; 4-layer fast autoregressive branch) plus a **~120M-parameter neural
  codec decoder** bundled as `codec.pth`. The complete stack stays under 300M parameters.
- Architecture: `ArkttsModel` (`configuration_arktts.py` / `modeling_arktts.py`, custom
  Transformers code) + `ArkttsCodec`. Dual-AR design: the slow branch predicts semantic tokens,
  the fast branch predicts 10 codebooks x 4096 entries conditioned on the slow hidden state.
  44.1 kHz output, 2048 samples per frame (~21.5 frames/s), context up to 2048 packed
  text/audio positions.
- Languages: primary **zh/en**; experimental de/es/fr/it/ja/ko. The ONNX release lists 11
  languages: zh/yue/nl/en/fr/de/it/ja/ko/pl/es. This is a preview checkpoint, not a fully
  multilingual model.
- License of the weights: **Audio8 Community License v1.0** (custom, revenue-capped) – free for
  non-commercial use; commercial use is free below US$2M annual revenue (including affiliates),
  otherwise a separate license is required. The upstream runtime code is Apache-2.0, but the
  weights keep their own license.

## 2. Model files (Transformers checkpoint)

```
LICENSE  README.md  chat_template.jinja  config.json  generation_config.json
configuration_arktts.py  modeling_arktts.py  modeling_arktts_codec.py
preprocessor_config.json  processing_arktts.py  processor_config.json
special_tokens_map.json  tokenizer.json  tokenizer_config.json
codec.pth (1.35 GB)  model.safetensors (340 MB)  20260729-124515.jpeg
```

Total ~1.7 GB. `codec.pth` is required and ships with the checkpoint – no separate download.

Key fields in `config.json`: `architectures: ["ArkttsModel"]`, `model_type: "arktts"`,
Falcon-H1 slow backbone, `mamba_d_state: 64`, `num_codebooks: 10`, `codec_sample_rate: 44100`,
`max_seq_len: 2048`, and an `auto_map` that requires `trust_remote_code=True`.

## 3. Three ways to run

### A. Transformers + PyTorch (used by the scripts in this repository)

Upstream install: `pip install "torch>=2.5.0" "torchaudio>=2.5.0" "transformers>=4.57.0,<5" "soundfile>=0.12" "safetensors>=0.4"`. Use `requirements.txt` from this repository instead, which additionally
pins `torch<2.16` (see the caveats in section 7). Python 3.11+ and a CUDA GPU are recommended; CPU
inference works in float32 but is slower. Apple MPS is not recommended for this model, so the
scripts fall back to CPU on Apple Silicon.

```python
import soundfile as sf, torch
from transformers import AutoModel, AutoProcessor

model_id = "Edge0/Audio8-TTS-Preview-0.1b"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype).eval().to(device)

# no-clone
inputs = processor(text=["Hello from Audio8 TTS."], return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}
with torch.inference_mode():
    out = model.generate(
        **inputs, max_new_tokens=512, temperature=0.7, top_p=0.9, top_k=50, do_sample=True, return_dict_in_generate=True
    )
    wavs, lens = model.decode_audio(out.codes)
sf.write("output.wav", wavs[0, : int(lens[0])].float().cpu().numpy(), model.config.codec_sample_rate)

# clone – add reference_audio + reference_text (transcript must match the audio exactly)
inputs = processor(
    text=["Target text"],
    reference_audio=["reference.wav"],
    reference_text=["Reference transcript"],
    return_tensors="pt",
)
```

In this repository use `python run_transformers.py` instead of copying the snippet; it wraps the
same calls with CLI flags, seeding, device selection and optional cloning. Batch inference over a
JSONL manifest is available upstream in `audio8_tts_infer.py`. The Hugging Face `pipeline("text-to-speech", ...)`
helper is not used here: the model exposes custom `AutoModel` / `AutoProcessor` code rather than a
standard TTS pipeline class.

### B. ONNX Runtime CPU INT8 (upstream runtime, recommended for CPU-only machines)

No CUDA and no torch/transformers after the download. About 0.4–0.6 GiB resident after loading
with a small runtime. Uses per-token INT8 slow/fast AR graphs and an FP16 codec decoder. The
runtime lives entirely in the upstream repository under `onnx_runtime_0_1b_int8/` (the separate
`onnx_runtime/` directory targets the incompatible 0.6B INT4 export).

```bash
git clone https://github.com/Edge0-AI/Audio8_TTS.git
cd Audio8_TTS/onnx_runtime_0_1b_int8

python3 -m pip install -U "huggingface_hub[cli]"
hf download Edge0/audio8-TTS-0.1B-ONNX-INT8 --local-dir model
bash setup.sh
.venv/bin/python scripts/register_default_voice.py

bash run_infer.sh --voice default --text "Hello from the ONNX runtime." --max-new-tokens 256 --output outputs/example.wav
bash start_server.sh   # http://127.0.0.1:8024 , Swagger at /docs
```

Windows PowerShell equivalents (from the same directory):

```powershell
py -3 -m pip install -U huggingface_hub
hf download Edge0/audio8-TTS-0.1B-ONNX-INT8 --local-dir model
.\setup.ps1
.\.venv\Scripts\python.exe scripts\register_default_voice.py
.\run_infer.ps1 --voice default --text "Hello from the ONNX runtime." --max-new-tokens 256 --output outputs\example.wav
.\start_server.ps1   # stop with .\stop_server.ps1
```

If PowerShell blocks local scripts, run `powershell -ExecutionPolicy Bypass -File .\setup.ps1`.

Layout after download:

```
model/slow_ar_int8.onnx(.data)  model/fast_ar_int8.onnx(.data)  model/codec_decoder_fp16.onnx(.data)
model/runtime_manifest.json  model/tokenizer/tokenizer.json  model/reference_codes.npy  model/LICENSE
model/registration/codec_encoder_fp16.onnx(.data)  model/registration/registration_manifest.json
```

Once the server is running, the upstream API exposes:

```bash
curl http://127.0.0.1:8024/api/tts -H 'Content-Type: application/json' \
  -d '{"text":"Hello","voice_name":"default","max_new_tokens":256}' -o out.wav
curl http://127.0.0.1:8024/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"arktts","input":"Hello","voice":"default","response_format":"wav"}' -o out.wav
curl http://127.0.0.1:8024/api/voices/register -F 'audio=@reference.wav' -F 'text=exact transcript' -F 'name=speaker_a'
```

Streaming PCM, voice profiles, a browser UI and the OpenAI-compatible endpoint are documented in
the upstream `onnx_runtime_0_1b_int8/README.md`. Upstream reports (Jetson AGX Thor, 8 threads)
an RTF of 2.96 for the shipped runtime and 1.76 with prefix cache plus an optimized FP32 codec
decoder; the remaining bottleneck is the slow model's per-step time. The model directory must
contain the files listed above; `scripts/register_default_voice.py` only needs
`reference_codes.npy` and `tokenizer/`.

### C. SGLang Omni serving (upstream, production GPU serving)

The upstream `sglang_omni/` adapter provides an OpenAI-compatible `v1/audio/speech` endpoint
with paged attention, CUDA graphs and BF16. According to the upstream README it was tested on
H20/H100 GPUs with Python 3.12, SGLang Omni, SGLang 0.5.8, torch 2.9.1+cu128 and transformers
4.57.1; it auto-detects Falcon-H1 for the 0.1B model, disables CUDA graphs for the hybrid cache
and uses FlashInfer on Blackwell (RTX 5090). Nothing in this repository scripts or benchmarks
this path.

### Comparison

| Path | Hardware | Memory after load | Deps after download | Output quality | Use case |
|---|---|---|---|---|---|
| Transformers (this repo) | CUDA > CPU; MPS not recommended | ~2–3 GB RAM (float32) | torch + transformers | reference (BF16 on CUDA) | research, benchmarking, fine-tuning |
| ONNX INT8 (upstream) | CPU native | ~0.4–0.6 GiB | onnxruntime only | INT8-quantized (close, sampling may diverge) | local dev, edge, CPU-only laptops |
| SGLang Omni (upstream) | H20/H100 class | BF16 weights + KV cache | SGLang Omni | bit-exact hybrid | high-throughput service |

## 4. Hardware notes: which path to pick

- **CUDA GPU (Ampere or newer, 6 GB+ VRAM as a starting point):** path A in `bfloat16`. The
  scripts pick CUDA automatically, use `bfloat16` when the GPU reports support and fall back to
  `float16` otherwise. VRAM use grows with `--max-new-tokens` and reference-clip length; no CUDA
  numbers are published in this repository because the recorded runs were CPU-only.
- **CPU-only machine (8 GB RAM or more):** path A works in `float32` with about 2–3 GB of RAM,
  but generation is slower than real time. Path B (ONNX INT8) is the better fit when you want
  small memory and a small runtime; it is maintained upstream, not in this repository.
- **Apple Silicon:** MPS is not used. The scripts run on CPU in `float32`; see
  [docs/BENCHMARK.md](docs/BENCHMARK.md) for a recorded CPU run on an Apple M2 with 8 GB of
  unified memory.
- Keep inputs to roughly 150 characters or less for the best quality and split longer text into
  sentences. Reference clips of 0.5–30 s, clean and noise-free, with an exact transcript work best.

## 5. Auth and `.env`

The default model is public, so no token is required for a normal run. If you hit anonymous
rate limits or use a private mirror:

1. Copy `.env.example` to `.env` (it is git-ignored).
2. Set `HF_TOKEN` (and optionally `HUGGING_FACE_HUB_TOKEN`) to your Hugging Face access token.
3. The scripts load `<repo>/.env` through `python-dotenv`, and `huggingface_hub` picks the token
   up from the environment. Tokens are never written to outputs or JSON records.

Alternatively run `hf auth login` once. Never commit `.env`, paste a token into a script, or pass
it on a command line that is logged; rotate any token that has been exposed.

## 6. How to verify locally

```bash
# 1. create an isolated environment (Python 3.11+ recommended)
python3 -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. smoke checks that need no model download
python -m unittest discover -s tests -v
python run_transformers.py --dry-run

# 3. Transformers path
pip install -r requirements.txt
python run_transformers.py --text "Hello from Audio8 TTS." --max-new-tokens 64
# -> outputs/test_no_clone.wav

# 4. ONNX path (optional, upstream runtime)
git clone https://github.com/Edge0-AI/Audio8_TTS.git ../Audio8_TTS
cd ../Audio8_TTS/onnx_runtime_0_1b_int8
hf download Edge0/audio8-TTS-0.1B-ONNX-INT8 --local-dir model
bash setup.sh
.venv/bin/python scripts/register_default_voice.py
bash run_infer.sh --voice default --text "Hello world" --output outputs/onnx.wav
```

Both paths write 44.1 kHz mono WAV files. Inspect them with any audio player or `ffprobe`.

## 7. Caveats

- `transformers` 5.x can emit all-zero codes – `requirements.txt` pins `<5`.
- `torch` 2.16 removed `torch.jit.script`, but `modeling_arktts_codec.py` decorates helpers with
  `@torch.jit.script`, so a plain `pip install torch` (which resolved to 2.16.0) fails with
  `AttributeError: module 'torch.jit' has no attribute 'script'` when the codec is imported during
  `decode_audio`. `requirements.txt` therefore pins `torch>=2.5.0,<2.16`; the combination
  torch 2.15.0 (CPU) + transformers 4.57.6 + Python 3.12 loads the checkpoint and decodes audio,
  and torch prints a deprecation warning for `torch.jit.script`.
- Sampling defaults: `generation_config.json` ships `temperature 0.7`, `top_p 0.9`,
  `max_new_tokens 512`, `do_sample true`, `eos_token_id 228`, `pad_token_id 0`. The scripts pass
  `top_k=50` explicitly, matching the upstream example.
- The first generation after loading is much slower (lazy kernel/Mamba fallback compilation), so
  the benchmark scripts run a warmup call by default. See `docs/BENCHMARK.md`.
- The default CPU path prints a warning that the fast Mamba path is unavailable and falls back to
  a naive implementation. Installing `mamba-ssm` + `causal-conv1d` needs a CUDA build and a
  compiler toolchain; it was not used for the recorded benchmarks.
- `max_new_tokens` caps the audio length (512 frames ≈ 23.8 s at 44.1 kHz). Increase it for longer
  text, up to the model's `max_seq_len=2048`.
- Very long, noisy or mismatched reference clips degrade cloning. The upstream model card
  reports Seed-TTS similarity of 56.7 (en) / 68.2 (zh) for this 0.17B preview versus 82.3 for
  IndexTTS2.5, so do not expect the similarity of much larger models.
- `trust_remote_code=True` downloads and executes Python code from the model repository. Pin a
  trusted `--revision` if you need reproducible or audited behaviour.
- Obtain consent before cloning a voice and disclose synthetic audio where required.

## 8. License and attribution

- **This repository's scripts and docs:** MIT (see `LICENSE`).
- **Model weights and custom modeling code:** Audio8 TTS Preview 0.1B, © the Audio8 / Edge0
  authors, under the [Audio8 Community License v1.0](https://huggingface.co/Edge0/Audio8-TTS-Preview-0.1b/blob/main/LICENSE).
  Review that license before commercial use; it is not the MIT license of this repository.
- **Upstream runtimes** (`onnx_runtime_0_1b_int8/`, `sglang_omni/`): Apache License 2.0,
  © the Audio8 / Edge0 authors.
- Third-party names such as Audio8, Edge0, Falcon-H1, Mamba, ONNX Runtime, PyTorch, Transformers,
  Hugging Face, SGLang and Apple M2 are trademarks of their respective owners and are used here
  only for identification and attribution.

## 9. Open questions

- Measure CUDA latency/VRAM per sample (not covered by the recorded CPU-only runs).
- Compare the Transformers float32 path against the upstream ONNX INT8 path on the same machine
  and sample suite.
- Add WER/CER and speaker-similarity evaluation; this repository currently measures only speed
  and output length.
