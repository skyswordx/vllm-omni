# MOSS-TTS-Realtime on RTX 5060 Laptop 8GB

The stock profile ran out of memory on this 8 GB card (8,151 MiB total; 7.53 GiB
visible to PyTorch). This profile combines three changes: Stage 1 decoder-only
codec loading (`load_encoder=False`, eliminating ~3.45 GiB of unused encoder
startup peak), Stage 0 FP8 Talker quantization with a 256 MiB KV cache at 2,048
context and CUDA Graphs enabled, and CPU placement of the API reference encoder
(`VLLM_OMNI_MOSS_REALTIME_REF_ENCODER_DEVICE=cpu`) with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. At HTTP concurrency 1 it
runs sub-realtime (`EOF RTF p50 0.686`, `20/20` zero playback deficit);
concurrency 2 completes without OOM but introduces high first-audio queuing
delays.

## Supported model contract

| Item | Tested contract |
| --- | --- |
| Endpoint | `POST /v1/audio/speech` |
| Input | Complete English or Chinese text and a fixed synthetic reference WAV |
| Output | Streaming PCM, 24 kHz, mono, signed 16-bit |
| Profile | Stage 0 & Stage 1 on GPU 0, API reference encoder on CPU; stage capacities 2 / 1; HTTP concurrency 1 (recommended) / 2 (boundary) |
| Precision | FP8 Talker (CUDA Graph enabled), FP32 codec decoder (`load_encoder=False`, eager); CPU reference encoder |
| Generation | 15-frame codec chunks; 2,048 context; 2,048 new-frame cap; 256 MiB Talker KV cache; sampling seed 42 |

The measurements cover full-text input with streaming audio output on native
Linux. They do not qualify native incremental text input, full-duplex
conversation, WSL2, or concurrent real-time serving above `c=1`. Sleep/wake is
disabled and was not measured.

## Hardware and software

One laptop GPU, 8,151 MiB (7.53 GiB PyTorch visible); native Linux, 30 GiB host
RAM.

| Component | Measured version |
| --- | --- |
| GPU architecture / driver | RTX 5060 Laptop (SM120) / `580.105.08` |
| OS / CUDA | Ubuntu 24.04.4 LTS (kernel `6.17.0-1033-oem`) / `13.0` |
| Python / PyTorch | `3.12.3` / `2.14.0+cu130` |
| vLLM / Transformers | `0.34.0` / `5.22.2` |
| TorchAudio / TorchVision | `2.11.0+cu130` / `0.29.0+cu130` |
| Omni source | `c95e1813f30e840b90897a4d392da4f0a0c742f5` plus Stage 1 `load_encoder=False` |

## Checkpoints and deployment

Run from the repository root in a matching vLLM 0.34.0 environment. Pin the
Talker and codec revisions so the API reference encoder and Stage 1 decoder use
identical weights (matching the `#10312` 16 GB qualification):

```bash
export MOSS_A7_MODELS="$PWD/moss-a7-models"
hf download OpenMOSS-Team/MOSS-TTS-Realtime \
  --revision 75682787d8e2fcc73faca37ba2931453ca9c4022 \
  --local-dir "$MOSS_A7_MODELS/MOSS-TTS-Realtime"
hf download OpenMOSS-Team/MOSS-Audio-Tokenizer \
  --revision 3cd226ba2947efa357ef453bcad111b6eafba782 \
  --local-dir "$MOSS_A7_MODELS/codec"

python - <<'PY'
import json
import os
from pathlib import Path

import yaml

models = Path(os.environ["MOSS_A7_MODELS"]).resolve()
path = models / "MOSS-TTS-Realtime/config.json"
config = json.loads(path.read_text())
config["codec_model_name_or_path"] = str(models / "codec")
path.write_text(json.dumps(config, indent=2) + "\n")

deploy = yaml.safe_load(Path("vllm_omni/deploy/moss_tts_realtime.yaml").read_text())
talker = next(stage for stage in deploy["stages"] if stage["stage_id"] == 0)
talker["max_num_seqs"] = 2
talker["gpu_memory_utilization"] = 0.46
talker["max_num_batched_tokens"] = 2048
talker["max_model_len"] = 2048
talker["kv_cache_memory_bytes"] = 268435456
talker["enforce_eager"] = False
talker.setdefault("engine_args", {})["quantization"] = "fp8"
talker.setdefault("default_sampling_params", {})["max_tokens"] = 2048

codec = next(stage for stage in deploy["stages"] if stage["stage_id"] == 1)
codec["max_num_seqs"] = 1
codec["gpu_memory_utilization"] = 0.05
codec["enforce_eager"] = True

Path("moss-realtime-8gb.yaml").write_text(yaml.safe_dump(deploy, sort_keys=False))
PY

CUDA_VISIBLE_DEVICES=0 \
VLLM_OMNI_MOSS_REALTIME_REF_ENCODER_DEVICE=cpu \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
vllm serve "$MOSS_A7_MODELS/MOSS-TTS-Realtime" --omni \
  --served-model-name OpenMOSS-Team/MOSS-TTS-Realtime \
  --deploy-config moss-realtime-8gb.yaml \
  --host 127.0.0.1 --port 18081
```

All other stage and connector settings match `vllm_omni/deploy/moss_tts_realtime.yaml`
(`codec_chunk_frames: 15`, `codec_left_context_frames: 0`, `async_chunk: true`).

## Qualification results

One fresh server process ran the `#10312` `inputs-v1` corpus (10 English and 10
Chinese alternating short/long texts with two fixed synthetic 48 kHz reference
WAVs) at `c=1` and `c=2`. Server readiness was reached in `68.05 s` (including
Talker CUDA Graph capture). The first cold API request (`en-01`, excluded from
steady-state timing) took `6.183 s` to first read and `6.716 s` to EOF,
followed by two EN and two ZH warmup requests (also excluded from timing).

| HTTP concurrency | Completed | First PCM read p50 / p95 (s) | EOF RTF p50 / p95 | Transport interval p95 (s) | Within 100ms playback deficit | Audio s / wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (EN + ZH) | 20/20 | 0.883 / 1.096 | 0.686 / 0.829 | 1.007 | 20/20 | 1.428 |
| 1 (EN) | 10/10 | 0.868 / 0.904 | 0.681 / 0.704 | 0.817 | 10/10 | 1.502 |
| 1 (ZH) | 10/10 | 0.888 / 1.121 | 0.695 / 0.856 | 1.036 | 10/10 | 1.370 |
| 2 (EN + ZH) | 20/20 | 2.987 / 16.393 | 1.157 / 5.311 | 1.565 | 12/20 | 1.316 |
| 2 (EN) | 10/10 | 2.987 / 14.666 | 1.171 / 5.296 | 1.561 | 6/10 | 1.317 |
| 2 (ZH) | 10/10 | 2.939 / 17.155 | 1.157 / 5.288 | 1.564 | 6/10 | 1.316 |

At `c=1`, all 20 requests ran sub-realtime with zero playback deficit. At
`c=2`, all 20 requests completed without OOM, but Stage 1 single-slot queueing
raised first-PCM p95 to `16.393 s` and dropped playback-continuity passes to
`12/20`. Use `c=1` as the recommended serving tier on 8 GB GPUs.

First audio is the first nonempty client read, not the first audible sample.
EOF RTF is request-to-EOF time divided by decoded PCM duration. Benchmark
command (run per locale and concurrency with separate result files):

```bash
vllm bench serve --omni --host 127.0.0.1 --port 18081 \
  --model OpenMOSS-Team/MOSS-TTS-Realtime \
  --tokenizer "$MOSS_A7_MODELS/MOSS-TTS-Realtime" \
  --backend openai-audio-speech --endpoint /v1/audio/speech \
  --dataset-name seed-tts --dataset-path "$MOSS_A7_INPUTS" \
  --seed-tts-locale en --disable-shuffle --seed 42 \
  --num-prompts 10 --num-warmups 0 --output-len 2048 \
  --ready-check-timeout-sec 0 --max-concurrency 1 --request-rate inf \
  --omni-request-timeout-s 120 --percentile-metrics audio_ttfp,e2el,audio_rtf \
  --metric-percentiles 50,95,99 --save-result --save-detailed \
  --result-dir results --result-filename timing_en_c1.json
```

## Memory and interruption

Peak memory was recorded across the entire qualification session (cold start,
`c=1`, `c=2`, 20-sample WAV capture, cancellation/recovery, and 52 sustained
requests) using per-process PyTorch peak tracking matched to stage PIDs in the
server log alongside an independent NVML sampler (`7,208` samples; median
interval `149.15 ms`, max `180.10 ms`; idle baseline `18 MiB`).

| Process / role | PyTorch peak allocated / reserved (GiB) | NVML peak (MiB) |
| --- | ---: | ---: |
| Stage 0 Talker (FP8 + 256 MiB KV + CUDA Graph) | 3.450 / 3.500 | 3,772 |
| Stage 1 Codec Decoder (FP32, `load_encoder=False`) | 3.514 / 3.527 | 3,818 |
| API Reference Encoder (`REF_ENCODER_DEVICE=cpu`) | 0.000 / 0.000 | 0 |
| Device peak (NVML sampled) | — | **7,572** |

Reserved includes allocated; independent process peaks must not be summed. The
device peak (`7,572 MiB`) leaves `579 MiB` of headroom below the `8,151 MiB`
hardware limit with `0` `OutOfMemoryError` occurrences in the server log.

In an isolated Stage 1 codec benchmark on `OpenMOSS-Team/MOSS-Audio-Tokenizer`
(`3cd226ba2947efa357ef453bcad111b6eafba782`),
`load_encoder=False` reduced Stage 1 load peak CUDA allocated memory from
`6,903.47 MiB` to `3,454.44 MiB` (`-3,449.03 MiB`), NVML device peak from
`7,355 MiB` to `3,943 MiB` (`-3,412 MiB`), and load time from `5.097 s` to
`1.796 s` (`2.84×` faster), while producing bit-exact 15-frame streaming PCM
(`max_abs_diff = 0.0`, identical SHA-256).

For interruption testing, a long EN request (`en-25`) was disconnected at
`3.072 s` after receiving `155,648` bytes; the server logged clean request
cancellation (`8` abort log entries, no worker crash). A subsequent `c=1`
recovery probe (`en-01`) completed with `HTTP 200`, `1.071 s` first read,
`2.558 s` EOF, and `0.0 s` playback deficit. This verifies HTTP cancellation
and recovery, not native full-duplex barge-in.

## Quality and verification

All 20 `inputs-v1` EN/ZH outputs were captured as 24 kHz 16-bit mono WAV files
and checked for non-silence, duration, peak amplitude, and ASR intelligibility
using `openai-whisper` (`base`):

| Language | Samples | Non-silent | Duration range (s) | Peak amplitude range | ASR metric (`whisper-base`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| EN | 10 | 10/10 | 2.64–15.92 | 0.9589–1.0000 | WER 0/296 words (0.00%) |
| ZH | 10 | 10/10 | 2.96–18.48 | 0.6040–0.9767 | CER 18/487 chars (3.70%) |

EN reached `0.00%` WER under FP8 Talker quantization, matching the BF16 16 GB
baseline (`0/296`). ZH differences under the lightweight `whisper-base` model
were predominantly homophones and simplified/traditional character variants; no
sample exhibited silence, clipping collapse, or premature truncation.

## Sustained workload

Two consecutive `c=1` windows of 26 EN requests each (52 total, alternating
short/long from `#10312` `inputs-sustained-v1`) ran on the same server without
restarting:

| Window | Completed / failed | Window duration (s) | Audio duration (s) | Audio s / wall s | Within 100ms deficit | NVML before → after (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Window 1 | 26 / 0 | 198.099 | 236.880 | 1.1958 | 26/26 | 7,572 → 7,572 |
| Window 2 | 26 / 0 | 198.618 | 236.880 | 1.1926 | 26/26 | 7,572 → 7,572 |
| Pooled | **52 / 0** | 396.717 | 473.760 | **1.1942** | **52/52** | 7,572 → 7,572 |

Pooled sustained latency was `First PCM p50 / p95 = 1.100 / 1.184 s`,
`EOF RTF p50 / p95 = 0.858 / 0.932`, and `Transport interval p95 = 1.078 s`,
with zero VRAM drift and zero OOM/HTTP errors.

## Controlled ablation and failed configurations

Each prerequisite in this 8 GB profile was validated via controlled
single-variable ablations (preserving all OOM/failed configurations):

| Configuration change | Result | NVML peak (MiB) | Decision |
| --- | --- | ---: | --- |
| Stock `moss_tts_realtime.yaml` (BF16 + FP32, pure GPU) | OOM at Stage 0 KV init (`Available KV: 0.0 GiB`) | 5,445 | Cannot start on 8 GB |
| FP8 Talker + 256 MiB KV @ 2048, pre-PR1 (`load_encoder=True`) | Stage 0 OK (3.74 GiB); Stage 1 OOM building unused encoder | 7,688 | Requires Stage 1 `load_encoder=False` |
| Post-PR1 (`load_encoder=False`), pure GPU (no CPU ref encoder) | Server ready (`128.08 s`); first request OOM loading API ref encoder on GPU | 7,664 | Require `REF_ENCODER_DEVICE=cpu` |
| Post-PR1, BF16 Talker + CPU ref encoder | Stage 0 OK; Stage 1 OOM loading FP32 decoder | 7,698 | Require Stage 0 `quantization: fp8` |
| Post-PR1, FP8 Talker + 256 MiB KV @ 2048 + CPU ref encoder (default allocator) | Server ready (`57.03 s`); first request Stage 1 `_RingKVCache` OOM by 20 MiB (`96.94 MiB` fragmented) | 7,704 | Require `expandable_segments:True` |
| Post-PR1, FP8 Talker + 512 MiB KV @ 4096 + CPU ref encoder | Stage 1 startup OOM | 7,700 | Keep 256 MiB KV @ 2048 |
| Post-PR1, FP8 Talker + FP8 KV cache (`kv_cache_dtype: fp8`, 128 MiB) | FlashInfer XQA FP8-KV JIT increased Stage 0 to 4.21 GiB; Stage 1 startup OOM | 7,692 | Keep BF16 KV cache |
| Post-PR1, FP8 Talker + 128 MiB KV @ 1024 + `expandable_segments:True` + CPU ref encoder | Passed (`57.03 s` ready, `0.959 s` TTFA) | 7,432 | Optional max-headroom fallback (`719 MiB` free) |
| Post-PR1, FP8 Talker + 256 MiB KV @ 2048 + `expandable_segments:True` + CPU ref encoder + **Talker CUDA Graph (`enforce_eager: false`)** | Passed (`68.05 s` ready, `c=1` First PCM p50 `0.883 s`, EOF RTF p50 `0.686`, `20/20` zero deficit) | **7,572** | **Selected 8 GB recipe** |
