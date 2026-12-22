# Model / tool research and alternatives

Research snapshot: 2026-12-22. Links to official developer repos or provider API docs. Benchmarks are external reports and estimates, not measurements on our Victus. No paid call, install or actual generation was performed yet.

## Video models
| Primary / alternative | Strength and decision | Source |
|---|---|---|
| MiniMax H3 Base FL2VA (primary candidate) | Native synchronized stereo video/audio; first/last frame; local open weights with Community License. Base local output 768p short-side; 2K regeneration and Context-IR hosted stages not included. Use low VRAM quant and offload. | [official repo](https://github.com/MiniMax-AI/MiniMax-H3), [deployment / license FAQ](https://design.minimax.io/h3) |
| MiniMax H3 Ref2VA | Multiple image/video/audio references for visual continuity; test voice adherence and shot consistency. | [H3 integrations](https://github.com/MiniMax-AI/awesome-minimax-h3-integration) |
| LTX 2.5 / 2.3 | Audio-video, keyframe controls; 8GB paths experimental. LTX Desktop's supported local floor can exceed 8GB. Older LTX-Video distilled is lighter but not equivalent quality/audio capability. | [LTX repo](https://github.com/Lightricks/LTX-Video), [desktop compatibility](https://github.com/Lightricks/LTX-Desktop/blob/main/docs/hardware-compatibility.md) |
| Index-AniSora V3.2 / V3.1 | Purpose-built anime/manhwa, keyframe masks, arbitrary-frame generation and visual consistency, anime benchmark. V3.1 lower-VRAM distribution still 12GB; 8GB offload test needed. | [official code](https://github.com/bilibili/Index-anisora), [paper](https://arxiv.org/abs/2412.10255) |
| Wan 2.1 VACE / Wan 2.2 Lightning | Reference images, pose, depth, mask, edge control; 1.3B VACE for light experimentation, 14B for higher-quality alternative. Wan2.2 TI2V-5B reference recommends 24GB; optimized quantization needed on 8GB. | [Wan2.1](https://github.com/Wan-Video/Wan2.1), [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Lightning](https://huggingface.co/lightx2v/Wan2.2-Lightning) |
| FramePack | Longer clips with 6GB target, but slow/host RAM-dependent. Not primary for short film. | [official](https://github.com/lllyasviel/FramePack) |
| 2D/2.5D compositing | Best for still/dynamic portraits and preserving art. No diffusion per frame when not necessary. | [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [FFmpeg](https://ffmpeg.org/) |

### RTX 4060 evidence
[4060 Laptop 8GB/16GB community workflow](https://github.com/reventadirecta/MiniMax-H3-ComfyUI-8GB-VRAM) and [performance notes](https://github.com/reventadirecta/MiniMax-H3-ComfyUI-8GB-VRAM/blob/main/docs/PERFORMANCE.md): 544×960, 158 frames / roughly 6.6 sec, observed 10–11+ min (exact log absent). 480×864 stable but exact duration not recorded. Landscape result may differ. This is not a guaranteed runtime/quality on target.
[H3 official integration guide](https://github.com/MiniMax-AI/awesome-minimax-h3-integration/blob/main/docs/run-h3-locally.md): system RAM/offload can be limiting; 32–64 GB RAM suggested by publisher; 8GB NF4 route exists. Benchmark pruned Q4/Q8/INT4, tool-specific kernels, 4/8/20 steps if compatible; compare quality, do not assume fastest is best. Large checkpoints and 2 VAEs require disk; pin versions/checksum. Verify exact system RAM and free storage first.

## PDF, vision and stylization
| Role | Primary | Alternatives / condition |
|---|---|---|
| Embedded PDF images / raster | [pypdf](https://github.com/py-pdf/pypdf), [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) | PDF raster at source-equivalent quality as needed |
| Reading order / panels / cast / speaker | [MAGI v2/v3](https://github.com/ragavsachdeva/magi) | OpenCV whitespace/contour, custom webtoon reading order, VLM validation; test color elongated/borderless panels. Model-specific license can be noncommercial. |
| OCR / bubbles / cleanup | [Comic Translate](https://github.com/ogkalu2/comic-translate) RT-DETR + LaMa/AOT | PaddleOCR for Korean/English, manga-ocr for Japanese, OpenCV simple regions; masks and original pixel preservation |
| Scene semantics | [Qwen3-VL 4B/8B](https://github.com/QwenLM/Qwen3-VL) local | [DeepSeek Vision](https://api-docs.deepseek.com/guides/vision/) remote with permission, low confidence review. |
| Planning | [DeepSeek V4.1 Flash](https://api-docs.deepseek.com/quick_start/pricing/) API | Local quantized Qwen or other installed model via Ollama/llama.cpp; use structured JSON, no cloud video by default. |
| Inpaint & outpaint | [ComfyUI](https://github.com/comfy-org/ComfyUI) SDXL Inpaint + ControlNet | Qwen Image Edit/FLUX Fill quant candidates when SDXL misses style; memory and license check, locked original area. |
| Depth / layer | [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2) | segmentation/manual masks; don't infer unreliable depth as fact |
| Upscale | [Real-ESRGAN Anime and AnimeVideo v3](https://github.com/xinntao/Real-ESRGAN) | conventional resize if upscaler alters features |
| Interpolation | [RIFE anime models](https://github.com/hzwer/ECCV2022-RIFE) | preserve intentional holds; never interpolate through distinct cuts |

## Audio
[Chatterbox multilingual](https://github.com/resemble-ai/chatterbox), [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), [Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync), [MuseTalk](https://github.com/TMElyralab/MuseTalk), [Stable Audio 3](https://github.com/Stability-AI/stable-audio-3), [ACE-Step 1.5](https://github.com/ACE-Music/ACE-Step-1.5). Read AUDIO_DESIGN.md. Local speech and master mix separate; H3 native audio is opt-in support, not automatically reliable exact dialogue.

## Existing projects and prior art
- [Comic Manga Narrator](https://github.com/MushiSenpai/comic-manga-narrator): fully local model stack on RTX 5090; PDF scale, panel parsing, voice identities, 2.5D parallax, music/ambience, FFmpeg. Closest architectural match; [9.3s rights-clean public sample](https://github.com/MushiSenpai/comic-manga-narrator/blob/main/docs/sample/pepper-carrot-e02p01.mp4). Cannot infer RTX 4060 throughput.
- [ACMP](https://github.com/vc-tr/acmp): manhwa panel detection, LLM semantics, Wan VACE or Ken Burns, motion comic; lacks full sound design. Reuse ideas and applicable code under license.
- [OpenManga](https://github.com/pr0h0/OpenManga): character bibles, reference graphs, prompt templates, narrated video and providers. Not turnkey source-PDF adaptation.
- [AniME](https://arxiv.org/abs/2508.18781) plus [AniSora demos](https://bilibili.github.io/Index-anisora/): director-agent decomposition and comic-to-video demonstration. Analyze data contracts and quality assessment, not blanket dependency.
- [Panel Reader](https://github.com/PinedaMiguel/panel-reader): image-to-panel, MAGI and per-character narration. 
- [AniMaker](https://arxiv.org/abs/2506.10540): long-form shot evaluation/candidate selection; avoid costly multi-candidate generation by default.

## Optional cloud fallback pricing (USD, research day)
| Provider/model | Rate | 300 sec if all generated | Caveat |
|---|---:|---:|---|
| [LongCat Distilled 480p](https://fal.ai/models/fal-ai/longcat-video/distilled/image-to-video/480p/api) | 0.005/s | 1.50 | 15fps billing, image+prompt; no last frame control |
| [LongCat Distilled 720p](https://fal.ai/models/fal-ai/longcat-video/distilled/image-to-video/720p/api) | 0.01/s | 3.00 | 30fps billing, video-only |
| [MiniMax H3 Max Turbo](https://www.minimax.io/h3-family) | from 0.025/s 480p | from 7.50 | verify actual resolution/audio/route and per-job cost |
| [Hailuo 2.3 Fast](https://fal.ai/models/fal-ai/minimax/hailuo-2.3-fast/standard/image-to-video) | 0.19/6s (768p) | 9.50 | use important short plan, video-only |
| [Veo 3.1 Lite first/last](https://fal.ai/models/fal-ai/veo3.1/lite/first-last-frame-to-video) | 0.05/s 720p audio | 15.00 | higher-priced FLF rescue |
| [Wan 2.7](https://fal.ai/models/fal-ai/wan/v2.7/image-to-video/api) | 0.10/s 720p | 30.00 | first/last and driving audio |
| [LTX 2.3 Fast](https://fal.ai/models/fal-ai/ltx-2.3/image-to-video/fast/api) | 0.06/s 1080p audio | 18.00 | first/last controls |

Prices aren't a guarantee; do preflight for current endpoint, duration, retries, resolution, rights and account fees prior to paid use. Default local; budget cap and explicit selector. H3 weights have a community license and geographic/use restrictions (Turkey not listed among excluded regions in the cited FAQ); no reliance on copyright exception without verifying rights. Do not commit user manga, credentials, unknown-license model weights or voice assets.
