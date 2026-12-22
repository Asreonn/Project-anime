# Architecture — Yerel üretim ve deterministik orkestrasyon

## Karar
Python/FastAPI backend, React/TypeScript local UI, SQLite + disk artifact store, ComfyUI model API, FFmpeg. Yerel sunucu 127.0.0.1; model adapter'ları ve kullanılan endpointler açıkça listelenir. İlk pilotta basit tek GPU worker; dağıtık sistem gerekmez.

    PDF import -> image/pages -> panels + OCR
      -> character/location codex -> structured scene analysis
      -> source-preserving framing -> storyboard/shot planner
      -> voice performance and duration -> locked timeline
      -> 2D/2.5D + lipsync or full motion render
      -> SFX / ambience / music -> mix + upscale + mux
      -> review/QC -> approved master + manifest

### 1. Bölümler
- ingest: embedded görüntü çıkar, aksi halde PDFium rasterize; hash, dedupe, panel koordinat dönüşümleri.
- analysis: MAGI, OpenCV, OCR, segmentation; VLM/LLM öneri üretir; schema-validation layer. Pydantic, SQLite.
- continuity: karakter/mekân/prop bible, refs, state history. LLM'e tüm ayıklanmış eseri göndermek yerine gerekli panel + önceki/sonraki bağlam + onaylı canon.
- edit: mask, color/geometry/lettering cleanup; outpaint vs crop vs letterbox; original-pixel lock ve source-to-output overlay karşılaştırması.
- director: model-agnostic shot planning and fallback, camera/timing, match cuts, no unnecessary interpolation; dialogue timing comes from recorded/synthesized audio rather than arbitrary holds.
- renderer: per-shot H3/alternative ComfyUI adapters, 2D deterministic camera compositor, 2.5D parallax, mouth shapes; upscaling/interpolation optional.
- sound: separate dialogue stems, Foley events, ambience and music. Dialogue locks before lip-sync. Native H3 audio optional for effects preview, not canonical dialogue; if using audio-conditioned generation test actual lip alignment and source voice.
- post: ffmpeg concat, color/RGB consistency, CFR, normalize dialogue, duck music, mix, H264/AAC, subtitle file. 1080p output is delivery goal not claim of generation native quality.
- controller: project policy, resource scheduler, budget ledger, ETA, cancellation/restart/checkpoint, artifact caching and quality gates.

### 2. Panel framing and visual preservation
1. Keep original bytes and image SHA. Remove conversation balloon and captions only from visual layer after OCR; use verified masks. Transparent or over-character balloons may necessitate local inpaint with manual inspection; preserve source unmodified.
2. For existing 16:9 source, no generative redraw. For vertical panel, choose wide crop only if all necessary subjects fit. Otherwise pad edges with purposeful letterbox or outpaint.
3. SDXL Inpaint/ControlNet or an image-edit alternative receives source, dilated mask, style/environment constraints. Composite original pixels back outside editable regions. A face/body/style correction must be explicitly reviewed.
4. Segment depth layers (foreground/middle/background), use Depth Anything V2 Small as candidate. Animate limited pan/zoom, parallax, blink or mouth. Avoid stretching anatomy or filling cutouts with hallucinated bodies.
5. FL2VA uses normalized first/last frames for adjacent same-scene moments; Ref2VA uses approved character/location references for other valid angle shots. Sharp cuts for distinct compositions; no uncontrolled cross-shot morphs. Never require video generation for an already visually sufficient panel.
6. Use 4–10s generation chunks; H3 model ceiling up to 15s. Clip end frame is not automatically accepted as next identity source. Prefer canonical refs; continuity review on joins.
7. Upscale with Real-ESRGAN anime models, RIFE only within shots if needed. Preserve animation timing / holds rather than blindly smooth every image.

### 3. Deterministic policy vs generative steps

| Deterministic / validated | Generative / reviewable |
|---|---|
| File hash, page order, IDs, exact crop, panel-to-shot map | Panel boundaries and semantics proposed, then confirmed |
| Onaylı OCR, identity registry, speaker assignment, source refs | OCR/identity matching suggestions, environment inference |
| Shot order, audio alignment, validated timing, cuts | LLM shot/animation and camera proposal |
| Renderer selection based on explicit rule, budget and profile | Inpaint/outpaint, visual/audio generation |
| Explicit model hash, parameters, seed, input/output assets | Generation is not necessarily bit-identical across devices |
| Render queue, cache, time/cost counters, mix/export | Reviewer confidence/retry suggestion; never open-ended retries |

A deterministic compositor plus locked original raster is the strongest identity safeguard. Do not claim a fixed seed guarantees visual consistency. Store approved artifacts and manual revisions.

### 4. Scheduling / cost control
One GPU-heavy model at a time on 8 GB VRAM. RAM limits with CPU offload; no arbitrary unlimited swap loops. Preflight free RAM, free disk, driver/GPU status, current power/thermal state. Unload models between stages; reuse loaded checkpoint during compatible job batches. Queue stage per shot; hash model/workflow/input/params for reuse; retries capped and budget reserved before requests; actual cost reconciled.
- API disabled by default for video/image/audio. Allowed only if user enables fallback and has usage/rights for content sent. Cloud LLM optional; local Qwen alternative.
- Global budget_limit_usd=2.0; reserve for queued jobs atomically. No spending past budget even if output failed or estimated cost changes. Pause and expose tradeoff, not silently lower quality.
- Episode wall clock <=8h target, 6–7h preferred. Track stage model-specific rates from pilot and use projected ETA. If projected >8h, propose fewer generative shots or a different candidate first; quality settings not silently reduced.
- Store raw/imported, extracted, storyboard, character, audio, jobs, approved, exports as local directories; refs in SQLite. Preserve checkpoint per completed stage. Git tracks docs, implementation config and synthetic test fixtures only (not source comic, generated copyrighted material, checkpoint weights, private voice or secrets).

### 5. API / UI contract (planned)
POST import, GET panel list, PATCH corrections; character/scene edit; POST storyboard; POST pilot estimate; POST render job with dry-run default; job status/progress via SSE; pause/cancel/resume/retry; review lock; export. IDs and hashes validated; user changes invalidate affected descendant jobs only. Credentials in local secret store, never logs/repo. Local rights-clean sample fixtures for tests.
