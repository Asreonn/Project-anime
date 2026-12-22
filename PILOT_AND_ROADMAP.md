# Pilot, benchmark, 6–8h / $2 ceiling and implementation roadmap

## Evidence and baseline
The Spark in Your Eyes is the example, not bundled input. [Official series](https://www.webtoons.com/en/fantasy/the-spark-in-your-eyes/list?title_no=3210). The first two episode viewers exposed 97 and 83 image entries during research; image strips are not guaranteed panels. Actual episode duration must be derived from user's local PDF, panel grouping, dialogue length and timing. Approx. 5–10 min is only an initial assumption. 
[Same GPU class report](https://github.com/reventadirecta/MiniMax-H3-ComfyUI-8GB-VRAM/blob/main/docs/PERFORMANCE.md) observed 6.6 s output in 10–11+ min at 544x960. Use target hardware benchmark, not a guaranteed service level.

## Pilot user flow (about 10 seconds)
1. User adds PDF, chooses analysis language and voice language. Hash and extract first relevant pages; display ordered source panels and bounding boxes.
2. Select first coherent narrative segment (roughly 1–3 panels, around 10 seconds, use actual dialogue time, don't artificially omit words to enforce 10s). User can inspect/move boundary. If no speaking/foley in first clip, run a second 10s speaking/action sample to test essential functionality.
3. Extract entities, environment, bubble/SFX, emotions and canon refs. Approve source text and ids. Display proposed storyboard and timeline time budget.
4. Create cleaned source, 16:9 extension or exact-preserved framing, masks and compare to original with overlay. Do not invent extra objects beyond needed visual extension.
5. Generate approved voices and timed phonetic/viseme cues, ambience and foley. Preview separate audio. Confirm continuity.
6. Compare same scene: A = source-preserving 2D/2.5D, B = H3 FL2VA low VRAM workflow, C = H3 Ref2VA or LTX if fit. If conditions allow add anime-specialized AniSora; do not download every heavy model at once. If H3 native audio is good, compare to separate audio mix using same source. Keep source dialogue text canonical in all variants.
7. Final compose 16:9 MP4 + separate stems, source refs, params and benchmark JSON; user chooses preferred render based on visible quality.
8. Test 60 seconds across multiple shots and characters. Only then run full episode. Check cache invalidation and resume after interruption before long jobs.

## Budget model
10 minute illustrative allocation: 150s full motion + 270s dialogue/face movement + 180s hold/parallax, or 180s + 240s + 180s. At the reported 6.6-second shot / 10–11 min, 150–180s H3 alone approximately 3.8–5h, before setup/retries/other processing. Reserve ~1–2h for analysis, image prep, audio, upscale and final rendering; target 0.5–1h contingency. True runtime may exceed 8h depending on VRAM, RAM, aspect ratio, models, retries and thermals. Extrapolate from actual profile; do not claim 8h until real episode passes.
- Performance log: wall clock, stage durations, # clips, ratio render seconds/output second, time/model, GPU/CPU peak temps, max VRAM/RAM, swap and GPU power/utilization, free disk, failures/retries, encoded duration.
- Toggle user-configured hardware thermal/power behavior; no unsafe overclock. Target laptop has known cooling concerns; monitor thermals and stop/resume failed tasks safely.
- Budget: DeepSeek <= $0.10 planning target; <= $1.60 optional visual API rescue; $0.30 reserve; hard $2 API max. At peak current Flash cache-miss $0.30/M in and $1.20/M out, 100k in & 20k out $0.054 excluding additional image/retry tokens. Meter real usage, no undisclosed provider calls. [Pricing](https://api-docs.deepseek.com/quick_start/pricing/).
- Local energy excluded from API cap but logged for total cost: electricity = average whole system watts × runtime /1000 × tariff. Require confirmation before cost-incurring model API. If budget includes electricity, reduce optional API cap accordingly.
- E.g. eight 6-second Hailuo 2.3 Fast clips × $0.19 = $1.52; remaining shots local. A lower priced LongCat API can be optional but not necessarily quality equivalent. Do not spend entire cap blindly.

## Quality gates & measurement
| Dimension | Pilot criterion |
|---|---|
| Canon | All selected panels in order; exact spoken lines/source speaker; no story expansion invented |
| Character | Same face, hair, costume, color palette and voice across two adjacent shots; identity merge/swap errors = blocker |
| Image | No unintended text remnants, cut-off subjects or outpaint corruption in locked source areas; compare original/normalized keyframes |
| Motion | Natural directed movement, no morphing between unrelated panels, no broken limbs/duplicated humans or flicker |
| Audio | Intelligible acting and verified lines, stable voice; audible steps align roughly with action; no clipping or music masking |
| Lip | Visible character speaks correct line; visually plausible mouth timing; no face regeneration outside mouth unless approved |
| Performance | Real measurement of both pilot and 60s; predicted <=8h; full validation only when 1 full actual 10min episode succeeds |
| Cost | Ledger incl retries <=$2 API; no unauthorized uploads/calls; no surprise charges |
| Repeatability | Resume from partial state, rerender a single shot, preserve approved shots; hashes, model revisions and refs |

Use human side-by-side review as primary quality assessment; LPIPS/SSIM on locked source, face/character embedding similarity, dialogue ASR word-error and perceptual sync metrics as diagnostic aids, not sole gates. Candidate scores 1–5 per visual fidelity, voice consistency, motion, audio emotion, SFX sync and speed. No quality compromise silently accepted when time cap is threatened; surface tradeoff.

## Phases / exit conditions
- P0 Baseline & license: inventory disk/RAM/GPU/driver; rights-clean synthetic art and supplied PDF rights; research/reuse review; install only required components in isolated environments; pin model revisions. Exit: 1 image + 6s local video proof, audio generation and hardware logs.
- P1 PDF ingestion & feature extraction: robust vertical panel order, OCR, MAGI, entity registry and review UI. Exit: first 10s selection and correct dialogue/characters on actual PDF plus edge-case tests.
- P2 Storyboard/geometry: masked cleanup, source-preserved 16:9 reframe, editable shot records, real visual comparison. Exit: every source keyframe/asset id traceable and no broken character.
- P3 Sound & lip: stable voices, emotion, foley, music, phonetic/lip timing; actual audio mix. Exit: user approves 10s performance and 2 character dialogue sample.
- P4 Multiple renderer backends: deterministic 2D/2.5D and H3 low-VRAM on ComfyUI API; comparison vs LTX/AniSora where hardware supports. Exit: 10s MP4 with source comparison, quality and resource log.
- P5 Director/full queue: 60s multiple scene test, resources, retries, budget prediction, stage-level restart, locked approval and caching. Exit: quality gates and calibrated ETA <=8h.
- P6 End-to-end episode: 10min actual full episode, user review, verify runtime/cost/export/playback. Fix measured shortcomings before optimizing more.
- P7 Polish: independent renderer providers, alternate languages, accessibility, batch episodes only after acceptance, project/codex reuse.

Future phase code goes in planned app/backend, app/frontend, engine/adapters, tests synthetic fixtures, docs decisions; no production implementation committed in this initial documentation task.
