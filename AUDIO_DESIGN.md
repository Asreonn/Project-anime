# Audio design — Duygu ve lip sync

## Canonical layers (separate)
1. Dialogue: every approved speaker ID receives one voice profile (fictional/original or authorized voice); per-line emotion, pace, intensity, pauses and optional breathing. Voice identity stable across episodes; don't synthesize new voice in every shot.
2. Narration and inner monologue as distinct track; off-screen speakers not automatically given an on-screen mouth mask.
3. Foley: step events from movement/pose timing (surface grass/stone/wood, weight/intensity, distance, cadence, reverb). Cloth, armor, doors, breaths, touch, props. Written SFX is semantic input, not spoken dialogue.
4. Ambience: location-specific continuous room/outdoor tone, weather, time, birds and others; preserve continuity across cuts unless scene changes.
5. Music: original instrumental motifs, mood arcs, scene transitions, duck under speaking; use silence on purpose.

## Candidate tools
- [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox): initial TTS incl Turkish, 500M class and emotion controls. Lock voice ref/profile and params, generate 2–3 variants only for lines with material emotional role; compare words and tone. Need voice-cloning rights, no celebrity imitation.
- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS): expressive voice design/clone for supported languages incl Korean/Japanese/English; Turkish not in official list. Benchmark where appropriate.
- [Stable Audio 3 Small-SFX](https://github.com/Stability-AI/stable-audio-3): local CPU-capable effects generator. Prefer CC0/appropriate-license curated effects for common tangible sounds; use generator for rare ambiance/foley. Store attribution and source licenses.
- [ACE-Step 1.5](https://github.com/ACE-Music/ACE-Step-1.5): local instrumental music; adapts to 6–8GB VRAM. Another option the same Stable Audio family's music model. Avoid vocals over dialogue.
- [Rhubarb](https://github.com/DanielSWolf/rhubarb-lip-sync): deterministic audio timestamps for 2D viseme sprites; source-style mouth assets (closed/open/A/E/O etc) generated/drawn once for each view, local mask/composite. Non-English phonetic recognition is basic; test Turkish/Korean.
- [MuseTalk](https://github.com/TMElyralab/MuseTalk): candidate audio-driven mouth region; tests required specifically on drawn faces and unusual angles. Reject if face/line texture changes outside mouth.
- MiniMax H3 Ref2VA: optional synced reference audio/video and effects native; may not honor exact words or reference voice, so not the master dialogue by default. If generated clip has usable effects, separate/mix only after listening; audio separation can introduce artifacts.

## Synchronization workflow
1. Approve OCR + speaker + translation and performance. No invented lines; preserve source intent.
2. Generate dialogue stems, measure actual duration, align words/phoneme estimates. Shot boundaries follow performance, not arbitrary fixed lengths.
3. Apply lip timing only to visible speaking character; eyes, brows, mouth and slight upper body movement preserve raster. Multi-speaker shots edited/cut deliberately; no background character talking incorrectly.
4. Generate actual movement video where needed with frame duration constraints. Detect movement/cadence or annotate events. Foley cues snapped to frame/time, repeat footsteps only when visible/implied; room and perspective.
5. Mix stems at fixed 48kHz in FFmpeg (or equivalent), loudness normalization, limiter, no audible clipping, clean speech. Candidate target -16 LUFS integrated stereo, -1 dBTP; refine for content.
6. Export dialogue, Foley, ambience and music WAVs separately, final MP4 and SRT optional. QC compare spoken text to approved script with ASR, check audible cuts and lip timing. Human listening to emotional delivery, unlike numeric score alone.

## Audio acceptance
Every line assigned correctly; no skipped/doubled/mistranscribed dialogue; voice stable; natural pauses/prosody; lip timing plausible; footfalls and effect impact time match picture; music and ambience enhance, not obscure. Severe voice drift or wrong story dialogue is a blocker, not just a score penalty.
