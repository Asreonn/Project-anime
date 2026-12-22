# Feature extraction specification

PDF kaynak görüntüleri bozulmadan saklanır. Her feature kanıtı, bounding box/poligon, güven skoru, kaynak sayfa ve panel kimliğiyle birlikte tutulur. Belirsiz sonuç null/unknown; LLM tahmini kesin olgu olarak yazılmaz.

## 1. PDF import ve topoloji
- document_id, input SHA-256, page_count, sayfa boyutları, embedded text/image durumu, source_language, okuma yönü, çözünürlük/DPI.
- page_id, page_index, image refs, crop/rotation transform; uzun webtoon sayfalarını gerektiğinde overlap ile böl, overlap duplicate'lerini kaldır.
- panel_id, page range, reading_index, bbox/polygon, size, aspect, panel sınırı/çerçeve, panel türü (normal/full-bleed/insert/monologue), gutter, cross-page continuity.
- Arka arkaya gelen görüntü parçaları otomatik olarak panel sayılmaz. Vertical and borderless paneller için MAGI + OpenCV whitespace/geometry + VLM denetimi. PDF referansı ve düzenleme geçmişi kalıcı.

## 2. Metin ve ses ipuçları
Önce OCR ve balon/karakter bbox; metni temizlemeden önce orijinali sakla.
- text_region_id, kind: dialogue / thought / narrator / SFX / label / unknown.
- source_text, normalized_text, language, optional_translation, reading_order.
- bubble bbox/polygon, tail direction, speaker_candidate_ids, selected_speaker_id, confidence, on/off-screen, voice_over.
- emotion, prosody: angry/sad/surprised/calm, loudness, pace, emphasis, hesitation, breathing, pause, whispered/shouted; görünür kanıt veya öneri ayrımı.
- SFX onomatopoeia: exact written text, normalized cue, sound family, source object/character, location, intensity, timing relationship, repeat pattern, material (e.g., footsteps on wood vs stone), environment/reverb.
- Ambient cues: room tone, wind, birds, rain, street/crowd, fire, water; soundtrack mood; sessizlik gerektiren anlar.
- Konuşmacı ve metin öncelikli kontrolden geçmeli. Onaylı senaryo olmadan ücretli üretim yok.

## 3. Karakter codex ve kimlik
- character_id, aliases/name, referenced panel_ids; unknown-name geçici kimlik.
- presentation/approx age range if evidenced, body silhouette, height relation, hair shape/style/color, eyes, face shape, skin and distinctive features, line/color style, costume palette, props, accessories.
- face_bbox, body_bbox, mask, character_crop/ref images: front/side/three-quarter, full body, emotion refs.
- appearance embedding + MAGI cluster; cosine comparison ile adaylar, VLM ile multi-view karşılaştırma; yalnız yüz tanımına güvenme. High confidence merge, ambiguous review, human-confirmed permanent IDs and aliases.
- voice_id, language, timbre, pace, pitch range, reference_audio rights metadata; first-time voice creation user-review.
- State timeline: outfit, location, facing, posture, hand/held props, injury/marks, expression, emotion, gaze, wetness/lighting; sabit kimlik ile sahneye özgü değişimler ayrılır.
- Karakter referansları episode'lar arasında taşınır; önceki costume/state yalnız hikâye izin veriyorsa değişir.

## 4. Çevre ve asset codex
- scene_id, location_id, establishing/reference panels, time_of_day, indoor/outdoor, weather, atmosphere.
- environment classification: forest, castle room, street, field etc.; geography/layout and positions; foreground/midground/background.
- floor surface (wood/earth/grass/tile/stone), wall/ceiling, stairs, door/window, furniture, trees, water, props; semantic labels and optional bbox/mask.
- lighting: direction, softness, weather, color/temp, shadows, palette.
- objects: object_id, owner, position, state, expected action/sound; reusable backgrounds/props.
- Style description: line work, palette, shading, texture, proportions, aspect of original composition, action lines and typography-to-SFX map.

## 5. Hareket ve kurgu
- Shot semantic type: establishing / wide / medium / close-up / insert / reaction / POV; camera anchor, angle, foreground and depth.
- character motion/action, trajectory/pose, gaze targets, movement direction, interaction, speaking turn; preserve / animate / extend / parallax / lip_sync modes.
- panel relation: same moment, before/after, cut, close-up, angle change, temporal gap, montage; do not interpolate unrelated compositions.
- source_begin/end refs, approved first/last keyframes, transition, continuity constraints, shot_priority, estimated duration (dialogue waveform beats fixed 5s rule).
- source_to_timeline mapping: panel_id -> shot_id(s) -> frame window. Necessary exact source poses preserved as approved keyframes. No unsupported event inference presented as story fact.
- Quality gate flags: unread OCR, new/ambiguous ID, wrong reading order, missing panels, different costume, mismatched geography, unclear action, cropped face, missing SFX or risky outpaint.

## 6. Proposed records (planning schema)
    Episode { episode_id, input_hash, language, pages[], panels[], character_ids[], location_ids[], scenes[], shots[], budget }
    Panel { panel_id, page_ids[], reading_index, source_ref, bbox, regions[], character_instances[], features, confidence }
    Character { character_id, aliases[], appearance, refs[], voice_id, state_events[], status }
    Shot { shot_id, panel_ids[], start_ms, end_ms, mode, camera, first_ref, last_ref, canonical_entities[], prompt_version, audio_cues[], constraints }
    AudioCue { cue_id, kind, speaker_id?, source_text?, emotion?, start_ms, end_ms, asset_ref, gain, pan, reverb }
    RenderJob { job_id, shot_id, stage, provider, model, revision, parameters, seed, input_hashes[], status, attempts, gpu_ms, peak_vram, cost, output_ref }

Typed Pydantic/JSON Schema validate records; sorted order; all references valid; start < end; time ranges within episode; unknown confidence goes to review rather than inventing data.
