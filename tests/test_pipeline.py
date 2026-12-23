"""Fast tests on synthetic art; no model or GPU is needed."""
import json
import subprocess
import sys
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from animemaker import chapter as whole_chapter
from animemaker import analyze, audio, casting, cli, comfy, core, critic, direct, export, ingest, panels, pipeline, plan, plates, render, series, voice
from animemaker.core import Config, PipelineError, Run

rng = np.random.default_rng(0)


def art(h, w):
    small = rng.integers(0, 255, (h // 20 + 2, w // 20 + 2, 3), np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def page(height, color=255):
    return np.full((height, 800, 3), color, np.uint8)


def test_natural_order_and_chapters(tmp_path):
    cbz = tmp_path / "My Comic.cbz"
    with zipfile.ZipFile(cbz, "w") as z:
        for name in ("Chapter 10/1.png", "Chapter 2/10.png", "Chapter 2/2.png"):
            z.writestr(name, cv2.imencode(".png", page(40, int(name[-5])))[1].tobytes())
    assert ingest.list_chapters(cbz) == {2: ["Chapter 2/2.png", "Chapter 2/10.png"], 10: ["Chapter 10/1.png"]}
    meta = ingest.ingest(cbz, 2, tmp_path / "out")
    assert meta["height"] == 80 and meta["pages"][1]["top"] == 40
    with pytest.raises(PipelineError):
        ingest.ingest(cbz, 3, tmp_path / "out")


@pytest.mark.parametrize("color", [255, 0])
def test_panels_on_plain_gutters(color):
    strip = page(2000, color)
    strip[100:600, 0:800] = art(500, 800)
    strip[900:1300, 60:380] = art(400, 320)       # two side by side
    strip[950:1350, 420:740] = art(400, 320)
    boxes = panels.find_panels(strip, [], 0.012, 2.6)
    assert len(boxes) == 3
    assert abs(boxes[0][1] - 100) < 8 and abs(boxes[0][3] - 600) < 8
    assert boxes[1][0] < boxes[2][0]


def test_balloon_in_gutter_is_not_a_panel_but_is_attached():
    strip = page(1500)
    strip[100:500] = art(400, 800)
    strip[900:1400] = art(500, 800)
    cv2.ellipse(strip, (400, 760), (150, 80), 0, 0, 360, (0, 0, 0), 3)
    regions = [{"kind": "bubble", "box": [248, 678, 552, 842]}, {"kind": "text_bubble", "box": [300, 720, 500, 800]}]
    found = panels.build(strip, regions, 0.012, 2.6)
    assert [len(p["texts"]) for p in found] == [0, 1]
    assert found[1]["texts"][0]["bubble"] == [248, 678, 552, 842]


def test_gradient_gutter():
    strip = np.repeat(np.linspace(255, 120, 1600)[:, None], 800, 1)[..., None].repeat(3, 2).astype(np.uint8)
    strip[500:1000, 100:700] = art(500, 600)
    boxes = panels.find_panels(strip, [], 0.012, 2.6)
    assert len(boxes) == 1 and abs(boxes[0][1] - 500) < 12


def test_tall_picture_is_split():
    strip = page(4000)
    strip[50:3950] = art(3900, 800)
    boxes = panels.find_panels(strip, [], 0.012, 2.6)
    assert len(boxes) >= 2 and boxes[0][3] == boxes[1][1]


def test_erase_mask_covers_balloon_and_nothing_far_away():
    crop = art(400, 600) // 2
    cv2.ellipse(crop, (200, 200), (100, 60), 0, 0, 360, (255, 255, 255), -1)
    cv2.putText(crop, "HI", (170, 215), 0, 1.5, (0, 0, 0), 4)
    text = {"box": [160, 170, 240, 230], "bubble": [100, 140, 300, 260], "kind": "text_bubble"}
    mask = panels.erase_mask(crop, [0, 0, 600, 400], [text])
    assert mask[200, 200] and mask[200, 105] and not mask[50, 500] and not mask[145, 105]
    # A balloon that hangs over the panel's edge is still followed along its outline.
    lower = panels.erase_mask(crop, [0, 200, 600, 400], [text])
    assert np.array_equal(lower, mask[200:]) and lower[0, 105] and not lower[55, 110]


@pytest.mark.parametrize("w,h", [(800, 450), (800, 1400), (1600, 400), (900, 900)])
@pytest.mark.parametrize("camera", analyze.CAMERAS)
def test_camera_stays_inside(w, h, camera):
    for focus in ([0, 0], [1, 1], [.5, .3]):
        for cx, cy, ww in render.path(w, h, camera, focus, 4.0, 16 / 9):
            assert cx - ww / 2 >= -1e-6 and cx + ww / 2 <= w + 1e-6
            assert cy - ww * 9 / 32 >= -1e-6 and cy + ww * 9 / 32 <= h + 1e-6


def test_frame_counts_fit_the_h3_grid():
    for s in np.arange(0.5, 12, 0.37):
        n = plan.snap_frames(s, 24, 158)
        assert 124 <= n <= 158 and n % 17 == 5


def test_unspoken_balloons():
    assert voice.spoken_text({"text": "...?!"}) == ""
    assert voice.spoken_text({"text": '"Solene..."'}) == "Solene..."


def test_srt_time():
    assert export.stamp(3661.5) == "01:01:01,500"


def test_loop_and_ducking_lengths():
    x = np.ones((audio.RATE * 4, 2), np.float32)
    assert len(audio.loop(x, audio.RATE * 13)) == audio.RATE * 13
    d = audio.ducking([(1, 2)], audio.RATE * 4, -8)
    assert len(d) == audio.RATE * 4 and d[int(1.5 * audio.RATE)] == pytest.approx(audio.db(-8), abs=.01)
    assert d[-1] == pytest.approx(1, abs=.01)


def test_graph_validation_reports_problems():
    nodes = {"A": {"input": {"required": {"model": [["real.safetensors"], {}], "steps": ["INT", {}]}}}}
    with pytest.raises(PipelineError) as e:
        comfy.validate({"1": comfy.n("A", model="missing"), "2": comfy.n("B")}, nodes)
    assert "missing" in str(e.value) and "steps" in str(e.value) and "B is not installed" in str(e.value)


def test_graph_links_exist():
    for g in (comfy.h3_graph("p", 864, 480, 124, 20, 1, "a.png", speech="s.wav", keep_audio=True), comfy.sfx_graph("x", 4, 1), comfy.music_graph("x", 30, 90, "D minor", 1)):
        for node in g.values():
            for v in node["inputs"].values():
                if isinstance(v, list):
                    assert v[0] in g


def make_config(tmp_path):
    c = Config()
    c.data = json.loads(json.dumps(c.data))
    c["paths"]["workspace"] = str(tmp_path / "ws")
    c["paths"]["voices"] = str(tmp_path / "voices")
    c["video"].update(width=320, height=180)
    c["animate"].update(enabled=False)
    c["sound"].update(sfx=False, music=False)
    return c


def test_stage_reuses_and_protects_edits(tmp_path):
    run = Run(make_config(tmp_path), "t", 1)
    calls, f = [], tmp_path / "a.json"
    build = lambda: calls.append(1) or {"v": len(calls)}
    assert run.stage("s", f, ["x"], build) == run.stage("s", f, ["x"], build) == {"v": 1}
    assert run.stage("s", f, ["y"], build) == {"v": 2}
    f.write_text('{"v": 99}')
    assert run.stage("s", f, ["z"], build) == {"v": 99}
    assert Run(run.config, "t", 1, force=frozenset({"s"})).stage("s", f, ["z"], build) == {"v": 3}


def test_end_to_end_without_models(tmp_path, monkeypatch):
    """Real panels, camera, mix, mux and export; only the neural models are replaced."""
    monkeypatch.setattr(analyze, "subtitle_lines", lambda config, lines, *_: ["Merhaba"] * len(lines))
    monkeypatch.setattr(analyze, "ask_agy", lambda *a: (_ for _ in ()).throw(ValueError("offline")))       # no real questions
    strip = page(2400)
    strip[100:560] = art(460, 800)
    strip[900:2000, 100:700] = art(1100, 600)
    cbz = tmp_path / "comic.cbz"
    with zipfile.ZipFile(cbz, "w") as z:
        z.writestr("Chapter 1/1.png", cv2.imencode(".png", strip)[1].tobytes())
    config = make_config(tmp_path)
    monkeypatch.setattr(Config, "model", lambda self, rel: Path(rel))
    monkeypatch.setattr(series, "load", lambda slug: dict(series.EMPTY))

    def vision(config, task, work, **job):
        if task == "detect":
            return {"regions": [[{"kind": "text_free", "box": [200, 700, 500, 760], "score": 1}]]}
        for i in job["items"]:
            img = cv2.imread(i["image"])
            cv2.imwrite(i["out"], img[..., 0] if task == "depth" else img)
        return {}

    def ask(self, messages, schema):
        words = messages[1]["content"][-1]["text"]
        if "new_people" in schema["properties"]:              # proofreading: nothing to correct
            return {"new_people": [], "panels": [{"id": i, "characters": [], "description": "A hill.", "lines": []} for i in re.findall(r"panel (p\d+):", words)]}
        return {"panels": [{"id": i, "kind": "story", "description": "A hill.", "characters": [], "motion": "Grass sways.", "motion_score": 1,
                "lines": [{"box": n + 1, "text": "Hello there", "type": "narration", "speaker": "x", "emotion": "calm", "delivery": "", "pace": "slow", "intensity": 2} for n in range(int(count or 0))],
                "focus_x": .5, "focus_y": .5, "camera": "static", "mood": "calm", "ambience": "wind", "sounds": []}
                for i, count in re.findall(r"is panel (p\d+)\. (?:Numbered boxes: (\d+))?", words)]}

    def tts(python, script, job, cwd, config=None):
        for l in job["lines"]:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=300:d=1.5", l["out"]], check=True)
        return {l["out"]: {"score": 1.0, "heard": l["text"]} for l in job["lines"]}

    monkeypatch.setattr(pipeline, "vision", vision)
    monkeypatch.setattr(analyze.Director, "ask", ask)
    monkeypatch.setattr(voice, "run_worker", tts)
    monkeypatch.setattr(voice, "require_memory", lambda *a: None)
    out = pipeline.execute(Run(config, "comic", 1), cbz)
    manifest = json.loads(out.with_suffix(".manifest.json").read_text())
    assert len(manifest["shots"]) == 2
    streams = {s["codec_type"]: s for s in export.probe(out)["streams"]}
    assert int(streams["video"]["nb_read_packets"]) == sum(s["frames"] for s in manifest["shots"])
    assert "Hello there" in out.with_suffix(".en.srt").read_text() and "Merhaba" in out.with_suffix(".tr.srt").read_text()
    assert out.with_suffix(".tr.mp4").stat().st_size > 1000 and not (out.parent / "burn.srt").exists()
    assert -19 < audio.loudness(out) < -13
    before = out.stat().st_size
    assert pipeline.execute(Run(config, "comic", 1), cbz).stat().st_size == before


def test_small_upright_panel_stays_whole():
    strip = page(1200)
    strip[100:900, 200:450] = art(800, 250)
    assert len(panels.find_panels(strip, [], 0.012, 2.0)) == 1


def test_title_card_stands_alone():
    strip = page(3000)
    strip[100:600] = art(500, 800)
    regions = [{"kind": "text_free", "score": .9, "box": [200, 1600, 600, 1900]}, {"kind": "text_free", "score": .9, "box": [300, 1950, 500, 2000]}]
    found = panels.build(strip, regions, 0.012, 2.0)
    assert [p["text_only"] for p in found] == [False, True] and len(found[1]["texts"]) == 2


def test_lines_without_a_picture_move_to_the_next_shot():
    story = [{"id": "p001", "lines": ["a"]}, {"id": "p002", "lines": ["b"]}, {"id": "p003", "lines": ["c"]}]
    geometry = {"p001": {"text_only": True}, "p002": {}, "p003": {"text_only": True}}
    assert plan.join_text_only(story, geometry) == [{"id": "p002", "lines": ["a", "b", "c"]}]


def test_ends_of_one_wide_picture_are_joined():
    strip = page(900)
    strip[200:600] = art(400, 800)
    strip[200:600, 200:600] = 255
    assert len(panels.find_panels(strip, [], 0.012, 2.0)) == 1


LINE = {"id": "l", "speaker": "daren", "type": "dialogue", "emotion": "calm", "text": "Hello.", "at": 0.45}
PANEL = {"characters": ["daren"], "lines": [], "description": "A man.", "motion": "He turns.", "camera": "static", "sounds": [], "ambience": "wind"}


def test_shipped_profiles_are_valid():
    for f in (series.ROOT / "series").glob("*.json"):
        assert series.validate(json.loads(f.read_text())) == [], f.name


def test_profile_problems_are_explained():
    bad = {"characters": [{"id": "A B"}, {"id": "x", "gender": "m", "voice": {"description": "v", "pitch": 40}}]}
    text = " ".join(series.validate(bad))
    assert "lower_snake_case" in text and "gender" in text and "voice.pitch" in text


def test_aliases_resolve_to_one_character():
    people = series.cast(series.load("example"))
    assert series.resolve("aldric", people) == series.resolve("master_aldric", people) == "rhea"
    assert series.resolve("dame_theodora", people) == "theodora" and series.resolve("stranger", people) == "stranger"


def test_research_reply_parsing_and_lockdown():
    assert series.last_json('Notes {not json} then {"a": {"b": 1}} ok') == {"a": {"b": 1}}
    rules = series.agent_config("x")["agents"]["casting"]["permissions"]
    assert rules[0] == {"action": "*", "resource": "*", "effect": "deny"}
    assert {r["action"] for r in rules[1:]} == {"webfetch", "websearch"}


def test_prompt_dialogue():
    profile = series.load("example")
    people = series.cast(profile)
    seen = plan.h3_prompt(PANEL, people, [LINE], profile, "en")
    assert "(S1), calm, at a normal speaking level, says: <d>[English] Hello.</d>" in seen and "voiceover" not in seen
    hidden = plan.h3_prompt({**PANEL, "characters": ["rhea"]}, people, [LINE], profile, "en")
    assert "off-screen voiceover" in hidden and "remain completely closed" in hidden
    assert "lips closed" in plan.h3_prompt(PANEL, people, [], profile, "en")


@pytest.mark.parametrize("mode", ["synced", "h3", "off"])
def test_h3_speech_modes(tmp_path, monkeypatch, mode):
    config = make_config(tmp_path)
    config["animate"].update(width=64, height=32)
    wav, frames, asked = tmp_path / "v.wav", tmp_path / "f", []
    audio.save(wav, np.full((audio.RATE, 2), .1, np.float32))
    frames.mkdir()

    class Fake:
        def run(self, graph):
            asked.append(graph)
            for i in range(30):
                cv2.imwrite(str(frames / f"{i:03d}.png"), art(32, 64))
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=300:d=2", str(frames / "s.flac")], check=True)
            return sorted(frames.iterdir())

    monkeypatch.setattr(render, "upload", lambda p: p.name)
    shot = {"id": "s1", "speech": mode, "prompt": "p", "render_frames": 124, "lines": [{**LINE, "wav": str(wav)}]}
    clip, sound = render.h3_clip(Fake(), config, shot, art(180, 320), tmp_path)
    assert clip.exists() and (sound is not None) == (mode == "h3")
    assert ("speech" in asked[0]) == (mode == "synced") and ("save_audio" in asked[0]) == (mode == "h3")


def test_voice_redo_asks_for_a_new_take(tmp_path, monkeypatch):
    config, seeds = make_config(tmp_path), []

    class Fake:
        def __init__(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def run(self, graph):
            seeds.append(graph["noise"]["inputs"]["noise_seed"])
            f = tmp_path / "x.flac"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=300:d=4", str(f)], check=True)
            return [f]

    monkeypatch.setattr(comfy, "Comfy", Fake)
    profile = series.load("example")
    for redo in (False, False, True, True):
        voice.design(config, "c", profile, ["rhea"], redo, tmp_path / "log")
    assert seeds == [100, 101, 102]
    assert voice.reference_for(config, "c", "rhea").name == "rhea.wav"
    assert len(list((tmp_path / "voices/c/designed").glob("rhea.take*.wav"))) == 2


def test_lettering_becomes_sentences():
    names = ["Solene", "Daren"]
    assert analyze.sentence_case("AH, YES... I'M SURE YOU ALL KNOW...", names) == "Ah, yes... I'm sure you all know..."
    assert analyze.sentence_case('"solene, goddess of the sun"...', names) == '"Solene, goddess of the sun"...'
    assert analyze.sentence_case("OH, MR. DAREN. WAIT!", names) == "Oh, Mr. Daren. Wait!"
    assert analyze.sentence_case("Already Fine", names) == "Already Fine"


def test_descriptions_lose_lettering_and_story_is_never_dropped():
    assert analyze.without_lettering("A candle burns. A white speech bubble contains the text: 'HI'.") == "A candle burns."
    lines = [{"text": "Solene, goddess of the sun"}]
    assert analyze.settle_kind("title_card", {}, lines, "The Lamp in the Tower") == "story"
    assert analyze.settle_kind("title_card", {"text_only": True}, lines, "x") == "title_card"
    assert analyze.settle_kind("title_card", {}, [{"text": "THE LAMP IN THE TOWER"}], "The Lamp in the Tower") == "title_card"


def test_broken_sentence_keeps_its_speaker():
    said = lambda who, text, kind="dialogue": {"speaker": who, "text": text, "type": kind}
    lines = [said("unknown", '"Solene"...'), said("storyteller", "Ah, you all know..."), said("unknown", "...the name."),
             said("unknown", "The first light.", "narration"), said("unknown", "Halt!")]
    analyze.continue_sentences(lines)
    assert [l["speaker"] for l in lines] == ["storyteller", "storyteller", "storyteller", "narrator", "unknown"]


def test_pdf_name_gives_series_and_chapter():
    assert ingest.identify(Path("my-comic_1.pdf")) == ("my-comic", 1)
    assert ingest.identify(Path("My Comic Chapter 12.pdf")) == ("My Comic", 12)
    assert ingest.identify(Path("Plain.pdf")) == ("Plain", None)


def test_pdf_pictures_are_taken_unchanged(tmp_path):
    from PIL import Image
    pages = [Image.fromarray(art(300, 200)) for _ in range(3)]
    pages[0].save(tmp_path / "c_4.pdf", save_all=True, append_images=pages[1:])
    meta = ingest.ingest(tmp_path / "c_4.pdf", 4, tmp_path / "o")
    assert (meta["width"], meta["height"], len(meta["pages"])) == (200, 900, 3)


def test_h3_reads_lines_in_the_reference_voice(tmp_path, monkeypatch):
    config, graphs = make_config(tmp_path), []
    config["voice"]["engine"] = "h3"
    folder = tmp_path / "voices/c/designed"
    folder.mkdir(parents=True)
    t = np.arange(audio.RATE * 7) / audio.RATE
    sound = np.sin(t * 1500)[:, None].repeat(2, 1).astype(np.float32) * .3
    sound[int(3.4 * audio.RATE):int(3.6 * audio.RATE)] = 0
    audio.save(folder / "daren.wav", sound)

    class Fake:
        def __init__(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def run(self, graph):
            graphs.append(graph)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=300:d=5.5", str(tmp_path / "x.flac")], check=True)
            return [tmp_path / "x.flac"]

    monkeypatch.setattr(comfy, "Comfy", Fake)
    monkeypatch.setattr(comfy, "upload", lambda f: f.name)
    line = {"id": "a", "type": "dialogue", "speaker": "daren", "text": "Of course I didn't!", "emotion": "afraid",
            "delivery": "hands raised", "pace": "fast", "intensity": 4}
    script = {"characters": {}, "panels": [{"kind": "story", "lines": [line]}]}
    profile = series.load("example")
    for c in profile["characters"]:
        c["voice"].pop("actor", None)       # tests never download recordings
    out = voice.synthesize(config, script, tmp_path, tmp_path, "c", profile)
    prompt = graphs[0]["cond"]["inputs"]["prompt"]
    assert "raised voice" in prompt and "fast pace" in prompt and "hands raised" in prompt and "Of course I didn't!" in prompt
    assert 1.8 < out["a"]["seconds"] < 2.3            # the 3.5 s of reference are gone
    assert graphs[0]["cond"]["inputs"]["length"] % 17 == 5
    voice.synthesize(config, script, tmp_path, tmp_path, "c", profile)
    assert len(graphs) == 1
    line["speaker"] = "rhea"
    with pytest.raises(PipelineError, match="rhea"):
        voice.synthesize(config, script, tmp_path, tmp_path, "c", profile)


def test_a_person_called_by_name_is_not_the_speaker():
    people = series.cast(series.load("example"))
    assert analyze.addressed("And how do I know you didn't just sell me a broken lamp, Daren?", people["daren"])
    assert analyze.addressed("Mr. Barlow!", people["mr_barlow"]) and analyze.addressed("Oh, Mr. Daren.", people["daren"])
    assert not analyze.addressed("How dare you speak to Daren that way?!", people["daren"])
    assert not analyze.addressed("You must be a Northerner.", people["daren"])


def test_actor_takes_follow_the_line(tmp_path, monkeypatch):
    config, fetched = make_config(tmp_path), []

    def fetch(actor, folder):
        fetched.append(actor)
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("neutral", "angry", "whisper"):
            (folder / f"{name}.wav").write_bytes(b"x")

    monkeypatch.setattr(casting, "fetch", fetch)
    profile = {"characters": [{"id": "jen", "voice": {"actor": "ears:p025"}}]}
    actor = voice.actor_of(config, "c", profile, "jen")
    ref = lambda emotion, force: voice.reference_for(config, "c", "jen", {"emotion": emotion, "intensity": force}, actor).stem
    assert [ref("angry", 4), ref("angry", 2), ref("angry", 1), ref("happy", 3)] == ["angry", "neutral", "whisper", "neutral"]
    (tmp_path / "voices/c/jen.wav").write_bytes(b"mine")
    assert ref("angry", 5) == "jen"
    voice.actor_of(config, "c", profile, "jen")
    assert fetched == ["ears:p025"]                     # your own recording needs no download
    assert voice.actor_of(config, "c", profile, "nobody") is None


def test_recordings_are_read_out_of_a_remote_zip(tmp_path, monkeypatch):
    sound = tmp_path / "s.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=300:d=2", "-af", "adelay=1000", str(sound)], check=True)
    with zipfile.ZipFile(tmp_path / "p016.zip", "w") as z:
        for member in casting.TAKES.values():
            z.write(sound, f"p016/{member}.wav")
    monkeypatch.setattr(casting, "Remote", lambda url: (tmp_path / url.rsplit("/", 1)[1]).open("rb"))
    made = casting.fetch("ears:p016", tmp_path / "a")
    assert len(made) == len(casting.TAKES) and 1.9 < voice.wav_seconds(made[0]) < 2.2     # leading silence is gone
    assert casting.fetch("ears:p016", tmp_path / "a") == [] and not list((tmp_path / "a").glob(".*"))
    with pytest.raises(PipelineError, match="ears:p001"):
        casting.fetch("ears:p200", tmp_path / "a")
    bad = series.load("example")
    bad["characters"][0]["voice"]["actor"] = "bob"
    assert any("actor" in p for p in series.validate(bad))


def test_bad_takes_are_recognised():
    from animemaker.workers import tts
    line = "And how do I know you didn't just sell me a broken lamp, Daren?"
    assert tts.match(line, "And how do I know you didn’t just sell me a broken lamp, Duren?") > 0.95
    assert tts.match(line, "And how do I know") < voice.ACCEPT
    assert tts.match(line, line + " the the the ah and so we went to the other side of") < voice.ACCEPT
    assert 9 < tts.longest(line) < 15 and tts.longest("What?!") < 4


def test_camera_keeps_faces_whole():
    view = 800 * 9 / 16
    tops = lambda faces: [cy - view / 2 for _, cy, _ in render.path(800, 1400, "static", [.5, .5], 6.0, 16 / 9, faces)]
    start, end = tops([])
    assert end > 280                                                    # without faces the head is left behind
    start, end = tops([[.4, .1, .6, .25]])
    assert max(start, end) <= 140 and end + view >= 350                 # one face: always in view
    start, end = tops([[.1, .02, .3, .15], [.5, .7, .9, .95]])
    assert start <= 28 and start + view >= 210 and end <= 980 and end + view >= 1330    # two: from one to the other


def test_music_follows_the_longest_mood():
    shots = lambda *runs: {"fps": 24, "shots": [{"start_frame": 0, "frames": round(s * 24), "mood": m} for m, s in runs]}
    assert audio.spans(shots(("calm", 4), ("comedic", 4), ("tense", 24)), "mood", 20.0) == [("tense", 0.0, 32.0)]
    assert [s[0] for s in audio.spans(shots(("calm", 30), ("tense", 25), ("calm", 5)), "mood", 20.0)] == ["calm", "tense"]
    assert [s[0] for s in audio.spans(shots(("a", 3), ("a", 3), ("b", 3)), "mood")] == ["a", "b"]


def test_the_strongest_take_is_kept():
    from animemaker.workers import tts
    assert tts.liveliest([(180, 40, .3), (240, 90, .6), (200, 60, .4)]) == 1


def test_lines_are_cut_into_shots_and_prompted():
    line = lambda i, who, text: {"id": i, "speaker": who, "type": "dialogue", "text": text, "emotion": "angry", "intensity": 5, "pace": "fast"}
    panel = lambda i, people, *lines: {"id": i, "kind": "story", "characters": people, "lines": list(lines), "mood": "tense",
                                       "ambience": "shop", "sounds": [], "description": "", "motion": ""}
    profile = series.load("example")
    script = {"characters": series.cast(profile), "panels": [
        panel("p001", []), panel("p002", ["mr_barlow", "daren"], line("a", "mr_barlow", "How?!"), line("b", "daren", "What?!")),
        panel("p003", ["daren"], line("c", "daren", "Of course I didn't!"), line("d", "daren", "I told you."))]}
    voices = {k: {"seconds": s, "wav": f"{k}.wav"} for k, s in (("a", 2.0), ("b", 0.5), ("c", 3.0), ("d", 4.0))}
    cut = direct.beats(script, [{"id": f"p00{i}"} for i in (1, 2, 3)], voices, 5.5)
    assert [(b["panel"], b["lines"]) for b in cut] == [("p001", []), ("p002", ["a"]), ("p003", ["b", "c"]), ("p003", ["d"])]
    assert direct.people(cut[2], cut[:2], set(script["characters"])) == ["daren", "mr_barlow"]
    board = {"places": {"shop": {"look": "a herb shop", "panel": "p001"}}, "shots": [
        {"id": "s001", "panel": "p002", "on_screen": ["mr_barlow", "daren"], "place": "shop", "framing": "close-up of Mr. Barlow",
         "action": "mr_barlow lunges at Daren.", "camera": "push-in", "lines": ["a"], "lead": 1.5, "sounds": [{"sound": "slam", "when": 50}]}]}
    shot = direct.plan(make_config(Path("/tmp")), script, board, voices, profile, "none")["shots"][0]
    assert shot["lines"][0]["at"] == 1.5 and shot["sounds"] == ["slam"] and abs(shot["sounds_at"][0] - (1.5 + 2.0 + direct.TAIL) / 2) < 0.02
    shot["signs"] = ["Lantern Store"]
    drawn = lambda **k: [r["panel"] for r in direct.plan(make_config(Path("/tmp")), script, {**board, "shots": [{**board["shots"][0], **k}]},
                                                         voices, profile, "none")["shots"][0]["pictures"] if "panel" in r]
    assert drawn() == ["p001"] and drawn(people_in_panel=False) == ["p001", "p002"]     # a panel with actors in it is never shown to H3
    shot["pictures"] = [{"who": "mr_barlow", "file": "x"}, {"who": "daren", "file": "y"}, {"panel": "p001"}, {"panel": "p002"}]
    text = direct.prompt(shot, board["shots"][0], board["places"]["shop"], script["characters"], profile, "en")
    assert "<Subject 1> lunges at <Subject 2>." in text and "close-up of <Subject 1>" in text
    assert "<Subject 1> (S1), the middle-aged man" in text and "angry, shouting" in text and "<Subject 2>, the young man, only listens" in text and "Barlow" not in text
    assert "<Picture 3> shows the location" in text and "<Picture 4> is a drawing of this moment" in text
    assert 'reads "Lantern Store"; no other text' in text and "slam" in text
    graph = comfy.film_graph(text, 864, 480, shot["render_frames"], 8, 1, list("abcd"), speech="s.wav")
    assert graph["cond"]["inputs"]["ref_images.ref_image_3"] == ["picture3", 0] and graph["pin"]["inputs"]["positive"] == ["cond", 0]


def test_director_asks_online_and_then_its_backups(tmp_path, monkeypatch):
    config, asked = make_config(tmp_path), []
    config["director"].update(model="a/b", backups=["c/d"], wait_for_quota=False)
    question = [{"role": "system", "content": "Be exact."}, analyze.user_message("Where?", Image.new("RGB", (8, 8)))]
    system, message = analyze.claude_message(question)
    image = message["message"]["content"][0]["source"]
    assert system == "Be exact." and image["type"] == "base64" and image["media_type"].startswith("image/") and "," not in image["data"]
    monkeypatch.setattr(analyze, "ask_opencode", lambda model, m, s: asked.append(model) or {"by": model})
    assert analyze.Director(config, tmp_path / "l").ask(question, {}) == {"by": config["director"]["model"]}

    def down(*_):
        asked.append("down")
        raise ValueError("no quota")
    monkeypatch.setattr(analyze, "ask_opencode", down)
    reader = analyze.Director(config, tmp_path / "l")
    with pytest.raises(core.PipelineError):
        reader.ask(question, {})
    assert asked.count("down") == 3
    monkeypatch.setattr(analyze, "ask_agy", lambda model, m, s: {"by": model})
    config["director"]["model"] = "agy/gemini-4-neon-high"
    assert reader.ask(question, {}) == {"by": "agy/gemini-4-neon-high"}
    config["director"]["model"] = "a/b"
    config["director"]["wait_for_quota"] = True
    with pytest.raises(core.NoQuota):                       # better late than badly
        analyze.Director(config, tmp_path / "l").ask(question, {})


def test_marks_skip_faces_and_scenery(tmp_path, monkeypatch):
    picture = tmp_path / "p.png"
    Image.new("RGB", (100, 100), "white").save(picture)
    answer = {"heads": [[400, 100, 600, 400]], "marks": [[450, 200, 500, 250], [0, 0, 900, 900], [100, 100, 200, 150]]}
    monkeypatch.setattr(analyze.Director, "ask", lambda self, m, s: answer)
    assert analyze.marks(make_config(tmp_path), [picture], tmp_path, tmp_path / "l") == {picture: [[0.1, 0.1, 0.2, 0.15]]}


def test_mark_mask_follows_a_stroke_out_of_its_box():
    picture = np.full((200, 200, 3), 255, np.uint8)
    cv2.line(picture, (40, 50), (80, 50), (0, 0, 0), 2)         # the mark; its box covers the left half only
    cv2.line(picture, (55, 100), (55, 199), (0, 0, 0), 2)       # something long that is not part of it
    mask = pipeline.mark_mask(picture, [[0.2, 0.2, 0.31, 0.3]])
    assert mask[50, 78] and not mask[150, 55]


def test_faulty_shots_are_filmed_again_with_the_reviewers_note(tmp_path, monkeypatch):
    config, filmed, rounds = make_config(tmp_path), [], []
    config["animate"]["retakes"] = 2
    shot = {"id": "s001", "seed": 7, "plan": "x", "prompt": "He shouts. Camera: still. No text.", "pictures": [{"who": "rhea", "file": "k"}, {"panel": "p1"}]}
    good = {**shot, "id": "s002"}
    monkeypatch.setattr(render, "film_clip", lambda comfy, config, s, refs, cache: filmed.append(s) or (Path(f"{s['id']}-{s['seed']}.mp4"), None))
    scores = {"s001-7.mp4": 3, "s001-108.mp4": 5, "s001-209.mp4": 4, "s002-7.mp4": 8}

    def reviews(config, clips, cache):
        rounds.append(len(clips))
        return [{"score": scores[c.name], "problem": "p", "fix": "rhea keeps his hands down."} for c, _ in clips]
    monkeypatch.setattr(direct, "reviews", reviews)
    made = render.film_all(None, config, [(shot, []), (good, [])], tmp_path)
    assert made["s001"][0].name == "s001-108.mp4" and made["s002"][0].name == "s002-7.mp4"      # the best take, not the last one
    assert rounds == [2, 1, 1] and [s["seed"] for s in filmed if s["id"] == "s001"] == [7, 108, 209]
    assert filmed[2]["prompt"] == "He shouts. <Subject 1> keeps his hands down. Camera: still. No text."


def test_reviews_are_asked_four_at_a_time_and_kept(tmp_path, monkeypatch):
    config, asked = make_config(tmp_path), []
    clips = [tmp_path / f"c{i}.mp4" for i in range(5)]
    for c in clips:
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:r=24:d=1", str(c)], check=True)

    def online(config, messages, schema, model=None):
        assert [p["type"] for p in messages[1]["content"]].count("media") == schema["properties"]["reviews"]["minItems"]      # film, not stills
        asked.append(schema["properties"]["reviews"]["minItems"])
        return {"reviews": [{"score": 5, "problem": "p", "fix": "f"}] * asked[-1]}
    monkeypatch.setattr(analyze, "ask_online", online)
    work = [(c, {"render_frames": 24, "plan": "x"}) for c in clips]
    assert [r["score"] for r in direct.reviews(config, work, tmp_path)] == [5] * 5 == [r["score"] for r in direct.reviews(config, work, tmp_path)]
    assert sorted(asked) == [1, 4]          # side by side, in any order


@pytest.mark.parametrize("module", ["render", "plan", "plates", "direct", "comfy", "export", "analyze"])
def test_every_module_can_be_imported_first(module):
    subprocess.run([sys.executable, "-c", f"import animemaker.{module}"], check=True, cwd=Path(__file__).parents[1])


def test_work_makes_way_for_a_game(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    config["limits"]["yield_to"] = ["surely-no-such-game"]
    assert not core.playing(config)
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "my-test-game"]) as game:
        config["limits"]["yield_to"] = ["my-test-game"]
        try:
            assert core.playing(config)
            with pytest.raises(core.Busy):
                core.require_memory(config, "comfy")
            server = comfy.Comfy(config, tmp_path / "l")
            stopped = []
            monkeypatch.setattr(server, "start", lambda: None)
            monkeypatch.setattr(server, "stop", lambda: stopped.append(1))
            monkeypatch.setattr(comfy, "validate", lambda *_: None)
            monkeypatch.setattr(comfy.time, "sleep", lambda s: None)
            monkeypatch.setattr(comfy.urllib.request, "urlopen", lambda *a, **k: __import__("io").BytesIO(b'{"prompt_id": "1"}'))
            with pytest.raises(core.Busy):
                server.run({})
            assert stopped
        finally:
            game.kill()


def test_run_continues_by_itself_after_the_game(tmp_path, monkeypatch):
    book, tries = tmp_path / "Comic 1.cbz", []
    with zipfile.ZipFile(book, "w") as z:
        z.writestr("Comic Ch.1/01.png", cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes())

    def work(run, source, until):
        tries.append(run.force)
        if len(tries) == 1:
            raise core.Busy("A game was started")
        return tmp_path
    monkeypatch.setattr(cli, "execute", work)
    monkeypatch.setattr(cli, "wait_until_free", lambda config: tries.append("waited"))
    monkeypatch.setattr(cli, "Config", lambda file: make_config(tmp_path))
    assert cli.main(["run", "1", "--source", str(book), "--redo", "plan"]) == 0
    assert tries == [frozenset({"plan"}), "waited", frozenset()]
    tries.clear()
    assert cli.main(["run", "1", "--source", str(book), "--no-wait"]) == 1


def test_shots_are_filmed_from_plates_that_pass_the_check(tmp_path, monkeypatch):
    config, drawn = make_config(tmp_path), []
    config["director"]["model"] = "sonnet"
    run = Run(config, "t", 1)
    files = {k: tmp_path / f"{k}.png" for k in ("calm", "pointing", "shop", "attic")}
    for i, f in enumerate(files.values()):
        Image.new("RGB", (8, 8), (i, 0, 0)).save(f)
    shots = {"shots": [{"mode": "film", "pictures": [{"who": "a", "file": str(files["calm"])}, {"who": "b", "file": str(files["pointing"])},
                                                     {"panel": "p1"}, {"panel": "p2"}]}]}
    media = {"p1": {"clean": files["shop"]}, "p2": {"clean": files["attic"]}}
    board = {"places": {"shop": {"look": "a shop", "panel": "p1"}, "attic": {"look": "an attic", "panel": "p2"}}}

    def draw(self, graph):
        drawn.append(graph)
        out = tmp_path / f"frame{len(drawn)}.png"
        Image.new("RGB", (8, 8), (0, len(drawn), 0)).save(out)
        return [out]
    monkeypatch.setattr(comfy.Comfy, "run", draw)
    monkeypatch.setattr(comfy, "BASE", tmp_path / "base")
    asked = {files["calm"]: False, files["pointing"]: True}
    monkeypatch.setattr(plates, "yes", lambda c, question, pictures, cache: asked[pictures[0]] if question == plates.POSED else Image.open(pictures[0]).getpixel((0, 0))[0] != 3)
    out = plates.prepare(config, run, shots, board, {"a": {"look": "tall"}, "b": {"look": "short"}}, media, {}, tmp_path / "l")
    assert files["calm"] not in out                         # already a good reference
    assert out[files["pointing"]].name.startswith("plate-") and out[files["shop"]].name.startswith("plate-")
    assert out[files["attic"]].name.startswith("lit-") and len(drawn) == 4        # tried twice, then kept the original


def test_neighbouring_shots_become_one_take_with_cuts(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    config["animate"]["joined_frames"] = 226
    profile = series.load("example")
    cast = series.cast(profile)
    line = lambda i, who: {"id": i, "speaker": who, "type": "dialogue", "text": f"Line {i}", "emotion": "angry"}
    script = {"characters": cast, "panels": [{"id": f"p00{i}", "lines": [line(k, w)], "mood": "tense", "ambience": "", "sounds": []}
                                             for i, k, w in ((1, "a", "daren"), (2, "b", "mr_barlow"), (3, "c", "daren"), (4, "d", "daren"))]}
    voices = {k: {"seconds": 3.0, "wav": f"{k}.wav"} for k in "abcd"}
    staged = lambda i, k, place: {"id": f"s00{i}", "panel": f"p00{i}", "on_screen": ["daren", "mr_barlow"], "place": place, "framing": "wide",
                                  "action": f"action {k}", "camera": "still", "opening": f"opening {k}", "lines": [k]}
    board = {"places": {"shop": {"look": "a shop", "panel": "p009"}, "street": {"look": "a street", "panel": "p008"}},
             "shots": [staged(1, "a", "shop"), staged(2, "b", "shop"), staged(3, "c", "shop"), staged(4, "d", "street")]}
    made = direct.plan(config, script, board, voices, profile, "none")
    assert [t["shots"] for t in made["takes"]] == [["s001", "s002"]]          # a third shot would be too long, the street is elsewhere
    take, second = made["takes"][0], made["shots"][1]
    begin = second["start_frame"] / made["fps"]
    assert [l["at"] for l in take["lines"]] == [0.45, round(begin + 0.45, 3)] and take["render_frames"] >= sum(s["frames"] for s in made["shots"][:2])
    assert f"[Shot 2] At 00:0{begin:.3f}, hard cut" in take["prompt"] and take["prompt"].count("The background is fully painted") == 1
    config["animate"]["joined_frames"] = 0
    assert "takes" not in direct.plan(config, script, board, voices, profile, "none")

    # H3 was asked to cut after 40 frames and cut after 46: the wrong picture may not flash, and the timing stays.
    whole = tmp_path / "whole.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=64x64:r=24:d=1.9", "-f", "lavfi", "-i", "color=blue:s=64x64:r=24:d=2", "-filter_complex",
                    "[0][1]concat=n=2:v=1", str(whole)], check=True)
    parts = [list(render.decode(p, (64, 64))) for p in render.parts_of(whole, [40, 30], (64, 64), tmp_path)]
    assert [len(p) for p in parts] == [40, 30] and all(f[32, 32, 2] > 200 for f in parts[0]) and all(f[32, 32, 0] > 200 for f in parts[1])
    assert render.real_cuts(whole, (64, 64), [40]) == [46]


def test_desmear_graph_is_connected():
    graph = comfy.film_graph("x", 864, 480, 124, 4, 7, ["a"], speech="s.wav", film_model="m", film_lora="l", film_vae="v", desmear=True)
    links = [(k, v[0]) for k, node in graph.items() for v in node["inputs"].values() if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int)]
    assert all(target in graph for _, target in links)
    assert graph["unet"]["inputs"]["unet_name"] == "m" and graph["fast"]["inputs"]["lora_name"] == "l" and graph["vae"]["inputs"]["vae_name"] == "v"
    assert graph["save"]["inputs"]["images"] == ["decode", 0] and graph["decode"]["class_type"] == "MiniMaxH3TemporalVAEDecode"


def test_answers_are_checked_against_the_schema():
    schema = {"type": "object", "properties": {"n": {"type": "integer"}, "l": {"type": "array", "items": {"type": "string"}, "maxItems": 2}},
              "required": ["n", "l"]}
    assert analyze.missing({"n": 1, "l": ["a"]}, schema) is None
    for wrong in ({"n": 1}, {"n": True, "l": []}, {"n": 1, "l": [2]}, {"n": 1, "l": ["a"] * 3}, []):
        assert analyze.missing(wrong, schema)


def test_black_shade_is_cut_off_a_place():
    grey = np.full((300, 600, 3), 200, np.uint8)
    grey[:30, :150] = 10                                    # a dark corner, as comics lay over a panel
    cut = plates.without_shade(Image.fromarray(grey))
    assert 260 <= cut.height <= 270 and cut.width == 600 and np.asarray(cut).min() == 200
    assert plates.without_shade(Image.fromarray(np.full((300, 600, 3), 200, np.uint8))).size == (600, 300)


def test_props_stay_and_signs_get_a_card(tmp_path):
    config = make_config(tmp_path)
    config["animate"]["joined_frames"] = 0
    profile = series.load("example")
    panel = lambda i, *lines: {"id": i, "lines": list(lines), "mood": "tense", "ambience": "", "sounds": []}
    script = {"characters": series.cast(profile), "panels": [panel("p001", {"id": "x", "type": "sign", "text": "Old Inn"}), panel("p002"), panel("p003")]}
    staged = lambda i, people: {"id": f"s00{i}", "panel": f"p00{i}", "on_screen": [], "place": "inn", "framing": "wide", "action": "a", "camera": "still",
                                "lines": [], "people_in_panel": people}
    board = {"places": {"inn": {"look": "an inn", "panel": "p009"}}, "shots": [staged(1, False), staged(2, False), staged(3, True)]}
    first, second, third = direct.plan(config, script, board, {}, profile, "none")["shots"]
    assert first["pictures"][0] == {"panel": "p009"} and first["pictures"][1]["sign"] == "Old Inn" and Path(first["pictures"][1]["file"]).exists()
    assert "the exact spelling" in first["prompt"] and "has to read" in first["plan"]
    prop = {"panel": "p002", "prop": True}
    assert second["pictures"] == third["pictures"] == [{"panel": "p009"}, prop] and "an object of this scene" in third["prompt"]


def test_proofreading_corrects_speakers_and_adds_people(tmp_path, monkeypatch):
    config, seen = make_config(tmp_path), []
    line = lambda i, who, text: {"id": i, "type": "dialogue", "speaker": who, "text": text, "emotion": "neutral", "delivery": "", "pace": "normal", "intensity": 3}
    pages = [{"id": f"p{n:03}", "description": "x", "characters": [], "lines": [line(f"p{n:03}t1", "rhea", "Hey!"), line(f"p{n:03}t2", "rhea", "Yes?")]} for n in range(1, 11)]

    class Fake:
        def __init__(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def ask(self, messages, schema):
            ids = [p["id"] for p in pages[len(seen) * 8:len(seen) * 8 + 8]]
            seen.append(ids)
            return {"new_people": [{"id": "Townsman", "name": "Townsman", "gender": "male", "age": "adult", "look": "a hat"}],
                    "panels": [{"id": i, "characters": ["townsman", "nobody"], "description": "A man waves.", "lines": [
                        {**line(f"{i}t1", "townsman", "Hey!"), "emotion": "angry"}]} for i in ids]}
    monkeypatch.setattr(analyze, "Director", Fake)
    profile = series.load("example")
    cast, views = series.cast(profile), {p["id"]: Image.new("RGB", (8, 8)) for p in pages}
    analyze.proofread(config, pages, cast, profile, views, None, tmp_path, tmp_path / "log")
    assert [len(s) for s in seen] == [8, 2] and "townsman" in cast
    assert all(p["lines"][0]["speaker"] == "townsman" and p["lines"][0]["emotion"] == "angry" and p["characters"] == ["townsman"] for p in pages)
    assert all(p["lines"][1]["speaker"] == "rhea" for p in pages)                  # left out of the answer: the draft stays
    analyze.proofread(config, pages[:0], cast, profile, views, None, tmp_path, tmp_path / "log")


def test_an_effect_is_heard_once():
    rate, rng = audio.RATE, np.random.default_rng(1)
    clip = rng.normal(0, 0.0005, (5 * rate, 2)).astype(np.float32)
    for at, force in ((0.5, 0.2), (2.0, 0.4), (3.5, 0.2)):          # the model repeats a thud three times
        n = int(0.4 * rate)
        clip[int(at * rate):int(at * rate) + n] += (rng.normal(0, force, (n, 2)) * np.exp(-np.linspace(0, 6, n))[:, None]).astype(np.float32)
    once = audio.one_event(clip)
    assert 0.15 < len(once) / rate < 0.7 and np.abs(once).max() == pytest.approx(np.abs(clip).max(), rel=0.05)
    steady = rng.normal(0, 0.1, (5 * rate, 2)).astype(np.float32)
    assert len(audio.one_event(steady)) / rate < 2.2


def test_scene_notes_cover_the_panels_and_what_follows():
    scene = lambda a, b, story: {"first": a, "last": b, "story": story, "feeling": "dread", "power": "x over y", "leads_to": "z",
                                 "people": [{"who": "y", "wants": "peace", "feels": "shame", "bearing": "shoulders drawn in", "never": "a glare"}]}
    scenes = [scene("p001", "p018", "A dream."), scene("p019", "p032", "A quarrel."), scene("p033", "p040", "A kindness."), scene("p041", "p050", "A legend.")]
    notes = direct.scene_notes(scenes, ["p020", "p024"])
    assert "A quarrel." in notes and "shoulders drawn in" in notes and "The scene after it: A kindness." in notes
    assert "A dream." not in notes and "A legend." not in notes
    assert direct.scene_notes([], ["p001"]) == ""


def test_staging_reads_the_chapter_first_and_is_checked_on_paper(tmp_path, monkeypatch):
    config, asked = make_config(tmp_path), []
    config["director"]["model"] = "sonnet"
    shot = {"power": "a bears down on b", "opening": "a stands", "framing": "close-up", "action": "a waits.", "camera": "still", "place": "Hall",
            "place_look": "a hall", "place_sound": "", "sounds": [], "people_in_panel": True, "costumes": [], "objects": [], "black_before": 0.6, "layer": "nightmare", "seconds": 1.2, "lead": 0.5,
            "reaction": {"who": "b", "framing": "close-up of b", "action": "b flinches.", "seconds": 2}}

    class Fake:
        local = False
        def __init__(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def ask(self, messages, schema):
            system, words = messages[0]["content"], messages[1]["content"][-1]["text"]
            asked.append((system[:40], words))
            if "scenes" in schema["properties"]:
                return {"objects": [{"what": "a letter", "panel": "3"}], "empty": ["1"], "scenes": [{"first": "p001", "last": "p003", "story": "S", "feeling": "F", "power": "P", "leads_to": "L",
                                    "layer": "nightmare",
                                    "people": [{"who": "b", "looks": "a guess", "wants": "w", "feels": "f", "bearing": "b", "never": "n"}]}]}
            return {"shots": [{**shot, "action": "a corrected." if "supervising" in system else "a drafted."}] * schema["properties"]["shots"]["minItems"]}
    monkeypatch.setattr(analyze, "Director", Fake)
    monkeypatch.setattr(direct, "wardrobe", lambda *a: {"b": ("a red coat", "p002")})
    monkeypatch.setattr(direct, "best_view", lambda *a: None)
    Image.new("RGB", (100, 300), "white").save(tmp_path / "strip.png")
    panels = [{"id": f"p00{i}", "box": [0, i * 90 - 90, 100, i * 90]} for i in (1, 2, 3)]
    page = lambda i: {"id": i, "kind": "story", "lines": [], "characters": [], "description": "d", "motion": "", "mood": "calm"}
    whole = {"characters": {"b": {"name": "B", "look": "a boy"}}, "panels": [page("p001"), page("p002"), page("p003")]}
    part = {**whole, "panels": whole["panels"][1:2]}
    board = direct.storyboard(config, tmp_path / "strip.png", part, panels[1:2], {}, tmp_path, tmp_path / "log", panels, whole)
    assert len(asked) == 3 and "p003" in asked[0][1] and "Your notes on this part" in asked[1][1] and "a drafted." in asked[2][1]
    assert board["shots"][1]["action"] == "a corrected." and board["shots"][1]["power"].startswith("a bears")
    assert [x["id"] for x in board["shots"]] == ["s001k", "s001", "s001r"] and [x["seconds"] for x in board["shots"]] == [0.6, 1.2, 2]
    assert board["shots"][0]["still"] == "black" and board["shots"][2]["on_screen"] == ["b"] and board["shots"][1]["costumes"]["b"] == "a red coat"
    assert board["models"] == {"b: a red coat": "p002"} and "p003: a letter" in asked[1][1]


def test_antigravity_gets_the_pictures_as_files(monkeypatch):
    seen = {}

    def run(args, cwd, **_):
        seen.update(args=args, files=sorted(p.name for p in Path(cwd).iterdir()))
        return subprocess.CompletedProcess(args, 0, json.dumps({"status": "SUCCESS", "structured_output": {"ok": True}}), "")
    monkeypatch.setattr(analyze.subprocess, "run", run)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    ask = [{"role": "system", "content": "Be exact."}, analyze.user_message("Where?", Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8)))]
    assert analyze.ask_agy("agy/gemini-4-neon-high", ask, schema) == {"ok": True}
    assert "gemini-4-neon-high" in seen["args"] and "--sandbox" in seen["args"] and seen["files"] == ["picture1.png", "picture2.png", "schema.json"]
    assert "Picture 2: @picture2.png" in seen["args"][-1] and "Be exact." in seen["args"][-1]
    monkeypatch.setattr(analyze.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, json.dumps({"status": "ERROR", "error": "quota reached"}), ""))
    with pytest.raises(ValueError, match="quota"):
        analyze.ask_agy("agy/x", ask, schema)


def test_music_that_ends_early_is_repeated():
    rate = audio.RATE
    piece = np.random.default_rng(2).normal(0, 0.1, (30 * rate, 2)).astype(np.float32)
    piece[20 * rate:] *= 0.0005
    assert len(audio.without_end(piece)) / rate == 20
    whole = audio.loop(audio.without_end(piece), 30 * rate, 3.0)
    assert np.abs(whole[26 * rate:]).max() > 0.1


def test_people_without_a_portrait_are_described_with_their_gender():
    assert direct.described({"look": "tall knight, short silver hair, red eyes", "gender": "female"}) == "the woman who is a tall knight, short silver hair"
    assert direct.described({"look": "young woman, wavy hair, an apron", "gender": "female"}) == "the young woman, wavy hair"


def test_a_lasting_sound_runs_on_over_the_cuts():
    breath = {"sounds": ["breath"], "sounds_at": [0.0], "sounds_loud": ["medium"], "sounds_last": [True], "sounds_human": [None]}
    shot = lambda a, n, **k: {"start_frame": a, "frames": n, **breath, **k}
    slap = {"sounds": ["slap"], "sounds_at": [0.5], "sounds_loud": ["loud"], "sounds_last": [False], "sounds_human": [None]}
    cry = {"sounds": ["a scream"], "sounds_at": [0.2], "sounds_loud": ["faint"], "sounds_last": [False], "sounds_human": [["scream", "rhea"]]}
    heard = audio.effects({"fps": 24, "shots": [shot(0, 24), shot(24, 48), shot(72, 24, **slap), shot(96, 24), shot(120, 24, **cry)]})
    assert [(h[0], h[1], h[2]) for h in heard] == [("breath", 0.0, 3.0), ("slap", 3.5, 0.0), ("breath", 4.0, 1.0), ("a scream", 5.2, 0.0)]
    assert heard[-1][4] == ["scream", "rhea"]
    assert len(audio.effects({"fps": 24, "shots": [shot(0, 24, **cry), shot(24, 48, **cry), shot(120, 24, **cry)]})) == 2


def test_cries_without_words_are_not_read_aloud():
    line = lambda text, emotion="afraid": {"text": text, "emotion": emotion}
    assert voice.wordless(line("Ahhhhhh")) == "scream" and voice.wordless(line("AAAAAHH!!", "angry")) == "yell" and voice.wordless(line("Arghh", "sad")) == "pain"
    assert not any(voice.wordless(line(t)) for t in ("Ah, you came.", "No!", "Oh, Mr. Barlow!", "Again...", "Haha", "What?!"))


def test_dreams_are_drained_but_blood_stays_red():
    frame = np.zeros((90, 160, 3), np.uint8)
    frame[:, :80], frame[:, 80:] = (200, 90, 40), (20, 20, 220)
    dream = next(render.graded(iter([frame]), "nightmare", 0.0, 24)).astype(int)
    left, right = dream[45, 60], dream[45, 100]
    assert left.max() - left.min() < 25 and right[2] > 2.5 * right[:2].max() and dream[2, 2].max() < left.max()
    memory = next(render.graded(iter([frame]), "memory", 0.0, 24))
    assert memory[2, 2].min() > 190 and next(render.graded(iter([frame]), "real", 0.0, 24)) is frame


def test_black_gaps_do_not_split_a_take(tmp_path):
    config = make_config(tmp_path)
    config["animate"]["joined_frames"] = 243
    script = {"characters": series.cast(series.load("example")), "panels": [{"id": "p001", "lines": [], "mood": "tense", "ambience": "", "sounds": []}]}
    shot = lambda i, sec: {"id": i, "panel": "p001", "place": "wood", "layer": "nightmare", "on_screen": [], "costumes": {}, "framing": "wide", "action": "a", "camera": "c",
                           "sounds": [], "people_in_panel": False, "lines": [], "seconds": sec}
    gap = {"id": "s2k", "panel": "p001", "place": "wood", "layer": "nightmare", "costumes": {}, "still": "black", "seconds": 0.5, "sounds": []}
    plan = direct.plan(config, script, {"places": {"wood": {"look": "a wood", "sound": "", "panel": "p001"}}, "shots": [shot("s1", 1.0), gap, shot("s2", 0.75)]},
                       {}, series.load("example"), "none")
    take = plan["takes"][0]
    assert take["shots"] == ["s1", "s2"] and "00:01.000, hard cut" in take["prompt"] and take["prompt"].count("This is a nightmare") == 2
    assert [s["start_frame"] for s in plan["shots"]] == [0, 24, 36] and plan["shots"][1]["mode"] == "still"


def test_the_critic_sends_a_scene_back_and_the_best_cut_is_kept(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    run = Run(config, "t", 1)
    run.dir.mkdir(parents=True)
    chapter = run.dir.parent
    Image.new("RGB", (100, 300), "white").save(chapter / "strip.png")
    run.cache.mkdir(parents=True, exist_ok=True)
    film, scores, again = run.dir / "t.mp4", iter([3, 5, 4]), []
    shots = {"fps": 24, "shots": [{"id": "s001", "lines": [{"id": "x"}]}]}
    monkeypatch.setattr(critic, "watch", lambda *a: {"score": next(scores), "summary": "", "problems": [
        {"shot": "s001", "kind": "voice", "what": "flat", "fix": "louder"}, {"shot": "s001", "kind": "music", "what": "silly", "fix": "dark"}]})
    monkeypatch.setattr(direct, "restage", lambda config, board, *a: board)

    def once_more(run_, source, until="export", screening=0):
        film.write_text(f"cut {screening}")
        again.append(core.read_json(run.dir / "sent-back.json"))
        return pipeline.screened(run, source, film, shots, {}, {}, [{"box": [0, 0, 100, 300]}], chapter, json.loads(json.dumps(again[-1])), run.dir / "sent-back.json", screening, 2)
    monkeypatch.setattr(pipeline, "execute", once_more)
    film.write_text("cut 0")
    assert pipeline.screened(run, tmp_path, film, shots, {}, {}, [{"box": [0, 0, 100, 300]}], chapter, {}, run.dir / "sent-back.json", 0, 2) == film
    assert again == [{"voice": {"x": 1}, "music": 1}, {"voice": {"x": 2}, "music": 2}] and film.read_text() == "cut 1"


def test_the_director_repairs_only_what_was_criticised(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    old = lambda i, **k: {"id": i, "panel": "p001", "place": "hall", "layer": "real", "on_screen": ["daren"], "costumes": {"daren": "a coat"}, "framing": f"old {i}", "action": "a",
                          "camera": "c", "sounds": [], "people_in_panel": True, "lines": [], "seconds": 2, **k}
    board = {"places": {"hall": {"look": "a hall", "sound": "", "panel": "p001"}}, "shots": [old("s001", lines=["x"]), old("s002"), old("s003")]}
    new = {"power": "p", "opening": "o", "framing": "daren close", "action": "a", "camera": "c", "place": "hall", "place_look": "l", "place_sound": "s", "sounds": [],
           "people_in_panel": True, "costumes": [], "objects": [], "black_before": 0, "layer": "real", "seconds": 1, "lead": 0.5, "reaction": None}
    monkeypatch.setattr(analyze, "ask_online", lambda *a: {"changed": [{**new, "id": "s001"}, {**new, "id": "s002b"}, {**new, "id": "s099"}], "removed": ["s001", "s003"]})
    script = {"characters": series.cast(series.load("example")), "panels": [{"id": "p001", "lines": [{"id": "x", "speaker": "daren"}]}]}
    verdict = {"score": 3, "summary": "", "problems": [{"shot": "s001", "kind": "acting", "what": "w", "fix": "f"}]}
    made = direct.restage(config, board, verdict, script, Image.new("RGB", (8, 8)), tmp_path)["shots"]
    assert [(s["id"], s["framing"]) for s in made] == [("s001", "daren close"), ("s002", "old s002"), ("s002b", "daren close")]
    assert made[0]["lines"] == ["x"] and made[2]["lines"] == [] and made[0]["costumes"] == {"daren": "a coat"}
    only_music = {**verdict, "problems": [{"shot": "s001", "kind": "music", "what": "w", "fix": "f"}]}
    assert direct.restage(config, board, only_music, script, Image.new("RGB", (8, 8)), tmp_path) is board


def test_a_voice_from_outside_the_picture_has_a_room_around_it():
    click = np.zeros((audio.RATE, 2), np.float32)
    click[100:200] = 0.8
    far = audio.from_afar(click)
    assert len(far) == audio.RATE * 3 // 2 and np.abs(far[audio.RATE * 30 // 1000:audio.RATE * 100 // 1000]).max() > 0.1 and np.abs(far[-100:]).max() < 0.01


def test_sounds_move_to_the_moment_they_are_seen(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    clip = tmp_path / "part.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:r=24:d=1", str(clip)], check=True)
    asked = []
    monkeypatch.setattr(analyze, "ask_online", lambda c, m, s, model=None: asked.append(m[1]["content"][0]["text"]) or {"recordings": [{"seconds": [0.8, -1]}]})
    work = [(clip, ["a thud", "a creak"]), (clip, [])]
    assert critic.moments(config, work, tmp_path) == [[0.8, -1], []] == critic.moments(config, work, tmp_path) and len(asked) == 1 and "2. a creak" in asked[0]


def test_waking_up_belongs_to_the_scene_after_the_dream():
    scenes = [{"first": "p001", "last": "p006", "layer": "nightmare"}, {"first": "p007", "last": "p009", "layer": "real"}]
    assert direct.scene_of(scenes, "p006", "real") is scenes[1] and direct.scene_of(scenes, "p006", "nightmare") is scenes[0] is direct.scene_of(scenes, "p003")


def staged_plan(tmp_path, lines, **shot):
    config = make_config(tmp_path)
    config["animate"].update(joined_frames=0, plates=True)
    profile = series.load("example")
    script = {"characters": series.cast(profile), "panels": [{"id": "p041", "lines": lines, "mood": "epic", "ambience": "", "sounds": []}]}
    voices = {l["id"]: {"seconds": 2.0, "wav": f"{l['id']}.wav"} for l in lines}
    board = {"places": {"hall": {"look": "a hall", "sound": "", "panel": "p067"}}, "models": {"daren: a boy in rags": "p089"}, "shots": [{
        "id": "s001", "panel": "p041", "place": "hall", "layer": "real", "on_screen": ["daren"], "costumes": {}, "framing": "daren close", "action": "daren looks up.", "camera": "c",
        "opening": "o", "sounds": [], "people_in_panel": True, "lines": [l["id"] for l in lines], **shot}]}
    return direct.plan(config, script, board, voices, profile, "example")


def line(who, kind, text="My home."):
    return {"id": "x", "speaker": who, "type": kind, "text": text, "emotion": "calm", "intensity": 2, "pace": "slow"}


def test_thoughts_never_move_lips(tmp_path):
    thought = staged_plan(tmp_path, [line("daren", "thought")])["shots"][0]
    assert thought["speech"] == "off" and "My home." not in thought["prompt"] and "All lips stay closed" in thought["prompt"] and thought["lines"][0]["text"] == "My home."
    aloud = staged_plan(tmp_path, [line("daren", "dialogue")])["shots"][0]
    assert aloud["speech"] == "synced" and "<d>[English] My home.</d>" in aloud["prompt"]
    outside = staged_plan(tmp_path, [line("millie", "dialogue")])["shots"][0]
    assert outside["speech"] == "off" and outside["lines"][0]["away"]


def test_a_legend_is_a_painting_that_comes_to_life(tmp_path):
    shot = staged_plan(tmp_path, [line("daren", "thought")], layer="legend")["shots"][0]
    assert shot["pictures"] == [{"panel": "p041", "painting": True}] and "comes to life" in shot["prompt"] and "This is a legend" in shot["prompt"]


def test_people_are_drawn_as_the_scene_shows_them_before_filming(tmp_path, monkeypatch):
    (tmp_path / "faces").mkdir()
    Image.new("RGB", (8, 8), "white").save(tmp_path / "faces" / "daren.png")
    monkeypatch.setattr(series, "portrait_dir", lambda slug: tmp_path / "faces")
    made = staged_plan(tmp_path, [], costumes={"daren": "a boy in rags"}, seconds=2, objects=["p071"])
    design = made["designs"][0]
    assert design["looks"] == "a boy in rags" and design["panel"] == "p089" and design["portrait"].endswith("daren.png")
    assert made["shots"][0]["pictures"][0] == {"who": "daren", "file": design["file"], "design": True} and {"panel": "p071", "prop": True} in made["shots"][0]["pictures"]
    drawn, verdicts, page = [], iter([False, True]), tmp_path / "p089.png"
    Image.new("RGB", (8, 8), "white").save(page)

    class Fake:
        def __init__(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def run(self, graph):
            drawn.append(graph)
            f = tmp_path / f"frame{len(drawn)}.png"
            Image.new("RGB", (8, 8), (len(drawn), 0, 0)).save(f)
            return [f]
    monkeypatch.setattr(plates, "Comfy", Fake)
    monkeypatch.setattr(plates, "upload", lambda f, name: name)
    monkeypatch.setattr(plates, "yes", lambda *a: next(verdicts))
    run = Run(make_config(tmp_path), "t", 1)
    run.cache.mkdir(parents=True, exist_ok=True)
    plates.designs(run.config, run, made, {"p089": {"clean": page}}, tmp_path / "log")
    assert len(drawn) == 2 and Image.open(design["file"]).getpixel((0, 0)) == (2, 0, 0)
    plates.designs(run.config, run, made, {"p089": {"clean": page}}, tmp_path / "log")
    assert len(drawn) == 2                                  # once for all scenes with these clothes


def test_thoughts_are_subtitled_in_italics():
    assert export.spoken({"type": "thought"}, "Evim.") == "<i>Evim.</i>" and export.spoken({"type": "dialogue"}, "Evet.") == "Evet."


def test_empty_strips_are_not_filmed_but_their_words_are_kept():
    line_ = lambda i: {"id": i, "speaker": "daren", "type": "thought", "text": "Long ago..."}
    page = lambda i, *l: {"id": i, "kind": "story", "characters": [], "lines": list(l)}
    script = {"characters": {}, "panels": [page("p1"), page("p2", line_("a")), page("p3", line_("b")), page("p4")]}
    chosen = direct.without_picture([{"id": f"p{i}"} for i in (1, 2, 3, 4)], ["p1", "p2", "p4"], script)
    cut = direct.beats(script, chosen, {k: {"seconds": 2.0} for k in "ab"}, 6)
    assert [(b["panel"], b["lines"]) for b in cut] == [("p3", ["a", "b"])]
    assert direct.without_picture([{"id": "p1"}], ["p1"], script) == [{"id": "p1"}]


def test_a_bang_is_heard_before_the_cut():
    bang = {"start_frame": 48, "frames": 48, "sounds": ["a door bang"], "sounds_at": [-0.2], "sounds_loud": ["loud"], "sounds_last": [False], "sounds_human": [None]}
    assert audio.effects({"fps": 24, "shots": [bang]})[0][1] == pytest.approx(1.8)


def test_a_flat_shout_fails_even_if_it_sounds_nice():
    heard = {"kind": "voice", "what": "", "sex": "woman", "age": "adult", "feeling": "tense", "energy": 4, "natural": 8, "faults": ""}
    shout, her = {"emotion": "tense", "intensity": 4}, {"gender": "female"}
    assert critic.judge_voice(heard, shout, her, 1.6)["score"] == 8 and critic.judge_voice(heard, shout, her, 1.12)["score"] < voice.GOOD > critic.judge_voice(heard, shout, her, 1.05)["score"]
    assert critic.judge_voice({**heard, "energy": 3, "feeling": "calm"}, shout, her, None)["score"] < voice.GOOD
    assert critic.judge_voice({**heard, "sex": "man"}, shout, her, 1.6)["score"] == 2 and critic.judge_voice(None, shout, her, 1.0)["score"] == 10
    assert critic.judge_voice({**heard, "energy": 2, "feeling": "calm"}, {"emotion": "calm", "intensity": 2}, her, 1.0)["score"] == 8


def test_pitch_is_measured(tmp_path):
    t = np.arange(audio.RATE * 2) / audio.RATE
    for hz in (170, 290):
        audio.save(tmp_path / f"{hz}.wav", (0.4 * np.sin(2 * np.pi * hz * t) + 0.2 * np.sin(4 * np.pi * hz * t))[:, None].repeat(2, 1).astype(np.float32))
        assert voice.pitch(tmp_path / f"{hz}.wav") == pytest.approx(hz, rel=0.03)


def test_a_chapter_is_split_into_scenes_that_can_be_judged():
    starts = [1, 7, 10, 12, 16, 34, 41, 53, 61, 79, 89, 91]
    scenes = [{"first": f"p{a:03d}"} for a in starts]
    assert whole_chapter.parts(scenes, 96) == [(1, 9), (10, 15), (16, 33), (34, 40), (41, 52), (53, 60), (61, 78), (79, 88), (89, 96)]
    assert whole_chapter.parts([], 5) == [(1, 5)] and whole_chapter.parts([{"first": "p001"}, {"first": "p010"}], 12) == [(1, 12)]


def test_a_chapter_is_staged_and_filmed_side_by_side_and_survives_a_broken_scene(tmp_path, monkeypatch):
    config, done = make_config(tmp_path), []
    chapter = Run(config, "t", 1).chapter
    chapter.mkdir(parents=True)
    Image.new("RGB", (10, 10)).save(chapter / "strip.png")
    core.write_json(chapter / "panels.json", [{"id": f"p{i:03d}"} for i in range(1, 25)])
    tries = {}

    def execute(run, source, until="export"):
        if until == "voice":
            run.dir.mkdir(parents=True, exist_ok=True)
            core.write_json(run.dir / "script.json", {})
            return run.dir
        if until == "export":
            tries[run.selection] = tries.get(run.selection, 0) + 1
            if run.selection == (9, 16):
                raise PipelineError("broken for good")
            if run.selection == (1, 8) and tries[run.selection] == 1:
                raise core.Busy("Not enough free memory. x")
        done.append((run.selection, until))
        return tmp_path / f"{run.selection[0]}.mp4"
    monkeypatch.setattr(whole_chapter, "execute", execute)
    monkeypatch.setattr(whole_chapter.time, "sleep", lambda s: None)
    monkeypatch.setattr(whole_chapter, "playing", lambda c: False)
    monkeypatch.setattr(direct, "treatment", lambda *a: {"scenes": [{"first": "p001"}, {"first": "p009"}, {"first": "p017"}]})
    monkeypatch.setattr(whole_chapter, "join", lambda config, run, films: films)
    assert whole_chapter.produce(config, "t", 1, tmp_path) == [tmp_path / "1.mp4", tmp_path / "17.mp4"]
    assert tries == {(1, 8): 2, (9, 16): 3, (17, 24): 1} and all(done.index((p, "guides")) < done.index((p, "export")) for p in ((1, 8), (17, 24)))


def test_an_empty_quota_goes_to_the_backup_and_does_not_stop_the_film(monkeypatch):
    asked = []

    def empty(model, *a):
        asked.append(model)
        raise ValueError("Individual quota reached. Resets in 52m34s.")
    monkeypatch.setattr(analyze, "_empty", {})
    monkeypatch.setattr(analyze, "ask_agy", empty)
    monkeypatch.setattr(analyze, "ask_claude", lambda *a: {"ok": True})
    c = {"director": {"model": "agy/x", "backups": ["sonnet"], "wait_for_quota": True, "wait_for_critic": False}}
    look, hear = [{"role": "user", "content": [{"type": k, "text": "?"}]} for k in ("text", "media")]
    assert analyze.ask_online(c, [look], {}) == {"ok": True} and asked == ["agy/x"]
    with pytest.raises(ValueError):
        analyze.ask_online(c, [hear], {})
    c["director"]["wait_for_critic"] = True
    with pytest.raises(core.NoQuota):
        analyze.ask_online(c, [hear], {})
    assert asked == ["agy/x"]


def test_somebody_seen_from_behind_still_has_a_face():
    seen = direct.with_face("Woman with short hair, face hidden, wearing a tunic")
    assert seen == "Woman with short hair, wearing a tunic, a clearly drawn face with both eyes, nose and mouth"
    assert "hidden" not in direct.with_face("Woman with layered bangs, upper face and eyes hidden in shadow beneath her bangs, wearing a gown")
    for covered in ("hair and face completely hidden under a loose hood", "A man, his face hidden and featureless", "A man with grey eyes"):
        assert direct.with_face(covered) == covered


def test_work_stops_before_the_desktop_is_killed(monkeypatch):
    state = {"MemTotal": 16.0, "MemAvailable": 2.0, "SwapTotal": 16.0, "SwapFree": 2.5}
    monkeypatch.setattr(core, "memory_gb", state.get)
    assert core.crowded()
    state["SwapFree"] = 8.0
    assert not core.crowded()
    state |= {"SwapFree": 1.0, "MemAvailable": 6.0}
    assert not core.crowded()
    monkeypatch.setattr(core, "playing", lambda c: False)
    monkeypatch.setattr(core, "free_vram_gb", lambda: 8.0)
    with pytest.raises(core.Busy, match="swap"):
        core.require_memory({"limits": {"comfy_ram_gb": 4, "comfy_vram_gb": 5, "comfy_swap_gb": 6}}, "comfy")


def test_questions_run_side_by_side_but_never_too_many(monkeypatch):
    import threading, time
    now, most, lock = [0], [0], threading.Lock()

    def work(n):
        with analyze.a_seat():
            with lock:
                now[0] += 1
                most[0] = max(most[0], now[0])
            time.sleep(0.05)
            with lock:
                now[0] -= 1
        return n
    monkeypatch.setattr(analyze, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(analyze, "memory_gb", lambda kind: 10.0)
    with __import__("concurrent.futures").futures.ThreadPoolExecutor(8) as pool:
        assert list(pool.map(work, range(12))) == list(range(12)) and most[0] == analyze.ASKING
    most[0] = 0
    monkeypatch.setattr(analyze, "free_ram_gb", lambda: 1.0)
    assert analyze.together(work, [1, 2, 3]) == [1, 2, 3] and most[0] == 1


def test_parts_are_joined_without_a_gap(tmp_path):
    config, films = make_config(tmp_path), []
    config["subtitles"]["burn"] = False
    for n, colour in enumerate(("red", "blue")):
        films.append(tmp_path / f"{n}.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={colour}:s=64x64:r=24:d=1", "-f", "lavfi", "-i", "sine=300:d=1", "-shortest", str(films[-1])], check=True)
    run = Run(config, "t", 1)
    run.dir.mkdir(parents=True)
    out = whole_chapter.join(config, run, films)
    frames = list(render.decode(out, (64, 64)))
    assert 47 <= len(frames) <= 49 and frames[10][32, 32, 2] > 200 and frames[40][32, 32, 0] > 200
