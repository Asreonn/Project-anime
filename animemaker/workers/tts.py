"""Chatterbox Multilingual worker. usage: tts.py job.json result.json

Chatterbox sometimes babbles on after a line or swallows words, more so with emotional references.
Every take is therefore length-limited and read back by Whisper; a bad one is spoken again.
"""
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

TOKENS_PER_SECOND = 25
ATTEMPTS = 5


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower().replace("'", "").replace("’", ""))


def match(wanted: str, heard: str) -> float:
    """How much of the line was said, 0 to 1. Letters count, not words, so 'Daren' heard as 'Duren' is fine."""
    return SequenceMatcher(None, "".join(words(wanted)), "".join(words(heard)), autojunk=False).ratio()


def longest(text: str) -> float:
    """Seconds after which a reading of this text has certainly gone wrong."""
    return 2.5 + len(words(text)) * 0.75 + 0.3 * len(re.findall(r"[.,!?…]+", text))


def effort(wav, rate: int) -> tuple[float, float, float]:
    """How worked up a voice sounds: pitch, how far it moves, and the brightness that comes with vocal force."""
    import librosa
    import numpy as np
    loud = librosa.feature.rms(y=wav, frame_length=2048, hop_length=512)[0]
    pitch = librosa.yin(wav, fmin=65, fmax=500, sr=rate, frame_length=2048, hop_length=512)
    n = min(len(loud), len(pitch))
    voiced = pitch[:n][loud[:n] > 0.25 * loud.max()]
    power = np.abs(np.fft.rfft(wav)) ** 2
    hz = np.fft.rfftfreq(len(wav), 1 / rate)
    bright = power[(hz > 1000) & (hz < 5000)].sum() / max(1e-9, power[(hz > 80) & (hz <= 1000)].sum())
    return float(np.median(voiced)), float(np.percentile(voiced, 85) - np.percentile(voiced, 15)), float(bright)


def liveliest(takes: list[tuple[float, float, float]]) -> int:
    """The take that ranks highest over all three signs of effort."""
    rank = lambda k: {i: r for r, i in enumerate(sorted(range(len(takes)), key=lambda i: takes[i][k]))}
    ranks = [rank(k) for k in range(3)]
    return max(range(len(takes)), key=lambda i: sum(r[i] for r in ranks))


def main() -> None:
    import librosa
    import soundfile as sf
    import torch
    from chatterbox.models.tokenizers import tokenizer
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    job = json.loads(Path(sys.argv[1]).read_text())
    if job["language"] != "zh":     # its start-up otherwise downloads Chinese dictionaries
        tokenizer.ChineseCangjieConverter.__init__ = lambda self, *a, **k: None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ChatterboxMultilingualTTS.from_local(job["model"], device, t3_model="v3")
    builtin, infer = model.conds, model.t3.inference
    processor = WhisperProcessor.from_pretrained(job["listener"])
    listener = WhisperForConditionalGeneration.from_pretrained(job["listener"]).to(device).eval()

    def hear(wav) -> str:
        features = processor(librosa.resample(wav, orig_sr=model.sr, target_sr=16000), sampling_rate=16000,
                             return_tensors="pt").input_features.to(device)
        with torch.inference_mode():
            ids = listener.generate(features, language=job["language"], task="transcribe", max_new_tokens=200)
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    report = {}
    for i, line in enumerate(job["lines"], 1):
        print(f"  voice {i}/{len(job['lines'])}: {line['text'][:70]}", flush=True)
        if not line["reference"]:
            model.conds = builtin
        limit = int(longest(line["text"]) * TOKENS_PER_SECOND)
        model.t3.inference = lambda *a, **k: infer(*a, **{**k, "max_new_tokens": limit})
        # An emotional line is acted several times and the strongest clean take is kept.
        good, best, wanted = [], None, line.get("takes", 1)
        for attempt in range(ATTEMPTS + wanted - 1):
            torch.manual_seed(line["seed"] + attempt)
            wav = model.generate(line["text"], language_id=job["language"], audio_prompt_path=line["reference"],
                                 exaggeration=line["exaggeration"], cfg_weight=line["cfg_weight"]).squeeze().cpu().numpy()
            heard = hear(wav)
            ran_on = len(wav) / model.sr > (limit - 4) / TOKENS_PER_SECOND
            score = match(line["text"], heard) * (0.5 if ran_on else 1)
            if best is None or score > best[0]:
                best = score, wav, heard
            if score >= job["accept"]:
                good.append((score, wav, heard))
                if len(good) == wanted:
                    break
            else:
                print(f"    take {attempt + 1} rejected ({score:.2f}{', ran on' if ran_on else ''}): heard {heard[:80]!r}", flush=True)
        if len(good) > 1:
            signs = [effort(w, model.sr) for _, w, _ in good]
            best = good[liveliest(signs)]
            print("    takes: " + "; ".join(f"{p:.0f} Hz ±{s:.0f}, {b:.2f}" for p, s, b in signs) + f" -> {liveliest(signs) + 1}", flush=True)
        score, wav, heard = best
        tmp = Path(line["out"]).with_suffix(".tmp.wav")
        sf.write(tmp, wav, model.sr)
        tmp.replace(line["out"])
        report[line["out"]] = {"score": round(score, 3), "heard": heard}
    Path(sys.argv[2]).write_text(json.dumps(report))


if __name__ == "__main__":
    main()
