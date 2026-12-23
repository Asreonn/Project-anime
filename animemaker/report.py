"""Pages for a human to check: where the panels are, and what the models understood."""
from __future__ import annotations

import html
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLORS = [(230, 57, 70), (29, 120, 220), (20, 150, 90), (210, 120, 0), (140, 70, 200)]


def overview(strip_file: Path, panels: list[dict], out: Path, column: int = 2400, across: int = 8) -> list[Path]:
    """The strip folded into columns with panel and lettering boxes drawn on it; long chapters take several sheets."""
    strip = Image.open(strip_file).convert("RGB")
    draw, big = ImageDraw.Draw(strip), ImageFont.load_default(54)
    for i, p in enumerate(panels):
        c = COLORS[i % len(COLORS)]
        x0, y0, x1, y1 = p["box"]
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=c, width=7)
        draw.rectangle([x0, y0, x0 + 128, y0 + 62], fill=c)
        draw.text((x0 + 8, y0), p["id"][1:], fill="white", font=big)
        for t in p["texts"]:
            draw.rectangle(t["box"], outline=c, width=4)
    tops = list(range(0, strip.height, column))
    sheets = []
    for old in out.parent.glob(f"{out.stem}-*{out.suffix}"):
        old.unlink(missing_ok=True)
    for s in range(0, len(tops), across):
        part = tops[s:s + across]
        sheet = Image.new("RGB", (len(part) * (strip.width + 24), column), (40, 40, 46))
        for i, top in enumerate(part):
            sheet.paste(strip.crop((0, top, strip.width, min(strip.height, top + column))), (i * (strip.width + 24), 0))
        sheet.thumbnail((2400, 2400), Image.LANCZOS)
        sheets.append(out if len(tops) <= across else out.with_name(f"{out.stem}-{s // across + 1}{out.suffix}"))
        sheet.save(sheets[-1], quality=88)
    return sheets


STYLE = """
:root{color-scheme:light dark;--bg:#f6f5f2;--card:#fff;--ink:#1d1d22;--dim:#6b6b76;--line:#dddbd4;--warn:#b3261e}
@media(prefers-color-scheme:dark){:root{--bg:#15151a;--card:#1f1f26;--ink:#ececf0;--dim:#9a9aa8;--line:#33333d;--warn:#ff8a80}}
*{box-sizing:border-box}body{margin:0;padding:24px;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1200px;margin:auto}h1{font-size:22px;margin:0 0 4px}.dim{color:var(--dim)}
article{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr) minmax(0,1.5fr);gap:18px;background:var(--card);
border:1px solid var(--line);border-radius:8px;padding:16px;margin:16px 0}
article img{width:100%;max-height:420px;object-fit:contain}h2{font-size:16px;margin:0 0 6px}p{margin:0 0 8px}
ul{list-style:none;margin:0;padding:0}li{padding:6px 0;border-top:1px solid var(--line)}.warn{color:var(--warn)}
@media(max-width:800px){article{grid-template-columns:1fr}}"""


def review(out: Path, run, panels: list[dict], pictures: dict, script: dict, shots: dict | None) -> None:
    e, by_panel = html.escape, {s["panel"]: s for s in (shots or {}).get("shots", [])}
    rel = lambda p: e(os.path.relpath(p, out.parent))
    cards = []
    for p in script["panels"]:
        pic, shot = pictures[p["id"]], by_panel.get(p["id"])
        lines = "".join(
            f"<li><b>{e(l['speaker'])}</b> <span class=dim>{e(l['type'])}, {e(l['emotion'])}, {e(l.get('pace', 'normal').replace('_', ' '))}, force {l.get('intensity', 3)}/5</span><br>{e(l['text'])}"
            + (f"<br><span class=dim>{e(l['delivery'])}</span>" if l.get("delivery") else "")
            + (f"<br><i>{e(l['spoken'])}</i>" if l.get("spoken") else "")
            + (f"<br><span class=warn>{e(l['review'])}</span>" if l.get("review") else "") + "</li>" for l in p["lines"])
        timing = (f"{shot['frames'] / shots['fps']:.1f}s, {'full motion' if shot['mode'] == 'animate' else 'camera move'}"
                  if shot else p["kind"].replace("_", " "))
        cards.append(
            f"<article><img src='{rel(pic['source'])}' alt='original panel' loading=lazy>"
            f"<img src='{rel(pic['clean'])}' alt='cleaned panel' loading=lazy><div>"
            f"<h2>{e(p['id'])} <span class=dim>{timing}, {e(p['camera'])}, {e(p['mood'])}</span></h2>"
            f"<p>{e(p['description'])}</p><p class=dim>Motion {p['motion_score']}/3: {e(p['motion'])}</p>"
            f"<ul>{lines}</ul></div></article>")
    out.write_text(
        f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'>"
        f"<title>{e(run.title)} chapter {run.number} review</title><style>{STYLE}</style><main>"
        f"<h1>{e(run.title)}, chapter {run.number}</h1><p class=dim>Correct anything wrong in script.json next to this "
        f"file, then run the same command again. Your edits are kept.</p>{''.join(cards)}</main></html>", encoding="utf-8")
