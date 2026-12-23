"""Read CBZ/ZIP, PDF or an image folder; stitch each chapter into one vertical strip."""
from __future__ import annotations

import io
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

from .core import PipelineError, file_hash, write_json

Image.MAX_IMAGE_PIXELS = None      # chapter strips are legitimately huge
IMAGES = {".webp", ".png", ".jpg", ".jpeg"}


def natural(name: str) -> list:
    return [(0, int(t), "") if t.isdigit() else (1, 0, t.lower()) for t in re.split(r"(\d+)", name) if t]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "untitled"


def identify(source: Path) -> tuple[str, int | None]:
    """Series name and chapter number from a file such as "my-comic_12.pdf" or "My Comic ch 12.pdf"."""
    if source.suffix.lower() == ".pdf":
        m = re.fullmatch(r"(.+?)[\s_-]+(?:ch(?:apter)?|bolum|ep(?:isode)?)?[\s._-]*(\d{1,4})", source.stem, re.I)
        if m:
            return m[1], int(m[2])
    return source.stem, None


def pdf_pages(source: Path, folder: Path) -> list[Path]:
    """The original pictures when every page is just one picture; otherwise the pages drawn at 150 dpi."""
    listing = subprocess.run(["pdfimages", "-list", str(source)], capture_output=True, text=True).stdout.splitlines()[2:]
    rows = [l.split() for l in listing]
    info = subprocess.run(["pdfinfo", str(source)], capture_output=True, text=True).stdout
    count = int(re.search(r"Pages:\s+(\d+)", info)[1]) if "Pages:" in info else 0
    if rows and [int(r[0]) for r in rows] == list(range(1, count + 1)) and all(r[2] == "image" for r in rows):
        subprocess.run(["pdfimages", "-all", str(source), str(folder / "p")], check=True)
    else:
        subprocess.run(["pdftoppm", "-r", "150", "-png", str(source), str(folder / "p")], check=True)
    return sorted(folder.iterdir(), key=lambda p: natural(p.name))


def list_chapters(source: Path) -> dict[int, list[str]]:
    """Map chapter number -> page names, both in natural order."""
    if source.is_dir():
        names = [str(p.relative_to(source)) for p in source.rglob("*") if p.suffix.lower() in IMAGES]
    elif source.suffix.lower() in {".cbz", ".zip"}:
        with zipfile.ZipFile(source) as z:
            names = [n for n in z.namelist() if Path(n).suffix.lower() in IMAGES
                     and not n.startswith("__MACOSX")]
    elif source.suffix.lower() == ".pdf":
        return {identify(source)[1] or 1: ["*"]}
    else:
        raise PipelineError(f"Unsupported source: {source}")
    groups: dict[str, list[str]] = {}
    for n in sorted(names, key=natural):
        groups.setdefault(str(Path(n).parent), []).append(n)
    chapters: dict[int, list[str]] = {}
    for i, folder in enumerate(sorted(groups, key=natural), 1):
        found = re.findall(r"\d+", Path(folder).name)
        number = int(found[-1]) if found else i
        if number in chapters:
            raise PipelineError(f"Two folders both look like chapter {number}")
        chapters[number] = groups[folder]
    if not chapters:
        raise PipelineError(f"No page images in {source}")
    return chapters


def load_pages(source: Path, names: list[str]) -> list[tuple[str, Image.Image]]:
    if source.is_dir():
        return [(n, Image.open(source / n).convert("RGB")) for n in names]
    if source.suffix.lower() == ".pdf":
        with tempfile.TemporaryDirectory() as tmp:
            return [(p.name, Image.open(p).convert("RGB")) for p in pdf_pages(source, Path(tmp))]
    with zipfile.ZipFile(source) as z:
        return [(n, Image.open(io.BytesIO(z.read(n))).convert("RGB")) for n in names]


def ingest(source: Path, chapter: int, out: Path) -> dict:
    chapters = list_chapters(source)
    if chapter not in chapters:
        raise PipelineError(f"Chapter {chapter} not found; available: {sorted(chapters)}")
    pages = load_pages(source, chapters[chapter])
    width = max(im.width for _, im in pages)
    placed, y = [], 0
    for name, im in pages:
        h = round(im.height * width / im.width)
        placed.append((name, im if im.width == width else im.resize((width, h), Image.LANCZOS), y, h))
        y += h
    strip = Image.new("RGB", (width, y))
    for _, im, top, _ in placed:
        strip.paste(im, (0, top))
    out.mkdir(parents=True, exist_ok=True)
    strip.save(out / "strip.png", compress_level=1)
    return {"source": source.name, "source_sha256": file_hash(source) if source.is_file() else None,
            "chapter": chapter, "width": width, "height": y,
            "strip_sha256": file_hash(out / "strip.png"),
            "pages": [{"name": n, "top": top, "height": h} for n, _, top, h in placed]}
