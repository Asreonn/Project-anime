"""Find panels in a vertical strip and attach balloons and captions to them.

Gutters in webtoons are white, black or a vertical gradient, and balloons spill into them. So
lettering is masked out first, a gutter is any row that is flat across the page, and what
remains between gutters is separated into panels by connected components.
"""
from __future__ import annotations

import cv2
import numpy as np

FLAT = 10          # largest grey-level spread that still counts as an empty row
MIN_GUTTER = 14    # rows
FAR = 0.35         # lettering further than this from every picture (in page widths) stands alone


def letter_mask(shape: tuple[int, int], regions: list[dict], pad: int = 6) -> np.ndarray:
    mask = np.zeros(shape, bool)
    for r in regions:
        x0, y0, x1, y1 = r["box"]
        mask[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = True
    return mask


def runs(flags: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def content_mask(strip: np.ndarray, letters: np.ndarray) -> np.ndarray:
    """True where a pixel differs from the page background of its row."""
    h, w = letters.shape
    flat, base = np.zeros(h, bool), np.zeros((h, 3), np.int16)
    lettered = letters.any(axis=1)
    k = len(range(0, w, 2))
    lo, mid, hi = k // 100, k // 2, k - 1 - k // 100
    for top in range(0, h, 256):                 # small blocks: a chapter can be 100,000 rows tall
        rows = np.flatnonzero(~lettered[top:top + 256]) + top
        if len(rows):
            ordered = np.sort(strip[rows, ::2], axis=1).astype(np.int16)
            flat[rows] = (ordered[:, hi] - ordered[:, lo]).max(axis=1) <= FLAT
            base[rows] = ordered[:, mid]
    for y in np.flatnonzero(lettered):
        row = strip[y, ::2][~letters[y, ::2]].astype(np.int16)
        if len(row) < w * 0.04:      # a balloon spans the page: treat as background, art would show around it
            flat[y] = True
            base[y] = base[y - 1] if y else 255
            continue
        a, b = np.percentile(row, (1, 99), axis=0)
        flat[y] = (b - a).max() <= FLAT
        base[y] = np.median(row, axis=0)
    # Rows with art borrow the background colour of the nearest empty row.
    empty = [r for r in runs(flat) if r[1] - r[0] >= MIN_GUTTER]
    real = np.zeros(h, bool)
    for a, b in empty:
        real[a:b] = True
    if not real.any():
        return ~letters
    idx = np.flatnonzero(real)
    pos = np.searchsorted(idx, np.arange(h))
    before, after = idx[np.clip(pos - 1, 0, len(idx) - 1)], idx[np.clip(pos, 0, len(idx) - 1)]
    mask = np.empty((h, w), bool)
    for top in range(0, h, 1024):
        part = slice(top, min(h, top + 1024))
        img = strip[part].astype(np.int16)
        d_before = np.abs(img - base[before[part]][:, None]).max(axis=2)
        d_after = np.abs(img - base[after[part]][:, None]).max(axis=2)
        mask[part] = np.minimum(d_before, d_after) > 14
    mask &= ~letters
    mask[real] = False
    return mask


def _merge(boxes: list[list[int]]) -> list[list[int]]:
    """Join boxes that substantially overlap (one drawing broken into pieces)."""
    boxes = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                w = min(a[2], b[2]) - max(a[0], b[0])
                h = min(a[3], b[3]) - max(a[1], b[1])
                small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
                if w > 0 and h > 0 and w * h > 0.25 * small:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return boxes


def _split_tall(strip: np.ndarray, box: list[int], max_aspect: float) -> list[list[int]]:
    """Cut an over-tall picture at its calmest row, away from the ends."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if h <= strip.shape[1] * max_aspect:       # relative to the page: small upright panels stay whole
        return [box]
    grey = strip[y0:y1, x0:x1].mean(axis=2)
    detail = grey.std(axis=1) + np.abs(np.gradient(grey, axis=0)).mean(axis=1) * 4
    k = max(9, h // 60)
    calm = np.convolve(np.pad(detail, k // 2, mode="edge"), np.ones(k) / k, "same")[k // 2:k // 2 + h]
    a, b = int(h * 0.3), int(h * 0.7)
    cut = y0 + a + int(np.argmin(calm[a:b]))
    return _split_tall(strip, [x0, y0, x1, cut], max_aspect) + _split_tall(strip, [x0, cut, x1, y1], max_aspect)


def find_panels(strip: np.ndarray, regions: list[dict], min_area: float, max_aspect: float) -> list[list[int]]:
    h, w = strip.shape[:2]
    mask = content_mask(strip, letter_mask((h, w), regions))
    joined = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # Balloons may cut a picture in two; bridge only through lettering that touches art on both sides.
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    boxes = []
    for x, y, bw, bh, area in stats[1:]:
        filled = 0.04 if bw > 0.9 * w else 0.1       # a white scene between page-wide borders is mostly empty
        if bw * bh >= min_area * w * w and area >= filled * bw * bh and min(bw, bh) >= 0.16 * w:
            boxes.append([int(x), int(y), int(x + bw), int(y + bh)])
    boxes = _bridge(_join_sides(_merge(boxes), w), regions)
    out = [part for b in boxes for part in _split_tall(strip, b, max_aspect)]
    return reading_order(out)


def _join_sides(boxes: list[list[int]], width: int) -> list[list[int]]:
    """A white shape in the middle of a page-wide picture leaves its left and right ends: rejoin them."""
    out = [list(b) for b in boxes]
    for a in [b for b in out if b[0] <= 4 and b[2] < width - 4]:
        for b in out:
            if b is not a and b[0] > a[2] and b[2] >= width - 4 and abs(a[1] - b[1]) <= 3:
                a[:] = [a[0], min(a[1], b[1]), b[2], max(a[3], b[3])]
                out.remove(b)
                break
    return out


def _bridge(boxes: list[list[int]], regions: list[dict]) -> list[list[int]]:
    """Rejoin the halves of one picture that a full-width balloon separated."""
    boxes = sorted(boxes, key=lambda b: b[1])
    i = 0
    while i + 1 < len(boxes):
        a, b = boxes[i], boxes[i + 1]
        same_columns = abs(a[0] - b[0]) <= 6 and abs(a[2] - b[2]) <= 6
        gap = [a[3], b[1]]
        covered = any(r["box"][1] - 8 <= gap[0] and r["box"][3] + 8 >= gap[1] for r in regions)
        if same_columns and 0 <= gap[1] - gap[0] <= MIN_GUTTER * 2 and covered:
            boxes[i] = [a[0], a[1], a[2], b[3]]
            del boxes[i + 1]
        else:
            i += 1
    return boxes


def reading_order(boxes: list[list[int]]) -> list[list[int]]:
    """Top to bottom; panels sharing most of their height read left to right."""
    rest, out = sorted(boxes, key=lambda b: b[1]), []
    while rest:
        first = rest[0]
        row = [b for b in rest if min(b[3], first[3]) - max(b[1], first[1])
               > 0.6 * min(b[3] - b[1], first[3] - first[1])]
        nxt = min(row, key=lambda b: b[0])
        out.append(nxt)
        rest.remove(nxt)
    return out


def _distance(text: list[int], panel: list[int]) -> tuple[float, float]:
    dx = max(panel[0] - text[2], text[0] - panel[2], 0)
    dy = max(panel[1] - text[3], text[1] - panel[3], 0)
    ix = max(0, min(text[2], panel[2]) - max(text[0], panel[0]))
    iy = max(0, min(text[3], panel[3]) - max(text[1], panel[1]))
    return dy + 0.5 * dx, -float(ix * iy)


def build(strip: np.ndarray, regions: list[dict], min_area: float, max_aspect: float) -> list[dict]:
    # Free lettering scored lower than this is as often a railing or a fence as a sound effect.
    regions = [r for r in regions if r["kind"] != "text_free" or r.get("score", 1) >= 0.4]
    boxes = find_panels(strip, regions, min_area, max_aspect)
    texts = [r for r in regions if r["kind"] != "bubble"]
    bubbles = [r for r in regions if r["kind"] == "bubble"]
    # A balloon whose lettering the detector missed is still a line to read.
    for b in bubbles:
        if not any(_inside(t["box"], b["box"]) for t in texts):
            texts.append({**b, "kind": "text_bubble"})
    attached: list[list[dict]] = [[] for _ in boxes]
    alone: list[dict] = []
    for t in sorted(texts, key=lambda t: (t["box"][1], t["box"][0])):
        if not boxes:
            break
        bubble = next((b["box"] for b in bubbles if _inside(t["box"], b["box"]) and is_balloon(strip, b["box"], t["box"])), None)
        nearest = min(range(len(boxes)), key=lambda i: _distance(bubble or t["box"], boxes[i]))
        item = {"box": t["box"], "bubble": bubble, "kind": t["kind"]}
        if _distance(bubble or t["box"], boxes[nearest])[0] > FAR * strip.shape[1]:
            alone.append(item)
        else:
            attached[nearest].append(item)
    entries = [(b, a, False) for b, a in zip(boxes, attached)]
    for card in _cards(alone, strip.shape):
        at = next((i for i, e in enumerate(entries) if e[0][1] > card[0][1]), len(entries))
        entries.insert(at, card)
    panels, previous = [], 0
    for i, (box, found, text_only) in enumerate(entries, 1):
        panels.append({"id": f"p{i:03d}", "box": box, "text_only": text_only, "gap_before": max(0, box[1] - previous),
                       "texts": [{"id": f"p{i:03d}t{j}", **t} for j, t in enumerate(found, 1)]})
        previous = max(previous, box[3])
    return panels


def _cards(texts: list[dict], shape: tuple) -> list[tuple[list[int], list[dict], bool]]:
    """Group free-standing lettering (chapter titles, lines on an empty page) into text-only entries."""
    groups: list[list[dict]] = []
    for t in texts:
        if groups and t["box"][1] - max(g["box"][3] for g in groups[-1]) < FAR * shape[1]:
            groups[-1].append(t)
        else:
            groups.append([t])
    out = []
    for g in groups:
        around = [t["bubble"] or t["box"] for t in g]
        out.append(([0, max(0, min(b[1] for b in around) - 30), shape[1],
                     min(shape[0], max(b[3] for b in around) + 30)], g, True))
    return out


def _inside(inner: list[int], outer: list[int]) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def erase_mask(strip: np.ndarray, panel: list[int], texts: list[dict]) -> np.ndarray:
    """Pixels to repaint inside one panel: whole balloons, and a tight area around free lettering.

    Balloons are outlined on the whole strip: one that hangs over the panel's edge is open on the panel alone.
    """
    px0, py0, px1, py1 = panel
    mask = np.zeros((py1 - py0, px1 - px0), np.uint8)
    bubbles = [t["bubble"] for t in texts if t["bubble"]]
    for t in texts:
        box = t["bubble"] or t["box"]
        local = [box[0] - px0, box[1] - py0, box[2] - px0, box[3] - py0]
        reach = 120                                  # tails and spikes stick out of the detected box
        if not _paint(mask, local, reach if t["bubble"] else 7, None):
            continue
        x0, y0 = max(0, box[0] - reach), max(0, box[1] - reach)
        x1, y1 = min(strip.shape[1], box[2] + reach), min(strip.shape[0], box[3] + reach)
        near = [(b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0) for b in bubbles]
        shape = _balloon(strip[y0:y1, x0:x1], (box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0), near) if t["bubble"] else None
        if shape is None:
            _paint(mask, local, 10 if t["bubble"] else 7, 1)
            continue
        cx0, cy0, cx1, cy1 = max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1)
        if cx1 > cx0 and cy1 > cy0:
            mask[cy0 - py0:cy1 - py0, cx0 - px0:cx1 - px0] |= shape[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    return mask * 255


def _paint(mask: np.ndarray, box: list[int], pad: int, value: int | None) -> bool:
    """Fill a padded box; with no value only report whether it touches the picture."""
    h, w = mask.shape
    x0, y0, x1, y1 = max(0, box[0] - pad), max(0, box[1] - pad), min(w, box[2] + pad), min(h, box[3] + pad)
    if x1 <= x0 or y1 <= y0:
        return False
    if value is not None:
        mask[y0:y1, x0:x1] = value
    return True


def is_balloon(strip: np.ndarray, box: list[int], text: list[int]) -> bool:
    """The detector also calls bare captions balloons; a real one is light, closed and roomier than its text."""
    size = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    if text != box and size(box) < 1.5 * size(text):
        return False
    reach = 60
    x0, y0 = max(0, box[0] - reach), max(0, box[1] - reach)
    area = strip[y0:box[3] + reach, x0:box[2] + reach]
    return _balloon(area, (box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0)) is not None


def _balloon(area: np.ndarray, inner: tuple[int, int, int, int], others: list[tuple] = ()) -> np.ndarray | None:
    """Silhouette of the light balloon around `inner`, including its outline and tail.

    `others` are the remaining balloons: two that are joined share one outline, which is not a leak.
    """
    h, w = area.shape[:2]
    x0, y0, x1, y1 = max(0, inner[0]), max(0, inner[1]), min(w, inner[2]), min(h, inner[3])
    light = (area.min(axis=2) > 225).astype(np.uint8)
    _, labels = cv2.connectedComponents(light, connectivity=4)
    counts = np.bincount(labels[y0:y1, x0:x1].ravel(), minlength=2)
    counts[0] = 0
    best = int(np.argmax(counts))
    if counts[best] < 0.3 * (y1 - y0) * (x1 - x0):
        return None
    body = (labels == best).astype(np.uint8)
    known = np.zeros((h, w), bool)
    for a, b, c, d in [inner, *others]:
        known[max(0, b):max(0, d), max(0, a):max(0, c)] = True
    if body.sum() > 1.35 * body[known].sum():        # leaked through an open outline into white art
        return None
    contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    shape = np.zeros((h, w), np.uint8)
    cv2.drawContours(shape, contours, -1, 1, cv2.FILLED)
    shape = cv2.dilate(shape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    # The point of a tail is solid ink: take small dark leftovers that touch the outline.
    ink = ((area.max(axis=2) < 110) & (shape == 0)).astype(np.uint8)
    n, marks, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    touching = np.unique(marks[cv2.dilate(shape, np.ones((3, 3), np.uint8)) > 0])
    tips = [i for i in touching if i and stats[i, cv2.CC_STAT_AREA] < 160 and max(stats[i, 2:4]) <= 32]
    if tips:
        shape |= cv2.dilate(np.isin(marks, tips).astype(np.uint8), np.ones((7, 7), np.uint8))
    return shape
