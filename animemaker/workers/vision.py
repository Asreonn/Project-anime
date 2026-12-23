"""Vision model worker. Runs in ComfyUI's interpreter (torch, transformers, spandrel).

usage: vision.py job.json result.json   -   job = {"task": ..., "device": ..., ...}
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def iou_min(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / min(area(a), area(b))


def detect(job, device):
    """Balloons and lettering over a tall strip, using overlapping square tiles."""
    from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection
    proc = AutoImageProcessor.from_pretrained(job["model"])
    net = RTDetrV2ForObjectDetection.from_pretrained(job["model"]).to(device).eval()
    return {"regions": [_detect_strip(Image.open(i).convert("RGB"), proc, net, job["threshold"], device)
                        for i in job["images"]]}


def _detect_strip(strip, proc, net, threshold, device):
    w, h = strip.size
    tile = int(w * 1.25)
    tops = list(range(0, max(1, h - tile), tile // 2)) + [max(0, h - tile)]
    raw = []
    for top in sorted(set(tops)):
        bottom = min(h, top + tile)
        crop = strip.crop((0, top, w, bottom))
        with torch.inference_mode():
            out = net(**proc(images=crop, return_tensors="pt").to(device))
        res = proc.post_process_object_detection(out, threshold=threshold,
                                                 target_sizes=[(crop.height, crop.width)])[0]
        for s, c, b in zip(res["scores"].tolist(), res["labels"].tolist(), res["boxes"].tolist()):
            # A box cut by a tile edge is seen whole by the neighbouring tile.
            if (b[1] < 3 and top > 0) or (b[3] > crop.height - 3 and bottom < h):
                continue
            raw.append({"kind": net.config.id2label[c], "score": round(s, 3),
                        "box": [max(0, round(b[0])), round(b[1] + top), min(w, round(b[2])), round(b[3] + top)]})
    kept = []
    for r in sorted(raw, key=lambda r: -r["score"]):
        same = [k for k in kept if (k["kind"] == "bubble") == (r["kind"] == "bubble")]
        if all(iou_min(r["box"], k["box"]) < 0.6 for k in same):
            kept.append(r)
    return sorted(kept, key=lambda r: (r["box"][1], r["box"][0]))


def inpaint(job, device):
    from lama import LaMa
    net = LaMa.load(job["model"]).to(device)
    for item in job["items"]:
        img = np.asarray(Image.open(item["image"]).convert("RGB"), dtype=np.float32) / 255
        mask = (np.asarray(Image.open(item["mask"]).convert("L")) > 127).astype(np.float32)
        if mask.any():
            h, w = mask.shape
            ph, pw = -h % 8, -w % 8
            mode = "reflect" if min(h, w) > 8 else "edge"
            pi = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode)
            pm = np.pad(mask, ((0, ph), (0, pw)), mode)
            ti = torch.from_numpy(pi).permute(2, 0, 1)[None].to(device)
            tm = torch.from_numpy(pm)[None, None].to(device)
            with torch.inference_mode():
                out = net(ti, tm)[0].permute(1, 2, 0).cpu().numpy()[:h, :w]
            img = img * (1 - mask[..., None]) + out * mask[..., None]  # untouched pixels stay exact
        Image.fromarray((img * 255).round().clip(0, 255).astype(np.uint8)).save(item["out"])
    return {}


def upscale(job, device):
    from spandrel import ModelLoader
    net = ModelLoader(device=device).load_from_file(job["model"]).eval()
    scale, tile, pad = net.scale, 256, 16
    for item in job["items"]:
        src = torch.from_numpy(np.asarray(Image.open(item["image"]).convert("RGB"), dtype=np.float32) / 255)
        src = src.permute(2, 0, 1)[None]
        _, _, h, w = src.shape
        out = torch.zeros(1, 3, h * scale, w * scale)
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y0, x0, y1, x1 = max(0, y - pad), max(0, x - pad), min(h, y + tile + pad), min(w, x + tile + pad)
                with torch.inference_mode():
                    t = net(src[:, :, y0:y1, x0:x1].to(device)).cpu()
                ye, xe = min(h, y + tile), min(w, x + tile)
                out[:, :, y * scale:ye * scale, x * scale:xe * scale] = \
                    t[:, :, (y - y0) * scale:(ye - y0) * scale, (x - x0) * scale:(xe - x0) * scale]
        arr = (out[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8)
        im = Image.fromarray(arr)
        if item.get("width") and im.width != item["width"]:
            im = im.resize((item["width"], round(im.height * item["width"] / im.width)), Image.LANCZOS)
        im.save(item["out"], compress_level=1)
    return {"scale": scale}


def enlarge_clip(job, device):
    """Redraw a clip's lines at the size of the film, frame by frame."""
    import subprocess
    from spandrel import ModelLoader
    net = ModelLoader(device=device).load_from_file(job["model"]).eval()
    if device == "cuda":
        net = net.half()
    (w, h), (width, height) = job["from"], job["to"]
    fit = max(width / w, height / h)
    big = max(height, round(h * fit)), max(width, round(w * fit))
    top, left = (big[0] - height) // 2, (big[1] - width) // 2
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24"]
    source = subprocess.Popen(["ffmpeg", "-v", "error", "-i", job["clip"], *raw, "-"], stdout=subprocess.PIPE)
    target = subprocess.Popen(["ffmpeg", "-y", "-v", "error", *raw, "-s", f"{width}x{height}", "-r", str(job["fps"]), "-i", "-", "-c:v", "libx264",
                               "-preset", "fast", "-crf", "8", "-pix_fmt", "yuv444p", job["out"]], stdin=subprocess.PIPE)
    count = 0
    with torch.inference_mode():
        while len(data := source.stdout.read(w * h * 3)) == w * h * 3:
            x = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(1, h, w, 3).permute(0, 3, 1, 2).to(device)
            x = (x.half() if device == "cuda" else x.float()) / 255
            y = torch.nn.functional.interpolate(net(x).float(), big, mode="bicubic", antialias=True)
            y = y[0, :, top:top + height, left:left + width].permute(1, 2, 0).clamp(0, 1)
            target.stdin.write((y * 255).round().byte().cpu().numpy().tobytes())
            count += 1
    target.stdin.close()
    if target.wait() or source.wait():
        raise RuntimeError(f"ffmpeg failed on {job['clip']}")
    return {"frames": count}


def depth(job, device):
    """8-bit relative depth per image; white is near."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(job["model"])
    net = AutoModelForDepthEstimation.from_pretrained(job["model"]).to(device).eval()
    for item in job["items"]:
        im = Image.open(item["image"]).convert("RGB")
        with torch.inference_mode():
            d = net(**proc(images=im, return_tensors="pt").to(device)).predicted_depth[0].cpu().float().numpy()
        lo, hi = np.percentile(d, (1, 99))
        d = ((d - lo) / max(hi - lo, 1e-6)).clip(0, 1)
        Image.fromarray((d * 255).astype(np.uint8)).resize(im.size, Image.BICUBIC).save(item["out"])
    return {}


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text())
    device = job.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(6)
    result = {"detect": detect, "inpaint": inpaint, "upscale": upscale, "enlarge_clip": enlarge_clip, "depth": depth}[job["task"]](job, device)
    Path(sys.argv[2]).write_text(json.dumps(result))
