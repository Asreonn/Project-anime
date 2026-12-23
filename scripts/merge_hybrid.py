"""Merge our two MiniMax H3 files: FL2VA's cleaner motion with Ref2VA's understanding of reference pictures.

  merge_hybrid.py FL2VA REF2VA OUT      (--check only measures the error of the converted layers)

After CCP6/DopeRef and the community's "b25-49" hybrids: everything comes from FL2VA except the text refiner, condition_proj and
the time modulation (adaln_proj) of blocks 25-49. The two pruned files store modulation against different time tables, so the
Ref2VA layers are first re-expressed on FL2VA's table by least squares.
"""
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

FROM_REF = re.compile(r"^(token_refiner\.|condition_proj\.)")


class File:
    def __init__(self, path):
        self.f = open(path, "rb")
        size = struct.unpack("<Q", self.f.read(8))[0]
        self.head, self.start = json.loads(self.f.read(size)), 8 + size
        self.meta = self.head.pop("__metadata__", {})

    def raw(self, key):
        a, b = self.head[key]["data_offsets"]
        self.f.seek(self.start + a)
        return self.f.read(b - a)

    def floats(self, key):
        kind, data = self.head[key]["dtype"], self.raw(key)
        if kind == "BF16":
            out = (np.frombuffer(data, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            out = np.frombuffer(data, {"F16": np.float16, "F32": np.float32, "F64": np.float64}[kind])
        return out.reshape(self.head[key]["shape"]).astype(np.float64)


def rebase(weight, bias, table_from, table_to):
    """(W', b') with W' t' + b' as close as possible to W t + b at every time step."""
    wanted = table_from @ weight.T + bias
    basis = np.hstack([table_to, np.ones((len(table_to), 1))])
    fit, *_ = np.linalg.lstsq(basis, wanted, rcond=None)
    error = np.linalg.norm(basis @ fit - wanted) / np.linalg.norm(wanted)
    return fit[:-1].T, fit[-1], error


def main():
    check = "--check" in sys.argv
    fl, ref, *out = [a for a in sys.argv[1:] if a != "--check"]
    fl, ref = File(fl), File(ref)
    old, new, changed = ref.floats("adaln_t_table"), fl.floats("adaln_t_table"), {}
    worst = 0.0
    for block in range(25, 50, 6 if check else 1):
        name = f"blocks.{block}.adaln_proj.linear."
        w, b, error = rebase(ref.floats(name + "weight"), ref.floats(name + "bias"), old, new)
        worst = max(worst, error)
        for part, value in (("weight", w), ("bias", b)):
            kind = fl.head[name + part]["dtype"]
            assert kind == "F16" and np.abs(value).max() < 65000, (name, kind)
            changed[name + part] = value.astype(np.float16).tobytes()
    plain = np.linalg.norm(new - old) / np.linalg.norm(old)
    print(f"time tables {old.shape}, differ by {plain:.1%}; worst error after conversion {worst:.3%}")
    if worst > 0.02:
        sys.exit("The time modulation does not convert cleanly; no file written")
    if check:
        return
    plan, offset, head = [], 0, {}
    for source in (fl, ref):
        for key, info in source.head.items():
            if (source is ref) != bool(FROM_REF.match(key)):
                continue
            size = info["data_offsets"][1] - info["data_offsets"][0]
            head[key] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + size]}
            plan.append((source, key))
            offset += size
    text = json.dumps({"__metadata__": fl.meta, **head}).encode()
    text += b" " * (-len(text) % 8)
    draft = Path(out[0]).with_suffix(".part")
    with draft.open("wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for source, key in plan:
            data = changed.get(key) or source.raw(key)
            assert len(data) == head[key]["data_offsets"][1] - head[key]["data_offsets"][0], key
            f.write(data)
    draft.replace(out[0])
    print(f"wrote {out[0]}: {len(plan)} tensors, {offset / 1e9:.2f} GB")


main()
