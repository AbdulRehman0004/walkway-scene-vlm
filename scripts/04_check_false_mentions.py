#!/usr/bin/env python3
"""When a general answer names a person or vehicle that the labels say is absent, look at the mask:
is the object really not there, or is it there but smaller than the 0.15% size rule?"""
import argparse, collections, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import importlib.util
spec = importlib.util.spec_from_file_location("ev", os.path.join(os.path.dirname(os.path.abspath(__file__)), "02_evaluate.py"))
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
IDS = {"person": [13], "micromobility": [14], "motorcycle": [15], "car": [16, 17]}

ap = argparse.ArgumentParser()
ap.add_argument("--gt_dir", required=True)
ap.add_argument("--data_root", default="/content/ped/data")
ap.add_argument("--results", required=True, help="folder with predictions.jsonl")
a = ap.parse_args()
have = {}
for s in ("valid", "test"):
    for line in open(os.path.join(a.gt_dir, s + ".jsonl")):
        r = json.loads(line); have[r["image"]] = {o["what"] for o in r["facts"]["objects"]}
out = collections.Counter(); per = collections.defaultdict(collections.Counter)
for line in open(os.path.join(a.results, "predictions.jsonl")):
    p = json.loads(line)
    if p["kind"] != "general":
        continue
    low = re.sub(ev.NEGATION, " ", re.sub(r"bike lane|bicycle lane", " ", p["prediction"].lower()))
    mask = None
    for c, pat in ev.MENTION.items():
        if c in have[p["image"]] or not re.search(pat, low):
            continue
        if mask is None:
            mask = np.array(Image.open(os.path.join(a.data_root, p["image"].replace("/images/", "/masks/")[:-4] + ".png")))
        share = 100.0 * float(np.isin(mask, IDS[c]).mean())
        kind = "not in the mask at all" if share == 0 else "in the mask but under the 0.15% size rule" if share < 0.15 else "in the mask, 0.15% or more (zone split)"
        out[kind] += 1; per[c][kind] += 1
print("FALSE_MENTIONS", a.results, "total", sum(out.values()), dict(out))
for c, v in per.items():
    print("FALSE_MENTIONS  ", c, dict(v))
