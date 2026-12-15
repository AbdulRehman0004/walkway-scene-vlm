#!/usr/bin/env python3
"""Before/after examples: the same test photos answered by the base model and by a fine-tuned run.

Images are picked at random with a fixed seed (not hand-picked), a few per camera source.
Writes one HTML page and returns it, so it can also be shown inside a notebook.
"""
import argparse, base64, html, importlib.util, io, json, os, random, zipfile
from PIL import Image

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if "__file__" in globals() else "."
NAMES = {"sidewalk": "sidewalk", "crosswalk": "crosswalk", "bike-lane": "bike lane", "minor-road": "shared alley",
         "road": "road", "parking-area": "parking area", "terrain": "unpaved ground", "none": "no surface named", "unknown": "unknown"}


def build(before="results/v3_baseline", after="results/run3", gt="ground_truth/v3/test_unseen.jsonl",
          per_source=(("robot_frame", 3), ("street_photo", 2), ("aihub_style", 3)), seed=11, out=None):
    spec = importlib.util.spec_from_file_location("ev", os.path.join(D, "scripts", "02_evaluate.py"))
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    recs = [json.loads(l) for l in open(os.path.join(D, gt))]
    def load(run):
        p = {}
        for l in open(os.path.join(D, run, "predictions.jsonl")):
            r = json.loads(l)
            if r["kind"] in ("general", "surface"):
                p[r["image"], r["kind"]] = r["prediction"]
        return p
    B, A = load(before), load(after)
    rnd = random.Random(seed)
    picked = []
    for s, n in per_source:
        pool = sorted(r["image"] for r in recs if r["source"] == s and r["facts"]["standing_on"] != "unknown")
        picked += rnd.sample(pool, n)
    by = {r["image"]: r for r in recs}
    z = zipfile.ZipFile(os.path.join(os.path.dirname(D), "data.zip"))
    mark = lambda ok: "<b style='color:#1a7f37'>right</b>" if ok else "<b style='color:#c62828'>wrong</b>"
    rows = []; build.lines = []
    for n, im in enumerate(picked, 1):
        r = by[im]; truth = r["facts"]["standing_on"]
        pic = Image.open(io.BytesIO(z.read("data/" + im))).convert("RGB"); pic.thumbnail((420, 420))
        buf = io.BytesIO(); pic.save(buf, "JPEG", quality=80)
        label = [q["a"] for q in r["qa"] if q["type"] == "general"][0]
        sb, sa = ev.parse_surface(B[im, "surface"]), ev.parse_surface(A[im, "surface"])
        rows.append(
            "<div style='display:flex;flex-wrap:wrap;gap:12px;border-top:1px solid #ccc;padding:12px 0'>"
            "<div style='flex:0 1 380px'><img alt='test photo %d' src='data:image/jpeg;base64,%s' style='width:100%%;max-width:380px'>"
            "<div style='color:#555;font-size:12px'>%d. %s</div></div><div style='flex:1 1 280px;font-size:14px;line-height:1.45'>"
            "<div><b>Asked:</b> What is in front of me?</div>"
            "<div style='margin-top:6px'><b>Before (base model):</b> %s</div>"
            "<div style='margin-top:6px'><b>After (fine-tuned):</b> %s</div>"
            "<div style='margin-top:6px;color:#555'><b>Label from the mask:</b> %s</div>"
            "<div style='margin-top:10px'><b>Asked:</b> What am I standing on? (label: %s)</div>"
            "<div>Before: %s, %s &nbsp;|&nbsp; After: %s, %s</div></div></div>" % (
                n, base64.b64encode(buf.getvalue()).decode(), n, html.escape(r["source"].replace("_", " ")),
                html.escape(B[im, "general"]), html.escape(A[im, "general"]), html.escape(label),
                NAMES[truth], NAMES[sb], mark(sb == truth), NAMES[sa], mark(sa == truth)))
        build.lines.append("EX %d | %s | label surface %s | before %s | after %s || BEFORE: %s || AFTER: %s || LABEL: %s" % (
            n, r["source"], truth, sb, sa, B[im, "general"], A[im, "general"], label))
    page = ("<div style='background:#fff;color:#111;font-family:system-ui,sans-serif;padding:10px'>"
            "<h3 style='margin:4px 0'>Before and after fine-tuning: %d test photos picked at random (seed %d)</h3>"
            "<div style='font-size:13px;color:#555'>Before = %s, after = %s. Photos are from scenes the model did not see in training. "
            "Labels come from the masks and have not been checked by a person.</div>%s</div>" % (
                len(picked), seed, before, after, "".join(rows)))
    if out:
        with open(os.path.join(D, out), "w") as f:
            f.write("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Before and after examples</title></head><body>" + page + "</body></html>")
    return page


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/run3/before_after_examples.html")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    build(seed=a.seed, out=a.out); print("EXAMPLES", a.out)
