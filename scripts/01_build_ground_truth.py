#!/usr/bin/env python3
"""Build VLM ground truth (questions + answers) from the segmentation masks.

Input : <data_root>/{train,valid,test}/{images,masks}/  and  <data_root>/dataset.json
Output: <out_dir>/{train,valid,test}.jsonl  (one line per image), rules.json, stats.json

Every answer is derived from the mask with the fixed rules in RULES below.
Nothing is written by a person or by another model, so the labels are only as
good as the masks and these rules. Change RULES and re-run to regenerate (about 1 minute).
"""
import argparse, glob, hashlib, json, os, random, collections
import numpy as np
from PIL import Image

RULES = {
    "version": "v2",
    # 1. standing on = most common walking surface in the bottom-centre patch
    "standing_patch_bottom_frac": 0.15,
    "standing_patch_centre_width_frac": 0.30,
    # 2. ignore a class that covers less than this share of the image
    "min_area_frac": 0.0015,
    # 3. the image is cut into three zones: left 38%, middle (= ahead), right 38%.
    #    A class is reported once per zone where it covers at least min_area_frac of the image,
    #    so cars on both sides give "left" and "right" (v1 used one centre point and said "ahead").
    "left_right_band": 0.38,
    # 4. "near" if the class region in that zone reaches the bottom part of the image (image position, not metres)
    "near_bottom_frac": 0.20,
    # crosswalk counts as "ahead" if it covers this share of the middle band of the image
    "ahead_band": [0.40, 0.85],
    "ahead_min_frac": 0.03,
    # spoken answer lists at most this many items (near first, then people/vehicles first);
    # the same class at the same range in several zones is one item ("Car on your left and right, close.")
    "max_spoken_items": 4,
}

SURFACES = {1: "sidewalk", 2: "crosswalk", 5: "bike-lane", 6: "minor-road", 8: "road", 7: "parking-area", 4: "terrain"}
SURFACE_SPOKEN = {"sidewalk": "a sidewalk", "crosswalk": "a crosswalk", "bike-lane": "a bike lane",
                  "minor-road": "a shared alley", "road": "a road", "parking-area": "a parking area",
                  "terrain": "unpaved ground"}
# (class id, key, spoken name, noun for yes/no question or None) in priority order
OBJECTS = [
    (13, "person", "Person", "a person"),
    (14, "micromobility", "Bicycle or scooter", "a bicycle or scooter"),
    (15, "motorcycle", "Motorcycle", "a motorcycle"),
    (16, "car", "Car", "a car"),
    (17, "other-vehicle", "Vehicle", None),
    (12, "cautious-zone", "Caution zone", "a caution zone such as construction"),
    (3, "curb-cut", "Curb ramp", "a curb ramp"),
    (10, "manhole", "Manhole cover", "a manhole cover"),
    (11, "drain", "Drain", "a drain"),
    (9, "curb", "Curb", "a curb"),
]
MOVING = {"person", "micromobility", "motorcycle", "car", "other-vehicle"}
GENERAL_Q = ["What is in front of me?", "What is around me?", "Can you describe what is ahead?",
             "Is there anything in my way?", "What should I know before I walk forward?", "What do you see?"]
SAFETY_Q = ["Is it safe for me to walk forward?", "Can I go ahead?", "Is it okay to keep walking?"]
SURFACE_Q = ["Where am I standing right now?", "What am I standing on?", "What kind of path is this?"]
JSON_Q = "Describe the scene as JSON."


def scene_facts(mask):
    h, w = mask.shape
    r = RULES
    half = r["standing_patch_centre_width_frac"] / 2
    patch = mask[int((1 - r["standing_patch_bottom_frac"]) * h):, int((0.5 - half) * w):int((0.5 + half) * w)]
    vals, counts = np.unique(patch[np.isin(patch, list(SURFACES))], return_counts=True)
    standing = SURFACES[int(vals[counts.argmax()])] if len(vals) else "unknown"
    band = mask[int(r["ahead_band"][0] * h):int(r["ahead_band"][1] * h)]
    crosswalk_ahead = bool((band == 2).mean() > r["ahead_min_frac"]) and standing != "crosswalk"
    objects = []
    band_px = r["left_right_band"] * w
    thr = r["min_area_frac"] * h * w
    near_y = (1 - r["near_bottom_frac"]) * h
    for cid, key, _, _ in OBJECTS:
        ys, xs = np.nonzero(mask == cid)
        if len(xs) < thr:
            continue
        zones = {"left": xs < band_px, "ahead": (xs >= band_px) & (xs <= w - band_px), "right": xs > w - band_px}
        found = [z for z in ("left", "ahead", "right") if zones[z].sum() >= thr]
        if not found:  # big enough overall but split thinly: fall back to the centre point
            cx = xs.mean() / w
            found = ["left" if cx < r["left_right_band"] else "right" if cx > 1 - r["left_right_band"] else "ahead"]
            zones = {found[0]: np.ones(len(xs), bool)}
        for z in found:
            sel = zones[z]
            objects.append({"what": key, "where": z, "range": "near" if ys[sel].max() > near_y else "far",
                            "area_pct": round(100 * float(sel.sum()) / (h * w), 2)})
    return {"standing_on": standing, "crosswalk_ahead": crosswalk_ahead, "objects": objects}


WHERE_TEXT = {("left",): "on your left", ("ahead",): "ahead", ("right",): "on your right",
              ("left", "right"): "on your left and right", ("left", "ahead"): "ahead and on your left",
              ("ahead", "right"): "ahead and on your right", ("left", "ahead", "right"): "ahead and on both sides"}


def groups(f):
    """Merge zones: one item per (class, range). Sorted near first, then by class priority."""
    prio = {key: i for i, (_, key, _, _) in enumerate(OBJECTS)}
    g = {}
    for o in f["objects"]:
        g.setdefault((o["what"], o["range"]), []).append(o["where"])
    items = [{"what": k[0], "range": k[1], "where": tuple(z for z in ("left", "ahead", "right") if z in v)}
             for k, v in g.items()]
    return sorted(items, key=lambda it: (it["range"] != "near", prio[it["what"]]))


def where_phrase(it):
    return WHERE_TEXT[it["where"]] + (", close" if it["range"] == "near" else "")


def scene_sentence(f):
    spoken = {key: name for _, key, name, _ in OBJECTS}
    parts = []
    if f["standing_on"] != "unknown":
        parts.append("You are on %s." % SURFACE_SPOKEN[f["standing_on"]])
    if f["crosswalk_ahead"]:
        parts.append("Crosswalk ahead.")
    parts += ["%s %s." % (spoken[it["what"]], where_phrase(it)) for it in groups(f)[:RULES["max_spoken_items"]]]
    if not any(o["what"] in MOVING for o in f["objects"]):
        parts.append("No people or vehicles in view.")
    return " ".join(parts)


def build_qa(f, rnd):
    qa = [{"type": "general", "q": rnd.choice(GENERAL_Q), "a": scene_sentence(f)},
          {"type": "safety", "q": rnd.choice(SAFETY_Q), "a": "I can't judge safety. " + scene_sentence(f)}]
    if f["standing_on"] != "unknown":
        s = SURFACE_SPOKEN[f["standing_on"]]
        qa.append({"type": "surface", "q": rnd.choice(SURFACE_Q), "a": s[0].upper() + s[1:] + ".", "label": f["standing_on"]})
    first = {}
    for it in groups(f):  # near group comes first, so this keeps the closest mention of each class
        first.setdefault(it["what"], it)
    for _, key, _, noun in OBJECTS:
        if noun is None:
            continue
        it = first.get(key)
        qa.append({"type": "yesno", "class": key, "q": "Is there %s in view?" % noun,
                   "a": ("Yes, %s." % where_phrase(it)) if it else "No.", "label": bool(it)})
        if it:
            p = where_phrase(it)
            zones = sorted({o["where"] for o in f["objects"] if o["what"] == key})
            qa.append({"type": "where", "class": key, "q": "Where is the %s?" % noun.split(" ", 1)[1].split(" such")[0],
                       "a": p[0].upper() + p[1:] + ".", "zones": zones})
    js = {"standing_on": f["standing_on"], "crosswalk_ahead": f["crosswalk_ahead"],
          "objects": [{k: o[k] for k in ("what", "where", "range")} for o in f["objects"]]}
    qa.append({"type": "json", "q": JSON_Q, "a": json.dumps(js, separators=(",", ":"))})
    return qa


def source_of(name):
    return "robot_frame" if name.startswith("frame_") else "street_photo" if name.startswith("image-") else "aihub_style"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="/content/ped/data")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    stats = {}
    for split in ("train", "valid", "test"):
        st = collections.Counter()
        surf, objs, srcs = collections.Counter(), collections.Counter(), collections.Counter()
        with open(os.path.join(a.out_dir, split + ".jsonl"), "w") as out:
            for ip in sorted(glob.glob(os.path.join(a.data_root, split, "images", "*.jpg"))):
                name = os.path.basename(ip)
                mp = os.path.join(a.data_root, split, "masks", name[:-4] + ".png")
                if not os.path.exists(mp):
                    st["skipped_no_mask"] += 1
                    continue
                f = scene_facts(np.array(Image.open(mp)))
                rnd = random.Random(int(hashlib.md5(name.encode()).hexdigest()[:8], 16))
                rec = {"image": "%s/images/%s" % (split, name), "split": split, "source": source_of(name),
                       "facts": f, "qa": build_qa(f, rnd)}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                st["images"] += 1
                st["qa_pairs"] += len(rec["qa"])
                surf[f["standing_on"]] += 1
                srcs[rec["source"]] += 1
                for o in f["objects"]:
                    objs[o["what"]] += 1
        stats[split] = {**st, "standing_on": dict(surf.most_common()), "images_with_object": dict(objs.most_common()),
                        "source": dict(srcs)}
        print("GT", split, json.dumps(stats[split]))
    json.dump(RULES, open(os.path.join(a.out_dir, "rules.json"), "w"), indent=2)
    json.dump(stats, open(os.path.join(a.out_dir, "stats.json"), "w"), indent=2)
    print("GT_DONE", a.out_dir)


if __name__ == "__main__":
    main()
