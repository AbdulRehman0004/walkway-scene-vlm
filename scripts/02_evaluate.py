#!/usr/bin/env python3
"""Score a model (base, or base + LoRA adapter) against the mask-derived ground truth.

Closed questions with one checkable answer are used so the same test is fair before and after fine-tuning:
  surface : "What am I standing on? Choose one: ..."          -> accuracy
  yesno   : "Is there a car in view? Answer yes or no."       -> per object: found when present, false yes when absent,
                                                                 balanced accuracy (mean of the two sides)
  where   : "Where is the car? Answer left, ahead or right."  -> accuracy (only when the class is in exactly one zone)
  general : "What is in front of me?"                         -> answer length, surface named correctly,
                                                                 people/vehicles and rare objects named when present / absent

Scoring version 2 (2026-12-09):
  - a sentence such as "No people or vehicles in view." is no longer counted as naming people or vehicles;
  - yes/no is also reported as balanced accuracy per object, so an object that is rarely present cannot be
    hidden behind a model that always answers "No";
  - rare objects (curb ramp, manhole cover, drain, caution zone) are reported separately.
Use --rescore to recompute the metrics of an earlier run from its saved predictions.jsonl (no GPU needed).
"""
import argparse, collections, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SURFACE_Q = ("What am I standing on? Choose one: sidewalk, crosswalk, road, shared alley, bike lane, "
             "parking area, unpaved ground.")
SURFACE_KEYS = [("crosswalk", "crosswalk"), ("zebra", "crosswalk"), ("bike", "bike-lane"), ("bicycle lane", "bike-lane"),
                ("alley", "minor-road"), ("shared", "minor-road"), ("sidewalk", "sidewalk"), ("pavement", "sidewalk"),
                ("walkway", "sidewalk"), ("footpath", "sidewalk"), ("parking", "parking-area"),
                ("unpaved", "terrain"), ("dirt", "terrain"), ("grass", "terrain"), ("road", "road"), ("street", "road")]
NOUNS = {"person": "a person", "micromobility": "a bicycle or scooter", "motorcycle": "a motorcycle", "car": "a car",
         "cautious-zone": "a caution zone such as construction", "curb-cut": "a curb ramp",
         "manhole": "a manhole cover", "drain": "a drain", "curb": "a curb"}
RARE = ("cautious-zone", "curb-cut", "manhole", "drain")
MENTION = {"person": r"\b(person|people|pedestrians?|man|woman|men|women|someone|child|children)\b",
           "car": r"\b(cars?|suvs?|vehicles?|trucks?|vans?|taxis?|bus|buses)\b",
           "motorcycle": r"\b(motorcycles?|motorbikes?|mopeds?)\b",
           "micromobility": r"\b(bicycles?|bikes?|scooters?|cyclists?)\b"}
RARE_MENTION = {"curb-cut": r"\bcurb (ramps?|cuts?)\b", "manhole": r"\bmanholes?\b", "drain": r"\bdrains?\b",
                "cautious-zone": r"\bcaution zones?\b|\bconstruction\b"}
# a sentence that says nothing is there must not count as naming it
NEGATION = r"\b(no|not any|without) (people|person|pedestrians?|vehicles?|cars?)\b[^.,;]*"


def parse_surface(text):
    t = text.lower()
    hits = [(t.find(k), lab) for k, lab in SURFACE_KEYS if k in t]
    return min(hits)[1] if hits else "none"


def parse_first(text, options):
    t = text.lower()
    hits = [(m.start(), o) for o in options for m in [re.search(r"\b%s\b" % o, t)] if m]
    return min(hits)[1] if hits else "none"


def build_tasks(recs):
    tasks = []
    for r in recs:
        f = r["facts"]
        present = collections.defaultdict(set)
        for o in f["objects"]:
            present[o["what"]].add(o["where"])
        if f["standing_on"] != "unknown":
            tasks.append({"image": r["image"], "kind": "surface", "class": None, "question": SURFACE_Q, "max_new": 8})
        for cls, noun in NOUNS.items():
            tasks.append({"image": r["image"], "kind": "yesno", "class": cls,
                          "question": "Is there %s in view? Answer yes or no." % noun, "max_new": 6})
        for cls in ("person", "car"):
            if len(present[cls]) == 1:
                tasks.append({"image": r["image"], "kind": "where", "class": cls,
                              "question": "Where is the %s? Answer left, ahead or right." % cls, "max_new": 8})
        tasks.append({"image": r["image"], "kind": "general", "class": None, "question": "What is in front of me?", "max_new": 70})
    tasks.sort(key=lambda t: (t["kind"], t["image"]))
    return tasks


def score(preds, recs):
    by_image = {r["image"]: r for r in recs}
    pct = lambda x, n: round(100.0 * x / n, 1) if n else None
    C = collections.Counter()
    grp = collections.defaultdict(collections.Counter)
    per = collections.defaultdict(collections.Counter)
    words = []
    for p in preds:
        r = by_image[p["image"]]
        f, kind, cls, text = r["facts"], p["kind"], p.get("class"), p["prediction"]
        zones = {o["where"] for o in f["objects"] if o["what"] == cls}
        have = {o["what"] for o in f["objects"]}
        if kind == "surface":
            ok = parse_surface(text) == f["standing_on"]
            C["surface_n"] += 1; C["surface_ok"] += ok
            for key in (r["source"], "surface=" + f["standing_on"]):
                grp[key]["n"] += 1; grp[key]["ok"] += ok
        elif kind == "yesno":
            ans, truth = parse_first(text, ["yes", "no"]), bool(zones)
            C["yesno_n"] += 1; C["yesno_ok"] += ans == ("yes" if truth else "no")
            per[cls]["present" if truth else "absent"] += 1
            per[cls]["yes_present" if truth else "yes_absent"] += ans == "yes"
        elif kind == "where":
            C["where_n"] += 1; C["where_ok"] += parse_first(text, ["left", "ahead", "right"]) in zones
        else:
            words.append(len(text.split()))
            if f["standing_on"] != "unknown":
                C["gs_n"] += 1; C["gs_ok"] += parse_surface(text) == f["standing_on"]
            low = re.sub(NEGATION, " ", re.sub(r"bike lane|bicycle lane", " ", text.lower()))
            for c, pat in MENTION.items():
                said = bool(re.search(pat, low))
                C["mv_present" if c in have else "mv_absent"] += 1
                C["mv_present_said" if c in have else "mv_absent_said"] += said
            for c, pat in RARE_MENTION.items():
                said = bool(re.search(pat, low))
                C["rare_present" if c in have else "rare_absent"] += 1
                C["rare_present_said" if c in have else "rare_absent_said"] += said
    by_class, bal = {}, {}
    for c, v in per.items():
        found, false_yes = pct(v["yes_present"], v["present"]), pct(v["yes_absent"], v["absent"])
        by_class[c] = {"present": v["present"], "found": found, "absent": v["absent"], "false_yes": false_yes}
        if found is not None and false_yes is not None:
            bal[c] = round((found + 100 - false_yes) / 2, 1)
            by_class[c]["balanced_accuracy"] = bal[c]
    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None
    rp = sum(per[c]["present"] for c in RARE); ra = sum(per[c]["absent"] for c in RARE)
    return {
        "scoring_version": 2, "images": len({p["image"] for p in preds}), "questions": len(preds),
        "surface_accuracy": pct(C["surface_ok"], C["surface_n"]), "surface_n": C["surface_n"],
        "surface_accuracy_by_group": {k: [pct(v["ok"], v["n"]), v["n"]] for k, v in sorted(grp.items())},
        "yesno_accuracy": pct(C["yesno_ok"], C["yesno_n"]), "yesno_n": C["yesno_n"],
        "yesno_balanced_accuracy_all_objects": mean(list(bal.values())),
        "yesno_balanced_accuracy_rare_objects": mean([bal[c] for c in RARE if c in bal]),
        "yesno_balanced_accuracy_common_objects": mean([v for c, v in bal.items() if c not in RARE]),
        "yesno_rare_found": pct(sum(per[c]["yes_present"] for c in RARE), rp), "yesno_rare_present_n": rp,
        "yesno_rare_false_yes": pct(sum(per[c]["yes_absent"] for c in RARE), ra),
        "yesno_by_class": by_class,
        "where_accuracy": pct(C["where_ok"], C["where_n"]), "where_n": C["where_n"],
        "general_median_words": sorted(words)[len(words) // 2] if words else None,
        "general_names_correct_surface": pct(C["gs_ok"], C["gs_n"]),
        "general_names_present_people_vehicles": pct(C["mv_present_said"], C["mv_present"]),
        "general_names_absent_people_vehicles": pct(C["mv_absent_said"], C["mv_absent"]),
        "general_names_present_rare_objects": pct(C["rare_present_said"], C["rare_present"]),
        "general_names_absent_rare_objects": pct(C["rare_absent_said"], C["rare_absent"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--data_root", default="/content/ped/data")
    ap.add_argument("--out", required=True, help="output folder for predictions.jsonl and metrics_v2.json")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--splits", default="valid,test")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="use only N images (quick check)")
    ap.add_argument("--rescore", action="store_true", help="recompute metrics from the saved predictions.jsonl")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs = []
    for s in a.splits.split(","):
        with open(os.path.join(a.gt_dir, s + ".jsonl")) as f:
            recs += [json.loads(line) for line in f]
    pred_path = os.path.join(a.out, "predictions.jsonl")
    extra = {"adapter": a.adapter}

    if a.rescore:
        with open(pred_path) as f:
            preds = [json.loads(line) for line in f]
        extra = {"rescored_from": pred_path}
    else:
        import torch
        from PIL import Image
        from vlm_common import load_model, generate
        if a.limit:
            recs = recs[::max(1, len(recs) // a.limit)][:a.limit]
        tasks = build_tasks(recs)
        print("EVAL images %d, questions %d, adapter %s" % (len(recs), len(tasks), a.adapter), flush=True)
        proc, model = load_model(a.adapter)
        model.eval()
        cache = {}
        def img(path):
            if path not in cache:
                cache[path] = Image.open(os.path.join(a.data_root, path)).convert("RGB")
            return cache[path]
        preds, t0 = [], time.time()
        for b in range(0, len(tasks), a.batch):
            chunk = tasks[b:b + a.batch]
            outs = generate(proc, model, [img(t["image"]) for t in chunk], [t["question"] for t in chunk],
                            max(t["max_new"] for t in chunk))
            preds += [{"image": t["image"], "kind": t["kind"], "class": t["class"], "question": t["question"],
                       "prediction": o} for t, o in zip(chunk, outs)]
            if (b // a.batch) % 25 == 0:
                done = b + len(chunk)
                print("EVAL progress %d/%d  %.0fs elapsed, about %.0fs left" %
                      (done, len(tasks), time.time() - t0, (time.time() - t0) / done * (len(tasks) - done)), flush=True)
        with open(pred_path, "w") as fo:
            for p in preds:
                fo.write(json.dumps(p) + "\n")
        extra["seconds"] = round(time.time() - t0)

    m = {**extra, **score(preds, recs)}
    with open(os.path.join(a.out, "metrics_v2.json"), "w") as f:
        json.dump(m, f, indent=2)
    print("EVAL_RESULT " + json.dumps(m), flush=True)


if __name__ == "__main__":
    main()
