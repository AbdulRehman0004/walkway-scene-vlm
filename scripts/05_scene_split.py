#!/usr/bin/env python3
"""Scene-level train/test split.

The original valid/test folders contain frames from the same videos as train, so they leak.
Images are embedded with DINOv2-small, clustered into scenes per camera source, and whole
scenes are held out. Train images too close to a test image are dropped. Labels are not changed.

out: train.jsonl, test_unseen.jsonl, scenes.json, rules.json, stats.json
"""
import argparse, collections, glob, json, os, random, re
import numpy as np

RULES = {
    "version": "v3",
    "labels": "copied unchanged from ground_truth/v2 (rules v2)",
    "embedding": "facebook/dinov2-small pooled output, image + mirrored image, L2-normalised",
    # images above this average similarity are one scene
    "scene_similarity": 0.70,
    # share of each source held out
    "test_share": {"robot_frame": 0.20, "street_photo": 0.15, "aihub_style": 0.12},
    # random scene choices tried, the one with best rare-object coverage is kept
    "choices_tried": 20,
    # train images this similar to a test image are dropped
    "buffer_similarity": 0.80,
    # test images this similar are the same photo, keep one
    "same_photo_similarity": 0.90,
}
RARE = ("cautious-zone", "curb-cut", "manhole", "drain")


def source_of(name):
    return "robot_frame" if name.startswith("frame_") else "street_photo" if name.startswith("image-") else "aihub_style"


def embed(paths, cache):
    if os.path.exists(cache):
        E = np.load(cache)
        if len(E) == len(paths):
            return E
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    net = AutoModel.from_pretrained("facebook/dinov2-small").cuda().half().eval()
    out = []
    for b in range(0, len(paths), 128):
        x = proc(images=[Image.open(p).convert("RGB") for p in paths[b:b + 128]], return_tensors="pt")["pixel_values"].cuda().half()
        with torch.no_grad():
            e = net(pixel_values=x).pooler_output.float() + net(pixel_values=torch.flip(x, dims=[3])).pooler_output.float()
        out.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
    E = np.concatenate(out)
    np.save(cache, E)
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--gt_v2", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--emb", default="emb.npy")
    a = ap.parse_args()
    from scipy.cluster.hierarchy import linkage, fcluster
    os.makedirs(a.out_dir, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(a.data_root, "*", "images", "*.jpg")))
    rel = [os.path.relpath(p, a.data_root) for p in paths]
    split = [r.split("/")[0] for r in rel]
    src = [source_of(os.path.basename(r)) for r in rel]
    E = embed(paths, a.emb)
    recs = {}
    for s in ("train", "valid", "test"):
        with open(os.path.join(a.gt_v2, s + ".jsonl")) as f:
            for line in f:
                r = json.loads(line); recs[r["image"]] = r
    assert all(r in recs for r in rel), "an image has no v2 record"
    have = [{o["what"] for o in recs[r]["facts"]["objects"]} for r in rel]

    # scenes per source
    scene = [None] * len(rel)
    by_src = collections.defaultdict(list)
    for i, s in enumerate(src):
        by_src[s].append(i)
    members = {}
    for s, idx in by_src.items():
        lab = fcluster(linkage(E[idx], method="average", metric="cosine"), t=1 - RULES["scene_similarity"], criterion="distance")
        for i, l in zip(idx, lab):
            scene[i] = "%s_%04d" % (s.split("_")[0], l)
            members.setdefault(scene[i], []).append(i)
        sizes = sorted((len(members[k]) for k in members if k.startswith(s.split("_")[0])), reverse=True)
        print("SPLIT", s, "files", len(idx), "scenes", len(sizes), "largest", sizes[:8], "scenes with one file", sum(x == 1 for x in sizes))

    # choose whole scenes
    def choose(seed):
        rnd = random.Random(seed)
        chosen = []
        for s, idx in sorted(by_src.items()):
            names = sorted({scene[i] for i in idx}); rnd.shuffle(names)
            target, got = RULES["test_share"][s] * len(idx), 0
            for n in names:
                if got >= target:
                    break
                if got + len(members[n]) <= 1.15 * target:
                    chosen.append(n); got += len(members[n])
        test = [i for n in chosen for i in members[n]]
        cover = min(sum(c in have[i] for i in test) for c in RARE)
        return cover, chosen, test
    best = max((choose(seed)[0], -seed) for seed in range(RULES["choices_tried"]))
    seed = -best[1]
    _, chosen, test_all = choose(seed)
    in_test_scene = np.zeros(len(rel), bool); in_test_scene[test_all] = True
    print("SPLIT chosen seed", seed, "held-out scenes", len(chosen), "files in them", len(test_all))

    # one test image per photo
    order = sorted(test_all, key=lambda i: (split[i] == "train", rel[i]))
    kept = []
    for i in order:
        if not kept or float((E[kept] @ E[i]).max()) < RULES["same_photo_similarity"]:
            kept.append(i)
    kept_set = set(kept)

    # buffer: drop train images too close to test scenes
    T = E[test_all]
    role = {}
    for i in range(len(rel)):
        if in_test_scene[i]:
            role[i] = "test" if i in kept_set else "test_scene_duplicate"
        elif float((T @ E[i]).max()) >= RULES["buffer_similarity"]:
            role[i] = "dropped_buffer"
        elif split[i] == "train":
            role[i] = "train"
        else:
            role[i] = "old_eval_not_used"
    train_idx = [i for i in range(len(rel)) if role[i] == "train"]

    # sanity check on the buffer
    worst = (E[kept] @ E[train_idx].T).max(1)
    assert float(worst.max()) < RULES["buffer_similarity"], "buffer failed"
    assert not ({scene[i] for i in kept} & {scene[i] for i in train_idx}), "a scene is on both sides"
    pc = lambda x: [round(float(v), 3) for v in np.percentile(x, [5, 25, 50, 75, 95, 100])]
    print("SPLIT check: closest training image to each test image, similarity p5/p25/p50/p75/p95/max", pc(worst))

    with open(os.path.join(a.out_dir, "train.jsonl"), "w") as f:
        for i in train_idx:
            f.write(json.dumps({**recs[rel[i]], "scene": scene[i]}, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out_dir, "test_unseen.jsonl"), "w") as f:
        for i in sorted(kept, key=lambda i: rel[i]):
            f.write(json.dumps({**recs[rel[i]], "scene": scene[i]}, ensure_ascii=False) + "\n")
    json.dump({rel[i]: {"source": src[i], "scene": scene[i], "role": role[i]} for i in range(len(rel))},
              open(os.path.join(a.out_dir, "scenes.json"), "w"))
    json.dump({**RULES, "chosen_seed": seed}, open(os.path.join(a.out_dir, "rules.json"), "w"), indent=2)

    stats = {"roles": {}, "test": {}, "train": {}}
    for s in sorted(by_src):
        stats["roles"][s] = dict(collections.Counter(role[i] for i in by_src[s]))
    for name, idx in (("test", kept), ("train", train_idx)):
        stats[name] = {
            "images": len(idx),
            "source": dict(collections.Counter(src[i] for i in idx)),
            "from_old_split": dict(collections.Counter(split[i] for i in idx)),
            "standing_on": dict(collections.Counter(recs[rel[i]]["facts"]["standing_on"] for i in idx).most_common()),
            "images_with_object": dict(collections.Counter(c for i in idx for c in have[i]).most_common()),
            "scenes": len({scene[i] for i in idx}),
        }
    json.dump(stats, open(os.path.join(a.out_dir, "stats.json"), "w"), indent=2)
    for k in ("roles", "test", "train"):
        print("SPLIT", k, json.dumps(stats[k]))
    print("SPLIT_DONE", a.out_dir)


if __name__ == "__main__":
    main()
