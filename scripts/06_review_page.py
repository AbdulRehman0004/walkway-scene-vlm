#!/usr/bin/env python3
"""Build one HTML page on which a person checks the robot's answers and the mask-derived labels.

For each test image the page shows the photo, the robot's answer to "What is in front of me?",
the label answer made from the mask, and three quick questions. The answers are saved in the browser
while you work and downloaded as a JSON file with the button at the bottom.

  python 06_review_page.py --gt_dir ground_truth/v3 --split test_unseen --results results/run3 \
      --out results/run3/review_robot_view.html
"""
import argparse, base64, io, json, os
from PIL import Image

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{font-family:system-ui,sans-serif;max-width:900px;margin:20px auto;padding:0 12px;line-height:1.45;color:#111}
.card{border:1px solid #bbb;border-radius:8px;padding:12px;margin:18px 0}
.card.done{border-color:#2a7a2a;background:#f4fbf4}
img{max-width:100%;border-radius:4px}
.ans{padding:6px 8px;margin:6px 0;border-left:4px solid #888;background:#f3f3f3}
.q{margin:8px 0 2px;font-weight:600}
label{margin-right:14px;white-space:nowrap}
input[type=text]{width:100%;padding:6px;margin-top:6px;box-sizing:border-box}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #bbb;z-index:2}
button{font-size:16px;padding:8px 14px}
</style></head><body>
<h1>__TITLE__</h1>
<p>__N__ test images from scenes the model did not see in training. For each image answer the three
questions. "Robot" is the fine-tuned model's answer to <b>"What is in front of me?"</b>. "Label" is the answer
made from the segmentation mask, which the model is scored against. Left, ahead and right are as seen in the photo.
"Close" means near the bottom of the photo.</p>
<div id="bar"><span id="count"></span> &nbsp; <button onclick="save()">Download my answers</button></div>
<div id="cards"></div>
<p><button onclick="save()">Download my answers</button> Then put the downloaded file in the results folder on Drive or attach it in the chat.</p>
<script>
const ITEMS = __ITEMS__;
const KEY = "__KEY__";
let A = {};
try { A = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { A = {}; }
const QS = [["robot", "Is the robot's answer right?", ["right", "partly", "wrong"]],
            ["label", "Is the label answer right?", ["right", "partly", "wrong"]],
            ["curb", "Can you see a curb in the photo?", ["yes", "no", "not sure"]]];
function esc(s){return s.replace(/&/g,"&amp;").replace(/</g,"&lt;");}
function render(){
  const root = document.getElementById("cards");
  ITEMS.forEach((it, n) => {
    const d = document.createElement("div"); d.className = "card"; d.id = "c" + n;
    let h = "<div><b>" + (n + 1) + " / " + ITEMS.length + "</b> &nbsp; <small>" + esc(it.image) + "</small></div>" +
            "<img src='data:image/jpeg;base64," + it.jpg + "' alt='test image " + (n + 1) + "'>" +
            "<div class='ans'><b>Robot:</b> " + esc(it.robot) + "</div>" +
            "<div class='ans'><b>Label:</b> " + esc(it.label) + "</div>";
    QS.forEach(q => {
      h += "<div class='q'>" + q[1] + "</div>";
      q[2].forEach(o => { h += "<label><input type='radio' name='" + q[0] + n + "' value='" + o + "'> " + o + "</label>"; });
    });
    h += "<input type='text' placeholder='Note (optional): what is wrong or missing' id='note" + n + "'>";
    d.innerHTML = h; root.appendChild(d);
    const a = A[it.image] || {};
    QS.forEach(q => { d.querySelectorAll("input[name='" + q[0] + n + "']").forEach(r => {
      if (a[q[0]] === r.value) r.checked = true;
      r.addEventListener("change", () => { set(it.image, q[0], r.value); mark(n, it.image); }); }); });
    const t = d.querySelector("#note" + n); t.value = a.note || "";
    t.addEventListener("input", () => set(it.image, "note", t.value));
    mark(n, it.image);
  });
}
function set(img, k, v){ A[img] = A[img] || {}; A[img][k] = v; try { localStorage.setItem(KEY, JSON.stringify(A)); } catch (e) {} }
function mark(n, img){
  const a = A[img] || {}; const ok = QS.every(q => a[q[0]]);
  document.getElementById("c" + n).classList.toggle("done", ok);
  const done = ITEMS.filter(it => QS.every(q => (A[it.image] || {})[q[0]])).length;
  document.getElementById("count").textContent = done + " of " + ITEMS.length + " images answered";
}
function save(){
  const out = {page: KEY, saved: new Date().toISOString(), answers: ITEMS.map(it => Object.assign({image: it.image, robot_answer: it.robot, label_answer: it.label}, A[it.image] || {}))};
  const b = new Blob([JSON.stringify(out, null, 1)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = KEY + "_answers.json"; a.click();
}
render();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--split", default="test_unseen")
    ap.add_argument("--data_root", default="/content/ped/data")
    ap.add_argument("--results", required=True, help="folder with predictions.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default="robot_frame,street_photo", help="camera sources to include, in this order")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--width", type=int, default=720)
    a = ap.parse_args()
    with open(os.path.join(a.gt_dir, a.split + ".jsonl")) as f:
        recs = [json.loads(line) for line in f]
    pred = {}
    with open(os.path.join(a.results, "predictions.jsonl")) as f:
        for line in f:
            p = json.loads(line)
            if p["kind"] == "general":
                pred[p["image"]] = p["prediction"]
    order = {s: n for n, s in enumerate(a.sources.split(","))}
    chosen = sorted((r for r in recs if r["source"] in order and r["image"] in pred), key=lambda r: (order[r["source"]], r["image"]))[:a.limit]
    items = []
    for r in chosen:
        im = Image.open(os.path.join(a.data_root, r["image"])).convert("RGB")
        im.thumbnail((a.width, a.width))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=80)
        label = [q["a"] for q in r["qa"] if q["type"] == "general"][0]
        items.append({"image": r["image"], "source": r["source"], "robot": pred[r["image"]], "label": label,
                      "jpg": base64.b64encode(buf.getvalue()).decode()})
    key = "review_" + os.path.basename(os.path.normpath(a.results)) + "_robot_view"
    page = (PAGE.replace("__TITLE__", "Check the robot-view answers (%s)" % os.path.basename(os.path.normpath(a.results)))
            .replace("__N__", str(len(items))).replace("__KEY__", key).replace("__ITEMS__", json.dumps(items).replace("</", "<\\/")))
    with open(a.out, "w") as f:
        f.write(page)
    counts = {s: sum(i["source"] == s for i in items) for s in order}
    print("REVIEW_PAGE", a.out, "images", len(items), counts, "size %.1f MB" % (len(page) / 2**20))


if __name__ == "__main__":
    main()
