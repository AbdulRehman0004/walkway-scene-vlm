#!/usr/bin/env python3
"""Draw the before/after chart from two metrics files (base model and fine-tuned model, same test set).

  python scripts/make_results_figure.py --base results/base/metrics_v2.json \
      --tuned results/finetuned/metrics_v2.json --out docs/results_unseen_scenes.png
"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def no_curb(m):
    """Mean balanced yes/no accuracy over the 8 objects other than curb (curb labels are unreliable)."""
    v = [o["balanced_accuracy"] for k, o in m["yesno_by_class"].items() if k != "curb"]
    return sum(v) / len(v)


def rows(m):
    return [
        ("Walking surface correct", m["surface_accuracy"]),
        ("Walking surface correct, robot-view frames", m["surface_accuracy_by_group"]["robot_frame"][0]),
        ("Left / ahead / right correct", m["where_accuracy"]),
        ("Yes/no object questions, balanced accuracy", no_curb(m)),
        ("Open answer names the right surface", m["general_names_correct_surface"]),
        ("Open answer names people and vehicles that are there", m["general_names_present_people_vehicles"]),
        ("Open answer names rare hazards that are there", m["general_names_present_rare_objects"]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b, t = json.load(open(a.base)), json.load(open(a.tuned))
    rb, rt = rows(b), rows(t)
    fig, ax = plt.subplots(figsize=(9.6, 5.6), dpi=160)
    h, gap = 0.30, 0.035
    for i, ((name, vb), (_, vt)) in enumerate(zip(rb, rt)):
        y = len(rb) - 1 - i
        ax.barh(y + h / 2 + gap / 2, vb, height=h, color=BLUE, label="Base Qwen3-VL-2B" if i == 0 else None)
        ax.barh(y - h / 2 - gap / 2, vt, height=h, color=ORANGE, label="Fine-tuned (LoRA)" if i == 0 else None)
        ax.text(vb + 1.2, y + h / 2 + gap / 2, "%.1f%%" % vb, va="center", ha="left", fontsize=9, color=INK)
        ax.text(vt + 1.2, y - h / 2 - gap / 2, "%.1f%%" % vt, va="center", ha="left", fontsize=9, color=INK)
    ax.set_yticks(range(len(rb))); ax.set_yticklabels([r[0] for r in rb][::-1], fontsize=10, color=INK)
    ax.set_xlim(0, 108); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9, color=MUTED)
    ax.xaxis.grid(True, color=GRID, linewidth=1); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(length=0)
    fig.suptitle("Fine-tuning on scenes the model never saw in training", x=0.02, y=0.975, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.02, 0.915, "{:,} test images from held-out scenes, {:,} questions. Higher is better. Labels are mask-derived.".format(t["images"], t["questions"]),
             ha="left", fontsize=9.5, color=MUTED)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=INK)
    fig.subplots_adjust(left=0.40, right=0.97, top=0.87, bottom=0.07)
    fig.savefig(a.out, facecolor="white", bbox_inches="tight", pad_inches=0.25)
    print("FIGURE", a.out)


if __name__ == "__main__":
    main()
