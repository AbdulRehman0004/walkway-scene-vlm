# walkway-scene-vlm

Qwen3-VL-2B fine-tuned with LoRA to tell a blind pedestrian what is in front of them, in one short
sentence. I built it with a guide robot in mind. Personal project.

![Base vs fine-tuned on unseen scenes](docs/results_unseen_scenes.png)

## Problem

A guide robot already runs detection, segmentation and depth. That gives boxes and masks, not words, so
the person holding the handle can't simply ask "what is in front of me?".

I first tried Qwen3-VL-2B as it is. On robot-view street images it got the walking surface (sidewalk,
crosswalk, road, alley) right only 54% of the time, and a typical answer was "A red truck is in front of
me." Nothing about the ground, nothing about left or right.

## Solution

- I had a walkway segmentation dataset (9,834 images with 18-class masks). The masks are turned into
  question/answer pairs with a few fixed rules, so no captions had to be written by hand.
- Qwen3-VL-2B is fine-tuned with LoRA (rank 16, language model only, vision encoder frozen). It trains on
  one Colab T4 (15 GB).
- The model learns one short answer style: the surface you are on first, then what is there and where
  (left / ahead / right).
- The test set is made of whole scenes that are kept out of training. The dataset's own valid/test folders
  have frames from the same videos as train, so scores on them look better than they are.

## Outcomes

Test set: 480 images from scenes the model never saw, 5,610 questions.

| | Base | Fine-tuned |
|---|---|---|
| Walking surface correct | 69.0% | 91.0% |
| Walking surface correct, robot-view frames | 54.3% | 90.1% |
| Left / ahead / right correct | 79.5% | 93.7% |
| Yes/no questions about objects (balanced accuracy) | 79.8% | 87.7% |
| False "yes" on rare objects (lower is better) | 30.6% | 10.7% |
| "What is in front of me?" names the right surface | 30.1% | 90.4% |
| ... names the people and vehicles that are there | 48.9% | 91.8% |
| ... names rare objects that are there | 1.4% | 52.7% |

Rare objects are curb ramps, manhole covers, drains and caution zones.

Two examples, question "What is in front of me?":

| Photo | Base | Fine-tuned |
|---|---|---|
| <img src="docs/examples/example_1.jpg" width="220"> | A red truck is in front of me. | You are on a road. Crosswalk ahead. Car ahead and on both sides. |
| <img src="docs/examples/example_3.jpg" width="220"> | On the left, there is a pole with a yellow and black striped pattern. Ahead, there is a brick building with a round tower and a glass facade... (it goes on) | You are on a shared alley. Manhole cover ahead. Curb on your right. No people or vehicles in view. |

What is still weak: small rare objects. In yes/no questions they are found about as often as before
(75.7% base, 74.3% fine-tuned), and the model sometimes names a person or vehicle that is not there
(2.7% base, 5.6% fine-tuned). It describes a photo. It is not a safety check.

Full numbers are in `results/`.

## Try the fine-tuned model

The LoRA weights are in `weights/adapter/` (70 MB). The base model downloads from Hugging Face on the first
run. You need an NVIDIA GPU: about 8.7 GB of memory, or 4.1 GB with `--half`.

```bash
pip install -r requirements.txt
python scripts/ask.py --image docs/examples/example_1.jpg
python scripts/ask.py --image my_photo.jpg --question "What am I standing on?"
python scripts/ask.py --image my_photo.jpg --half            # less GPU memory
python scripts/ask.py --image my_photo.jpg --adapter none    # base model, to compare
```

```
Q: What is in front of me?
A: You are on a road. Crosswalk ahead. Car ahead and on both sides.
```

Questions it was trained on:

- What is in front of me?
- What am I standing on?
- Is there a car in view? (also person, bicycle, motorcycle, curb ramp, manhole cover, drain, caution zone)
- Where is the car?
- Is it safe for me to walk forward? (it answers "I can't judge safety." and then describes the scene)

The training photos are Korean streets, from walking height and from a low robot camera. I have not tested
other views.

## Running on a Jetson (in progress)

The setup above needs too much memory for an 8 GB Orin Nano, so the plan is: merge the LoRA into the base
model, convert to GGUF, run with llama.cpp.

1. Merge. Done and checked: the merged model gives the same answers as base + adapter on the example photos.

```bash
python scripts/merge_lora.py --out merged     # one normal model folder, about 4 GB (float16)
```

Or download it ready-made: [merged model on Google Drive](https://drive.google.com/drive/folders/1re2UdKACm68tT7gejp3BX4swxCZILKIh?usp=sharing)
(10 files, about 4.3 GB; keep them together in one folder).

2. Convert with llama.cpp. Not tested yet.

```bash
python llama.cpp/convert_hf_to_gguf.py merged --outtype f16 --outfile walkway-f16.gguf
python llama.cpp/convert_hf_to_gguf.py merged --outtype f16 --mmproj --outfile mmproj-walkway.gguf
llama.cpp/build/bin/llama-quantize walkway-f16.gguf walkway-Q4_K_M.gguf Q4_K_M
```

3. Run on the board. Not tested yet.

```bash
llama-mtmd-cli -m walkway-Q4_K_M.gguf --mmproj mmproj-walkway.gguf --image photo.jpg --temp 0 -p "What is in front of me?"
```

Use the same system prompt as `SYSTEM` in `scripts/vlm_common.py` and resize photos to 512 px high, like in
training. The merged model is too big for this repo, so build it with step 1 or use the Drive link.

## Train and evaluate your own

The dataset is not in this repo (I can't share the images). To use your own data, lay it out like this:

```
data/
  dataset.json
  train/images/*.jpg   train/masks/*.png
  valid/images/*.jpg   valid/masks/*.png
  test/images/*.jpg    test/masks/*.png
```

Then:

```bash
export DATA_ROOT=/path/to/data

# 1. masks -> questions and answers
python scripts/01_build_ground_truth.py --data_root $DATA_ROOT --out_dir ground_truth/v2

# 2. hold out whole scenes as the test set
python scripts/05_scene_split.py --data_root $DATA_ROOT --gt_v2 ground_truth/v2 --out_dir ground_truth/v3 --emb emb.npy

# 3. train (about 2 hours per pass on a T4)
python scripts/03_finetune.py --data_root $DATA_ROOT --gt_dir ground_truth/v3 --out_dir runs/mine --batch 2 --accum 2

# 4. score the base model, then your weights
python scripts/02_evaluate.py --data_root $DATA_ROOT --gt_dir ground_truth/v3 --splits test_unseen --out results/base_mine
python scripts/02_evaluate.py --data_root $DATA_ROOT --gt_dir ground_truth/v3 --splits test_unseen --out results/mine --adapter runs/mine/adapter
```

`bash scripts/run_all.sh` runs steps 3 and 4 in one go. Each results folder gets a `metrics_v2.json` with
all the scores. To score the weights from this repo, pass `--adapter weights/adapter`.

**Another model:** the model name is `MODEL_ID` at the top of `scripts/vlm_common.py`. A different
Qwen3-VL size should only need that line changed. A model from another family also needs its own class in
`load_model()` in the same file, and maybe different LoRA target layers in `03_finetune.py`. I only ran the
2B model.

The label rules (which mask class becomes which word, what counts as left / ahead / right) are at the top of
`01_build_ground_truth.py`. If your classes are different, that is the place to edit.
