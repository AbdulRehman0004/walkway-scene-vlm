#!/usr/bin/env python3
"""Ask the model one question about one or more photos.

  python scripts/ask.py --image docs/examples/example_1.jpg
  python scripts/ask.py --image photo.jpg --question "What am I standing on?"
  python scripts/ask.py --image photo.jpg --adapter none        # base model, for comparison

The fine-tuned (LoRA) weights are expected in weights/adapter/ (adapter_config.json and
adapter_model.safetensors); see "Use the fine-tuned model" in the README. Needs an NVIDIA GPU.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, nargs="+", help="one or more image files")
    ap.add_argument("--question", default="What is in front of me?")
    ap.add_argument("--adapter", default="weights/adapter", help='folder with the LoRA weights, or "none" for the base model')
    ap.add_argument("--half", action="store_true", help="load the weights in half precision (less GPU memory)")
    ap.add_argument("--height", type=int, default=512, help="images are resized to this height, as in training")
    ap.add_argument("--max_new_tokens", type=int, default=70)
    a = ap.parse_args()
    adapter = None if a.adapter.lower() == "none" else a.adapter
    if adapter and not os.path.exists(os.path.join(adapter, "adapter_config.json")):
        sys.exit('No LoRA weights found in "%s". Download them first (README, "Use the fine-tuned model") '
                 'or pass --adapter none to try the base model.' % adapter)
    import torch
    from PIL import Image
    from vlm_common import load_model, generate
    proc, model = load_model(adapter, dtype=torch.float16 if a.half else torch.float32)
    model.eval()
    for path in a.image:
        img = Image.open(path).convert("RGB")
        img = img.resize((max(1, round(img.width * a.height / img.height)), a.height))
        print("Image:", path)
        print("Q:", a.question)
        print("A:", generate(proc, model, [img], [a.question], a.max_new_tokens)[0])
    print("(peak GPU memory %.1f GB)" % (torch.cuda.max_memory_allocated() / 2**30))


if __name__ == "__main__":
    main()
