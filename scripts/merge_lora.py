#!/usr/bin/env python3
"""Merge the LoRA weights into the base model and save it as one normal model folder.

  python scripts/merge_lora.py --out merged
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from vlm_common import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="weights/adapter")
    ap.add_argument("--out", default="merged")
    ap.add_argument("--fp32", action="store_true", help="save float32 (about 8.5 GB) instead of float16")
    a = ap.parse_args()
    proc, model = load_model(a.adapter)  # merge in fp32
    model = model.merge_and_unload()
    if not a.fp32:
        model = model.half()
    model.save_pretrained(a.out)
    proc.save_pretrained(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
