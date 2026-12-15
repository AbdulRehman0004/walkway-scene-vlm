"""Shared helpers for the baseline evaluation and the fine-tuning scripts."""
import json
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import transformers
transformers.utils.logging.set_verbosity_error()  # keep the logs readable

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
# Fixed hidden instruction. The blind user only asks a plain question; the robot adds this line.
SYSTEM = ("You are the voice of a guide robot walking with a blind pedestrian. "
          "Describe only what the camera image shows. Answer in one to three short sentences. "
          "Say where things are: on the left, ahead, or on the right.")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_model(adapter=None, dtype=torch.float32):
    """Base model; the maths runs in half precision through autocast.
    Evaluation keeps full-precision weights. Training passes dtype=torch.float16 so it fits a 15 GB T4."""
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=dtype, device_map="cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return proc, model


def conversation(image, question, answer=None):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs


def encode(proc, conversations, for_generation):
    proc.tokenizer.padding_side = "left" if for_generation else "right"
    return proc.apply_chat_template(conversations, tokenize=True, add_generation_prompt=for_generation,
                                    return_dict=True, return_tensors="pt", padding=True)


@torch.no_grad()
def generate(proc, model, images, questions, max_new_tokens, amp_dtype=torch.float16):
    batch = encode(proc, [conversation(i, q) for i, q in zip(images, questions)], True).to(model.device)
    with torch.autocast("cuda", dtype=amp_dtype):
        out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
    texts = proc.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    return [t.strip() for t in texts]
