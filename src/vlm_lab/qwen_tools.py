"""Qwen2.5-VL helpers: chat-format prompting, captioning, and grounding (bounding boxes as JSON)."""
from __future__ import annotations

import json
import re

import torch
from PIL import Image

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


def load_qwen(name: str = DEFAULT_MODEL, max_pixels: int = 768 * 28 * 28):
    """Load the model (bf16 on GPU, fp32 on CPU) and its processor; ``max_pixels`` caps the visual tokens."""
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, dtype=dtype, device_map="auto").eval()
    processor = AutoProcessor.from_pretrained(name, min_pixels=256 * 28 * 28, max_pixels=max_pixels)
    return model, processor


@torch.no_grad()
def ask(model, processor, image: Image.Image, prompt: str, max_new_tokens: int = 256):
    """Send one image + one instruction; return (answer text, (input_h, input_w)) where the input size is the
    resized resolution the model actually saw (Qwen2.5-VL boxes are in that pixel space)."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    answer = processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    _, gh, gw = inputs["image_grid_thw"][0].tolist()
    patch = processor.image_processor.patch_size
    return answer.strip(), (gh * patch, gw * patch)


def parse_boxes(answer: str) -> list[dict]:
    """Extract [{"bbox_2d": [x1, y1, x2, y2], "label": ...}] from the model's answer (with or without ```json)."""
    m = re.search(r"\[.*\]", answer, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [it for it in items if isinstance(it, dict) and len(it.get("bbox_2d", [])) == 4]


def rescale(boxes: list[dict], input_hw: tuple[int, int], image_size: tuple[int, int]) -> list[dict]:
    """Map boxes from the model's input resolution back to the original image (width, height)."""
    (ih, iw), (w, h) = input_hw, image_size
    sx, sy = w / iw, h / ih
    return [{**b, "bbox_2d": [b["bbox_2d"][0] * sx, b["bbox_2d"][1] * sy,
                              b["bbox_2d"][2] * sx, b["bbox_2d"][3] * sy]} for b in boxes]
