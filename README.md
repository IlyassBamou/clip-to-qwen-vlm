# From CLIP to Qwen2.5-VL: vision-language models in practice

Two notebooks on how vision-language models work and how to use them. The first covers **CLIP**, which scores how well an image matches a text. The second covers **Qwen2.5-VL**, which writes text about an image: captions, and even bounding boxes as JSON.

| Notebook | Model | What it shows |
|---|---|---|
| [`01_clip_embeddings_zero_shot`](notebooks/01_clip_embeddings_zero_shot.ipynb) | `openai/clip-vit-base-patch32` | text and image embeddings in one space, image ↔ caption retrieval, zero-shot classification, a prompt-engineering experiment |
| [`02_qwen25vl_captioning_detection`](notebooks/02_qwen25vl_captioning_detection.ipynb) | `Qwen/Qwen2.5-VL-3B-Instruct` | chat-format prompting, captioning (short / detailed / JSON), open-vocabulary detection with boxes parsed from the model's JSON and rescaled to the original image |

## The models in one paragraph each

**CLIP** has a ViT image encoder and a Transformer text encoder, trained with a contrastive objective on ~400M web (image, caption) pairs: matching pairs get a high cosine similarity, mismatched pairs a low one. Both encoders map into the same 512-d space. A class can therefore be described in words and recognised with no task-specific training: this is zero-shot classification.

**Qwen2.5-VL** is a generative VLM: a native-resolution ViT encoder, an MLP merger that turns image patches into tokens, and the Qwen2.5 language model. It was pretrained on large interleaved image-text, OCR, document and grounding data, then instruction-tuned. It answers in free text, including bounding boxes in the pixel space of the resized image it received.

## Results (notebook 1, CPU)

Zero-shot top-1 accuracy of CLIP ViT-B/32 on 1,000 CIFAR-10 test images, with the same frozen model and only the class prompts changed:

| Class prompt | Top-1 |
|---|---|
| bare label (`"airplane"`) | 88.1% |
| one template (`"a photo of a airplane."`) | 88.9% |
| ensemble of 8 templates | **89.6%** |

On six COCO photos, every image is matched to its own caption, including two kitchens that differ only in their details.

Notebook 2 needs a GPU (~7 GB in bf16, e.g. a free Colab T4). It was written on a CPU-only laptop, so its outputs are not stored in the repository.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/
```

The helpers live in [`src/vlm_lab`](src/vlm_lab): CLIP embeddings and zero-shot classification, Qwen2.5-VL prompting and box parsing, plotting. Sample images are public COCO val2017 photos (CC BY 4.0), downloaded on first use into `data/`.

## Background

I wrote this after the [OpenCV University](https://opencv.org/university/) *Vision Language Models Bootcamp* (certificate of excellence, 98%). The code and notebooks in this repository are my own write-up but inspired from the course material.
