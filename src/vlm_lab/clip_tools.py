"""CLIP helpers: normalised embeddings, similarity, zero-shot classification with prompt templates."""
from __future__ import annotations

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DEFAULT_MODEL = "openai/clip-vit-base-patch32"


def load_clip(name: str = DEFAULT_MODEL, device: str = "cpu"):
    model = CLIPModel.from_pretrained(name).to(device).eval()
    return model, CLIPProcessor.from_pretrained(name)


@torch.no_grad()
def embed_text(model, processor, texts: list[str]) -> torch.Tensor:
    """(N, D) L2-normalised text embeddings."""
    batch = processor(text=texts, return_tensors="pt", padding=True).to(model.device)
    pooled = model.text_model(**batch).pooler_output          # EOS-token state of the text Transformer
    return torch.nn.functional.normalize(model.text_projection(pooled), dim=-1)  # into the shared space


@torch.no_grad()
def embed_images(model, processor, images: list[Image.Image], batch_size: int = 64) -> torch.Tensor:
    """(N, D) L2-normalised image embeddings, computed in batches."""
    out = []
    for i in range(0, len(images), batch_size):
        batch = processor(images=images[i:i + batch_size], return_tensors="pt").to(model.device)
        pooled = model.vision_model(**batch).pooler_output    # CLS-token state of the ViT
        out.append(torch.nn.functional.normalize(model.visual_projection(pooled), dim=-1))
    return torch.cat(out)


def class_embeddings(model, processor, labels: list[str], templates: list[str]) -> torch.Tensor:
    """One embedding per label: the normalised mean over prompt templates (prompt ensembling)."""
    rows = []
    for label in labels:
        e = embed_text(model, processor, [t.format(label) for t in templates]).mean(0)
        rows.append(torch.nn.functional.normalize(e, dim=-1))
    return torch.stack(rows)


def zero_shot(image_emb: torch.Tensor, class_emb: torch.Tensor, logit_scale: float = 100.0) -> torch.Tensor:
    """(N, C) class probabilities: softmax over scaled cosine similarities, as in CLIP's pretraining."""
    return (logit_scale * image_emb @ class_emb.T).softmax(dim=-1)
