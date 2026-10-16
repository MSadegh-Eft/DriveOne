"""Small Qwen3-VL binary candidate scorer.

The model receives seven candidate-marked images and a RefAV question.  It
returns a scalar from the next-token logits for the RELEVANT/NOT_RELEVANT
verbalizer.  Large model weights and generated artifacts stay outside Git.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Verbalizer:
    relevant_id: int
    not_relevant_id: int
    relevant_text: str
    not_relevant_text: str
    tokenization: dict[str, list[int]]


def overlay_candidate(path: str | Path | None, box: Sequence[float] | None, *, color=(0, 255, 0), width: int = 6) -> Image.Image:
    """Load one camera frame and draw a fixed candidate box without labels."""
    if path is None:
        # Keep candidates with no camera frame in the model input.  The
        # placeholder is explicit and has the same role as an out-of-view
        # mask; it is never treated as a real image.
        image = Image.new("RGB", (224, 168), (32, 32, 32))
        draw = ImageDraw.Draw(image)
        draw.text((12, 72), "NO CAMERA", fill=(255, 255, 255))
        return image
    image = Image.open(path).convert("RGB")
    if box is not None:
        x1, y1, x2, y2 = [int(round(float(value))) for value in box]
        draw = ImageDraw.Draw(image)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
    return image


def candidate_images(group: dict[str, Any], candidate: dict[str, Any], *, contact_sheet: bool = True) -> list[Image.Image]:
    views = [
        overlay_candidate(frame["image_path"], box)
        for frame, box in zip(group["camera_frames"], candidate["projected_boxes"])
    ]
    if not contact_sheet:
        return views
    panel_width, panel_height = 224, 168
    sheet = Image.new("RGB", (panel_width * 4, panel_height * 2), (32, 32, 32))
    draw = ImageDraw.Draw(sheet)
    for index, view in enumerate(views):
        panel = view.copy()
        panel.thumbnail((panel_width, panel_height), Image.Resampling.BILINEAR)
        x = (index % 4) * panel_width
        y = (index // 4) * panel_height
        sheet.paste(panel, (x, y))
        draw.rectangle((x, y, x + 26, y + 20), fill=(0, 0, 0))
        draw.text((x + 5, y + 3), str(index + 1), fill=(255, 255, 255))
    return [sheet]


def make_messages(prompt: str, image_count: int = 1) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "image"} for _ in range(image_count)]
    content.append({
        "type": "text",
        "text": (
            "You are ranking one candidate object in a driving scene. "
            "The candidate is marked with a green box in each camera image when it is visible.\n"
            f"Question: {prompt}\n"
            "Is this candidate the object referred to by the question? "
            "Answer with exactly YES or NO. YES means RELEVANT; NO means NOT_RELEVANT."
        ),
    })
    return [{"role": "user", "content": content}]


def prepare_inputs(processor, prompt: str, images: list[Image.Image], device: torch.device, *, max_pixels: int = 336 * 336):
    messages = make_messages(prompt, len(images))
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=images,
        padding=True,
        return_tensors="pt",
        min_pixels=28 * 28,
        max_pixels=max_pixels,
    )
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}


def _single_token(tokenizer, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def build_verbalizer(tokenizer) -> Verbalizer:
    candidates = {
        "relevant": [" YES", "YES", " yes", "yes", " RELEVANT", " relevant", "relevant"],
        "not_relevant": [" NO", "NO", " no", "no", " NOT_RELEVANT", " not_relevant", "not_relevant"],
    }
    tokenization: dict[str, list[int]] = {}
    selected: dict[str, tuple[str, list[int]]] = {}
    for key, values in candidates.items():
        for text in values:
            ids = _single_token(tokenizer, text)
            tokenization[f"{key}:{text}"] = ids
            if len(ids) == 1:
                selected[key] = (text, ids)
                break
        if key not in selected:
            raise ValueError(f"Could not find a single-token verbalizer for {key}: {tokenization}")
    return Verbalizer(
        relevant_id=selected["relevant"][1][0],
        not_relevant_id=selected["not_relevant"][1][0],
        relevant_text=selected["relevant"][0],
        not_relevant_text=selected["not_relevant"][0],
        tokenization=tokenization,
    )


def next_token_logits(model, inputs: dict[str, Any]) -> torch.Tensor:
    outputs = model(**inputs, use_cache=False)
    attention = inputs["attention_mask"]
    positions = attention.sum(dim=1).long() - 1
    return outputs.logits[torch.arange(outputs.logits.shape[0], device=outputs.logits.device), positions]


def verbalizer_score(logits: torch.Tensor, verbalizer: Verbalizer) -> torch.Tensor:
    return logits[:, verbalizer.relevant_id] - logits[:, verbalizer.not_relevant_id]


def apply_lora(model, *, rank: int = 16, alpha: int = 32, dropout: float = 0.05):
    """Freeze Qwen and attach LoRA to language attention projections."""
    from peft import LoraConfig, TaskType, get_peft_model

    for parameter in model.parameters():
        parameter.requires_grad = False
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    return get_peft_model(model, config)


def enable_lora_input_gradients(model) -> None:
    """Make checkpointed hidden states differentiable through a PEFT wrapper.

    Transformers exposes this hook on the base Qwen model.  Calling a method
    found only on the PEFT wrapper is version-dependent, so resolve the base
    model explicitly and attach the hook there.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
        return
    embeddings = base.get_input_embeddings()

    def make_inputs_require_grads(_module, _inputs, output):
        if hasattr(output, "requires_grad_"):
            output.requires_grad_(True)

    embeddings.register_forward_hook(make_inputs_require_grads)


def known_label(candidate: dict[str, Any]) -> int | None:
    label = candidate.get("label")
    if label not in (0, 1, 2):
        return None
    return 1 if int(label) == 0 else 0
