from __future__ import annotations

import random
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont

from generators.base import BaseGenerator, GenerationResult


class MockGenerator(BaseGenerator):
    """Deterministic placeholder generator used to test the pipeline."""

    def __init__(self) -> None:
        super().__init__(model_mode="mock", model_name="mock")

    def generate(
        self,
        prompt: str,
        seed: int | None = None,
        width: int = 512,
        height: int = 512,
        **kwargs: object,
    ) -> GenerationResult:
        serializable_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key != "init_image"
        }
        rng = random.Random(seed)
        bg = (
            rng.randint(80, 220),
            rng.randint(80, 220),
            rng.randint(80, 220),
        )
        image = Image.new("RGB", (width, height), bg)
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()

        title = "MOCK T2I"
        lines = [title, f"seed={seed}"] + wrap(prompt, width=48)[:8]
        y = 24
        for line in lines:
            draw.text((24, y), line, fill=(0, 0, 0), font=font)
            y += 18

        return GenerationResult(
            image=image,
            metadata={
                "model_mode": self.model_mode,
                "model_name": self.model_name,
                "prompt": prompt,
                "seed": seed,
                "width": width,
                "height": height,
                "generation_mode": "image-to-image"
                if kwargs.get("init_image") is not None
                else "text-to-image",
                **serializable_kwargs,
            },
        )
