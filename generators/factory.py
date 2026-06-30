from __future__ import annotations

from generators.base import BaseGenerator
from generators.diffusers_generator import DiffusersGenerator
from generators.mock_generator import MockGenerator
from PIL import Image


def create_generator(
    model_mode: str,
    model_name: str | None = None,
    variant: str | None = None,
    use_safetensors: bool = True,
    local_files_only: bool = False,
    disable_safety_checker: bool = False,
) -> BaseGenerator:
    mode = model_mode.lower().strip()
    if mode == "mock":
        return MockGenerator()
    if mode == "diffusers":
        return DiffusersGenerator(
            model_name=model_name,
            variant=variant,
            use_safetensors=use_safetensors,
            local_files_only=local_files_only,
            disable_safety_checker=disable_safety_checker,
        )
    raise ValueError(f"Unsupported model_mode: {model_mode}. Use 'mock' or 'diffusers'.")


def generate_image(
    prompt: str,
    seed: int | None = None,
    width: int = 512,
    height: int = 512,
    model_mode: str = "mock",
    model_name: str | None = None,
    **kwargs: object,
) -> Image.Image:
    """Convenience wrapper matching the v0.1 benchmark API.

    For repeated generation, prefer create_generator(...) once and reuse it.
    """
    generator = create_generator(model_mode=model_mode, model_name=model_name)
    return generator.generate(
        prompt=prompt,
        seed=seed,
        width=width,
        height=height,
        **kwargs,
    ).image
