from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from PIL import Image


@dataclass
class GenerationResult:
    image: Image.Image
    metadata: dict[str, Any]


class BaseGenerator(ABC):
    """Common interface for all text-to-image generators."""

    def __init__(self, model_mode: str, model_name: str | None = None) -> None:
        self.model_mode = model_mode
        self.model_name = model_name

    @abstractmethod
    def generate(
        self,
        prompt: str,
        seed: int | None = None,
        width: int = 512,
        height: int = 512,
        **kwargs: Any,
    ) -> GenerationResult:
        """Generate one image from a prompt."""
