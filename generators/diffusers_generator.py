from __future__ import annotations

from typing import Any

from generators.base import BaseGenerator, GenerationResult


class DiffusersGenerator(BaseGenerator):
    """Hugging Face diffusers text-to-image generator.

    Imports torch and diffusers lazily so mock mode can run without optional
    model dependencies installed.
    """

    def __init__(
        self,
        model_name: str | None,
        variant: str | None = None,
        use_safetensors: bool = True,
        local_files_only: bool = False,
        disable_safety_checker: bool = False,
    ) -> None:
        if not model_name:
            raise ValueError(
                "model_name is required when model_mode='diffusers'. "
                "Example: --model_name runwayml/stable-diffusion-v1-5"
            )

        try:
            import torch
            from diffusers import AutoPipelineForText2Image
        except ImportError as exc:
            raise ImportError(
                "diffusers mode requires optional dependencies. Install them with "
                "`pip install torch diffusers transformers accelerate safetensors`."
            ) from exc

        super().__init__(model_mode="diffusers", model_name=model_name)
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        try:
            load_kwargs: dict[str, Any] = {
                "torch_dtype": self.dtype,
                "use_safetensors": use_safetensors,
                "local_files_only": local_files_only,
            }
            if variant:
                load_kwargs["variant"] = variant
            self.pipe = AutoPipelineForText2Image.from_pretrained(model_name, **load_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load diffusers model '{model_name}'. If the model is not "
                "available locally, make sure network access and Hugging Face access "
                "permissions are configured, or download the model beforehand."
            ) from exc

        self.cpu_offload_enabled = False
        if self.device == "cuda" and "flux" in model_name.lower():
            if hasattr(self.pipe, "enable_model_cpu_offload"):
                self.pipe.enable_model_cpu_offload()
                self.cpu_offload_enabled = True
            else:
                self.pipe = self.pipe.to(self.device)
        else:
            self.pipe = self.pipe.to(self.device)

        if disable_safety_checker and hasattr(self.pipe, "safety_checker"):
            self.pipe.safety_checker = None
        if self.device == "cuda" and hasattr(self.pipe, "enable_attention_slicing"):
            self.pipe.enable_attention_slicing()
        if self.device == "cuda" and hasattr(self.pipe, "enable_vae_slicing"):
            self.pipe.enable_vae_slicing()
        if self.device == "cuda" and hasattr(self.pipe, "enable_vae_tiling"):
            self.pipe.enable_vae_tiling()
        self.variant = variant
        self.use_safetensors = use_safetensors
        self.local_files_only = local_files_only
        self.disable_safety_checker = disable_safety_checker
        self.img2img_pipe = None

    def generate(
        self,
        prompt: str,
        seed: int | None = None,
        width: int = 512,
        height: int = 512,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        negative_prompt: str | None = None,
        init_image: Any | None = None,
        strength: float | None = None,
        **kwargs: Any,
    ) -> GenerationResult:
        generator = None
        if seed is not None:
            generator = self.torch.Generator(device=self.device).manual_seed(seed)

        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "width": width,
            "height": height,
            **kwargs,
        }
        generation_mode = "image-to-image" if init_image is not None else "text-to-image"
        if init_image is not None:
            kwargs["image"] = init_image
            kwargs["strength"] = 0.72 if strength is None else strength
        if num_inference_steps is not None:
            kwargs["num_inference_steps"] = num_inference_steps
        if guidance_scale is not None:
            kwargs["guidance_scale"] = guidance_scale
        if negative_prompt:
            kwargs["negative_prompt"] = negative_prompt
        if generator is not None:
            kwargs["generator"] = generator

        try:
            if init_image is not None:
                if self.img2img_pipe is None:
                    from diffusers import AutoPipelineForImage2Image

                    self.img2img_pipe = AutoPipelineForImage2Image.from_pipe(self.pipe)
                result = self.img2img_pipe(**kwargs)
            else:
                result = self.pipe(**kwargs)
        except TypeError:
            # Some older pipelines do not accept width/height.
            kwargs.pop("width", None)
            kwargs.pop("height", None)
            if init_image is not None:
                result = self.img2img_pipe(**kwargs)
            else:
                result = self.pipe(**kwargs)

        image = result.images[0]
        return GenerationResult(
            image=image,
            metadata={
                "model_mode": self.model_mode,
                "model_name": self.model_name,
                "prompt": prompt,
                "seed": seed,
                "width": width,
                "height": height,
                "device": self.device,
                "dtype": str(self.dtype),
                "variant": self.variant,
                "use_safetensors": self.use_safetensors,
                "local_files_only": self.local_files_only,
                "disable_safety_checker": self.disable_safety_checker,
                "cpu_offload_enabled": self.cpu_offload_enabled,
                "generation_mode": generation_mode,
                "strength": kwargs.get("strength") if init_image is not None else None,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "negative_prompt": negative_prompt,
            },
        )
