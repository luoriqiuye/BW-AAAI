# Comic Generation Pipeline

This project builds generation-ready prompts and can generate new `panel_002` images for a black-and-white Chinese lianhuanhua entity-consistency experiment.

It does not call a VLM, extract entities, or evaluate images.

## Inputs

Required files:

```text
metadata/input_pairs.jsonl
metadata/entity_metadata.jsonl
```

Only samples where both metadata records have `status == "ready"` are included.

## Build Generation-Ready Metadata

```bash
python build_generation_ready.py \
  --input_pairs metadata/input_pairs.jsonl \
  --entity_metadata metadata/entity_metadata.jsonl \
  --output_jsonl metadata/generation_ready.jsonl \
  --output_csv metadata/generation_ready.csv \
  --prompt_dir metadata/generation_prompts \
  --overwrite
```

## Outputs

Machine-readable metadata:

```text
metadata/generation_ready.jsonl
```

Manual checking CSV:

```text
metadata/generation_ready.csv
```

Per-sample prompt files:

```text
metadata/generation_prompts/{book_name}/{group_id}/{clip_id}/prompt.txt
metadata/generation_prompts/{book_name}/{group_id}/{clip_id}/generation_ready.json
```

The script parses clip IDs like `group_001_clip_001` into:

```text
group_id = group_001
clip_id = clip_001
```

If no group can be found, it uses `group_001`.

## Notes

- `target_reference_image` is kept for later comparison and manual inspection.
- It is not used for prompt generation except through the already generated target caption and shared entity metadata.
- Folder names are sanitized for Windows/Linux compatibility.

## Prompts-Only Check

Use this before loading any generation model:

```bash
conda run -n project python generate_images.py \
  --input_jsonl metadata/generation_ready.jsonl \
  --output_dir outputs \
  --prompts_only \
  --limit 20 \
  --overwrite
```

This writes:

```text
outputs/generation_records.jsonl
outputs/generation_records.csv
```

with expected future image paths and `status = prompt_only`.

## Generate with FLUX Kontext

FLUX Kontext uses the `source_image` as image input and the generation prompt as the edit/generation instruction.

```bash
conda run -n project python generate_images.py \
  --input_jsonl metadata/generation_ready.jsonl \
  --output_dir outputs \
  --model_type kontext \
  --model_name black-forest-labs/FLUX.1-Kontext-dev \
  --seed 42 \
  --num_inference_steps 28 \
  --guidance_scale 3.5 \
  --height 768 \
  --width 768 \
  --device cuda \
  --dtype bf16 \
  --limit 20 \
  --overwrite
```

## Generate with FLUX.1-schnell

```bash
conda run -n project python generate_images.py \
  --input_jsonl metadata/generation_ready.jsonl \
  --output_dir outputs \
  --model_type diffusers \
  --model_name black-forest-labs/FLUX.1-schnell \
  --seed 42 \
  --num_inference_steps 4 \
  --height 768 \
  --width 768 \
  --device cuda \
  --dtype bf16 \
  --limit 20 \
  --overwrite
```

## Generate with SDXL

```bash
conda run -n project python generate_images.py \
  --input_jsonl metadata/generation_ready.jsonl \
  --output_dir outputs \
  --model_type sdxl \
  --model_name stabilityai/stable-diffusion-xl-base-1.0 \
  --seed 42 \
  --num_inference_steps 30 \
  --guidance_scale 7.5 \
  --height 1024 \
  --width 1024 \
  --device cuda \
  --dtype fp16 \
  --limit 20 \
  --overwrite
```

Generated images are saved as:

```text
outputs/generated_images/{model_name_safe}/{book_name}/{group_id}/{clip_id}/generated_panel_002_seed{seed}.png
```

`generation_records.jsonl` is intended for later VLM evaluation.

## CUDA Environment

Use the `project` conda environment for generation:

```bash
conda run -n project python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

On this machine, the base environment has a CUDA 13 PyTorch build that does not match the installed NVIDIA driver. The `project` environment uses a CUDA 12.1 PyTorch build and sees the RTX 4090 correctly.
