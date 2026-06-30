# Comic Entity-Consistency Generation Pipeline

This project builds metadata, prompts, generated next-panel images, and VLM evaluation files for a black-and-white Chinese comic entity-consistency experiment.

## Directory Layout

```text
split_clip_data/
  Book_Name/
    _vlm_refined_strict_clips/
      group_001/
        clip_001/
          panel_001.png
          panel_002.png
          edit_prompt.txt

metadata/
  input_pairs.jsonl
  input_pairs.csv
  entity_metadata.jsonl
  entity_metadata.csv
  generation_ready.jsonl
  generation_ready.csv
  groups/
    Book_Name/
      group_001.json

outputs/
  generated_images/
  generation_records.jsonl
  generation_records.csv

results/
  eval_results.jsonl
  eval_results.csv

scripts/
  build_input_pairs.py
  extract_entities_vlm.py
  build_generation_ready.py
  generate_images.py
  evaluate_entity_consistency_vlm.py
```

## Main Workflow

1. Build captions and input pairs:

```bash
python scripts/build_input_pairs.py --overwrite
```

2. Extract shared persistent entities:

```bash
python scripts/extract_entities_vlm.py --overwrite
```

3. Build generation-ready metadata and write `edit_prompt.txt` beside each clip:

```bash
python scripts/build_generation_ready.py --include_needs_review_entities --write_prompts_to_source_dirs --overwrite
```

4. Generate images, for example with Qwen Image Edit:

```bash
conda run -n project python scripts/generate_images.py \
  --model_type qwen_edit \
  --model_name Qwen/Qwen-Image-Edit \
  --input_jsonl metadata/generation_ready.jsonl \
  --output_dir outputs \
  --limit 3 \
  --height 512 \
  --width 512 \
  --num_inference_steps 30 \
  --true_cfg_scale 4.0 \
  --sequential_cpu_offload \
  --overwrite
```

5. Evaluate generated images:

```bash
python scripts/evaluate_entity_consistency_vlm.py --limit 3 --overwrite
```

## Notes

- `panel_001.png` is the source/reference image.
- `panel_002.png` is the target reference image.
- `edit_prompt.txt` is the prompt used by image-edit models such as FLUX Kontext and Qwen Image Edit.
- Structured metadata lives under `metadata/`.
- Generated images and generation records live under `outputs/`.
- Evaluation results live under `results/`.
