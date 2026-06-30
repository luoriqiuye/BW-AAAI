# Entity Extractor

Extract persistent visual entities from `panel_001` source comic panels for an entity-consistency generation experiment.

The script reads:

```text
metadata/input_pairs.jsonl
```

and writes:

```text
metadata/entity_metadata.jsonl
metadata/entity_metadata.csv
```

It only extracts persistent entities from `source_panel.image_path` (`panel_001`). It does not extract entities from `panel_002`, generate images, or evaluate results.

## Input Format

Each line in `metadata/input_pairs.jsonl` should be one JSON object containing:

- `sample_id`
- `book_name`
- `clip_id`
- `source_panel.image_path`
- `source_panel.caption_en`
- `target_panel.reference_image_path`
- `target_panel.caption_en`
- `status`

Only records with `status == "ready"` are processed.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
export OPENAI_API_KEY="your_api_key"
```

If you use an OpenAI-compatible gateway, you can also set:

```bash
export OPENAI_BASE_URL="https://your-gateway.example/v1"
```

On Windows PowerShell:

```powershell
$env:OPENAI_API_KEY="your_api_key"
$env:OPENAI_BASE_URL="https://your-gateway.example/v1"
```

## Dry Run

Dry run checks which samples would be processed and whether their source images exist. It does not call the VLM.

```bash
python extract_entities_vlm.py \
  --input_jsonl metadata/input_pairs.jsonl \
  --limit 20 \
  --dry_run
```

## Run Extraction

```bash
python extract_entities_vlm.py \
  --input_jsonl metadata/input_pairs.jsonl \
  --output_jsonl metadata/entity_metadata.jsonl \
  --output_csv metadata/entity_metadata.csv \
  --model gpt-4.1 \
  --limit 20 \
  --overwrite
```

If your API gateway does not support `gpt-4.1`, choose another vision-capable model:

```bash
python extract_entities_vlm.py \
  --input_jsonl metadata/input_pairs.jsonl \
  --output_jsonl metadata/entity_metadata.jsonl \
  --output_csv metadata/entity_metadata.csv \
  --model gpt-4o \
  --limit 20 \
  --overwrite
```

Resume a partial run:

```bash
python extract_entities_vlm.py \
  --input_jsonl metadata/input_pairs.jsonl \
  --output_jsonl metadata/entity_metadata.jsonl \
  --output_csv metadata/entity_metadata.csv \
  --resume
```

## JSONL Fields

Each line in `entity_metadata.jsonl` contains:

- `sample_id`: sample ID from `input_pairs.jsonl`
- `book_name`: book folder name
- `clip_id`: clip folder name
- `source_image`: path to `panel_001`
- `source_caption_en`: source panel caption from `input_pairs.jsonl`
- `target_caption_en`: target panel caption from `input_pairs.jsonl`
- `persistent_entities`: 3 to 5 persistent entities when possible
- `status`: `ready` or `needs_review`
- `notes`: empty by default, or an issue note when extraction needs review

Each entity contains:

- `entity_id`
- `name`
- `type`
- `description`
- `visual_features`
- `expected_target_role`

Allowed entity types:

```text
main_character, supporting_character, crowd, prop, background_entity,
scene_landmark, animal, vehicle, weapon, building, other
```

## CSV Output

`entity_metadata.csv` is a manual checking file with one row per persistent entity.

The `visual_features` list is joined with semicolons. The CSV uses UTF-8-SIG encoding so it can be opened in Excel.

## Scope

This script does not:

- modify `input_pairs.jsonl`
- extract entities from `panel_002`
- generate images
- evaluate images
- save raw VLM responses unless `--save_raw` is provided
