# Input Pair Builder

Build an input file for a black-and-white Chinese lianhuanhua entity-consistency generation experiment.

The script scans selected two-panel clips, asks an OpenAI VLM for concise English captions for `panel_001.png` and `panel_002.png`, then writes:

- `input_pairs.jsonl`
- `input_pairs.csv`

It only builds English captions and input pairs. It does not extract entities, generate images, or evaluate results.

## Expected Folder Structure

```text
selected_clips/
  Book_Name/
    clip_001/
      panel_001.png
      panel_002.png
    clip_002/
      panel_001.png
      panel_002.png
```

Each valid clip must contain both images:

- `panel_001.png`: source panel image
- `panel_002.png`: target reference panel image

Clips missing either image are skipped. Clips are sorted by `book_name` and `clip_id`.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
export OPENAI_API_KEY="your_api_key"
```

On Windows PowerShell:

```powershell
$env:OPENAI_API_KEY="your_api_key"
```

## Dry Run

Dry run scans the first valid clips without calling the VLM and without writing output files:

```bash
python build_input_pairs.py \
  --clips_dir selected_clips \
  --limit 20 \
  --dry_run
```

## Generate Input Files

```bash
python build_input_pairs.py \
  --clips_dir selected_clips \
  --output_jsonl input_pairs.jsonl \
  --output_csv input_pairs.csv \
  --model gpt-4.1 \
  --limit 20 \
  --sleep 1.0 \
  --max_retries 3 \
  --overwrite
```

By default, the script processes the first 20 valid clips.

## JSONL Fields

Each line in `input_pairs.jsonl` is one sample:

- `sample_id`: sequential ID such as `sample_000001`
- `book_name`: first-level folder name under `selected_clips/`
- `clip_id`: clip folder name such as `clip_001`
- `source_panel.panel_id`: always `panel_001`
- `source_panel.image_path`: relative path to the source image
- `source_panel.caption_en`: English caption for `panel_001.png`
- `target_panel.panel_id`: always `panel_002`
- `target_panel.reference_image_path`: relative path to the target reference image
- `target_panel.caption_en`: English caption for `panel_002.png`
- `status`: `ready` when captions are generated, or `needs_review` when captioning fails
- `notes`: empty by default

## CSV Review

`input_pairs.csv` contains the same core information in a spreadsheet-friendly format using UTF-8-SIG encoding.

You can manually edit the CSV to correct captions before using the pairs in later experiments.

## Scope

This script does not:

- extract persistent entities
- generate new panel images
- evaluate generated images
- save raw VLM responses
