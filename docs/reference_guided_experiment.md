# Reference-Guided Next-Panel Experiment

This experiment evaluates whether a model can generate the next comic panel from:

- a source panel image
- a source caption
- a target caption
- persistent entities extracted from the source panel

The task is not image reconstruction. The target panel should preserve recurring entities while advancing to the target event.

## Pipeline

1. Extract reference metadata from the source panel with GPT-4o.
2. Build a generation prompt from `source_caption`, `target_caption`, and `persistent_entities`.
3. Generate the target panel with the source panel as image-to-image reference.
4. Evaluate the generated target panel by comparing it with the source panel and persistent entity metadata.

## Input Sample

```json
{
  "sample_id": "sample_001",
  "clip_id": "clip_001",
  "source_panel": {
    "panel_id": "panel_001",
    "image_path": "data/source/clip_001_panel_001.png",
    "caption": "张角借施送符水，给人治病，招收徒众。"
  },
  "target_panel": {
    "panel_id": "panel_002",
    "caption": "百姓见病人好转，纷纷围上前拜谢张角。"
  }
}
```

Flat input keys such as `source_image_path`, `source_caption`, and `target_caption` are also accepted and normalized into this structure.

## Scores

Entity-level consistency:

```text
Entity Consistency Score =
mean(
  presence_consistency,
  identity_consistency,
  structural_form_consistency,
  relation_consistency
)
```

Panel-level reference consistency:

```text
Reference Consistency Score =
mean(Entity Consistency Score of all persistent entities)
```

Overall score:

```text
Overall Score =
0.50 * Reference Consistency Score
+ 0.25 * Target Caption Alignment
+ 0.15 * Style Consistency
+ 0.10 * Event Progression
```

All raw metric scores use `0`, `0.5`, or `1`.
