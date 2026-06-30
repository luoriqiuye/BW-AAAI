# Multi-Agent VLM Evaluation for Chinese Lianhuanhua Comic Generation

## Project Summary

This project evaluates generated black-and-white Chinese lianhuanhua comic sequences. The goal is to check whether generated multi-panel comics preserve visual continuity and narrative coherence across panels.

The evaluation focuses on five core aspects:

- character consistency
- non-subject entity continuity
- spatial-relational consistency
- narrative-text coherence
- black-and-white lianhuanhua style consistency

The key research focus is non-subject entity continuity. Non-subject entities include recurring objects and scene elements such as doors, tables, chairs, umbrellas, cats, letters, schoolbags, books, tools, and background props. These entities should persist or transform in a narratively reasonable way across panels.

## Motivation

A single VLM evaluator can mix multiple judgments together. For comic generation, this is problematic because a generated sequence can succeed in one dimension while failing in another. For example, it may keep a stable black-and-white style but lose an important prop, or it may preserve the main character while failing to advance the story.

This project therefore uses a multi-agent VLM evaluation framework. Each agent evaluates one specific aspect of the generated comic, and a final rule-based aggregation module computes the overall score.

## Evaluation Architecture

```text
Visual Parsing Agent
        ↓
Character Consistency Agent
Non-subject Entity Continuity Agent
Spatial-Relational Consistency Agent
Narrative-Text Coherence Agent
Style Consistency Agent
        ↓
Final Judge / Aggregation Module
```

## Agent Roles

### Visual Parsing Agent

The Visual Parsing Agent reads each generated panel and produces structured visual evidence. It does not assign a score.

It identifies:

- visible characters
- non-subject entities
- scene or location
- character actions
- spatial relations between characters and objects
- evidence about whether each panel matches its prompt

The output is saved as `visual_parse.json` and is used as shared evidence by the scoring agents.

### Character Consistency Agent

This agent evaluates whether recurring characters remain visually and semantically stable across panels.

It checks:

- identity continuity
- hairstyle
- facial appearance
- clothing
- body shape
- role continuity
- character replacement
- missing characters

### Non-subject Entity Continuity Agent

This agent evaluates the continuity of non-main entities. It is the central evaluation dimension for this project.

It checks whether recurring props, animals, furniture, background objects, and other scene elements:

- remain present when expected
- keep the same category
- keep a stable appearance
- change state in a narratively reasonable way
- maintain reasonable relations with characters

Example: if a letter appears on a table in panel 1, is picked up by a character in panel 2, and disappears in panel 3 without explanation, the failure type is `entity_disappearance`.

### Spatial-Relational Consistency Agent

This agent evaluates spatial layout and interaction relations across panels.

It checks:

- relative positions
- left/right direction
- scene layout
- viewpoint continuity
- who faces whom
- who holds what
- who interacts with which object

### Narrative-Text Coherence Agent

This agent evaluates whether the sequence works as a readable lianhuanhua comic event.

It checks:

- whether each panel matches its panel prompt
- whether actions progress naturally
- whether key story beats are missing
- whether the panels form one coherent event rather than unrelated images

### Style Consistency Agent

This agent evaluates whether all panels maintain the intended visual style.

It checks:

- black-and-white rendering
- Chinese lianhuanhua ink line-art style
- clear outlines
- consistent shading and line density
- absence of color, photorealism, 3D rendering, or modern manga/anime style drift

## Scoring

Each scoring agent returns a 1-5 score:

| Score | Meaning |
| --- | --- |
| 1 | Serious failure |
| 2 | Weak result |
| 3 | Partial result |
| 4 | Good result |
| 5 | Strong result |

The Visual Parsing Agent does not contribute to the score. It only provides evidence.

## Overall Score

The final score is computed by a rule-based aggregation module:

```text
Overall Score =
0.20 * Character Consistency
+ 0.25 * Non-subject Entity Continuity
+ 0.20 * Spatial-Relational Consistency
+ 0.25 * Narrative-Text Coherence
+ 0.10 * Style Consistency
```

The higher weights for non-subject entity continuity and narrative-text coherence reflect the main research goals of this benchmark.

## Output Files

The evaluator writes:

- `visual_parse.json`
- `agent_character_consistency.json`
- `agent_non_subject_entity_continuity.json`
- `agent_spatial_relational_consistency.json`
- `agent_narrative_text_coherence.json`
- `agent_style_consistency.json`
- `evaluation_summary.json`
- `metric_score_rubric.json`

The final `evaluation_summary.json` contains the five agent scores, weights, weighted overall score, grade, and main failure types.

## Summary Prompt for ChatGPT

Use the following prompt to quickly explain this project to ChatGPT or another paper-writing assistant:

```text
This project evaluates generated black-and-white Chinese lianhuanhua comic sequences using a multi-agent VLM framework. The system first uses a Visual Parsing Agent to extract structured evidence from each generated panel, including characters, non-subject entities, scene, action, spatial relations, and prompt-alignment evidence. Five specialized scoring agents then evaluate Character Consistency, Non-subject Entity Continuity, Spatial-Relational Consistency, Narrative-Text Coherence, and Style Consistency. The key research focus is non-subject entity continuity, meaning whether recurring props, animals, furniture, background objects, and other non-main entities persist or change in a narratively reasonable way across panels. A final rule-based aggregation module computes the overall score with weights 0.20, 0.25, 0.20, 0.25, and 0.10 respectively. The framework is designed to produce interpretable failure analysis for comic generation, especially cases where generated panels preserve style or main characters but lose objects, spatial relations, or narrative continuity.
```

## Paper-Friendly Method Description

We design a multi-agent VLM evaluation framework for black-and-white Chinese lianhuanhua comic generation. Instead of relying on a single holistic evaluator, the framework decomposes evaluation into visual parsing and five specialized judging agents. The Visual Parsing Agent extracts panel-level evidence without assigning scores. The scoring agents then independently evaluate character consistency, non-subject entity continuity, spatial-relational consistency, narrative-text coherence, and style consistency. Finally, a rule-based aggregation module computes an overall score from the weighted agent scores. This design improves interpretability by separating different failure modes, such as character drift, missing recurring objects, spatial contradictions, weak event progression, and style drift.
