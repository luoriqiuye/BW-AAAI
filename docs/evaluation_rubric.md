# Multi-Agent Generated Comic Evaluation Rubric

This rubric evaluates generated black-and-white Chinese lianhuanhua comic sequences with a multi-agent VLM framework.

All scoring agents use a 1-5 scale.

| Score | Meaning |
| --- | --- |
| 1 | Serious failure; the metric is mostly not satisfied. |
| 2 | Weak result; a few parts work but major problems remain. |
| 3 | Partial result; the main idea is present but obvious issues remain. |
| 4 | Good result; mostly correct with minor issues. |
| 5 | Strong result; the metric is clearly satisfied. |

## Visual Parsing Agent

The Visual Parsing Agent does not assign a score. It reads each generated panel and produces structured visual evidence for downstream evaluators.

Expected evidence:

| Field | Purpose |
| --- | --- |
| characters | Visible characters and concise visual descriptions. |
| non_subject_entities | Props, furniture, animals, background objects, text-bearing objects, and other non-main entities. |
| scene | The apparent location or setting. |
| action | The visible action in the panel. |
| spatial_relations | Character-object and object-object relations. |
| prompt_alignment_evidence | Concise evidence about whether the panel matches its prompt. |

## Scoring Agents

| Agent | Metric | Chinese | Target | Weight |
| --- | --- | --- | --- | --- |
| Character Consistency Agent | Character Consistency | 角色一致性 | Recurring characters keep stable identity, appearance, clothing, body shape, and role across panels. | 0.20 |
| Non-subject Entity Continuity Agent | Non-subject Entity Continuity | 非主体实体连续性 | Recurring props, background objects, animals, furniture, and other non-main entities remain continuous when expected. | 0.25 |
| Spatial-Relational Consistency Agent | Spatial-Relational Consistency | 空间-关系一致性 | Relative positions, directions, scene layout, and interaction relations remain coherent across panels. | 0.20 |
| Narrative-Text Coherence Agent | Narrative-Text Coherence | 叙事-文本连贯性 | Each panel matches its prompt and the full sequence forms a readable lianhuanhua event with clear progression. | 0.25 |
| Style Consistency Agent | Style Consistency | 风格一致性 | All panels maintain a consistent black-and-white Chinese lianhuanhua ink line-art style. | 0.10 |

## Aggregation

The Final Judge / Aggregation Module is rule-based and does not call an additional VLM.

```text
Overall Score =
0.20 * Character Consistency
+ 0.25 * Non-subject Entity Continuity
+ 0.20 * Spatial-Relational Consistency
+ 0.25 * Narrative-Text Coherence
+ 0.10 * Style Consistency
```

## Failure Types

Common failure tags include:

| Failure Type | Meaning |
| --- | --- |
| character_drift | A recurring character changes identity, face, clothing, body shape, or role. |
| missing_character | A required recurring character disappears without narrative reason. |
| entity_disappearance | A recurring non-subject entity disappears without narrative reason. |
| entity_category_drift | A prop or object changes into a different category. |
| entity_appearance_drift | A recurring non-subject entity remains present but changes visual identity. |
| spatial_drift | Relative positions, left/right directions, or scene layout change incoherently. |
| relation_error | Interactions such as holding, facing, or using an object become contradictory. |
| weak_prompt_alignment | One or more panels do not match their prompt. |
| weak_event_progression | Panels repeat the same state or fail to advance the event. |
| style_drift | Panels drift away from black-and-white lianhuanhua line-art style. |
