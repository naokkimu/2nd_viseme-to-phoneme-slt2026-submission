# Revision Instructions for LLM

You are revising academic text to match HCI/CS paper style.

## Current Metrics vs Target

| Metric | Current | Target | Action |
|--------|---------|--------|--------|
| F-K Grade | 12.2 | 11.0 | ✓ OK |
| Nominalization/1000 | 71.1 | 31.5 | ↓ Decrease |
| Passive Ratio | 13.0% | 10% | ✓ OK |
| Avg Sentence Length | 22.5 words | 17.0 words | ↓ Decrease |

## Specific Revision Tasks

### 1. Convert Nominalizations to Verbs

Replace these nominalizations with verb forms:

- `configuration` (7x) → `configure`
- `evaluation` (4x) → `evaluate`
- `improvement` (1x) → `improve`
- `complexity` (1x) → `be complex`

### 2. Simplify Complex Words

Replace these complex words:

- `approximately` (1x) → `about`

### 3. Split Long Sentences

Break these sentences (max 40 words each):

- (47 words): "The resulting hypothesis neighborhoods contain many locally plausible sequences, and the
beam-best t..."
- (47 words): "We do not claim a new SOTA VSR system; instead we isolate a controlled decoding
question: how much S..."
- (56 words): "Per-phoneme latency is under 0.1 ms.
Because KenLM scores are length-normalized log-probabilities, t..."

## General Rules

1. Maximum 40 words per sentence
2. Avoid noun chains (e.g., 'system design evaluation framework')
3. Use transition words: However, Furthermore, Therefore
4. Keep hedging words: may, suggest, indicate
5. Preserve technical accuracy

