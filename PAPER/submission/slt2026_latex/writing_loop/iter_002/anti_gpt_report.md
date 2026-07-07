# Anti-GPT Lint Report

- Generated: 2026-07-01T17:12:15+09:00
- File: `/Volumes/ly_backup/lyworks/2nd_viseme-to-phoneme/PAPER/submission/slt2026_latex/writing_loop/iter_002/extracted.txt`
- TOOL_ROOT: `/Users/naokkimu/Desktop/SLT_submission/extras/kimuras_word_distribution`

> Note: This report does **not** classify authorship. It surfaces rule-based *signals* that often read as generic assistant prose.

## Summary

- HIGH hits: 0 (rules fired: 0)
- MEDIUM hits: 1 (rules fired: 1)
- Kimura score/grade: 65/B

## Text Stats (computed)

- Characters: 28444
- Words: 1621
- Sentences: 80
- Avg sentence length: 20.26
- Sentence length variance: 173.57
- Long sentences (>40w): 5

## Kimura Style (computed)

- Score: 65
- Grade: B (良好 - 小さな改善点あり)

| Metric | Value |
|---|---:|
| `sentence_length` | 22.5 |
| `flesch_kincaid_grade` | 12.2 |
| `flesch_reading_ease` | 36.6 |
| `passive_ratio` | 0.13 |
| `awl_coverage` | 0.0259 |
| `hedge_per_1000` | 14.7 |
| `nominalization_per_1000` | 71.1 |

### Kimura Issues

- [NOMINALIZATION_HIGH] 名詞化が多すぎます (71.1/1000語 > 目標31.5)
- [LONG_SENTENCES] 40語以上の長文が 5 個あります

### Kimura Warnings

- [AWL_LOW] 学術語彙が不足しています (2.6% < 目標10.9%)

## HIGH signals (remove for academic prose)

- (none)

## MEDIUM signals (often worth tightening)

### EM_DASH (1)

- Why: Em dash usage (—) can read chatty
- Suggestion: Consider replacing em dashes with periods, commas, or parentheses for a more literal, translation-friendly style.
- Examples:
  - Match: `—`
    - Context: anking is null on the pub500 fixed pool with this 500-sentence Enron LM (Table )—a null result specific to this under-resourced corpus, not a general claim about

## Repetition signals (heuristic)

- 3×: `cached and cold cache`
- 3×: `kenlm matches llm only`
- 3×: `llm only on the`
- 3×: `matches llm only on`
- 3×: `null and rrf kenlm`
- 3×: `only on the anchor`
- 3×: `rrf kenlm matches llm`
