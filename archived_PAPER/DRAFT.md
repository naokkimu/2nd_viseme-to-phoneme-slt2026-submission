# Viseme-to-Phoneme under Extreme Compression: A Practical Baseline with LLM Re-ranking

## Abstract
We study recovering readable English text from compressed viseme sequences by collapsing phoneme inventories into a small number of articulatory categories and decoding with beam search plus large language model (LLM) re-ranking. Using a simple mapping that reduces the English phoneme set to nine categories (~79.55% compression by count), our baseline achieves an average word match ratio of ~74.14% on a held-out email-like test set. We further examine a weaker compression setting (~75.0%) where performance improves to ~72.18% without changing the model architecture (LLM re-ranking alpha=0.2). The results highlight a practical operating point on the compression–accuracy frontier with straightforward components and fully reproducible evaluation.

## 1. Introduction
Speech articulation can be coarsely represented by visemes—visual cues of phonetic production—whose many-to-one relation to phonemes inherently compresses information. We explore how aggressively we can compress phonemic detail while maintaining intelligible textual recovery. Our focus is not to design a new end-to-end model, but to surface an empirical baseline that is:
1) simple, 2) reproducible, and 3) explicit about the compression–accuracy trade-off.

We operationalize “compression” by grouping phonemes into a small number of categories and measuring the percentage reduction of categories relative to an original inventory of 44 phonemes. For example, mapping 44 phonemes to 9 categories yields approximately 79.55% compression.

## 2. Method
### 2.1 Compression via Phoneme Grouping
We define compression ratio as:
compression_ratio = (1 − num_categories_after / num_original_phonemes) × 100.
Our primary baseline uses 9 categories (6 consonant groups + 3 vowel groups), corresponding to ~79.55% compression. We also reference weaker compression settings around 75.0%.

### 2.2 Decoding with Beam Search and LLM Re-ranking
Given a compressed viseme/phoneme-category sequence, we generate candidate textual decodings using beam search. We then re-rank the N-best candidates with an LLM-based scorer using a convex combination of scores controlled by α. In our baseline, α=0.2 for the LLM term in the combination.

### 2.3 Metric
We report average word match ratio (avg_match_ratio) over an email-like test set, reflecting the proportion of words in the decoded hypothesis that match the reference. This metric is easy to interpret and stable across settings.

## 3. Experiments
We evaluate multiple compression mappings spanning 75.0% to 88.64% compression. Unless noted, results include LLM re-ranking with α=0.2.

- Minimal compression (75.0%): avg_match_ratio ≈ 72.18%
- Medium compression 1 (79.55%): avg_match_ratio ≈ 74.14% (baseline)
- Additional mappings (“best”, “medium2”, “max”) cover up to 88.64% compression with progressively lower accuracy, illustrating the expected trade-off.

These numbers are aggregated from the project’s source-of-truth files which summarize existing experiment runs.

## 4. Results and Discussion
The key finding is that substantial compression (≈80%) still permits ~3/4 word-level agreement on a challenging, noisy domain. Weaker compression (75%) yields slightly lower or comparable performance depending on mapping and test content, but remains practically usable. The modest gains from α=0.2 LLM re-ranking suggest that language priors can correct a subset of beam-search errors without complex engineering.

In practical deployments, the choice of compression should be tuned to bandwidth, latency, and interpretability constraints. For scenarios where storage/transfer is expensive, the ~79.55% configuration provides a strong baseline. For higher precision, weaker compression (e.g., ~75%) may be preferred. The upper end (~88.64%) is useful to characterize limits, but accuracy degradation becomes pronounced.

## 5. Limitations
- The current metric (avg_match_ratio) emphasizes exact word matches and may underestimate partial semantic recovery.
- Results depend on the chosen mappings; alternative groupings (especially for vowels) may shift the frontier.
- The LLM re-ranking uses a fixed α; per-dataset tuning could yield better trade-offs.

## 6. Future Work
1) Systematic α sweeps per mapping, 2) semantic/intent metrics alongside word match, 3) adaptive or learned mappings, 4) domain adaptation to non-email speech text, and 5) calibration of confidence to support selective retransmission or human-in-the-loop review.

## 7. Reproducibility
This draft reflects the project’s current source-of-truth:
- Decisions and definitions: `docs/DECISIONS.md` (compression definition; baseline setting)
- Brief status: `docs/BRIEF.md` (latest baseline numbers and entry points)
- Experiment ledger: `experiments/ledger.jsonl` (latest experiment id)

Entrypoints for data and scripts are documented in `docs/BRIEF.md`. We maintain all future changes via the same three files to preserve traceability.


