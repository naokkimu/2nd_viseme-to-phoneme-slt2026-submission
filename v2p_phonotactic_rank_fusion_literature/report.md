# V2P Phonotactic Rank Fusion Literature Map

Topic: V2P phonotactic rank fusion literature positioning

This report maps external literature to the project's no-retrain phonotactic rank-fusion claim. Local smoke or expanded artifacts are described only as project relation notes, not as bibliographic evidence.

## Table of Contents

| # | Item | Citation use | Relation |
|---:|---|---|---|
| 1 | [Viseme ambiguity and phoneme-to-viseme mappings](#viseme-ambiguity-and-phoneme-to-viseme-mappings) | Background and motivation for viseme ambiguity. | This is the background basis for the project's claim that strong viseme compression creates a decoding bottleneck. It supports the paper's emphasis on recoverability, oracle hea... |
| 2 | [VSR and AVSR encoder baselines](#vsr-and-avsr-encoder-baselines) | Related work context and non-direct baseline framing. | Use these papers to show that visual speech recognition is mature and encoder progress is strong, while the project's contribution is narrower: improving candidate selection whe... |
| 3 | [Phoneme-target VSR and WFST or lexicon decoding](#phoneme-target-vsr-and-wfst-or-lexicon-decoding) | Method motivation and future-work comparator. | This literature supports the claim that language and lexicon constraints are legitimate decoding priors. It also sets a stronger future-work baseline: first-pass WFST or lexicon... |
| 4 | [CTC beam search, lexicon constraints, shallow fusion, and KenLM](#ctc-beam-search-lexicon-constraints-shallow-fusion-and-kenlm) | Direct method motivation for CTC, KenLM, and shallow-fusion context. | This is direct support for the project's KenLM phonotactic component. The paper should emphasize that it uses KenLM as a weak prior over candidate ranks, not as a fully integrat... |
| 5 | [LLM and neural language-model n-best rescoring](#llm-and-neural-language-model-n-best-rescoring) | Method motivation and limitation for LLM plausibility scoring. | This literature justifies using an LLM as one weak signal but warns against relying on it alone. RRF+KenLM should be framed as conservative fusion that limits calibration and ha... |
| 6 | [ROVER, MBR, RRF, and rank or system combination](#rover-mbr-rrf-and-rank-or-system-combination) | Direct method motivation and future-work comparators. | This is the direct conceptual support for using RRF over beam, LLM, and KenLM rankings. It also suggests future comparisons against MBR and ROVER-style consensus. |
| 7 | [Candidate diversification and oracle headroom](#candidate-diversification-and-oracle-headroom) | Method motivation for candidate diversification and oracle reporting. | This supports the project's merged n-best and oracle-headroom analysis. It also motivates reporting candidate budgets and latency next to accuracy gains. |
| 8 | [Compressed-token recoverability, noise robustness, and budget tradeoffs](#compressed-token-recoverability-noise-robustness-and-budget-tradeoffs) | Positioning bridge between external literature and local experiment artifacts. | This item should be used to keep the paper honest: external literature justifies why the method is plausible, while the repository's own artifacts provide the quantitative evide... |
| 9 | [Dataset and generalization constraints for LRS3-style reporting](#dataset-and-generalization-constraints-for-lrs3-style-reporting) | Evaluation setup, benchmark caveat, and leakage guardrail. | This supports the project's fail-fast public subset policy and no-LRS3-leak KenLM statement. The report should treat LRS3-500 as a defined evaluation subset rather than a full b... |

## Detailed Items

### Viseme ambiguity and phoneme-to-viseme mappings

**bibliographic_identity**

short_name: Viseme ambiguity and mapping taxonomies; representative_sources: Bear et al. 2017, Chung and Zisserman 2017

**task_and_units**

This object concerns the many-to-one relation between spoken phonemes and visually distinguishable mouth shapes. It frames visemes as lossy visual units and phonemes as the hidden linguistic units that a decoder must recover.

**method_or_decoder**

The literature mostly compares or defines mapping tables rather than proposing a decoder. The key methodological issue is that different phoneme-to-viseme groupings produce different ambiguity structures and therefore different recoverability profiles.

**language_model_or_prior**

Mapping papers typically do not solve ambiguity with a language model. They motivate the need for lexical, phonotactic, or semantic priors after visual compression has merged multiple phonemes into the same visual class.

**dataset_and_metrics**

Bear et al. analyze mapping quality and variability across English phoneme-to-viseme schemes. VSR benchmark papers such as Chung and Zisserman use sentence-level lipreading datasets and WER-like metrics, but generally do not isolate phoneme recoverability under fixed compression.

**reported_results**

The stable takeaway is qualitative but central: viseme mappings are not unique, and some mappings preserve more recoverable structure than others. Exact numeric performance is mapping-, dataset-, and recognizer-dependent.

**retraining_required**

Not applicable for mapping taxonomies. A fixed map can be used without retraining, but learned visual recognizers may be trained against particular output units.

**cost_latency_reporting**

The mapping literature rarely reports decoding cost. The cost consequence is indirect: stronger compression reduces output classes but can increase downstream ambiguity and candidate search burden.

**relation_to_project_claims**

This is the background basis for the project's claim that strong viseme compression creates a decoding bottleneck. It supports the paper's emphasis on recoverability, oracle headroom, and conservative no-retrain reranking rather than only encoder accuracy.

**limitations_or_risks**

Do not imply that a single canonical viseme map exists. The project should state the exact map used and avoid universal phonological claims from one English transcript setup.

**citation_use**

Background and motivation for viseme ambiguity.

**sources**

- Phoneme-to-viseme mappings: The good, the bad, and the ugly, 2017, DOI: 10.1016/j.specom.2017.07.001: https://doi.org/10.1016/j.specom.2017.07.001
- Lip Reading Sentences in the Wild, 2017, DOI: 10.1109/CVPR.2017.367: https://openaccess.thecvf.com/content_cvpr_2017/html/Chung_Lip_Reading_Sentences_CVPR_2017_paper.html
- LRS3-TED: a large-scale dataset for visual speech recognition, 2018, DOI: 10.48550/arXiv.1809.00496: https://arxiv.org/abs/1809.00496

### VSR and AVSR encoder baselines

**bibliographic_identity**

short_name: End-to-end lipreading and AVSR baselines; representative_sources: LipNet, Lip Reading Sentences in the Wild, Deep AVSR, AV-HuBERT, Conformer AVSR

**task_and_units**

These systems map video-only or audio-visual inputs directly to characters, subwords, words, or phoneme-related sequences. They establish the modern VSR/AVSR context but usually optimize the recognizer, not a frozen decoder under a fixed viseme map.

**method_or_decoder**

Representative methods include CTC, sequence-to-sequence attention, Transformer/Conformer encoders, and self-supervised pretraining. Decoding is often beam search with optional external language-model support.

**language_model_or_prior**

External language models appear as shallow fusion or rescoring components in several systems. Some systems rely primarily on an implicit decoder language model, while CTC-based systems often use beam search plus a character, word, or subword LM.

**dataset_and_metrics**

Common datasets include GRID, LRS, LRS2, and LRS3. Metrics include WER, CER, sentence accuracy, and sometimes BLEU or exact sentence accuracy.

**reported_results**

The encoder literature shows large gains from data scale and architecture, for example from LipNet on GRID to AV-HuBERT and Conformer-style systems on LRS3. These numbers are not directly comparable to this repository's compressed V2P reranking setup because input units, outputs, training data, and evaluation protocols differ.

**retraining_required**

Most encoder baseline advances require training or fine tuning visual or audio-visual models. They are complementary to the project's no-retrain reranking stage.

**cost_latency_reporting**

Large encoders and self-supervised models can be expensive to train and run. The project should position its method as a lightweight decoding add-on rather than an encoder replacement.

**relation_to_project_claims**

Use these papers to show that visual speech recognition is mature and encoder progress is strong, while the project's contribution is narrower: improving candidate selection when a recognizer or compressed token map is already fixed.

**limitations_or_risks**

Do not compare raw WER numbers as if they were the same task. Dataset versions, modalities, output units, and training scale differ substantially.

**citation_use**

Related work context and non-direct baseline framing.

**sources**

- LipNet: End-to-End Sentence-level Lipreading, 2016, DOI: 10.48550/arXiv.1611.01599: https://arxiv.org/abs/1611.01599
- Lip Reading Sentences in the Wild, 2017, DOI: 10.1109/CVPR.2017.367: https://openaccess.thecvf.com/content_cvpr_2017/html/Chung_Lip_Reading_Sentences_CVPR_2017_paper.html
- Deep Audio-Visual Speech Recognition, 2018, DOI: 10.48550/arXiv.1809.02108: https://arxiv.org/abs/1809.02108
- AV-HuBERT: Self-Supervised Audio-Visual Speech Recognition, 2022, DOI: 10.48550/arXiv.2201.02184: https://arxiv.org/abs/2201.02184
- End-to-End Audio-Visual Speech Recognition with Conformers, 2021, DOI: 10.48550/arXiv.2102.06657: https://arxiv.org/abs/2102.06657

### Phoneme-target VSR and WFST or lexicon decoding

**bibliographic_identity**

short_name: Phoneme-target and lexicon-constrained visual decoding; representative_sources: Large-Scale Visual Speech Recognition, CTC, ASR CTC decoder documentation

**task_and_units**

This object covers systems that use phonemes or lexicon-constrained word decoding as an intermediate path from visual evidence to text.

**method_or_decoder**

The central pattern is to combine acoustic or visual model scores with a lexicon and language model, often through WFST composition or a CTC decoder with lexicon constraints.

**language_model_or_prior**

The prior is usually a word n-gram, character LM, or lexicon plus grammar graph. It constrains implausible output sequences before or during search rather than applying a post-hoc semantic edit.

**dataset_and_metrics**

Large visual speech systems use in-the-wild video datasets and WER. Documentation examples often use LibriSpeech or ASR corpora but the decoder principle transfers to VSR.

**reported_results**

Phoneme and lexicon-constrained decoding is a standard way to make a weak or ambiguous frame-level recognizer produce word sequences. It provides the closest classical analogue to this project's phonotactic KenLM component.

**retraining_required**

A WFST or lexicon decoder can often be attached without retraining the encoder, but integrating it as the primary first-pass decoder can require engineering changes and matched tokenization.

**cost_latency_reporting**

WFST and lexicon decoding can be efficient, but graph size, vocabulary, and beam width affect latency and memory. This project uses a lighter post-hoc rank fusion rather than full WFST first-pass integration.

**relation_to_project_claims**

This literature supports the claim that language and lexicon constraints are legitimate decoding priors. It also sets a stronger future-work baseline: first-pass WFST or lexicon decoding may recover more than a post-hoc reranker.

**limitations_or_risks**

A paper should not imply that post-hoc RRF+KenLM is equivalent to full WFST decoding. The comparison is methodological motivation, not a direct replacement.

**citation_use**

Method motivation and future-work comparator.

**sources**

- Large-Scale Visual Speech Recognition, 2018, DOI: 10.48550/arXiv.1807.05162: https://arxiv.org/abs/1807.05162
- Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks, 2006, DOI: 10.1145/1143844.1143891: https://doi.org/10.1145/1143844.1143891
- ASR inference with CTC decoder tutorial, 2022: https://docs.pytorch.org/audio/main/tutorials/asr_inference_with_ctc_decoder_tutorial.html

### CTC beam search, lexicon constraints, shallow fusion, and KenLM

**bibliographic_identity**

short_name: CTC, shallow fusion, and KenLM decoding; representative_sources: CTC, KenLM, Deep AVSR, PyTorch CTC decoder

**task_and_units**

This object covers sequence decoding from frame-level or token-level recognizers, including CTC beam search and external language model constraints.

**method_or_decoder**

CTC beam search keeps multiple prefix hypotheses. Shallow fusion adds an external LM score during decoding, while lexicon decoders restrict candidates to legal word sequences. KenLM provides fast n-gram scoring.

**language_model_or_prior**

The prior can be a word n-gram, character n-gram, RNN LM, Transformer LM, or phoneme n-gram. The project uses a small phoneme 5-gram as a phonotactic prior and fuses ranks rather than calibrated scores.

**dataset_and_metrics**

The sources cover ASR and VSR settings. Metrics are usually WER and sometimes CER; the project additionally reports SeqAcc, degradation rate, changed outputs, and oracle headroom.

**reported_results**

The literature establishes that external LMs often improve CTC decoding, but score calibration and LM weight tuning are recurring concerns. This motivates rank-level fusion when sources have incompatible scales.

**retraining_required**

No retraining is needed for attaching an external n-gram LM to a compatible decoder, although building the LM and matching tokenization are required.

**cost_latency_reporting**

KenLM is designed for fast and memory-efficient n-gram queries. Runtime cost is dominated by the number of candidate sequences and their length.

**relation_to_project_claims**

This is direct support for the project's KenLM phonotactic component. The paper should emphasize that it uses KenLM as a weak prior over candidate ranks, not as a fully integrated first-pass decoder.

**limitations_or_risks**

LM training text must be independent from evaluation transcripts. If the project reports LRS3 results, the paper should keep the Enron-only LM provenance visible.

**citation_use**

Direct method motivation for CTC, KenLM, and shallow-fusion context.

**sources**

- KenLM: Faster and Smaller Language Model Queries, 2011: https://aclanthology.org/W11-2123/
- Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks, 2006, DOI: 10.1145/1143844.1143891: https://doi.org/10.1145/1143844.1143891
- Deep Audio-Visual Speech Recognition, 2018, DOI: 10.48550/arXiv.1809.02108: https://arxiv.org/abs/1809.02108
- Decoding with Language Models: Shallow Fusion, 2023: https://k2-fsa.github.io/icefall/decoding-with-langugage-models/shallow-fusion.html

### LLM and neural language-model n-best rescoring

**bibliographic_identity**

short_name: Neural and LLM rescoring for ASR n-best lists; representative_sources: Deep AVSR shallow fusion, Conformer AVSR, ProGRes

**task_and_units**

This object covers rescoring of candidate transcripts or token sequences with neural language models or instruction-tuned LLMs.

**method_or_decoder**

The common pattern is two-pass decoding: a first-pass decoder generates an n-best list, then a stronger language model, neural scorer, or LLM selects or reorders candidates.

**language_model_or_prior**

The prior ranges from RNN and Transformer LMs to prompted generative LLMs. The project uses a deterministic LLM plausibility score and then converts scores to within-utterance ranks for RRF.

**dataset_and_metrics**

Most sources report ASR or AVSR WER. The project's SeqAcc and degradation-rate reporting should be explained as task-specific diagnostics rather than a replacement for WER.

**reported_results**

Neural and LLM rescoring can improve recognition, especially when the correct or better hypothesis already appears in the candidate set. The literature also shows that rescoring is bounded by oracle quality and candidate diversity.

**retraining_required**

Prompted LLM rescoring may not require training, but it can require paid or hosted inference. Neural LM rescoring may require model training or domain adaptation.

**cost_latency_reporting**

LLM rescoring adds per-utterance inference cost and latency. This is why the project reports token counts and supports length gates and candidate budgets.

**relation_to_project_claims**

This literature justifies using an LLM as one weak signal but warns against relying on it alone. RRF+KenLM should be framed as conservative fusion that limits calibration and hallucination risks.

**limitations_or_risks**

LLMs can over-regularize names, codes, or structured strings, and may produce confident but unsupported preferences. Entity freezing and fallback behavior should remain visible in the method.

**citation_use**

Method motivation and limitation for LLM plausibility scoring.

**sources**

- ProGRes: Prompted Generative Rescoring on ASR n-Best, 2024, DOI: 10.48550/arXiv.2409.00217: https://arxiv.org/abs/2409.00217
- Deep Audio-Visual Speech Recognition, 2018, DOI: 10.48550/arXiv.1809.02108: https://arxiv.org/abs/1809.02108
- End-to-End Audio-Visual Speech Recognition with Conformers, 2021, DOI: 10.48550/arXiv.2102.06657: https://arxiv.org/abs/2102.06657

### ROVER, MBR, RRF, and rank or system combination

**bibliographic_identity**

short_name: System combination and rank fusion; representative_sources: ROVER, MBR ASR, Reciprocal Rank Fusion

**task_and_units**

This object covers combining multiple recognizer outputs, candidate rankings, or decision criteria into a final sequence.

**method_or_decoder**

ROVER aligns and votes over recognizer outputs, MBR selects hypotheses that minimize expected loss, and RRF combines ranked lists by reciprocal rank without requiring calibrated score magnitudes.

**language_model_or_prior**

These methods do not require a language model, but they can combine outputs or ranks produced by language models, acoustic models, phonotactic priors, or semantic scorers.

**dataset_and_metrics**

ROVER and MBR are historically evaluated with WER in ASR. RRF was proposed for information retrieval, but its score-calibration advantage transfers naturally to heterogeneous candidate rankings.

**reported_results**

The shared result is that combination can outperform a single source when the sources make partially independent errors. RRF is especially attractive when only rank order is reliable.

**retraining_required**

These are decoding or post-processing methods and generally do not require retraining the base recognizer.

**cost_latency_reporting**

Combination cost depends on candidate count and alignment or ranking work. RRF is cheap because it only requires sorted candidate lists and a damping constant.

**relation_to_project_claims**

This is the direct conceptual support for using RRF over beam, LLM, and KenLM rankings. It also suggests future comparisons against MBR and ROVER-style consensus.

**limitations_or_risks**

RRF ignores score magnitudes. If one source is well calibrated and much stronger than the others, score-based fusion or MBR can outperform plain rank fusion.

**citation_use**

Direct method motivation and future-work comparators.

**sources**

- A post-processing system to yield reduced word error rates: Recognizer Output Voting Error Reduction (ROVER), 1997: https://ieeexplore.ieee.org/document/659110
- Minimum Bayes-Risk Automatic Speech Recognition, 2000, DOI: 10.1006/csla.2000.0138: https://doi.org/10.1006/csla.2000.0138
- Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods, 2009, DOI: 10.1145/1571941.1572114: https://doi.org/10.1145/1571941.1572114

### Candidate diversification and oracle headroom

**bibliographic_identity**

short_name: N-best diversity, beam variants, and oracle analysis; representative_sources: CTC, KenLM, CTC decoder documentation, ProGRes

**task_and_units**

This object concerns how to generate, retain, and analyze diverse candidate sequences before reranking.

**method_or_decoder**

Candidate diversification can come from beam-width changes, length penalties, alternative decoding parameters, exact or accelerated top-k search, and merged n-best lists. Oracle analysis measures whether better outputs are present before reranking.

**language_model_or_prior**

Candidate generation may be LM-free or LM-constrained. The project's candidate pool is diversified first, then LLM and KenLM rankings are applied downstream.

**dataset_and_metrics**

Relevant metrics include candidate count, oracle WER, oracle retention, lattice size, latency, and final WER or SeqAcc after reranking.

**reported_results**

The literature supports the idea that stronger rescoring cannot help if the n-best list lacks a good hypothesis. CTC beam search, language-model constrained decoding, and prompted n-best rescoring all depend on exposing useful alternatives before final selection.

**retraining_required**

Decoder changes usually do not require retraining, but exact or accelerated search may need implementation changes in the decoding stack.

**cost_latency_reporting**

Candidate budget is a central cost driver. Larger n-best lists increase reranking opportunity and compute cost; exact or accelerated search tries to improve that tradeoff.

**relation_to_project_claims**

This supports the project's merged n-best and oracle-headroom analysis. It also motivates reporting candidate budgets and latency next to accuracy gains.

**limitations_or_risks**

Oracle headroom is not achieved performance. The paper should keep oracle WER as an upper-bound diagnostic rather than a claimed result.

**citation_use**

Method motivation for candidate diversification and oracle reporting.

**sources**

- Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks, 2006, DOI: 10.1145/1143844.1143891: https://doi.org/10.1145/1143844.1143891
- KenLM: Faster and Smaller Language Model Queries, 2011: https://aclanthology.org/W11-2123/
- ASR inference with CTC decoder tutorial, 2022: https://docs.pytorch.org/audio/main/tutorials/asr_inference_with_ctc_decoder_tutorial.html
- ProGRes: Prompted Generative Rescoring on ASR n-Best, 2024, DOI: 10.48550/arXiv.2409.00217: https://arxiv.org/abs/2409.00217

### Compressed-token recoverability, noise robustness, and budget tradeoffs

**bibliographic_identity**

short_name: Compression and recoverability framing; representative_sources: Phoneme-to-viseme mappings, KenLM, RRF, ProGRes

**task_and_units**

This object maps external literature to the repository's compressed-token recoverability experiments, where phonemes are collapsed into fewer visual token classes and recovered with search plus priors.

**method_or_decoder**

The project-specific method combines candidate generation, weak semantic and phonotactic priors, and rank fusion. External analogues include phoneme-to-viseme mapping analysis, language-model constrained decoding, and rank fusion.

**language_model_or_prior**

The external literature supports both local phonotactic priors and global semantic rescoring. The project intentionally keeps these as weak, auditable signals.

**dataset_and_metrics**

The repository reports SeqAcc, WER, CER, oracle WER, candidate counts, budget proxies, noise robustness, and degradation rates. External sources mostly report WER or mapping quality, so metric alignment must be explicit.

**reported_results**

External sources do not provide a direct benchmark for this exact compressed V2P setup. They support the components and risks rather than validating the project's quantitative results.

**retraining_required**

The project's contribution is decoding-only. Most external analogues can be used as no-retrain post-processing or decoding components, while encoder baselines usually require retraining.

**cost_latency_reporting**

Budget tradeoffs should be reported in candidate count, LLM calls or tokens, KenLM query cost, and latency. The literature supports this because rescoring quality is candidate-budget dependent.

**relation_to_project_claims**

This item should be used to keep the paper honest: external literature justifies why the method is plausible, while the repository's own artifacts provide the quantitative evidence for compressed-token recoverability.

**limitations_or_risks**

Do not cite component literature as if it proves the complete pipeline. Keep local smoke results separate from external peer-reviewed claims and mark smoke-only evidence as non-final.

**citation_use**

Positioning bridge between external literature and local experiment artifacts.

**sources**

- Phoneme-to-viseme mappings: The good, the bad, and the ugly, 2017, DOI: 10.1016/j.specom.2017.07.001: https://doi.org/10.1016/j.specom.2017.07.001
- KenLM: Faster and Smaller Language Model Queries, 2011: https://aclanthology.org/W11-2123/
- Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods, 2009, DOI: 10.1145/1571941.1572114: https://doi.org/10.1145/1571941.1572114
- ProGRes: Prompted Generative Rescoring on ASR n-Best, 2024, DOI: 10.48550/arXiv.2409.00217: https://arxiv.org/abs/2409.00217

### Dataset and generalization constraints for LRS3-style reporting

**bibliographic_identity**

short_name: LRS3 provenance and benchmark comparability; representative_sources: LRS3-TED, Deep AVSR, AV-HuBERT, Conformer AVSR

**task_and_units**

This object covers dataset provenance, benchmark comparability, and external validity for LRS3-style visual speech recognition reporting.

**method_or_decoder**

The dataset literature defines the evaluation substrate. Decoder and rescoring papers then report results on selected versions, subsets, or modality settings.

**language_model_or_prior**

Dataset sources do not prescribe a specific LM, but benchmark comparability depends on whether external text, labels, or evaluation transcripts are used for language-model training.

**dataset_and_metrics**

LRS3 and LRS2 are common in-the-wild AVSR/VSR benchmarks. Reported WER varies with modality, supervision amount, pretraining, self-training, and data preprocessing.

**reported_results**

The main reliable conclusion for this project is not a single leaderboard number but the need to state the subset, duration filter, source IDs, and independence of LM training text.

**retraining_required**

Dataset reporting constraints apply to both trained encoders and no-retrain decoders.

**cost_latency_reporting**

Dataset papers generally emphasize accuracy; the project should additionally report LLM calls, token counts, and latency because rescoring introduces deployment costs absent from many encoder papers.

**relation_to_project_claims**

This supports the project's fail-fast public subset policy and no-LRS3-leak KenLM statement. The report should treat LRS3-500 as a defined evaluation subset rather than a full benchmark replacement.

**limitations_or_risks**

Avoid comparing private generated subsets, smoke subsets, and public benchmark results without provenance. Do not treat LRS3 transcript text as available LM training material.

**citation_use**

Evaluation setup, benchmark caveat, and leakage guardrail.

**sources**

- LRS3-TED: a large-scale dataset for visual speech recognition, 2018, DOI: 10.48550/arXiv.1809.00496: https://arxiv.org/abs/1809.00496
- Deep Audio-Visual Speech Recognition, 2018, DOI: 10.48550/arXiv.1809.02108: https://arxiv.org/abs/1809.02108
- AV-HuBERT: Self-Supervised Audio-Visual Speech Recognition, 2022, DOI: 10.48550/arXiv.2201.02184: https://arxiv.org/abs/2201.02184
- End-to-End Audio-Visual Speech Recognition with Conformers, 2021, DOI: 10.48550/arXiv.2102.06657: https://arxiv.org/abs/2102.06657

## Project Evidence Separation

The generated bibliography aggregates only `sources` entries from result JSON files. Local project paths named in relation fields remain provenance notes for this repository and must not be cited as external evidence.
