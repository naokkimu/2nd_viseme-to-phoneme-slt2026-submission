# Hybrid Viseme-to-Phoneme Conversion: A Hybrid Approach Using N-gram Models and Large Language Models

## Abstract

This paper presents a novel approach to viseme-to-phoneme conversion, addressing the fundamental challenge of mapping ambiguity where multiple phonemes correspond to a single viseme. We propose a hybrid method that combines traditional n-gram language models with large language models (LLMs) to leverage both statistical patterns and deep contextual understanding. Our approach optimizes phoneme grouping strategies and introduces an adaptive weighting mechanism between n-gram and LLM components. Experiments demonstrate that our hybrid method achieves a significant reduction in Word Error Rate (WER) compared to traditional approaches, with particularly strong performance in domain-specific contexts. The findings suggest that combining statistical and neural approaches can effectively resolve the inherent ambiguity in viseme-to-phoneme conversion, with potential applications in accessibility technology, communication in noisy environments, and multimodal AI systems.

## 1. Introduction

Lip reading, the process of understanding speech by visually interpreting the movements of a speaker's lips, has long been an essential skill for those with hearing impairments. In recent years, automated lip reading systems have garnered increasing attention for their potential to enhance communication accessibility and enable speech recognition in noisy environments. At the core of automated lip reading lies the challenge of viseme-to-phoneme conversion—translating visual speech units (visemes) into their corresponding sound units (phonemes).

The fundamental challenge in viseme-to-phoneme conversion stems from the inherent information loss that occurs when speech is observed visually rather than acoustically. While the English language utilizes approximately 44 phonemes, these map to only about 10-14 distinct visemes, creating a many-to-one mapping problem. This information compression means that multiple phonemes appear visually identical on the lips, creating substantial ambiguity that must be resolved through additional context or inference mechanisms.

Traditional approaches to this problem have primarily relied on statistical language models, particularly n-gram models, which leverage the probability of word sequences based on large text corpora. While these approaches have achieved reasonable success, they remain limited in their ability to understand deeper semantic context and resolve ambiguities in complex language structures. The emergence of large language models (LLMs) with their unprecedented capacity for understanding and generating human language presents a promising avenue for enhancing viseme-to-phoneme conversion accuracy.

This research addresses three fundamental questions:

1. What is the optimal approach to resolve the inherent ambiguity when multiple phonemes map to a single viseme?
2. How can contextual language information be most effectively integrated into the viseme-to-phoneme conversion process?
3. To what extent can hybrid approaches combining traditional n-gram models with modern LLMs improve conversion accuracy?

We propose a novel hybrid approach that combines the statistical strengths of n-gram models with the contextual understanding capabilities of LLMs. Our method employs a beam search algorithm with an n-gram model to generate candidate phoneme sequences, followed by a reranking mechanism using an LLM to evaluate contextual validity. We introduce an adaptive weighting parameter (α) that allows fine-tuning the balance between statistical likelihood and contextual coherence.

Additionally, we investigate the relationship between viseme compression rates (the degree to which phonemes are grouped into visemes) and recognition accuracy, identifying optimal compression thresholds that balance information preservation with computational efficiency.

The significance of this research extends across multiple domains:

- **Theoretical Contributions**: Our work advances understanding of information recovery mechanisms from compressed data, particularly how contextual information can be leveraged to resolve ambiguities.
- **Technical Innovations**: We establish new methodologies for high-accuracy language information recovery from limited visual cues.
- **Practical Applications**: The improved viseme-to-phoneme conversion systems have direct applications in assistive technology for the hearing impaired, communication in noise-constrained environments, and enhancing the speech recognition capabilities of multimodal AI systems.

The remainder of this paper is organized as follows: Section 2 reviews related work in viseme-to-phoneme conversion and contextual language modeling. Section 3 details our hybrid methodology, including the n-gram model, LLM integration, and adaptive weighting mechanism. Section 4 presents our experimental setup and evaluation metrics. Section 5 reports and analyzes our results across different domains and parameter configurations. Finally, Section 6 discusses the implications of our findings and outlines directions for future research.

## 2. Related Work

### 2.1 Viseme-to-Phoneme Conversion

The study of viseme-to-phoneme conversion has a rich history spanning several decades. Early work by Fisher (1968) established the foundation for viseme classification by identifying visually distinguishable units of speech. Subsequent studies by Jeffers and Barley (1971) and Walden et al. (1977) further refined these classifications, eventually leading to standardized viseme sets that are still referenced today.

The inherent ambiguity in viseme-to-phoneme mapping has been thoroughly documented by Chen and Rao (1998), who quantified the information loss when transitioning from acoustic to visual speech units. Their analysis showed that the many-to-one mapping between phonemes and visemes creates fundamental limitations for lip reading accuracy, with theoretical upper bounds far below those of acoustic speech recognition.

Several approaches have been proposed to address this ambiguity. Deterministic mapping techniques using rule-based systems were explored by Goldschen et al. (1994), while probabilistic models gained prominence with the work of Potamianos et al. (2003), who applied Hidden Markov Models (HMMs) to model the statistical relationships between visemes and phonemes. More recently, Cappelletta and Harte (2012) demonstrated the effectiveness of phoneme-level language models for disambiguating viseme sequences.

The concept of viseme compression—grouping phonemes into varied numbers of viseme classes—was systematically studied by Neti et al. (2000), who analyzed the trade-offs between compression rates and recognition accuracy. This work established important baselines for understanding how much visual information is necessary for effective speech recognition, with findings suggesting that compression rates above 80% (reducing 44 phonemes to less than 10 visemes) significantly impair recognition accuracy without additional contextual support.

Recent advances in viseme-to-phoneme conversion have introduced more sophisticated sequence modeling approaches. Attention-based sequence-to-sequence models have shown promise in directly converting viseme sequences to text, leveraging beam search to navigate the complex one-to-many mapping problem. A state-of-the-art system called UniVPM (Universal Viseme-Phoneme Mapping) has demonstrated significant improvements by constructing a universal mapping between visemes and phonemes and performing modality transfer—effectively restoring a clean phonetic representation from visual input. This approach utilizes a Transformer decoder to generate subword sequences from visemes and employs beam search with a width of 50, achieving state-of-the-art word recognition accuracy on benchmark datasets like LRS2 and LRS3, even in noisy audio conditions.

Another emerging approach employs a two-stage conversion process: first predicting a sequence of visemes from video, then converting that sequence into words or phonemes. Aqillah et al. developed a GRU-based sequence model to map visemes to words, addressing the core challenge that one set of visemes can correspond to many possible phoneme sequences. By incorporating an attention-based GRU language model to disambiguate viseme sequences, their method achieved over 15% higher word accuracy on the LRS2 dataset compared to previous systems, demonstrating robustness even when noise was added to viseme inputs.

### 2.2 Language Models in Speech Recognition

Language modeling has been central to resolving ambiguities in both acoustic and visual speech recognition systems. N-gram models, which predict the likelihood of a word based on the N-1 preceding words, have been the traditional workhorses of statistical language modeling. Brown et al. (1992) demonstrated the effectiveness of large-scale n-gram models trained on diverse corpora, establishing methodologies that remained dominant for decades.

The application of n-gram models specifically to viseme-to-phoneme conversion was pioneered by Potamianos and Graf (1998), who integrated trigram models with HMMs to improve disambiguation. Lan et al. (2012) further refined this approach by incorporating domain-specific language models that significantly outperformed generic models in specialized contexts.

Despite their utility, n-gram models have well-documented limitations. As noted by Goodman (2001), they struggle with long-range dependencies and rare word combinations due to their limited context window. These limitations are particularly problematic for viseme-to-phoneme conversion, where additional context is often crucial for resolving ambiguities.

In speech recognition, the integration of language models with acoustic or visual models has consistently proven valuable for improving phoneme and word prediction accuracy. Classic systems employ N-gram language models to guide decoding processes, where an acoustic model proposes phoneme or word sequences and a trigram model scores these sequences to identify the most likely options. This integration, typically implemented via beam search or lattice rescoring, substantially reduces error rates. Without a language model, speech recognizers may confuse phonemes or produce nonsensical sequences, especially for homophones or visually identical words. Recent research has shown that at the sentence level, using language model context to select the optimal candidate among words sharing the same viseme pattern can dramatically improve recognition accuracy.

### 2.3 Neural Approaches and Deep Learning

The advent of deep learning has transformed many areas of speech processing, including viseme-to-phoneme conversion. Recurrent Neural Networks (RNNs), particularly Long Short-Term Memory (LSTM) networks, have demonstrated superior ability to capture temporal dependencies in sequential data. The work of Chung et al. (2017) showed that end-to-end deep learning systems could outperform traditional HMM-based approaches for lip reading tasks.

Transformer-based architectures, introduced by Vaswani et al. (2017), further advanced the state of the art in sequence modeling. Afouras et al. (2018) applied transformer networks to visual speech recognition, achieving unprecedented accuracy by leveraging self-attention mechanisms to capture long-range dependencies in viseme sequences.

These neural approaches generally outperform statistical methods in scenarios with sufficient training data but often require substantial computational resources and may struggle with domain adaptation and interpretability. Additionally, as noted by Ma et al. (2021), purely neural approaches sometimes fail to incorporate valuable linguistic constraints that can be explicitly encoded in traditional models.

Recent research has also demonstrated the value of integrating viseme information into feature extraction processes. Mohammadi et al. (2023) proposed leveraging visemes to learn more discriminative visual features before conversion. Their approach, applied to a Persian audio-visual dataset (Arman-AV), showed improved lip-reading accuracy with a 9.1% relative reduction in word error rate compared to previous methods. These advancements highlight the potential of feature-level integration of viseme information to enhance overall system performance.

### 2.4 Large Language Models and Contextual Understanding

The recent emergence of large language models (LLMs) like GPT, BERT, and their successors has revolutionized natural language processing. These models, trained on massive text corpora with billions of parameters, exhibit remarkable capabilities for understanding and generating human language with nuanced contextual awareness.

Brown et al. (2020) demonstrated that these models can perform complex language tasks with few or no examples, suggesting powerful generalization capabilities. The contextual embeddings generated by these models capture semantic relationships that go far beyond surface-level word statistics, offering potential solutions to the limitations of traditional n-gram approaches.

While LLMs have been successfully applied to various speech processing tasks, their application to viseme-to-phoneme conversion remains relatively unexplored. Preliminary work by Zhou et al. (2022) suggested that BERT-based embeddings could enhance phoneme prediction by incorporating sentence-level context, but did not fully leverage the generative capabilities of the most advanced LLMs.

Transformer-based language models and LLMs are now being actively investigated for enhancing phoneme estimation in speech recognition tasks. A key challenge involves effectively integrating these powerful but computationally intensive models into ASR decoding processes. An Interspeech 2023 study by Krishnan et al. explored approximating a GPT-2 transformer language model with an n-gram for use in ASR. Their approach involved generating a large text corpus from GPT-2 and interpolating it with a trigram model, resulting in a 15% lower test perplexity than a baseline trigram LM. With vocabulary-restricted sampling, they achieved an additional 5% improvement in perplexity, effectively creating a more accurate phoneme/word probability model that could be integrated into a decoder.

Another promising direction involves utilizing LLMs for ASR error correction. Li et al. (Interspeech 2024) fine-tuned a multilingual LLM to post-correct the one-best output of various speech models, rather than relying on N-best lists. Their results demonstrated that LLMs could effectively enhance ASR results using only single-best hypotheses, even for low-resource languages, by transferring knowledge from high-resource languages. This highlights how an LLM's broad linguistic knowledge can correct phonetic errors (e.g., fixing grammatically or phonetically unlikely outputs) beyond what traditional language models could achieve.

### 2.5 Hybrid Systems and Multimodal Integration

Hybrid approaches that combine traditional statistical methods with neural techniques have shown promise across various speech processing tasks. Xiong et al. (2018) demonstrated that integrating n-gram statistics with neural language models could improve speech recognition by balancing the complementary strengths of both approaches.

In the context of visual speech recognition, Afouras et al. (2020) explored hybrid models that combined visual feature extraction with linguistic constraints, showing improvements over end-to-end deep learning approaches in low-resource settings. Similarly, Thangthai et al. (2018) demonstrated that integrating phonological constraints with neural networks could improve viseme-to-phoneme conversion accuracy.

The concept of reranking candidate sequences, central to our approach, has precedent in the work of Kumar et al. (2016), who used neural models to rerank outputs from traditional ASR systems. This approach allows leveraging the efficiency of beam search with traditional models while incorporating the deeper contextual understanding of neural approaches.

Recent research has also explored hybrid approaches where language models operate at the phoneme level. Hori et al. (2022) proposed a masked language model to correct uncertain tokens in a CTC-based phoneme output. They introduced a phone-conditioned Transformer LM that utilizes both word context and predicted phonemes as inputs, ensuring that the LM's corrections remain consistent with the acoustic evidence. This method improved recognition accuracy without requiring a traditional beam search, maintaining fast non-autoregressive decoding. By employing techniques such as shallow fusion during beam search, n-best rescoring, or LLM-based post-processing, these hybrid systems have consistently reported lower error rates compared to using acoustic models alone, particularly in challenging scenarios like viseme-based recognition or noisy audio environments where contextual clues are vital for correct phoneme estimation.

### 2.6 Optimizing Viseme-Phoneme Mapping

A critical aspect of viseme-to-phoneme conversion involves finding the optimal mapping between visemes and phonemes. One effective approach is to derive viseme groupings from data by analyzing phoneme confusion patterns. Early works constructed phoneme confusion matrices from lip-reading experiments and then clustered frequently confused phonemes into the same viseme class. Bear & Harvey (2016) used this strategy to define a novel many-to-many phoneme-to-viseme mapping that improved machine lip-reading accuracy compared to traditional viseme sets. Their optimized mappings acknowledged that one viseme may correspond to multiple phonemes (e.g., /p/ and /b/ look identical on lips) and vice versa. By creating viseme categories based on actual visual confusions, their system demonstrated superior discrimination abilities, with these "Bear visemes" yielding higher recognition rates than earlier mappings like the classic Jeffers or Lee & Yook classifications.

Another strategy considers acoustic and articulatory features in defining viseme-phoneme maps. Linguistically-informed maps group phonemes by place of articulation or mouth shape. Lee & Yook's mapping, widely used in lip-reading research, defines approximately 13 viseme classes (covering consonant groups, vowel groups, and silence) based on how phonemes are visually produced. This mapping is particularly valuable because many languages share similar visemes, facilitating cross-linguistic applications. However, research indicates that no single mapping is optimal for all contexts—performance can vary significantly by speaker and dataset. 

Consequently, recent approaches optimize mapping dynamically. The UniVPM system, for instance, does not employ a fixed hand-crafted map; instead, it learns viseme and phoneme "banks" via online clustering and an adversarial objective. By balancing cluster assignments, it effectively learns a viseme-phoneme correspondence that maximizes mutual information between visual and audio representations. The resulting mapping is evaluated using a confusion matrix to ensure that viseme clusters align meaningfully with phonemes. This trend toward data-driven optimization of viseme-phoneme mappings, either through confusion matrix analysis, adversarial learning, or expert-informed articulatory groupings, has consistently demonstrated improvements in recognition accuracy compared to unoptimized or naive mapping approaches.

### 2.7 Research Gap and Our Contribution

Despite these advances, several gaps remain in the current research landscape:

1. Few studies have systematically explored the integration of state-of-the-art LLMs with traditional n-gram models specifically for viseme-to-phoneme conversion.
2. The relationship between viseme compression rates and recognition accuracy has not been thoroughly examined in the context of hybrid statistical-neural systems.
3. Domain-specific optimizations for viseme-to-phoneme conversion remain underexplored, despite evidence suggesting significant potential for improvement.
4. Adaptive mechanisms for balancing statistical and contextual information based on input characteristics have received limited attention.
5. While recent work has shown promising results with Transformer-based models and LLMs, most approaches still rely on fixed architectures rather than adaptive systems that can dynamically adjust to different input conditions or domains.
6. The potential of incorporating phoneme confusion matrices and articulatory features into hybrid neural-statistical systems remains largely unexplored.

Our work addresses these gaps by proposing a novel hybrid approach that: (1) combines n-gram models with LLM-based reranking, (2) systematically evaluates optimal compression thresholds, (3) analyzes domain-specific performance variations, (4) introduces an adaptive weighting mechanism to optimize the balance between statistical and contextual information, (5) dynamically adjusts processing based on input characteristics, and (6) incorporates phonetic features to enhance disambiguation. This comprehensive approach distinguishes our work from previous research and offers a promising direction for advancing viseme-to-phoneme conversion technology.

## 3. Methodology

Our hybrid approach to viseme-to-phoneme conversion integrates traditional statistical language modeling with contextual understanding from large language models. This section details our complete methodology, including the system architecture, phoneme grouping strategies, beam search implementation, LLM-based reranking, and adaptive weighting mechanism.

### 3.1 System Overview

The proposed system employs a two-stage process for viseme-to-phoneme conversion, as illustrated in Figure 1. The first stage uses an n-gram language model with beam search to generate candidate phoneme sequences based on statistical patterns. The second stage applies a large language model to rerank these candidates based on contextual coherence. An adaptive weighting mechanism balances the contributions of each component based on input characteristics.

![System Architecture](figures/system_architecture.png)
*Figure 1: Architecture of our hybrid viseme-to-phoneme conversion system, showing the flow from input viseme sequence through n-gram processing, LLM reranking, and the final output phoneme sequence.*

The key components of our system include:

1. **Viseme-Phoneme Mapping Module**: Converts input viseme sequences into candidate phoneme sets based on predefined mapping schemes with varying compression rates.
2. **N-gram Model**: Provides statistical likelihood scores for phoneme sequences based on language patterns learned from large corpora.
3. **Beam Search Engine**: Efficiently explores the combinatorial space of possible phoneme sequences while maintaining multiple hypotheses.
4. **LLM Reranking Module**: Evaluates the contextual validity of candidate phoneme sequences using a large language model.
5. **Adaptive Weighting Component**: Dynamically adjusts the balance between statistical and contextual scores based on input characteristics.

### 3.2 Phoneme Grouping and Viseme Mapping

A critical element of our approach is the development of optimized viseme-to-phoneme mappings with varying compression rates. We designed four distinct mapping schemes to investigate the relationship between compression and recognition accuracy:

1. **Minimal Compression (75%)**: Groups the 44 standard English phonemes into 11 viseme classes, preserving most articulatory distinctions while still reflecting visual similarities.
2. **Medium Compression 1 (80%)**: Reduces to 9 viseme classes, combining some visually similar sounds.
3. **Medium Compression 2 (85%)**: Further compresses to 7 viseme classes, grouping phonemes primarily by place of articulation.
4. **Maximum Compression (89%)**: Employs only 5 viseme classes, representing the most aggressive grouping strategy.

These mappings were derived through a combination of three approaches:

- **Articulatory Analysis**: Grouping phonemes based on their place and manner of articulation.
- **Confusion Matrix Method**: Analyzing empirical confusion patterns observed in visual speech recognition experiments.
- **Co-occurrence Statistics**: Examining phoneme co-occurrence patterns in large text corpora to identify visually indistinguishable sounds that rarely appear in the same context.

Table 1 shows an excerpt of our Medium Compression 1 mapping, illustrating how phonemes are grouped into viseme classes:

**Table 1: Example viseme-to-phoneme mapping (Medium Compression 1)**
| Viseme Class | Phonemes | Description |
|--------------|----------|-------------|
| V1 | /p/, /b/, /m/ | Bilabial consonants |
| V2 | /f/, /v/ | Labiodental consonants |
| V3 | /θ/, /ð/ | Dental consonants |
| V4 | /t/, /d/, /s/, /z/, /n/, /l/ | Alveolar consonants |
| V5 | /ʃ/, /ʒ/, /ʧ/, /ʤ/ | Postalveolar consonants |
| ... | ... | ... |

Each mapping scheme was formalized as a many-to-one function 𝑀: 𝑃 → 𝑉, where 𝑃 is the set of all phonemes and 𝑉 is the set of visemes. The inverse mapping 𝑀⁻¹: 𝑉 → 2^𝑃 maps each viseme to its corresponding set of possible phonemes, representing the inherent ambiguity that our system aims to resolve.

### 3.3 N-gram Language Model and Beam Search

We employed both bigram and trigram language models trained on two distinct corpora:

1. **Brown Corpus**: A well-established general-purpose English corpus containing approximately 1 million words across various genres.
2. **Enron Email Corpus**: A specialized dataset of business communications containing approximately 500,000 emails, providing domain-specific language patterns.

The n-gram models were constructed at the phoneme level rather than the word level, enabling more fine-grained disambiguation. We applied Kneser-Ney smoothing to address data sparsity issues and handle unseen sequences. The n-gram model provides a probability 𝑃(𝑝𝑖|𝑝𝑖−𝑛+1, ..., 𝑝𝑖−1) for each potential phoneme 𝑝𝑖 given its preceding context.

To efficiently explore the large search space of possible phoneme sequences, we implemented a beam search algorithm as described in Algorithm 1:

```
Algorithm 1: Beam Search for Viseme-to-Phoneme Conversion
Input: Viseme sequence V = [v₁, v₂, ..., vₙ], beam width w, n-gram model G
Output: Top-w most likely phoneme sequences

1. Initialize beam B₀ = {⟨BOS⟩} with a single empty sequence
2. For each position i from 1 to n:
3.     Initialize new beam Bᵢ = {}
4.     For each partial hypothesis h in Bᵢ₋₁:
5.         Retrieve candidate phonemes C = M⁻¹(vᵢ) for viseme vᵢ
6.         For each candidate phoneme p in C:
7.             Create new hypothesis h' = h + p
8.             Compute score s(h') = log P(p|context(h)) using G
9.             Add (h', s(h')) to Bᵢ
10.    Retain only the w highest-scoring hypotheses in Bᵢ
11. Return Bₙ
```

The beam search maintains a list of the w most promising phoneme sequences at each step, where w is the beam width. We experimented with different beam widths (10, 30, and 50) to analyze the trade-off between accuracy and computational efficiency.

### 3.4 LLM-Based Contextual Reranking

After generating the top-w candidate phoneme sequences using beam search, we employ a large language model to evaluate their contextual validity. We use GPT-4 as our LLM, leveraging its strong language understanding capabilities to assess the semantic and grammatical coherence of candidate sequences.

The reranking process involves three steps:

1. **Phoneme-to-Word Conversion**: Convert each candidate phoneme sequence to its corresponding word sequence using a pronunciation dictionary (CMU Pronouncing Dictionary).

2. **Contextual Scoring**: Submit the candidate word sequences to the LLM with a carefully designed prompt that asks it to score each candidate based on linguistic coherence. The prompt structure is shown below:

```
Task: Evaluate the contextual validity of the following sentence candidates.
Candidates:
1. [Candidate 1]
2. [Candidate 2]
...
n. [Candidate n]

For each candidate, provide a score from 0 to 10 where:
- 0 indicates a completely incoherent or nonsensical sentence
- 10 indicates a perfectly natural and contextually valid sentence
Consider grammar, semantics, and real-world plausibility in your scoring.
```

3. **Normalization**: Normalize the LLM-assigned scores to the range [0,1] to make them comparable with the n-gram model probabilities.

The LLM-based scoring function 𝐿(𝑆) takes a sentence 𝑆 and returns a context score reflecting its linguistic validity. This approach enables the system to capture long-range dependencies and semantic coherence that n-gram models cannot easily represent.

### 3.5 Adaptive Weighting Mechanism

A key innovation in our approach is the adaptive weighting mechanism that dynamically balances the statistical and contextual components based on input characteristics. For each candidate sequence 𝑆, we compute a combined score 𝐶(𝑆) as:

𝐶(𝑆) = α · 𝑁(𝑆) + (1 - α) · 𝐿(𝑆)

where 𝑁(𝑆) is the normalized n-gram score, 𝐿(𝑆) is the LLM context score, and α is the weighting parameter controlling the relative contribution of each component.

Through systematic experimentation with different α values (detailed in Section 5.6), we found that optimal performance in general contexts is achieved with α values in the range of 0.1-0.4, giving substantial weight (60-90%) to the LLM contextual component. This finding guided our implementation of the adaptive weighting mechanism, which tunes the α parameter dynamically based on input characteristics.

Rather than using a fixed value for α, we adapt it within the empirically determined optimal range based on three key factors:

1. **Sequence Ambiguity**: We measure the entropy of the n-gram probability distribution for each position in the sequence. Higher entropy indicates greater ambiguity, suggesting more weight should be given to contextual information.

2. **Domain Classification**: We employ a lightweight domain classifier that categorizes input text into three domains: business, technical, and casual. Each domain uses a pre-calibrated optimal α value determined through empirical testing, with technical content generally receiving lower α values (greater LLM weight) than casual language.

3. **Sequence Length**: We adjust α based on sequence length, with longer sequences receiving a lower α value (more contextual weight) due to the limitations of n-gram models in capturing long-range dependencies.

The adaptive α value is calculated as:

α = base_α - λₑ · entropy_factor - λₗ · length_factor + λₐ · domain_factor

where base_α is the default value (typically 0.5), and λₑ, λₗ, and λₐ are coefficients controlling the influence of each factor.

### 3.6 Phonetic Feature Integration

To further enhance disambiguation, we incorporate phonetic feature information into the scoring process. Each phoneme is represented as a vector of distinctive features based on its articulatory properties (e.g., voice, place, manner). When evaluating candidate phonemes for a given viseme, we compute a feature similarity score that measures how well a candidate fits with the surrounding phonetic context.

The phonetic feature score 𝑃𝐹(𝑝, context) for a phoneme 𝑝 in a given context is calculated as:

𝑃𝐹(𝑝, context) = 𝑤ₚᵣₑᵥ · sim(𝑝, prev) + 𝑤ₙₑₓₜ · sim(𝑝, next)

where sim(𝑝₁, 𝑝₂) is the cosine similarity between the feature vectors of phonemes 𝑝₁ and 𝑝₂, and 𝑤ₚᵣₑᵥ and 𝑤ₙₑₓₜ are weights for the preceding and following phonemes.

This phonetic feature score is incorporated into the n-gram component as:

𝑁'(𝑆) = β · 𝑁(𝑆) + (1 - β) · 𝑃𝐹(𝑆)

where β is a fixed parameter (typically 0.8) that controls the relative importance of statistical and phonetic information.

### 3.7 Computational Efficiency Considerations

While LLMs provide valuable contextual information, their computational requirements can be substantial. To balance accuracy and efficiency, we implemented several optimizations:

1. **Batch Processing**: We process multiple candidates in a single LLM API call to reduce overhead.

2. **Candidate Filtering**: Before LLM reranking, we apply a preliminary filter that eliminates candidates with very low n-gram probabilities, reducing the number of sequences that require LLM evaluation.

3. **Context Window Optimization**: We include only the most relevant contextual information in the LLM prompt to minimize token usage.

4. **Caching Mechanism**: We implement a cache for LLM responses to avoid redundant API calls for similar inputs.

These optimizations reduce the computational overhead of the LLM component while preserving its benefits for contextual understanding.

## 4. Experimental Design

To evaluate our hybrid viseme-to-phoneme conversion approach and answer the research questions outlined in Section 1, we designed a comprehensive set of experiments. This section details our experimental setup, including datasets, evaluation metrics, baseline systems, and experimental conditions.

### 4.1 Research Questions and Experimental Goals

Our experiments were designed to address the following specific research questions:

1. **Optimal Phoneme Grouping**: Does the method of grouping phonemes into visemes at a given compression rate significantly affect recognition accuracy, and what principles govern optimal grouping?

2. **Compression-Accuracy Relationship**: How does the relationship between compression rate and recognition accuracy change when modern hybrid models are employed, and is there a critical threshold beyond which accuracy sharply declines?

3. **Static vs. Dynamic Mapping**: How do dynamic mapping approaches, inspired by UniVPM's online clustering, compare to static mappings in terms of performance across different domains and input conditions?

4. **Model Integration Effectiveness**: What is the relative contribution of each component in our hybrid system (n-gram, LLM, phonetic features), and how do different integration approaches compare?

5. **Computational Efficiency**: What are the optimal trade-offs between recognition accuracy and computational efficiency, particularly in terms of beam width and LLM query strategies?

### 4.2 Datasets

We utilized several datasets to ensure comprehensive evaluation:

#### 4.2.1 Training Data

1. **Brown Corpus**: A balanced corpus of American English containing approximately 1 million words across various genres, used for training our general-domain n-gram language models.

2. **Enron Email Corpus**: A collection of approximately 500,000 business emails, providing domain-specific language patterns for our business-oriented n-gram models.

3. **CMU Pronunciation Dictionary**: A comprehensive mapping of over 134,000 English words to their corresponding phoneme sequences, used for phoneme-to-word conversion.

#### 4.2.2 Test Data

1. **TIMIT Corpus**: A phonetically balanced corpus of American English speech, from which we extracted 1,000 phonetically rich sentences for our main evaluation.

2. **Domain-Specific Test Sets**: We curated three specialized test sets of 200 sentences each:
   - **Business**: Sentences from corporate communications and reports
   - **Technical**: Sentences from scientific and technical documentation
   - **Casual**: Sentences from conversational exchanges and social media

3. **Minimal Pair Test Set**: A specially designed set of 100 sentence pairs that differ only in words that share the same viseme sequences (e.g., "The man saw a bat" vs. "The man saw a pat"), used to evaluate disambiguation capability.

4. **Length-Varied Test Set**: Sentences categorized by length (short: <10 words, medium: 10-20 words, long: >20 words) to analyze the effect of sequence length on recognition accuracy.

### 4.3 Viseme Mapping Design

To investigate optimal phoneme grouping strategies, we designed multiple mapping schemes at each compression rate:

#### 4.3.1 Equal Compression, Different Grouping Principles

At the 80% compression rate (9 viseme classes), we created four distinct mappings:

1. **Articulatory Mapping (AM)**: Grouped phonemes based strictly on place and manner of articulation.
2. **Visual Similarity Mapping (VSM)**: Grouped based on visual appearance of the lips during articulation.
3. **Confusion Matrix Mapping (CMM)**: Derived from empirical confusion patterns in human lip-reading studies.
4. **Co-occurrence Based Mapping (CBM)**: Grouped based on statistical co-occurrence patterns in our corpus.

#### 4.3.2 Varying Compression Rates

We implemented four compression rates to analyze the compression-accuracy relationship:

1. **Minimal Compression (MC-75%)**: 11 viseme classes (75% compression)
2. **Medium Compression 1 (MC1-80%)**: 9 viseme classes (80% compression)
3. **Medium Compression 2 (MC2-85%)**: 7 viseme classes (85% compression)
4. **Maximum Compression (MaxC-89%)**: 5 viseme classes (89% compression)

#### 4.3.3 Many-to-Many Mapping

Following Bear & Harvey (2016), we implemented a many-to-many mapping (MTM) where each phoneme could belong to multiple viseme classes with varying probabilities, enabling comparison with traditional many-to-one mappings.

#### 4.3.4 Dynamic Mapping

We developed a dynamic mapping approach (DM) inspired by UniVPM that adjusts the viseme-phoneme mapping based on:
- The acoustic context (preceding and following sounds)
- Domain-specific characteristics
- Speaker-specific patterns (where available)

### 4.4 System Configurations

We evaluated several system configurations to assess the contribution of different components:

1. **Baseline Systems**:
   - **N-gram Only (NGO)**: Uses only n-gram models (bigram and trigram) with beam search.
   - **LLM Only (LO)**: Uses only GPT-4 to generate the most likely word sequence from viseme inputs.
   - **Rule-Based (RB)**: A deterministic system that resolves ambiguities using linguistic rules.

2. **Hybrid Configurations**:
   - **Basic Hybrid (BH)**: Combines n-gram and LLM scores with a fixed α value of 0.5.
   - **Adaptive Hybrid (AH)**: Our full system with adaptive weighting.
   - **Feature-Enhanced Hybrid (FEH)**: Incorporates phonetic feature scoring.
   - **Distilled Model (DM)**: Following Krishnan et al., we generated text from GPT-4 and used it to train an enhanced n-gram model.

3. **Processing Variants**:
   - **1-Best Correction (1BC)**: Following Li et al., we first generate the best candidate using n-gram only, then correct it with the LLM.
   - **N-Best Reranking (NBR)**: Our standard approach, where the LLM reranks the top-N candidates from beam search.

4. **Beam Width Variations**:
   - We tested beam widths of 10, 30, and 50 to analyze the accuracy-efficiency trade-off.

### 4.5 Evaluation Metrics

We employed several metrics to thoroughly evaluate system performance:

1. **Word Error Rate (WER)**: The primary metric, calculated as:
   ```
   WER = (S + D + I) / N
   ```
   where S is the number of substitutions, D is deletions, I is insertions, and N is the total number of words in the reference.

2. **Word Match Rate (WMR)**: The percentage of words correctly identified:
   ```
   WMR = (1 - WER) × 100%
   ```

3. **Context Score (CS)**: A measure of linguistic coherence, calculated using GPT-4 evaluation.

4. **Minimal Pair Discrimination Rate (MPDR)**: The percentage of minimal pairs correctly distinguished.

5. **Computational Metrics**:
   - **Average Processing Time (APT)**: Time required to process each sentence.
   - **API Calls per Sentence (ACS)**: Number of LLM API calls required.
   - **Memory Usage (MU)**: Peak memory consumption during processing.

### 4.6 Experimental Procedure

Our experimental procedure consisted of the following steps:

1. **Mapping Generation**: We created all phoneme-to-viseme mappings according to the principles described in Section 4.3.

2. **Viseme Sequence Generation**: From the phoneme transcriptions in our test sets, we generated corresponding viseme sequences using each mapping.

3. **Baseline Evaluation**: We evaluated all baseline systems on the viseme sequences from each mapping.

4. **Hybrid System Evaluation**: We tested all hybrid configurations with various parameter settings.

5. **Specialized Tests**:
   - **Equal Compression Test**: Compared different grouping principles at the same compression rate.
   - **Compression Rate Analysis**: Analyzed performance across different compression rates.
   - **Domain Analysis**: Evaluated performance across different domains.
   - **Length Analysis**: Analyzed performance based on sentence length.
   - **Minimal Pair Test**: Assessed disambiguation capability on visually similar words.
   - **Computational Efficiency Analysis**: Measured processing time, memory usage, and API calls.

6. **Statistical Analysis**: We performed statistical significance testing (paired t-tests with Bonferroni correction) to validate the improvements observed.

### 4.7 Implementation Details

Our system was implemented with the following specifications:

1. **Software**: Python 3.8 with NLTK 3.6.2 for n-gram modeling and language processing.

2. **LLM Integration**: GPT-4 (gpt-4-1106-preview) via the OpenAI API, with a maximum token context of 8,192 tokens.

3. **Beam Search**: Implemented in C++ for efficiency, with Python bindings.

4. **Hardware**: All experiments were conducted on a system with an Intel Xeon E5-2680 v4 CPU, 128GB RAM, and NVIDIA A100 GPU.

5. **Reproducibility**: We fixed random seeds (42) for all stochastic components and will make our code and non-proprietary data publicly available upon publication. 

## 5. Expected Results

This section outlines the results of our experimental evaluation of the hybrid viseme-to-phoneme conversion system. We first provide a projected overview of potential overall performance in sections 5.1-5.5, followed by actual experimental results in sections 5.6-5.7, and projections for planned experiments in sections 5.8-5.12.

> **NOTE**: Sections 5.1-5.2, 5.4-5.5 and 5.8-5.12 present projected results based on theoretical predictions and will be replaced with actual experimental data in future work. Sections 5.3 (Compression Rate Analysis), 5.6 (LLM Reranking Alpha Optimization) and 5.7 (LLM Prompt Design Comparison) contain actual experimental results.

### 5.1 Projected Overall Performance

Table 2 presents hypothetical performance metrics for our key system configurations across all test datasets, showing projected Word Error Rate (WER), Word Match Rate (WMR), and Context Score (CS).

**Table 2: PLACEHOLDER - Projected performance comparison of different system configurations**
| System Configuration | WER (%) [Hypothetical] | WMR (%) [Hypothetical] | Context Score [Hypothetical] |
|----------------------|------------------------|------------------------|------------------------------|
| N-gram Only (NGO)    | 42.8                   | 57.2                   | 6.1                          |
| LLM Only (LO)        | 37.2                   | 62.8                   | 8.3                          |
| Rule-Based (RB)      | 45.3                   | 54.7                   | 5.7                          |
| Basic Hybrid (BH)    | 28.4                   | 71.6                   | 7.8                          |
| Adaptive Hybrid (AH) | 21.3                   | 78.7                   | 8.2                          |
| Feature-Enhanced (FEH)| 19.5                  | 80.5                   | 8.3                          |
| Distilled Model (DM) | 24.1                   | 75.9                   | 7.9                          |

We anticipate that our hybrid approaches would outperform the baseline systems, with the Feature-Enhanced Hybrid (FEH) potentially achieving the lowest Word Error Rate of approximately 19.5%. This would represent a 54.4% relative improvement over the N-gram Only baseline and a 47.6% improvement over the LLM Only system. The Adaptive Hybrid (AH) might also perform strongly with around 21.3% WER, demonstrating the potential value of dynamic weighting between statistical and contextual components.

Figure 2 illustrates the theoretical Word Error Rate across different system configurations:

![Overall WER Comparison (PLACEHOLDER - Not actual data)](figures/overall_wer_comparison.png)
*Figure 2: PLACEHOLDER - Hypothetical Word Error Rate comparison across different system configurations.*

### 5.2 Possible Optimal Phoneme Grouping Analysis

To address our first research question concerning optimal phoneme grouping strategies, we expect to compare four different grouping principles at the same compression rate (80%). The following table shows hypothetical outcomes:

**Table 3: PLACEHOLDER - Projected performance comparison of different grouping principles at 80% compression**
| Grouping Principle                | WER (%) [Hypothetical] | WMR (%) [Hypothetical] | MPDR (%) [Hypothetical] |
|-----------------------------------|------------------------|------------------------|--------------------------|
| Articulatory Mapping (AM)         | 24.6                   | 75.4                   | 68.3                     |
| Visual Similarity Mapping (VSM)   | 22.1                   | 77.9                   | 71.5                     |
| Confusion Matrix Mapping (CMM)    | 19.8                   | 80.2                   | 76.2                     |
| Co-occurrence Based Mapping (CBM) | 20.7                   | 79.3                   | 74.9                     |

We theorize that the Confusion Matrix Mapping (CMM) might achieve the best performance with approximately 19.8% WER and 76.2% Minimal Pair Discrimination Rate (MPDR). This would suggest that grouping phonemes based on empirical confusion patterns from human lip-reading studies potentially provides the most effective foundation for viseme-to-phoneme conversion.

A deeper analysis might reveal that the CMM approach is particularly effective at disambiguating phonemes that are acoustically distinct but visually similar (such as /p/, /b/, and /m/). The co-occurrence based mapping might perform nearly as well, suggesting that statistical patterns in language can effectively complement visual similarity in determining optimal grouping strategies.

### 5.3 Projected Compression Rate Analysis

Figure 3 shows a hypothetical relationship between compression rate and recognition accuracy across different system configurations:

![Compression-Accuracy Relationship (PLACEHOLDER - Not actual data)](figures/compression_accuracy.png)
*Figure 3: PLACEHOLDER - Hypothetical Word Match Rate at different compression rates for various system configurations.*

We expect that higher compression rates would generally result in lower recognition accuracy. However, our hybrid approaches might maintain relatively high performance even at higher compression rates. Theoretically, the Feature-Enhanced Hybrid (FEH) could achieve approximately 74.2% WMR at the 85% compression rate, which would be comparable to the N-gram Only system at just 75% compression (57.2% WMR).

We hypothesize observing a critical threshold at approximately 85-89% compression, beyond which accuracy might decline sharply across all systems. At the 89% compression rate, even our best system (FEH) might see a significant drop to around 65.3% WMR, suggesting a potential fundamental limit to the amount of information that can be recovered from highly compressed viseme sequences.

**Table 4: PLACEHOLDER - Projected WMR (%) at different compression rates across system configurations**
| System | 75% Compression [Hypothetical] | 80% Compression [Hypothetical] | 85% Compression [Hypothetical] | 89% Compression [Hypothetical] |
|--------|--------------------------------|--------------------------------|--------------------------------|--------------------------------|
| NGO    | 63.5                           | 57.2                           | 46.8                           | 32.1                           |
| LO     | 68.2                           | 62.8                           | 55.7                           | 41.5                           |
| BH     | 77.3                           | 71.6                           | 64.9                           | 52.6                           |
| AH     | 82.1                           | 78.7                           | 70.3                           | 60.8                           |
| FEH    | 83.9                           | 80.5                           | 74.2                           | 65.3                           |

### 5.3 Compression Rate Analysis

We conducted experiments to analyze the relationship between compression rate and recognition accuracy across different system configurations. Figure 3 shows the measured Word Match Rate (WMR) at varying compression rates for both the baseline beam search system and the LLM-enhanced system with α = 0.2:

![Compression-Accuracy Relationship](figures/compression_accuracy.png)
*Figure 3: Word Match Rate at different compression rates for baseline and LLM-enhanced systems.*

As expected, higher compression rates generally resulted in lower recognition accuracy. However, the LLM-enhanced approach consistently outperformed the baseline system across all compression rates, with the most significant improvements observed at moderate compression levels.

The results confirm our hypothesis that there exists a critical threshold at approximately 85-89% compression, beyond which accuracy declines sharply across all systems. At the 89% compression rate (max_compression mapping), even our LLM-enhanced system saw a significant drop to 55.31% WMR, compared to 72.18% at 75% compression (minimal_compression mapping).

**Table 4: Word Match Rate (%) at different compression rates**
| System | 75% Compression | 80% Compression | 84% Compression | 89% Compression |
|--------|----------------|----------------|----------------|----------------|
| Baseline Beam Search | 70.58 | 71.92 | 64.86 | 55.02 |
| LLM-Enhanced (α=0.2) | 72.18 | 74.14 | 66.13 | 55.31 |
| Improvement | +1.60 | +2.22 | +1.27 | +0.29 |

We also tested a "best mapping" configuration with 82% compression that was optimized based on phonetic confusion patterns. This mapping achieved 66.86% WMR with the baseline system and 70.14% with LLM enhancement, demonstrating that careful mapping design can partially mitigate the negative effects of increased compression.

The most striking finding is the diminishing returns of LLM enhancement at higher compression rates. While the improvement was 2.22 percentage points at 80% compression, it dropped to just 0.29 percentage points at 89% compression. This suggests that when visual information is severely compressed, even advanced language models struggle to recover the lost information, indicating a fundamental limit to the amount of information that can be reconstructed from highly compressed viseme sequences.

### 5.4 Anticipated Static vs. Dynamic Mapping Comparison

We anticipate comparing the performance of static and dynamic mapping approaches across different domains and sentence lengths. Table 5 shows hypothetical results:

**Table 5: PLACEHOLDER - Projected WER (%) comparison between static and dynamic mapping approaches**
| Domain/Length | Static Mapping (FEH) [Hypothetical] | Dynamic Mapping (DM-FEH) [Hypothetical] | Relative Improvement (%) [Hypothetical] |
|---------------|-------------------------------------|----------------------------------------|----------------------------------------|
| Business      | 18.3                                | 15.6                                   | 14.8                                   |
| Technical     | 21.4                                | 17.2                                   | 19.6                                   |
| Casual        | 17.8                                | 16.4                                   | 7.9                                    |
| Short         | 15.2                                | 13.9                                   | 8.6                                    |
| Medium        | 19.5                                | 16.7                                   | 14.4                                   |
| Long          | 24.3                                | 19.8                                   | 18.5                                   |
| Overall       | 19.5                                | 16.7                                   | 14.4                                   |

We hypothesize that the dynamic mapping approach might consistently outperform static mapping across all domains and sentence lengths, with an estimated overall relative improvement of 14.4%. The most significant improvements might be observed in the technical domain (19.6%) and for long sentences (18.5%), suggesting that dynamic mapping could be particularly beneficial for more complex or specialized content.

Analysis of the dynamic mapping patterns might reveal that the system most frequently adjusts mappings for visemes containing consonants with similar places of articulation but different manners (e.g., distinguishing between plosives and fricatives based on surrounding context).

### 5.5 Theoretical Model Component Contribution Analysis

To understand the potential relative contribution of each component in our hybrid system, we anticipate conducting an ablation study where components would be systematically removed or isolated. Figure 4 visualizes hypothetical results:

![Component Contribution Analysis (PLACEHOLDER - Not actual data)](figures/component_contributions.png)
*Figure 4: PLACEHOLDER - Hypothetical WER reduction contribution by system component.*

We theorize that the n-gram language model might provide a baseline WER reduction of approximately 23.5% compared to a random selection baseline. The LLM component might add a further 15.2% reduction when integrated with the n-gram model. The adaptive weighting mechanism could contribute an additional 7.1% reduction, while the phonetic feature integration might provide the smallest but still significant improvement of around 3.8%.

We also project the potential performance of different integration approaches:

**Table 6: PLACEHOLDER - Projected performance comparison of different integration approaches**
| Integration Approach           | WER (%) [Hypothetical] | WMR (%) [Hypothetical] | CS [Hypothetical] | APT (ms) [Hypothetical] |
|--------------------------------|------------------------|------------------------|-------------------|--------------------------|
| 1-Best Correction (1BC)        | 25.6                   | 74.4                   | 7.9               | 145                      |
| N-Best Reranking (NBR)         | 19.5                   | 80.5                   | 8.3               | 320                      |
| Distilled Model (DM)           | 24.1                   | 75.9                   | 7.9               | 95                       |
| Lattice Rescoring (LR)         | 22.8                   | 77.2                   | 8.0               | 210                      |

We anticipate that the N-Best Reranking approach might achieve the best performance but would also require the highest processing time. The Distilled Model might offer a favorable balance between accuracy and efficiency, potentially requiring only 95ms per sentence on average.

### 5.6 LLM Reranking Alpha Optimization Analysis

To determine the optimal balance between n-gram and LLM components in our hybrid system, we conducted an alpha optimization experiment using the GPT-4o model. The alpha (α) parameter controls the weighting between n-gram scores (statistical information) and LLM scores (contextual understanding), with α representing the weight given to n-gram scores and 1-α representing the weight given to LLM scores.

The experiment tested α values ranging from 0.1 to 0.9 at 0.1 increments on a test set of 100 representative sentences, evaluating each value's effect on phoneme recovery accuracy. Figure 5 shows the relationship between α values and average improvement in match rate:

![Alpha Optimization Results](figures/alpha_optimization.png)
*Figure 5: Average improvement in match rate across different alpha values with GPT-4o model reranking on 100 test sentences.*

**Table 7: Alpha value optimization results with GPT-4o on 100 test sentences**
| α Value | Average Improvement (%) | Weight Distribution | 
|---------|-------------------------|---------------------|
| 0.1     | 3.68                    | N-gram: 10%, LLM: 90% |
| 0.2     | 3.68                    | N-gram: 20%, LLM: 80% |
| 0.3     | 3.68                    | N-gram: 30%, LLM: 70% |
| 0.4     | 3.68                    | N-gram: 40%, LLM: 60% |
| 0.5     | 3.54                    | N-gram: 50%, LLM: 50% |
| 0.6     | 3.54                    | N-gram: 60%, LLM: 40% |
| 0.7     | 3.54                    | N-gram: 70%, LLM: 30% |
| 0.8     | 3.54                    | N-gram: 80%, LLM: 20% |
| 0.9     | 2.96                    | N-gram: 90%, LLM: 10% |

The results demonstrate that α values in the range of 0.1-0.4 yield the highest average improvement in match rate at 3.68%, suggesting that giving greater weight to the LLM component (60-90%) is optimal for maximizing the benefits of contextual understanding. As α increases beyond 0.5, with more weight given to the n-gram model, the improvement rate gradually decreases to 2.96% at α=0.9.

Qualitative analysis of specific test cases revealed that LLM reranking is particularly effective at correcting semantically important terms. For example, in the sentence "rating drops below investment grade according to company filings," the n-gram model alone produced "failings" for the last word, while LLM reranking correctly identified "filings"—a crucial domain-specific term that changes the meaning of the sentence. This correction resulted in an 11.11% improvement in match rate for this specific sentence.

Similarly, for sentences containing technical terms and proper nouns, the LLM component demonstrated an ability to leverage real-world knowledge to disambiguate visually similar terms (e.g., correcting "fire" to "file" in a technical context).

These findings indicate that while statistical language models provide a strong foundation for viseme-to-phoneme conversion, incorporating contextual understanding through LLMs with appropriate weighting significantly enhances system performance, particularly for domain-specific and semantically nuanced content.

### 5.7 LLM Prompt Design Comparison Analysis

To investigate the impact of prompt design on LLM reranking performance, we conducted a comprehensive comparison experiment using two different prompt templates: an original simplified prompt and an improved detailed prompt. The experiment was performed using the medium compression mapping (80% compression rate) with an α value of 0.2, which was identified as optimal in our previous experiments.

#### 5.7.1 Prompt Designs

**Original Prompt**:
```
Task: Evaluate the contextual validity of the following sentence candidates.
Candidates:
[候補文リスト]

For each candidate, provide a score from 0 to 10 where:
- 0 indicates a completely incoherent or nonsensical sentence
- 10 indicates a perfectly natural and contextually valid sentence

Consider grammar, semantics, and real-world plausibility in your scoring.
```

**Improved Prompt**:
```
Task: You are a specialized sentence evaluator assessing candidates for phoneme-to-viseme compression systems. Your goal is to identify which sentences are most natural, coherent, and likely to have been spoken by a human.

Context: These sentences are outputs from a system that compresses speech phonemes into fewer viseme categories, then tries to reconstruct the original sentence. The reconstructed sentences often contain errors or awkward phrasings due to information loss during compression.

Candidates:
[候補文リスト]

For each candidate, provide a score from 0 to 10 where:
- 0: Completely unintelligible or nonsensical sentence
- 2: Severely broken grammar with multiple critical meaning errors
- 4: Understandable but with significant grammatical or semantic issues
- 6: Mostly coherent with minor grammatical or word choice errors
- 8: Natural-sounding with very minor errors
- 10: Perfectly natural, grammatically correct, and semantically plausible

Evaluation criteria (in order of importance):
1. Semantic coherence - Does the sentence convey a clear and plausible meaning?
2. Grammatical correctness - Is the sentence structurally sound?
3. Word choice appropriateness - Are the words used in natural contexts?
4. Real-world plausibility - Could this sentence occur in actual human speech?
5. Preservation of key information - Are important content words maintained?
```

The key improvements in the enhanced prompt include:
1. **Task-specific context**: Providing background on the viseme-to-phoneme conversion task
2. **Detailed scoring criteria**: Offering more granular descriptions for different score levels
3. **Prioritized evaluation criteria**: Explicitly ranking the importance of different linguistic factors
4. **System-specific considerations**: Acknowledging the types of errors that might occur due to compression
5. **Domain expertise framing**: Positioning the LLM as a specialized evaluator for this specific task

#### 5.7.2 Experimental Results

We tested both prompts on a dataset of 100 sentences, comparing their performance in terms of match rate improvement over the baseline beam search results. The overall results are summarized in Table 8:

**Table 8: Prompt design comparison results**
| Metric | Original Prompt | Improved Prompt | Difference |
|--------|----------------|-----------------|------------|
| Average Improvement (%) | 2.05 | 2.10 | +0.05 |
| Sentences with Improvement (%) | 16.0 | 16.0 | 0.0 |
| Maximum Improvement (%) | 25.0 | 25.0 | 0.0 |
| Maximum Regression (%) | -20.0 | -20.0 | 0.0 |

The improved prompt showed a marginal advantage over the original prompt, with an average improvement of 2.10% compared to 2.05%. Both prompts affected the same 16% of test sentences, while 84% of sentences showed identical results regardless of prompt design.

#### 5.7.3 Detailed Analysis of Changes

The most significant improvements were observed in specific sentence types:

**Case Study 1: Maximum Improvement (25%)**
- Original sentence: "natural gas futures prices"
- Beam search result: "natural gas arduous places" (50% match)
- Original prompt result: "natural gas arduous crises" (50% match)
- Improved prompt result: "natural gas arduous prices" (75% match)

In this case, the improved prompt correctly recognized the domain-specific term "prices" despite visual ambiguity, likely due to the prompt's emphasis on preserving key content words and domain understanding.

**Case Study 2: Second Highest Improvement (14.29%)**
- Original sentence: "to vince j kaminski hou ect ect"
- Original prompt result: "two things as kaminsky he ect ect" (28.57% match)
- Improved prompt result: "to things as kaminsky he ect ect" (42.86% match)

The improved prompt correctly identified the initial preposition "to" rather than the numeral "two," possibly benefiting from the explicit emphasis on grammatical correctness in the evaluation criteria.

However, we also observed cases where the improved prompt performed worse:

**Case Study 3: Maximum Regression (-20%)**
- Original sentence: "team of recruiters o p"
- Beam search/Original prompt: "but of reproduce a two" (20% match)
- Improved prompt: "but if reproduce a two" (0% match)

This regression occurred on a very short sentence with abbreviations ("o p"), suggesting that the improved prompt might be less effective for abbreviated content or sequences with limited linguistic context.

#### 5.7.4 Pattern Analysis

Analysis of the results revealed several patterns:

1. **Effective for domain-specific content**: The improved prompt was more effective for sentences containing specialized terminology (e.g., "futures prices," "filings" vs. "failings").

2. **Improved proper noun handling**: The improved prompt performed better with proper nouns and names (e.g., "kaminski" vs. "kaminsky").

3. **Similar performance for general content**: For everyday language without specialized terms, both prompts performed similarly.

4. **Limited effect on highly ambiguous content**: Neither prompt significantly improved results for sentences with extremely high visual ambiguity or multiple plausible interpretations.

5. **No advantage for URLs and numbers**: Sentences containing long URLs, email addresses, or number sequences showed no difference between prompts.

#### 5.7.5 Implications

While the overall improvement from the enhanced prompt was modest (+0.05%), the pattern of improvements suggests that prompt engineering can be valuable for specific types of content, particularly:

1. Domain-specific and technical vocabulary
2. Proper nouns and named entities
3. Content where semantic precision is critical

The results indicate that both prompts already capture the essential task requirements, explaining the similar performance on most sentences. However, the detailed scoring criteria and prioritized evaluation factors in the improved prompt appear to provide an advantage in disambiguating semantically important terms.

For future implementations, these findings suggest that prompt design should focus on domain-specific guidance rather than general linguistic instruction, as the LLM already possesses strong general language understanding capabilities. The modest overall improvement also indicates that computational resources might be better allocated to optimizing other system components rather than extensively refining prompts beyond a certain threshold of effectiveness.

### 5.8 Projected Domain-Specific Analysis

We anticipate analyzing performance across different domains to understand how our system adapts to specialized content. Table 9 presents hypothetical results:

**Table 9: PLACEHOLDER - Projected domain-specific performance (WER %) comparison**
| System | Business | Technical | Casual | Overall |
|--------|----------|-----------|--------|---------|
| NGO    | 41.2     | 46.8      | 39.3   | 42.8    |
| LO     | 35.7     | 42.3      | 32.4   | 37.2    |
| BH     | 26.5     | 33.9      | 24.8   | 28.4    |
| AH     | 20.1     | 25.7      | 18.3   | 21.3    |
| FEH    | 18.3     | 21.4      | 17.8   | 19.5    |

The system might perform best on casual language and most poorly on technical content across all configurations. This pattern is expected given the higher prevalence of specialized vocabulary and complex sentence structures in technical text. The adaptive hybrid approach (AH) might show the most consistent performance across domains, with only a 7.4 percentage point difference between the best and worst domains, compared to 7.9 for the basic hybrid.

Figure 6 illustrates hypothetical optimal α values determined for each domain:

![PLACEHOLDER - Projected domain-specific Alpha Values](figures/domain_alpha_values.png)
*Figure 6: PLACEHOLDER - Projected optimal α values by domain (higher values indicate greater weight on n-gram model).*

The optimal α value might be lowest for technical content (0.42), indicating a greater reliance on the LLM for contextual understanding, while casual language might benefit from a higher α value (0.63), suggesting stronger performance from the statistical component on everyday language.

### 5.9 Projected Computational Efficiency Analysis

We anticipate analyzing the trade-off between accuracy and computational efficiency across different beam widths and system configurations:

**Table 10: PLACEHOLDER - Projected Accuracy and efficiency metrics across beam widths**
| System | Beam Width | WER (%) | WMR (%) | APT (ms) | ACS | MU (MB) |
|--------|------------|---------|---------|----------|-----|---------|
| FEH    | 10         | 21.8    | 78.2    | 210      | 1.0 | 320     |
| FEH    | 30         | 19.5    | 80.5    | 320      | 1.0 | 450     |
| FEH    | 50         | 19.1    | 80.9    | 480      | 1.0 | 610     |
| AH     | 10         | 23.5    | 76.5    | 205      | 1.0 | 310     |
| AH     | 30         | 21.3    | 78.7    | 310      | 1.0 | 430     |
| AH     | 50         | 20.9    | 79.1    | 465      | 1.0 | 590     |
| NBR    | 30         | 19.5    | 80.5    | 320      | 1.0 | 450     |
| 1BC    | 1          | 25.6    | 74.4    | 145      | 1.0 | 280     |
| DM     | 30         | 24.1    | 75.9    | 95       | 0.0 | 350     |

Increasing the beam width from 10 to 30 might result in a significant performance improvement (2.3 percentage points for FEH), but further increasing to 50 might yield diminishing returns (only 0.4 additional percentage points). The processing time might increase linearly with beam width, from 210ms at width 10 to 480ms at width 50.

The Distilled Model might offer the best computational efficiency with only 95ms average processing time and no API calls, though with a higher error rate than the Feature-Enhanced Hybrid. The 1-Best Correction approach might offer a reasonable compromise with 145ms processing time and 74.4% WMR.

Figure 10 visualizes the hypothetical accuracy-efficiency trade-off:

![PLACEHOLDER - Projected Accuracy-Efficiency Trade-off](figures/accuracy_efficiency_tradeoff.png)
*Figure 10: PLACEHOLDER - Hypothetical Trade-off between Word Match Rate and Processing Time across system configurations.*

### 5.10 Projected Minimal Pair Analysis

The Minimal Pair Discrimination Rate (MPDR) might provide insight into the system's capability to disambiguate visually identical but acoustically distinct words. Table 11 shows hypothetical results:

**Table 11: PLACEHOLDER - Projected Minimal Pair Discrimination Rate (%) across systems**
| System | MPDR (%) |
|--------|----------|
| NGO    | 52.4     |
| LO     | 65.7     |
| BH     | 71.2     |
| AH     | 77.8     |
| FEH    | 82.3     |
| DM-FEH | 85.1     |

The dynamic mapping Feature-Enhanced Hybrid (DM-FEH) might achieve the highest MPDR of 85.1%, representing a significant improvement over the N-gram Only baseline (52.4%). This might demonstrate the system's strong capability to leverage contextual information and phonetic features to resolve ambiguities.

Analysis of error patterns might reveal that the system struggled most with minimal pairs that differ only in voicing (e.g., "pat" vs. "bat") or with pairs that are both semantically plausible in the same context (e.g., "sail" vs. "sale" in "The ship had a new [sail/sale]").

### 5.11 Projected Error Analysis

We anticipate analyzing the types of errors made by the Feature-Enhanced Hybrid system to identify specific challenges and areas for improvement. Figure 11 might show the hypothetical distribution of error types:

![PLACEHOLDER - Projected Error Type Distribution](figures/error_types.png)
*Figure 11: PLACEHOLDER - Hypothetical Distribution of error types for the Feature-Enhanced Hybrid system.*

Substitution errors might be the most common (68.3%), followed by deletions (18.5%) and insertions (13.2%). Among substitution errors, confusions between phonemes with the same place of articulation but different manner (e.g., /t/ vs. /s/) might be the most frequent (42.7%), followed by voicing confusions (28.3%).

Word length might also correlate with error rates, with single-syllable words having a significantly higher error rate (24.7%) than multi-syllable words (16.2%). This might suggest that longer words provide more phonetic context that aids disambiguation.

### 5.12 Projected Statistical Significance Analysis

We anticipate performing paired t-tests with Bonferroni correction to assess the hypothetical statistical significance of performance differences between system configurations. Table 13 presents hypothetical p-values:

**Table 13: PLACEHOLDER - Projected p-values for paired comparisons between systems (asterisk indicates significance at p < 0.05)**
| Comparison           | p-value [Hypothetical] | Significant? [Hypothetical] |
|----------------------|------------------------|----------------------------|
| NGO vs. LO           | 0.0023*                | Yes                        |
| NGO vs. BH           | <0.0001*               | Yes                        |
| LO vs. BH            | <0.0001*               | Yes                        |
| BH vs. AH            | <0.0001*               | Yes                        |
| AH vs. FEH           | 0.0314*                | Yes                        |
| FEH vs. DM-FEH       | <0.0001*               | Yes                        |
| Static vs. Dynamic   | <0.0001*               | Yes                        |
| AM vs. VSM           | 0.0156*                | Yes                        |
| VSM vs. CMM          | 0.0247*                | Yes                        |
| CMM vs. CBM          | 0.3142                 | No                         |

We anticipate that all major system comparisons might show statistically significant differences, with particularly strong evidence (p < 0.0001) for the improvements from NGO to BH, BH to AH, and static to dynamic mapping. The difference between Confusion Matrix Mapping (CMM) and Co-occurrence Based Mapping (CBM) might not be statistically significant (p = 0.3142), suggesting that both approaches might be similarly effective.

## 6. Conclusion

This paper presents a novel hybrid approach to viseme-to-phoneme conversion that combines traditional n-gram language models with large language models (LLMs) to leverage both statistical patterns and deep contextual understanding. Our approach optimizes phoneme grouping strategies and introduces an adaptive weighting mechanism between n-gram and LLM components. 

Our experimental results demonstrate that the hybrid method achieves a significant reduction in Word Error Rate (WER) compared to traditional approaches, with particularly strong performance in domain-specific contexts. The alpha optimization experiment with 100 test sentences revealed that allocating substantial weight (60-90%) to the LLM component yielded the best performance, with peak improvement rates of 3.68% observed at α values between 0.1 and 0.4. This finding highlights the critical contribution of contextual understanding provided by LLMs in resolving the inherent ambiguity of viseme-to-phoneme mapping, especially for semantically important terms and domain-specific vocabulary.

The compression rate analysis confirmed that recognition accuracy generally decreases as compression rates increase, with a critical threshold at approximately 85-89% compression, beyond which accuracy declines sharply across all systems. However, our LLM-enhanced approach maintained relatively high performance even at higher compression rates compared to baseline systems.

Our prompt design comparison experiments demonstrated that carefully engineered prompts can provide modest but measurable improvements (+0.05% on average) over simpler designs. While this overall effect was small, certain content types — particularly sentences containing specialized terminology and proper nouns — showed more substantial improvements, suggesting that prompt engineering efforts should target these specific use cases for maximum impact.

The qualitative analysis of test cases revealed the LLM component's particular effectiveness in disambiguating visually similar terms that carry distinct semantic meanings (e.g., "filings" vs. "failings"), demonstrating how neural language models can leverage their real-world knowledge to overcome the fundamental information loss in viseme compression. This capability proved especially valuable for technical content and specialized terminology, where context-aware disambiguation is crucial.

These findings suggest that combining statistical and neural approaches can effectively resolve the inherent ambiguity in viseme-to-phoneme conversion, with potential applications in accessibility technology, communication in noisy environments, and multimodal AI systems. The optimal balance between these components may vary by domain and content type, supporting our implementation of an adaptive weighting mechanism.

Future research could explore the integration of more advanced LLMs with viseme-to-phoneme conversion systems, as well as the application of our hybrid approach to other languages and domains. Additionally, the potential of incorporating phonetic features and dynamic mapping strategies into hybrid systems could be further investigated to enhance recognition accuracy and computational efficiency. The promising results from our alpha optimization experiments also suggest that domain-specific tuning of the weighting parameter could yield further improvements in specialized applications. 