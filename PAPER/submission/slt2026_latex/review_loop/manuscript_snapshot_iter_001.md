# Recoverability-Aware Rank Fusion for No-Retrain Viseme-to-Phoneme Decoding

## Abstract
We present a no-retrain decoding upgrade for viseme-to-phoneme (V2P) systems that combines candidate diversification via length-penalty CTC beam variants, LLM plausibility scoring, and a 5-gram ARPAbet phonotactic language model (KenLM) fused by reciprocal rank fusion (RRF). On 500 LRS3 utterances under medium viseme compression, RRF+KenLM improves sequence-level accuracy (SeqAcc) by +2.65 absolute points (95% CI [+1.99, +3.38]) with 5.0% degradation. Recoverability profiling of compressed phoneme-token maps explains where candidate lattices carry enough oracle headroom for such gains, and where collision structure makes recovery structurally impossible. Baseline WER 27.92% and oracle WER 14.56% on the merged N-best pool quantify up to 13.36 points of headroom.

## 1 Introduction
Compressed phoneme-token maps reduce the alphabet a decoder must search, but they merge visually confusable phoneme classes and create hypothesis neighborhoods where many sequences are locally plausible. The beam-best transcript is often not the highest-quality reachable candidate: merged N-best lists reveal measurable oracle headroom that beam scoring alone leaves unexploited.

Reranking and language model rescoring improve decoding only when a recoverable transcript remains in the candidate pool. Under viseme compression, whether that condition holds depends not only on compression rate but on collision structure, candidate budget, and map design. Existing work has not characterized this structural prerequisite independently of recognizer quality.

Contributions: no-retrain decoding upgrade; RRF fusion of beam+LLM+KenLM; +2.65 SeqAcc on LRS3-500; recoverability profiling.

## 2 Method
Fixed CTC V2P recognizer; reranking on N-best from three length-penalty beam variants (α ∈ {-0.2, 0.0, 0.3}), width-30, Top-K merged pool.

LLM plausibility (temp 0), rank-only for RRF. KenLM 5-gram ARPAbet on Enron (LRS3 held out). RRF with k∈{60,90}, optional 12-token gate. Recoverability metrics: WER, SeqAcc, Oracle-N WER, candidate budget.

## 3 Experimental Setup
500 LRS3 utterances, medium-compression map (9 token classes, 39 ARPAbet phonemes). Conditions: RRF (no LM) Top-K=20; RRF+KenLM Top-K=30, gate ≤12, λ=1.0. Metrics: SeqAcc (primary), WER, oracle WER, Degrade, Changed. Statistics: bootstrap CI, sign test, Cliff's δ, McNemar.

## 4 Main Results
Beam SeqAcc 68.73%. RRF +2.32 (CI [1.61, 2.98]) → 71.05%. RRF+KenLM +2.65 (CI [1.99, 3.38]) → 71.38%, 5.0% degrade, 28.6% changed. Sign test p=9.66e-13, Cliff's δ=0.510. Oracle headroom: WER 27.92% → oracle 14.56% (13.36 pt headroom).

## 5 Recoverability Analysis
K=8 random maps: balanced mean WER 0.128 vs unbalanced 0.407; oracle-30 WER 0.040 vs 0.316. Budget sweeps and synthetic noise mentioned but not tabulated in main text.

## 6 Ablations
Top-K 20→30, k=60 vs 90, λ grid, 12-token gate, source dropout — qualitative only, no tables.

## 7 Limitations
Transcript-only recoverability; single map; 500 utterances; LLM cost linear; RRF rank-only; recoverability-to-gain correlational not causal.

## 8 Conclusion
+2.65 SeqAcc, recoverability explains where gains possible.
