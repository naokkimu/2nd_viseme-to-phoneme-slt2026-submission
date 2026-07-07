# OpenReview Field Packet — IEEE SLT 2026

Generated from `main.tex`, `sections/00-abstract.tex`, and `\IEEEkeywords{}`.

## Title*

Stored-Pool LLM Reranking and Recoverability Analysis for Compressed Viseme-to-Phoneme Decoding

## Track*

Regular Paper

## Authors*

needs_user_decision — confirm OpenReview profile names before submit

## Keywords*

visual speech recognition, viseme-to-phoneme, LLM reranking, phonotactics, recoverability

## AI Generated Content Disclosure*

needs_user_decision — LLM drafting/editing was used in manuscript preparation; select the venue option that requires camera-ready acknowledgment if applicable

## TL;DR

Stored-pool LLM reranking lifts compressed V2P SeqAcc when merged N-best pools retain recoverable transcripts, but gains depend on collision structure and controlled decoding scope.

## Page Limit Confirmation*

☑ I confirm the paper follows the stated page limits for SLT 2026

## Abstract*

Under compressed phoneme-token maps, merged N-best pools often contain recoverable transcripts that beam scoring misses. We study stored-pool LLM naturalness reranking without retraining the visual encoder, using diversified CTC beams, a KenLM phonotactic prior, and reciprocal rank fusion (RRF). On the LRS3 pub500 subset ($N{=}498$), LLM-only reranking at Top-$K{=}30$ with gate $\leq 12$ lifts beam-best SeqAcc from **68.72%** by **+2.57** points (95% CI **[+1.89, +3.27]**). We quantify when reranking helps through recoverability profiling over collision structure, candidate budget, and map design. Cached stored-pool reranking adds negligible latency; uncached LLM API calls dominate wall time. All experiments use fixed recognizer weights and pre-merged pools under explicit scope limits (Section VIII).

## Ack Track Deadline Policy*

☑ I understand Regular track & Special Session track have earlier internal milestones than the OpenReview deadline.

## Primary Topic*

needs_user_decision — e.g. Speech Recognition / Spoken Language Understanding (confirm venue dropdown)

## Secondary Topic

(optional) omit unless clearly supported by manuscript

## Demo System Data Category*

Not a Demo / System / Data paper

## Special Session Category*

Not a Special Session paper

## Challenge Category*

Not a Challenge paper

## PDF*

Upload: `Stored-Pool LLM Reranking.pdf` (from submission pack)

## Supplementary Material*

Upload: `put_this_zip_to_your_agent_or_llm_chat.zip` (optional; for reviewer/agent audit)

## License*

CC BY 4.0
