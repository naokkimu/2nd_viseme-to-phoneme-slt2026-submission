# Revision notes — iter_001

## Source
- composite_writing_review.md
- slt_review_simulation.md
- PAPER/source/questions.yaml (Q.problem.*, Q.method.*, Q.result.analysis, Q.result.ablation, Q.limit.registration)

## Changes applied
1. **Abstract**: Problem-first; correlational caveat; oracle headroom contextualized vs gain
2. **Introduction**: Visual speech motivation; enumerated contributions; prerequisite framing
3. **Method**: Pipeline staging; gpt-4o LLM details, caching, privacy (phoneme strings only); transcript-only metric definition
4. **Experiments**: Condition isolation explained; Degrade/Changed defined
5. **Results**: KenLM interpretation softened; bridge to Sec. recoverability; headroom fraction
6. **Recoverability**: Transcript-only scope upfront; calibrate "explains"→"consistent with"; remove SeqAcc column; budget table from expanded sweep evidence
7. **Ablations**: Pre-specified grids; source dropout; K comparison linked to main table
8. **Limitations**: Affirmative scope; correlational boundary explicit
9. **Conclusion**: Conceptual takeaway, not number restatement

## Not addressed (requires new experiments, out of text-only scope)
- Full quantitative ablation table
- Neural VSR baselines
- Latency/memory systems table
