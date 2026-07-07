## 1. Overall score out of 6

**4 / 6 — Weak Accept**

## 2. Confidence out of 5

**4 / 5**

## 3. Main strengths

- Three-regime deployment accounting with JSON artifacts.
- External baselines prove LLM gain is not generic fusion.
- 5-fold stability and gpt-4o-mini proxy ablation are deployment-relevant.
- Cache-seeding disclosure added in abstract/setup (iter_012 revision).

## 4. Main weaknesses

- Live cached median requires prior stored-pool cache population.
- KenLM from 500 Enron sentences is too weak for general phonotactic conclusions.
- No streaming/API-fallback characterization.
- Cold-cache 80-utt subset is prefix-ordered, not random.

## 5. Blocking issues

- RC1 (cache seeding): addressed in revision prose.
- RC2 (KenLM scope): addressed in method section.
- Speaker generalization remains open.

## 6. Whether this reviewer score is >4

**No (at threshold).**
