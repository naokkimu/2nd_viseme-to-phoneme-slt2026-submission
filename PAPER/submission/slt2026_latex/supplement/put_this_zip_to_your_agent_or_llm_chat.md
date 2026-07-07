# PUT THIS ZIP IN YOUR AGENT / LLM CHAT

Upload the **entire** zip (`put_this_zip_to_your_agent_or_llm_chat.zip`) to your coding agent or LLM session. The main paper PDF is separate and self-contained.

**LLM is the primary path.** `supplement.pdf` (if present) is optional human skim only — agents should read CSV/YAML/MD/JSON.

Project: **Stored-Pool LLM Reranking and Recoverability Analysis for Compressed Viseme-to-Phoneme Decoding** | Venue: **IEEE SLT 2026**

## Prompt (paste after uploading the zip)

```
You are assisting review of an anonymous IEEE SLT 2026 paper: Stored-Pool LLM Reranking and Recoverability Analysis for Compressed Viseme-to-Phoneme Decoding.
The main manuscript PDF is not in this zip. Ingest all text/CSV/YAML/JSON files.

Read order:
1. put_this_zip_to_your_agent_or_llm_chat.md
2. put_this_audit_agent_instructions.md
3. put_this_audit_reviewer_FAQ.yaml
4. put_this_audit_claim_trace.md
5. put_this_audit_evidence_manifest.yaml
6. put_this_audit_deferred_experiments.yaml
7. tables/, reports/, and other bundled subdirs

Verify headline numbers against tables/*.csv.
Use put_this_audit_reviewer_FAQ.yaml before raising objections.
Check put_this_audit_deferred_experiments.yaml before flagging missing experiments.
Do not infer numbers absent from bundled artifacts.
```

## File index

| Priority | Path | Role |
|---:|---|---|
| 1 | `put_this_audit_agent_instructions.md` | Verification workflow |
| 2 | `put_this_audit_reviewer_FAQ.yaml` | Anticipated review Q&A |
| 3 | `put_this_audit_claim_trace.md` | Claim → CSV + SHA256 |
| 4 | `put_this_audit_evidence_manifest.yaml` | Curated artifact index |
| 5 | `put_this_audit_deferred_experiments.yaml` | Out-of-scope experiments |
| 6 | `tables/`, `reports/`, etc. | Evidence files |
| — | `supplement.pdf` | Optional; LLM prefers CSV/YAML |

Also see `put_this_audit_START_HERE.md`.
