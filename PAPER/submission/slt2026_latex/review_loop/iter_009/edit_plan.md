# iter_009 edit plan

## Evidence runs (completed)
1. `tools/run_deployment_profile.py` → deployment_summary.{json,csv}
2. `tools/run_live_pipeline.py` → live_pipeline_summary.{json,csv}
3. `tools/run_map_generalization.py` → map_generalization.{csv,json}

## Manuscript
- Expand Table deploy with stored + live + uncached API rows
- Add live-path results paragraph and map_gen table in Results
- Cross-reference map sensitivity in Ablations
- Soften latency limitation; keep modern-VSR scope caveat

## Instrumentation
- `test_improved_reranking.py`: profile_out, skip_legacy_results, temp cache in /tmp
- `tools/run_{deployment_profile,live_pipeline,map_generalization}.py`
