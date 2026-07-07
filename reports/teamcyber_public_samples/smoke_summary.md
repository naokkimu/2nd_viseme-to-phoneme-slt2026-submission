# TeamCyber Public Sample Ingestion

This report summarizes public sample outputs from TeamCyber's SpeechBCI 2024 repository. These are public participant outputs, not neural results produced by this repository.

## Artifact

- Machine-readable artifact: `experiments/teamcyber_public_samples/smoke/artifact.json`
- Test examples with references: 5
- Competition examples with public Llama2-chat ensemble output and no reference: 5

## Smoke Metrics

- Model 1 test WER: 0.1200
- Model 2 test WER: 0.1486
- Reference-aware best-of-two test WER: 0.1200

The best-of-two value is a diagnostic upper bound over public model outputs, not an LLM deployment result. The public Llama2-chat ensemble samples are preserved for stage-framing examples, but no reference text is available for those competition examples.

## Stage-Framing Use

The artifact separates neural model candidates from candidate selection. It can support a paper table that distinguishes model output generation, ensemble/reranking, and final selected text without claiming that TeamCyber validates this project's custom token mappings.

## Sources

- `notebooks/samples/Llama2chat_ensemble.txt`: https://raw.githubusercontent.com/CIBR-Okubo-Lab/speechBCI_2024/main/notebooks/samples/Llama2chat_ensemble.txt
- `notebooks/samples/model1_competition.txt`: https://raw.githubusercontent.com/CIBR-Okubo-Lab/speechBCI_2024/main/notebooks/samples/model1_competition.txt
- `notebooks/samples/model2_competition.txt`: https://raw.githubusercontent.com/CIBR-Okubo-Lab/speechBCI_2024/main/notebooks/samples/model2_competition.txt
- `notebooks/samples/model1_test.txt`: https://raw.githubusercontent.com/CIBR-Okubo-Lab/speechBCI_2024/main/notebooks/samples/model1_test.txt
- `notebooks/samples/model2_test.txt`: https://raw.githubusercontent.com/CIBR-Okubo-Lab/speechBCI_2024/main/notebooks/samples/model2_test.txt
- `notebooks/samples/target_test.txt`: https://raw.githubusercontent.com/CIBR-Okubo-Lab/speechBCI_2024/main/notebooks/samples/target_test.txt
