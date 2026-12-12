# Evaluation and reliability

## Automated retrieval evaluation

Run the offline retrieval report with:

```powershell
.\.venv\Scripts\python.exe -m smart_document_assistant.evaluate_retrieval
```

The evaluator builds the same in-memory chunk index used by the API, then reports:

- Expected-source recall at the top three retrieved chunks for answerable questions.
- Correct abstentions for questions that the sample documents cannot answer.
- Average local indexed-search latency. This is a small local measurement, not a production benchmark.

The current lexical baseline is expected to miss `vacation_paraphrase`: it does not yet understand that “time off” is a paraphrase of “annual leave.” The report returns a non-zero exit code while any case fails. Keep this failure visible rather than treating a partial score as a passing benchmark.

## Answer review

`data/evaluation_cases.json` also records reference answers and expected answer facts. These are review guidance, not a perfect ground truth. For each answerable case, a human reviewer should confirm that every factual claim is supported by the returned passage and that the source reference points to that passage. For unanswerable cases, the answer should state that the documents do not provide the requested information and should not add facts from general knowledge.

The automated tests use fake answer generators and mocked provider responses. They check that the model receives retrieved passages, citations come from application metadata, unsupported questions do not call the generator, and provider failures map to safe API errors. They do not measure the factual accuracy of a real model response.

The evaluator and tests never call OpenAI. Manually using `POST /questions/answer` with a configured API key sends document passages to the provider and may incur charges.
