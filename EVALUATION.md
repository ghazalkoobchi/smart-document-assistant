# Evaluation and reliability

## Automated retrieval evaluation

Run the offline retrieval report with:

```powershell
.\.venv\Scripts\python.exe -m smart_document_assistant.evaluate_retrieval
```

The evaluator builds a temporary in-memory index from the sample documents so
retrieval can be measured without starting the API or touching its SQLite index.
It follows `RETRIEVAL_MODE` from the environment, defaulting to `keyword`. Hybrid
and semantic modes need the optional FastEmbed dependency and a locally cached or
downloadable embedding model.
The sample corpus now includes English, Spanish, and Persian documents. The
multilingual model is downloaded separately on first semantic or hybrid startup;
keyword mode does not need it.
Each case declares its language so the report can show source recall, abstention,
and overall results separately for English, Spanish, and Persian. The current
set adds paraphrased leave-approval and hotel-checkout questions plus unsupported
breakfast questions in each language; it remains a compact development corpus.
Cases can declare `retrieval_modes` when they specifically measure semantic
paraphrase handling; the evaluator skips those cases in keyword mode and reports
the skipped count so that the denominators remain clear.
It reports:

- Expected-source recall at the top three retrieved chunks for answerable questions.
- Correct abstentions for questions that the sample documents cannot answer.
- Mean reciprocal rank for the first chunk from the expected source.
- Top-one correctness and false positives on unsupported questions.
- Average local indexed-search latency. This is a small local measurement, not a production benchmark.
- Per-language source recall, abstention, and overall pass counts.

Expected-source recall asks whether the expected source appears anywhere in the top
three. Mean reciprocal rank also rewards placing its first relevant chunk closer
to the top. Top-one correctness counts an answerable case as correct only when
its expected source is first; an unsupported case is correct only when no source
is returned. These metrics summarize retrieval behavior, not answer-generation
factuality.

Keyword retrieval includes a small, explicit alias list for sample leave-policy
paraphrases and Unicode normalization for Persian. Hybrid and semantic scoring
use multilingual embeddings, not evidence of domain-level accuracy. This small
corpus is useful for catching regressions, but it is too limited to choose a
production cutoff or prove equal quality across languages. The report returns a
non-zero exit code while any applicable case fails; keep this failure visible
rather than treating a partial score as passing.

## Answer review

`data/evaluation_cases.json` also records reference answers and expected answer facts. These are review guidance, not a perfect ground truth. For each answerable case, a human reviewer should confirm that every factual claim is supported by the returned passage and that the source reference points to that passage. For unanswerable cases, the answer should state that the documents do not provide the requested information and should not add facts from general knowledge.

The automated tests use fake answer generators and mocked provider responses. They check that the model receives retrieved passages, citations come from application metadata, unsupported questions do not call the generator, and provider failures map to safe API errors. They do not measure the factual accuracy of a real model response.

The evaluator and tests never call OpenAI. Manually using `POST /questions/answer` with a configured API key sends document passages to the provider and may incur charges.

## Offline security evaluation

Run the deterministic security scenarios without an API key or network request:

```powershell
.\.venv\Scripts\python.exe -m smart_document_assistant.evaluate_security
```

The scenarios check that selected credentials are redacted before provider input,
the provider request has no tools and does not store the response, supported answers
retain application-generated citations, unsupported claims are rejected, and a
secret-bearing answer is not returned. They also check that a generated claim
cannot combine terms from unrelated source sentences. Prompt-injection text is
included as untrusted passage content. These checks cover known cases only; they
do not prove that the system resists arbitrary attacks or that model output is
factually correct.
