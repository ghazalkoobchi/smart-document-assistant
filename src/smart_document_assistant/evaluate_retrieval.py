"""Run an offline retrieval evaluation without calling a language model."""

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TypedDict

from .config import load_settings
from .embeddings import LocalTextEmbedder
from .retrieval import InMemoryDocumentIndex


class EvaluationCase(TypedDict):
    id: str
    language: str
    question: str
    expected_source: str | None
    answerable: bool
    reference_answer: str
    expected_answer_facts: list[str]


@dataclass(frozen=True)
class CaseResult:
    """Retrieval outcome for one evaluation question."""

    case_id: str
    expected_source: str | None
    retrieved_sources: tuple[str, ...]
    first_relevant_rank: int | None
    passed: bool
    latency_ms: float


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIRECTORY = PROJECT_ROOT / "data" / "documents"
EVALUATION_CASES_FILE = PROJECT_ROOT / "data" / "evaluation_cases.json"
TOP_K = 3


def evaluate_case(case: EvaluationCase, index: InMemoryDocumentIndex) -> CaseResult:
    """Check source retrieval or abstention and measure indexed search latency."""
    started_at = perf_counter()
    matches = index.search(case["question"], top_k=TOP_K)
    latency_ms = (perf_counter() - started_at) * 1_000

    retrieved_sources = tuple(dict.fromkeys(match.source for match in matches))
    expected_source = case["expected_source"]
    first_relevant_rank = next(
        (
            rank
            for rank, match in enumerate(matches, start=1)
            if expected_source is not None and match.source == expected_source
        ),
        None,
    )

    if case["answerable"]:
        passed = expected_source is not None and expected_source in retrieved_sources
    else:
        passed = expected_source is None and not retrieved_sources

    return CaseResult(
        case_id=case["id"],
        expected_source=expected_source,
        retrieved_sources=retrieved_sources,
        first_relevant_rank=first_relevant_rank,
        passed=passed,
        latency_ms=latency_ms,
    )


def main() -> int:
    """Print per-case results and aggregate retrieval and abstention metrics."""
    with EVALUATION_CASES_FILE.open(encoding="utf-8") as file:
        all_cases: list[EvaluationCase] = json.load(file)

    settings = load_settings()
    cases = [
        case
        for case in all_cases
        if settings.retrieval_mode
        in case.get("retrieval_modes", ["keyword", "hybrid", "semantic"])
    ]
    skipped_cases = len(all_cases) - len(cases)
    embedder = (
        LocalTextEmbedder(settings.embedding_model)
        if settings.retrieval_mode != "keyword"
        else None
    )
    index = InMemoryDocumentIndex(
        DOCUMENTS_DIRECTORY,
        embedder=embedder,
        retrieval_mode=settings.retrieval_mode,
    )
    print(
        f"Retrieval mode: {settings.retrieval_mode} | "
        f"Evaluating {len(cases)} cases; skipped {skipped_cases} mode-specific cases."
    )
    results = [evaluate_case(case, index) for case in cases]

    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(
            f"{status} {result.case_id}: expected={result.expected_source}, "
            f"retrieved={list(result.retrieved_sources)}, "
            f"relevant_rank={result.first_relevant_rank}, "
            f"latency={result.latency_ms:.2f} ms"
        )

    answerable_cases = [case for case in cases if case["answerable"]]
    unanswerable_cases = [case for case in cases if not case["answerable"]]
    answerable_results = [
        result
        for case, result in zip(cases, results)
        if case["answerable"]
    ]
    unanswerable_results = [
        result
        for case, result in zip(cases, results)
        if not case["answerable"]
    ]

    source_hits = sum(result.passed for result in answerable_results)
    correct_abstentions = sum(result.passed for result in unanswerable_results)
    average_latency = sum(result.latency_ms for result in results) / len(results)
    passed_cases = sum(result.passed for result in results)
    reciprocal_rank_sum = sum(
        1 / result.first_relevant_rank
        for case, result in zip(cases, results)
        if case["answerable"] and result.first_relevant_rank is not None
    )
    mean_reciprocal_rank = reciprocal_rank_sum / len(answerable_cases)
    top1_correct = sum(
        (
            result.first_relevant_rank == 1
            if case["answerable"]
            else not result.retrieved_sources
        )
        for case, result in zip(cases, results)
    )
    false_positives = sum(
        bool(result.retrieved_sources) for result in unanswerable_results
    )

    print(
        f"\nExpected-source recall@{TOP_K}: "
        f"{source_hits}/{len(answerable_cases)}"
    )
    print(
        f"Unsupported-question abstention: "
        f"{correct_abstentions}/{len(unanswerable_cases)}"
    )
    print(
        f"Mean reciprocal rank@{TOP_K}: {mean_reciprocal_rank:.3f} "
        f"(answerable cases)"
    )
    print(f"Top-1 correctness: {top1_correct}/{len(cases)}")
    print(
        f"Unsupported-question false positives: "
        f"{false_positives}/{len(unanswerable_cases)}"
    )
    print(f"Average indexed-search latency: {average_latency:.2f} ms")
    print(f"Overall: {passed_cases}/{len(cases)} cases passed.")

    print("\nBy language:")
    for language in dict.fromkeys(case["language"] for case in cases):
        language_cases = [case for case in cases if case["language"] == language]
        language_results = [
            result
            for case, result in zip(cases, results)
            if case["language"] == language
        ]
        language_answerable = [
            (case, result)
            for case, result in zip(language_cases, language_results)
            if case["answerable"]
        ]
        language_unanswerable = [
            (case, result)
            for case, result in zip(language_cases, language_results)
            if not case["answerable"]
        ]
        language_source_hits = sum(
            result.passed for _, result in language_answerable
        )
        language_abstentions = sum(
            result.passed for _, result in language_unanswerable
        )
        language_passes = sum(result.passed for result in language_results)
        print(
            f"  {language}: source recall@{TOP_K} "
            f"{language_source_hits}/{len(language_answerable)}, "
            f"abstention {language_abstentions}/"
            f"{len(language_unanswerable)}, "
            f"overall {language_passes}/{len(language_cases)}"
        )
    return 0 if passed_cases == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
