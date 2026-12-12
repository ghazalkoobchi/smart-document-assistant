import json
from pathlib import Path
from typing import TypedDict

from document_reader import find_documents, search_documents


class EvaluationCase(TypedDict):
    id: str
    question: str
    expected_source: str | None
    answerable: bool


PROJECT_ROOT = Path(__file__).resolve().parent
DOCUMENTS_DIRECTORY = PROJECT_ROOT / "data" / "documents"
EVALUATION_CASES_FILE = PROJECT_ROOT / "data" / "evaluation_cases.json"
TOP_K = 3


def main() -> None:
    with EVALUATION_CASES_FILE.open(encoding="utf-8") as file:
        cases: list[EvaluationCase] = json.load(file)

    document_paths = find_documents(DOCUMENTS_DIRECTORY)
    passed_cases = 0

    for case in cases:
        # Retrieve all relevant chunks before limiting the number of unique
        # source documents; several top chunks may come from the same file.
        matches = search_documents(case["question"], document_paths, top_k=None)

        retrieved_sources: list[str] = []

        for match in matches:
            source = match.source

            if source not in retrieved_sources:
                retrieved_sources.append(source)

            if len(retrieved_sources) == TOP_K:
                break
        expected_source = case["expected_source"]

        if case["answerable"]:
            passed = (
                expected_source is not None
                and expected_source in retrieved_sources
            )
        else:
            passed = expected_source is None and not retrieved_sources

        status = "PASS" if passed else "FAIL"
        print(
            f"{status} {case['id']}: "
            f"expected={expected_source}, retrieved={retrieved_sources}"
        )

        if passed:
            passed_cases += 1

    print(f"\nEvaluation result: {passed_cases}/{len(cases)} cases passed.")


if __name__ == "__main__":
    main()
