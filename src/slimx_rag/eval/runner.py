from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from slimx_rag.answer.generator import INSUFFICIENT_CONTEXT, answer, passage_labels
from slimx_rag.retrieval import RetrievalResult, retrieve
from slimx_rag.settings import EmbedSettings, IndexSettings
from slimx_rag.utils.commons import _atomic_write_text


@dataclass(frozen=True, slots=True)
class EvalCase:
    question: str
    expected_sources: list[str] = field(default_factory=list)
    should_have_answer: bool = True
    expected_evidence: list[dict[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        def nonblank(s: object) -> bool:
            return isinstance(s, str) and bool(s.strip())

        if not nonblank(self.question):
            raise ValueError("question must be a nonempty string")
        if not isinstance(self.expected_sources, list) or not all(map(nonblank, self.expected_sources)):
            raise ValueError("expected_sources must be a list of nonempty paths")
        if not isinstance(self.should_have_answer, bool):
            raise ValueError("should_have_answer must be a boolean")
        if not isinstance(self.expected_evidence, list) or any(
            not isinstance(item, dict) or set(item) != {"source", "quote"} or not all(map(nonblank, item.values()))
            for item in self.expected_evidence
        ):
            raise ValueError("expected_evidence needs source and quote strings")
        if self.expected_evidence and not self.should_have_answer:
            raise ValueError("abstention cases cannot require answer evidence")


@dataclass(frozen=True, slots=True)
class EvalReport:
    cases: list[dict]
    hit_at_k: float | None
    citation_rate: float | None
    insufficient_context_pass_rate: float | None
    evidence_retrieved_rate: float | None = None
    evidence_admitted_rate: float | None = None
    evidence_cited_rate: float | None = None

    def to_markdown(self) -> str:
        def rate(value: float | None) -> str:
            return f"{value:.2f}" if value is not None else "n/a"

        lines = [
            "# SlimX-RAG Demo Evaluation",
            "",
            f"- hit@k: {rate(self.hit_at_k)}",
            f"- citation rate: {rate(self.citation_rate)}",
            f"- insufficient-context pass rate: {rate(self.insufficient_context_pass_rate)}",
            f"- All required quotes retrieved · {rate(self.evidence_retrieved_rate)}",
            f"- All required quotes admitted · {rate(self.evidence_admitted_rate)}",
            f"- All required quotes cited · {rate(self.evidence_cited_rate)}",
            "",
            "| Question | Hit | Cited | Evidence retrieved / admitted / cited | Warnings |",
            "| --- | --- | --- | --- | --- |",
        ]
        for case in self.cases:
            hit = case["hit"] if case["hit"] is not None else "n/a"
            evidence = "n/a"
            if "evidence_retrieved" in case:
                evidence = " / ".join(
                    "yes" if case[k] else "no" for k in ("evidence_retrieved", "evidence_admitted", "evidence_cited")
                )
            lines.append(
                f"| {case['question']} | {hit} | {case['cited']} | {evidence} | {', '.join(case['warnings'])} |"
            )
        return "\n".join(lines) + "\n"


def load_eval_cases(path: Path) -> list[EvalCase]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    cases: list[EvalCase] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"Malformed JSONL in {path} at line {line_no}: {e}") from e
        if not isinstance(obj, dict) or "question" not in obj:
            raise ValueError(f"Malformed eval case in {path} at line {line_no}: expected an object with a 'question'")
        try:
            cases.append(EvalCase(
                question=obj["question"],
                expected_sources=obj.get("expected_sources", []),
                should_have_answer=obj.get("should_have_answer", True),
                expected_evidence=obj.get("expected_evidence", []),
            ))
        except ValueError as exc:
            raise ValueError(f"Malformed eval case in {path} at line {line_no}: {exc}") from exc
    return cases


def run_eval(
    cases: list[EvalCase],
    *,
    index_path: Path,
    embed_settings: EmbedSettings,
    index_settings: IndexSettings,
    model: str,
    state_path: Path | None = None,
    top_k: int = 5,
    timeout: float | None = None,
    max_tokens: int | None = None,
    max_context_chars: int | None = None,
    retriever: Callable[[str], RetrievalResult] | None = None,
) -> EvalReport:
    """Evaluate ``cases``; ``retriever`` lets a host (the HTTP service) supply its own retrieval
    path so evaluation measures exactly what ``/api/retrieve`` serves."""
    rows: list[dict] = []
    for case in cases:
        if retriever is not None:
            retrieval = retriever(case.question)
        else:
            retrieval = retrieve(
                case.question,
                index_path=index_path,
                embed_settings=embed_settings,
                index_settings=index_settings,
                state_path=state_path,
                top_k=top_k,
            )
        result = answer(
            case.question,
            retrieval,
            model=model,
            timeout=timeout,
            max_tokens=max_tokens,
            max_context_chars=max_context_chars,
        )
        retrieved_sources = [
            str(chunk.metadata.get("parent_kb_relpath") or chunk.metadata.get("kb_relpath") or "")
            for chunk in retrieval.chunks
        ]
        expected = set(case.expected_sources) or {e["source"] for e in case.expected_evidence}
        row: dict = {
            "question": case.question,
            "hit": not expected.isdisjoint(retrieved_sources) if expected else None,
            "cited": bool(result.citations),
            "should_have_answer": case.should_have_answer,
            "warnings": result.warnings,
            "retrieved_sources": retrieved_sources,
        }
        if not case.should_have_answer:
            row["abstention_pass"] = (
                result.answer == INSUFFICIENT_CONTEXT and "context_passages_omitted" not in result.warnings
            )
        if case.expected_evidence:
            labels = passage_labels(retrieval, max_context_chars, model=model)
            cited = {i for i, label in labels.items() if label in result.citations}
            texts = [" ".join(chunk.text.split()) for chunk in retrieval.chunks]
            matches: list[set[int]] = []
            for item in case.expected_evidence:
                quote = re.escape(" ".join(item["quote"].split()))
                # Do not credit a substring of a word, signed number or decimal.
                pattern = re.compile(rf"(?<!\w)(?<!\d[.,:])(?<![+\-−]){quote}(?!\w|[.,:]\d)")
                matches.append({
                    i for i, source in enumerate(retrieved_sources)
                    if source == item["source"] and pattern.search(texts[i])
                })
            row["evidence_retrieved"] = all(matches)
            row["evidence_admitted"] = all(not ranks.isdisjoint(labels) for ranks in matches)
            row["evidence_cited"] = all(not ranks.isdisjoint(cited) for ranks in matches)
        rows.append(row)

    def rate(key: str) -> float | None:
        values = [r[key] for r in rows if r.get(key) is not None and (key != "cited" or r["should_have_answer"])]
        return sum(values) / len(values) if values else None

    return EvalReport(
        cases=rows,
        hit_at_k=rate("hit"),
        citation_rate=rate("cited"),
        insufficient_context_pass_rate=rate("abstention_pass"),
        evidence_retrieved_rate=rate("evidence_retrieved"),
        evidence_admitted_rate=rate("evidence_admitted"),
        evidence_cited_rate=rate("evidence_cited"),
    )


def write_eval_report(report: EvalReport, out_path: Path) -> None:
    if out_path.suffix.lower() == ".json":
        _atomic_write_text(out_path, json.dumps(asdict(report), ensure_ascii=False, indent=2))
    else:
        _atomic_write_text(out_path, report.to_markdown())
