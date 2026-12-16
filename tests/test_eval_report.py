from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from slimx_rag.eval.runner import EvalReport, load_eval_cases, run_eval, write_eval_report
from slimx_rag.retrieval import RetrievalResult, RetrievedChunk
from slimx_rag.settings import EmbedSettings, IndexSettings


def _report() -> EvalReport:
    return EvalReport(
        cases=[
            {
                "question": "What is X?",
                "hit": True,
                "cited": True,
                "warnings": [],
                "retrieved_sources": ["doc.md"],
            }
        ],
        hit_at_k=1.0,
        citation_rate=1.0,
        insufficient_context_pass_rate=1.0,
    )


def test_write_eval_report_markdown(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "report.md"
    write_eval_report(_report(), out)
    text = out.read_text(encoding="utf-8")
    assert "hit@k: 1.00" in text
    assert "| What is X? | True | True |" in text


def test_write_eval_report_json(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    write_eval_report(_report(), out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == asdict(_report())


def test_load_eval_cases_round_trip(tmp_path: Path) -> None:
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        json.dumps({"question": "Q1", "expected_sources": ["a.md"]})
        + "\n\n"
        + json.dumps({"question": "Q2", "should_have_answer": False})
        + "\n",
        encoding="utf-8",
    )
    cases = load_eval_cases(dataset)
    assert [c.question for c in cases] == ["Q1", "Q2"]
    assert cases[0].expected_sources == ["a.md"]
    assert cases[1].should_have_answer is False


def test_load_eval_cases_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.jsonl"):
        load_eval_cases(tmp_path / "missing.jsonl")

    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_eval_cases(bad)

    no_question = tmp_path / "noq.jsonl"
    no_question.write_text(json.dumps({"expected_sources": []}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="question"):
        load_eval_cases(no_question)


def _evaluate(tmp_path, rows, passages, limit=None):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    chunks = [
        RetrievedChunk(str(i), 1.0, text, {"kb_relpath": source}, "[Report]")
        for i, (source, text) in enumerate(passages)
    ]
    return run_eval(
        load_eval_cases(dataset), index_path=tmp_path / "index", embed_settings=EmbedSettings(),
        index_settings=IndexSettings(), model="fake:grounded", max_context_chars=limit,
        retriever=lambda q: RetrievalResult(q, chunks, {}, 0),
    )


def test_source_counts_exclude_unscored_cases_and_require_the_whole_path(tmp_path):
    report = _evaluate(tmp_path, [
        {"question": "Opening?", "expected_sources": ["a/guide.md"]},
        {"question": "Absent?", "should_have_answer": False},
    ], [("extra/guide.md.old", "Opening in April")])
    assert report.hit_at_k == 0
    assert report.cases[1]["hit"] is None
    assert report.insufficient_context_pass_rate == 1
    assert report.citation_rate == 1
    assert "| Absent? | n/a |" in report.to_markdown()


def test_evidence_tracks_budget_and_actual_citation_even_for_duplicate_labels(tmp_path):
    row = {"question": "Confirmed seating?", "expected_evidence": [{"source": "a", "quote": "12 seats"}]}
    passages = [("a", "Seating proposal for 112 seats"), ("a", "Seating fixed at 12\nseats")]
    report = _evaluate(tmp_path, [row], passages)
    assert report.evidence_retrieved_rate == report.evidence_admitted_rate == 1
    assert report.evidence_cited_rate == 0
    assert "yes / yes / no" in report.to_markdown()
    assert report.insufficient_context_pass_rate is None
    assert "n/a" in report.to_markdown()
    skipped = _evaluate(tmp_path, [row], passages, limit=len(passages[1][1]))
    assert skipped.evidence_cited_rate == 1
    omitted = _evaluate(tmp_path, [row], passages, limit=len(passages[0][1]))
    assert omitted.evidence_retrieved_rate == 1
    assert omitted.evidence_admitted_rate == omitted.evidence_cited_rate == 0


def test_misleading_numeric_substrings_are_not_evidence(tmp_path):
    row = {"question": "Seating?", "expected_evidence": [{"source": "a", "quote": "12"}]}
    report = _evaluate(tmp_path, [row], [("a", "Seating prices 112, 12.50, 1.12 or -12")])
    assert report.evidence_retrieved_rate == 0


def test_each_quote_needs_its_own_expected_source(tmp_path):
    row = {"question": "Compare rates", "expected_evidence": [
        {"source": "a", "quote": "Rate 10"}, {"source": "b", "quote": "Rate 20"},
    ]}
    report = _evaluate(tmp_path, [row], [("a", "Rate 10 and Rate 20"), ("b", "Rate 10")])
    assert report.evidence_retrieved_rate == 0


@pytest.mark.parametrize("bad", [
    {"question": None},
    {"expected_sources": "guide.md"}, {"should_have_answer": "false"},
    {"expected_evidence": [{"source": "a", "quote": " "}]},
    {"expected_evidence": [{"source": "a", "quote": "x"}], "should_have_answer": False},
])
def test_malformed_expectations_are_not_silently_scored(tmp_path, bad):
    with pytest.raises(ValueError, match="line 1"):
        _evaluate(tmp_path, [{"question": "When?", **bad}], [])
