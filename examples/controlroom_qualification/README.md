# ControlRoom qualification benchmark

Owner: `src/slimx_rag/eval/qualification/`. Dataset version: `cq-2026-09-25.1`.

This benchmark measures the served SlimX-RAG contract the way ControlRoom uses it: the
runner drives the FastAPI app through `/api/index/file`, `/api/index`, `/api/retrieve`,
`DELETE /api/documents/{id}`, `/ready` and `/api/config` with a Bearer service token.
Nothing is measured through a library shortcut.

## Corpus

A deterministic synthetic corpus (`corpus.py`, fictional company, parts and incidents):
28 documents across two workspaces and three projects, in Markdown, plain text, Python,
real multi-page PDF (30-page manual with repeated headers/footers) and real DOCX (Title,
Heading and table styles). `MANIFEST.json` pins the SHA-256 of every generated file;
`tests/test_qualification.py` refuses a silent corpus change. Workspace `beta` repeats
identifiers that exist in `alpha` (`PX-4471-B`, `LT-0917`, `47.5 kN`) as the strongest
possible cross-workspace lure; project `borealis` shares a workspace with `atlas`.

## Gold cases

`gold.py` holds 71 cases over exact identifiers, alphanumeric part codes, acronyms, file
names, names, dates, numbers, paraphrases, semantic questions, timelines, duplicated terms,
near-duplicate passages, distractors, multi-document questions, a long document, PDF pages,
DOCX/Markdown sections, an updated document, a deleted document, same-workspace/different-
project scope, different-workspace scope, explicit document restriction, no-answer
questions, conflicting passages, single-source facts and ranking ties. ControlRoom
expresses a project as an explicit `document_ids` set, so every scope here is a
`workspace_id` plus that set (a lagging host set keeps the deleted id on purpose).

## Comparing deployments

Run both title modes against the same corpus and model revision on each target.
Check the quality gates before comparing latency. Compare median, p95 and p99
on the same host under similar load. Peak process memory is reported in MiB
where available and as `null` otherwise. The hash provider exercises the service
contract without measuring semantic accuracy.

## Metrics and gate

Per case: hit@1/3/5/8, reciprocal rank, nDCG@8, expected-document coverage, top-1
citation source, page/section locator of the best expected-document result, scope leak
counters (cross-workspace, cross-scope, forbidden document, stale deleted, stale updated
text), in-scope distractor hits, duplicates and distinct documents. The report also records
determinism across two identical passes, restart consistency, index timings, retrieval
latency (median/p95) and peak RSS.

Two frozen acceptance gates, both mandatory (owner decision 2026-09-26):

- `quality-gate.json` — the benchmark's own document titles (`--title-mode benchmark`, the
  default). Unchanged since it was frozen on 2026-09-25; the historical qualification evidence.
- `quality-gate-filename.json` — ControlRoom's title convention (`--title-mode filename`: every
  document is titled by its upload filename, as `routes_documents` sends it). Every threshold is
  copied unchanged from `quality-gate.json`; the file additionally pins `title_mode` and
  `evaluator_version`, so a report from another regime or scoring version fails it.

A `hard` section is provider-neutral and must be zero; `ranking` thresholds apply to the real
CPU model. Do not lower a threshold after seeing post-change results without explicit owner
authorization.

Scoring semantics are versioned (`evaluator_version`, `metrics.EVALUATOR_VERSION`; recorded in
every report). Version 2: in the lifecycle phases, forbidden text counts only inside the revised
document's own chunks (the updated document, the deleted documents); text that legitimately occurs
in another retrieved document is not stale. The global occurrence count remains visible per case
(`forbidden_text_hits_any_document`) and in the report (`forbidden_text_any_document`).

## Running

```bash
# deterministic, offline (also run by the test suite)
python -m slimx_rag.eval.qualification --provider hash --out /tmp/cq-hash

# the real CPU model (sentence-transformers/all-MiniLM-L6-v2, cached; no network, no GPU)
HF_HUB_OFFLINE=1 python -m slimx_rag.eval.qualification --provider hf --out /tmp/cq-hf \
  --gate examples/controlroom_qualification/quality-gate.json

# ControlRoom's title convention (every document titled by its upload filename); same gold and
# corpus, the second mandatory gate.
HF_HUB_OFFLINE=1 python -m slimx_rag.eval.qualification --provider hf --title-mode filename \
  --out /tmp/cq-hf-filename --gate examples/controlroom_qualification/quality-gate-filename.json
```

`--hf-revision` defaults to the image's pinned model commit (`c9745ed1…`) and is recorded in the
report as `hf_revision`; `--title-mode` is recorded as `title_mode`, the scoring version as
`evaluator_version`. `gate-result.json` names the gate file, dataset, evaluator and regime it
was evaluated for.

Outputs: `report.json` (everything, per case), `report.md` (summary, by-tag table,
failing cases), `gate-result.{json,md}` when a gate is supplied (exit code 1 on failure).
