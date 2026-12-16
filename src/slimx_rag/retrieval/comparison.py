"""Bounded support for a question naming two in-scope documents."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from slimx_rag.retrieval.hybrid import HybridResult

Owner = tuple[str, str]  # document and revision within one workspace
Part = tuple[str, Owner]


def _owner(md: dict[str, Any]) -> Owner:
    return md.get("document_id", ""), md.get("content_hash", "")


def comparison_parts(
    question: str, scoped: Iterable[dict[str, Any]], head: list[HybridResult], metadata: dict[str, dict[str, Any]]
) -> list[Part]:
    """Split only at an explicit boundary between two unambiguous multiword titles."""
    titles: dict[str, set[Owner]] = defaultdict(set)
    folded = question.casefold()
    for md in scoped:
        title = str(md.get("own_title") or md.get("source_title") or "").strip().casefold()
        if len(title.split()) >= 2 and title in folded:
            titles[title].add(_owner(md))
    if len(titles) != 2:
        return []
    anchors = []
    for title, owners in titles.items():
        matches = list(re.finditer(r"(?<!\w)" + re.escape(title) + r"(?!\w)", question, re.I))
        if len(owners) != 1 or len(matches) != 1:
            return []
        owner = next(iter(owners))
        if not all(owner):
            return []
        anchors.append((matches[0].start(), matches[0].end(), owner))
    left, right = sorted(anchors)
    if left[2][0] == right[2][0]:
        return []
    between = question[left[1] : right[0]]
    marks = list(re.finditer(r"[?;]\s+", between)) or list(
        re.finditer(r"\b(?:and|while|plus|as well as)\s+", between, re.I)
    )
    if not marks:
        return []
    before = question[: left[1] + marks[-1].start()].strip(" ,;?")
    after = question[left[1] + marks[-1].end() :].strip(" ,;?")
    if min(len(before.split()), len(after.split())) < 4:
        return []
    counts = Counter(_owner(metadata[r.chunk_id]) for r in head)
    parts = sorted([(before + "?", left[2]), (after + "?", right[2])], key=lambda part: counts[part[1]])
    return parts if counts[parts[0][1]] < 2 <= counts[parts[1][1]] else []


def supplement(
    head: list[HybridResult], parts: list[Part], searches: list[list[HybridResult]], metadata: dict[str, dict[str, Any]]
) -> int:
    """Keep the first four and corroborated hits, replace at most two tail passages."""

    def owner(r: HybridResult) -> Owner:
        return _owner(metadata[r.chunk_id])

    weak, strong = parts[0][1], parts[1][1]
    candidates = [r for r in searches[0][:2] if owner(r) == weak]
    confirmed = [r.chunk_id for r in searches[1][:2] if owner(r) == strong]
    if not confirmed or confirmed[0] not in {r.chunk_id for r in head}:
        return 0
    added = 0
    for hit in candidates:
        if any(r.parent_id == hit.parent_id or r.chunk_id == hit.chunk_id for r in head):
            continue
        choices = [
            (owner(r) != strong, i) for i, r in enumerate(head)
            if i >= 4 and owner(r) != weak and r.chunk_id not in confirmed
        ]
        if not choices:
            break
        head.pop(max(choices)[1])
        hit.parent_reason = "named_comparison"
        head.append(hit)
        added += 1
    for i, hit in enumerate(head):
        hit.final_rank = i
    return added
