"""Cheap, deterministic metrics (no LLM calls): retrieval quality and abstention."""

import re

from docint.models import Hit

_ABSTAIN = re.compile(
    r"(do(es)? not (contain|mention|provide|specify|state|include|report|discuss)"
    r"|not (mentioned|provided|specified|stated|reported|discussed|available|found)"
    r"|no (information|mention|data|details?)"
    r"|(cannot|can't|unable to) (find|answer|determine)"
    r"|insufficient information)",
    re.IGNORECASE,
)


def retrieval_scores(hits: list[Hit], gold: list[tuple[str, int]]) -> dict[str, float]:
    """Page-level retrieval metrics over the final top-k hits.

    hit    : 1 if any gold page was retrieved
    recall : fraction of gold pages retrieved
    mrr    : 1 / rank of the first gold page (0 if none)
    """
    gold_set = set(gold)
    retrieved = [(h.chunk.doc_id, h.chunk.page) for h in hits]
    found = gold_set & set(retrieved)
    mrr = 0.0
    for rank, key in enumerate(retrieved, start=1):
        if key in gold_set:
            mrr = 1.0 / rank
            break
    return {
        "hit": 1.0 if found else 0.0,
        "recall": len(found) / len(gold_set) if gold_set else 0.0,
        "mrr": mrr,
    }


def is_abstention(answer: str) -> bool:
    """Heuristic: does the answer say the information is not in the sources?"""
    return bool(_ABSTAIN.search(answer))
