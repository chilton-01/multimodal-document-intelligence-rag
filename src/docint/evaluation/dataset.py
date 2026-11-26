"""Golden-set loading."""

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvalItem:
    id: str
    question: str
    reference: str
    kind: str  # text | table | cross_doc | unanswerable
    doc_id: str | None = None  # None -> search across all ingested documents
    gold: list[tuple[str, int]] = field(default_factory=list)  # (doc_id, page) that hold the answer

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"


def load_golden(path: str | Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            items.append(
                EvalItem(
                    id=row["id"],
                    question=row["question"],
                    reference=row.get("reference", ""),
                    kind=row["kind"],
                    doc_id=row.get("doc_id"),
                    gold=[(g["doc_id"], int(g["page"])) for g in row.get("gold", [])],
                )
            )
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in golden set")
    return items
