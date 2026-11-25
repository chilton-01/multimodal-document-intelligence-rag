import hashlib
from dataclasses import dataclass, field


@dataclass
class Chunk:
    doc_id: str
    page: int
    kind: str  # "text" | "table"
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        digest = hashlib.sha1(self.text.encode()).hexdigest()[:12]
        return f"{self.doc_id}:{self.page}:{self.kind}:{digest}"


@dataclass
class Hit:
    chunk: Chunk
    score: float
