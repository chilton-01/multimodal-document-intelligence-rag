from docint.evaluation.dataset import load_golden
from docint.evaluation.metrics import is_abstention, retrieval_scores
from docint.models import Chunk, Hit


def _hit(doc: str, page: int) -> Hit:
    return Hit(Chunk(doc, page, "text", f"{doc}-{page}"), 1.0)


def test_retrieval_scores_hit_and_mrr():
    hits = [_hit("bert", 2), _hit("bert", 6), _hit("attention", 3)]
    s = retrieval_scores(hits, [("bert", 6), ("attention", 3)])
    assert s == {"hit": 1.0, "recall": 1.0, "mrr": 0.5}


def test_retrieval_scores_miss():
    s = retrieval_scores([_hit("bert", 1)], [("bert", 6)])
    assert s == {"hit": 0.0, "recall": 0.0, "mrr": 0.0}


def test_doc_id_matters():
    assert retrieval_scores([_hit("attention", 3)], [("bert", 3)])["hit"] == 0.0


def test_abstention_detection():
    assert is_abstention("The sources do not contain any information about this.")
    assert is_abstention("This is not mentioned in the provided documents.")
    assert not is_abstention("BERT-BASE has 12 layers [1].")


def test_golden_file_is_valid():
    items = load_golden("eval/golden.jsonl")
    assert len(items) >= 40
    assert all(i.gold for i in items if i.answerable)
    assert {"text", "table", "cross_doc", "unanswerable"} <= {i.kind for i in items}
