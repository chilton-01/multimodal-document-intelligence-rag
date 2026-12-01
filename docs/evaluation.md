# Evaluation

## How to run

```powershell
# one-time: eval extras and the two public PDFs in eval/docs/ (arXiv 1706.03762 and 1810.04805)
pip install -e ".[eval]"

# retrieval metrics only (no LLM calls)
python -m docint.evaluation.run --no-ragas

# full run; --gen-model / --judge-model pick the answer and judge models
python -m docint.evaluation.run --label baseline --gen-model gemini-3.5-flash-lite --judge-model gemini-3.5-flash-lite

# fill in judge scores that failed (rate limits) without regenerating answers
python -m docint.evaluation.run --rescore eval/results/<report>.json
```

Golden set: `eval/golden.jsonl` (50 questions: text, table, cross-document, and unanswerable).
Reports land in `eval/results/` (gitignored).

## Metrics

| Metric | What it measures | Needs LLM |
|---|---|---|
| hit / recall / MRR | Were the gold pages among the final top-k chunks, and how high | no |
| faithfulness (RAGAS) | Is every claim in the answer supported by the retrieved context | yes |
| answer relevancy (RAGAS) | Does the answer address the question (embedding similarity of regenerated questions) | yes |
| answer correctness (RAGAS) | Agreement with the reference answer (factual + semantic) | yes |
| abstention rate | Unanswerable questions that were declined (phrase heuristic) | no |

## Baseline (text-only pipeline, hybrid + FlashRank, top_k=6)

Generator and judge: `gemini-3.5-flash-lite` (free-tier limits; see caveats).

| | value | target |
|---|---|---|
| faithfulness | 0.970 | > 0.85 |
| answer relevancy | 0.856 | > 0.80 |
| answer correctness | 0.732 | n/a |
| retrieval hit@6 / recall / MRR | 0.891 / 0.859 / 0.709 | n/a |
| abstention on unanswerable | 4/4 | n/a |

By kind: text correctness 0.77, table 0.68, cross-document 0.60 (relevancy 0.55).

## After retrieval fixes (hybrid RRF only, per-document balancing, no reranker)

| | baseline | now |
|---|---|---|
| faithfulness | 0.970 | 0.940 |
| answer relevancy | 0.856 | 0.914 |
| answer correctness | 0.732 | 0.866 |
| retrieval hit / recall / MRR | 0.891 / 0.859 / 0.709 | 1.000 / 0.978 / 0.858 |

Correctness by kind: text 0.885, table 0.854, cross-document 0.732 (n = 3).

Retrieval-only ablations (`--retrieval-only --set key=value`, no LLM calls):

| variant | hit | recall | MRR |
|---|---|---|---|
| FlashRank TinyBERT-L-2 | 0.891 | 0.859 | 0.709 |
| FlashRank MiniLM-L-12 | 0.935 | 0.902 | 0.696 |
| TinyBERT / MiniLM blended with fusion rank | 0.935 | 0.902 | 0.79 |
| no reranker, pool 20 | 1.000 | 0.967 | 0.856 |
| no reranker, pool 10 / 40 | 1.000 | 0.978 / 0.967 | 0.881 / 0.845 |
| no reranker, pool 20, per-document balancing | 1.000 | 0.978 | 0.858 |

The MS-MARCO cross-encoders lowered MRR on these papers, so reranking is off by default
(`rerank_enabled`). Chunk size was not varied: page-level retrieval is already near its ceiling.

## Findings

- Faithfulness is high because the generator declines rather than guesses. The cost is correctness.
- Retrieval is the bottleneck: misses on body-text facts (e.g. BooksCorpus sizes, WordPiece
  vocabulary, training hardware) lead to "the sources do not specify" answers.
- Table questions retrieve the right page but the model often reads the wrong row
  (e.g. BERT-BASE row instead of the largest model), which a page-image (ColPali) path should help.
- Cross-document questions with no `doc_id` filter retrieve from one paper only.

## Caveats

- The judge and the generator are the same model, which inflates scores (self-preference).
  Re-judge with a stronger model before drawing conclusions.
- 2 of 138 judge calls still failed in the baseline run and are excluded from the means.
- Gold labels are page-level and hand-written; treat small differences as noise (n = 46).
