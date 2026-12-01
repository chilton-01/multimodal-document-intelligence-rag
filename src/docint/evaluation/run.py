"""Run the evaluation: ingest docs, answer the golden set, score, write a report.

python -m docint.evaluation.run --limit 5          # smoke
python -m docint.evaluation.run                    # full baseline
"""

import argparse
import asyncio
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from docint.config import Settings, get_settings
from docint.evaluation.dataset import EvalItem, load_golden
from docint.evaluation.metrics import is_abstention, retrieval_scores
from docint.evaluation.ragas_judge import METRICS, RagasJudge
from docint.observability.tracing import flush
from docint.pipeline import Pipeline

TARGETS = {"faithfulness": 0.85, "answer_relevancy": 0.80}
RETRIEVAL = ("hit", "recall", "mrr")


def _mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(mean(vals), 4) if vals else None


def aggregate(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["kind"] != "unanswerable"]
    unans = [r for r in rows if r["kind"] == "unanswerable"]
    summary: dict = {"n_answerable": len(answerable), "n_unanswerable": len(unans)}
    for m in RETRIEVAL:
        summary[m] = _mean([r["retrieval"][m] for r in answerable])
    for m in METRICS:
        summary[m] = _mean([r["ragas"][m] for r in answerable])
    summary["abstention_rate"] = _mean(
        [1.0 if r["abstained"] else 0.0 for r in unans if r["abstained"] is not None]
    )
    by_kind: dict = {}
    for kind in sorted({r["kind"] for r in answerable}):
        sub = [r for r in answerable if r["kind"] == kind]
        by_kind[kind] = {"n": len(sub)} | {
            m: _mean([r["retrieval"][m] for r in sub]) for m in RETRIEVAL
        }
        by_kind[kind] |= {m: _mean([r["ragas"][m] for r in sub]) for m in METRICS}
    summary["by_kind"] = by_kind
    summary["ops"] = ops_summary(rows)
    summary["targets"] = {
        m: {"target": t, "value": summary[m], "met": summary[m] is not None and summary[m] > t}
        for m, t in TARGETS.items()
    }
    return summary


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def ops_summary(rows: list[dict]) -> dict | None:
    """Latency percentiles, token totals and cost; None for reports without per-query stats."""
    stats = [r["stats"] for r in rows if r.get("stats", {}).get("total_ms") is not None]
    if not stats:
        return None
    totals = [s["total_ms"] for s in stats]
    return {
        "n": len(stats),
        "total_ms_p50": _percentile(totals, 0.5),
        "total_ms_p95": _percentile(totals, 0.95),
        "generate_ms_mean": round(mean(s["generate_ms"] for s in stats)),
        "retrieve_ms_mean": round(mean(s["retrieve_ms"] for s in stats)),
        "input_tokens": sum(s["input_tokens"] for s in stats),
        "output_tokens": sum(s["output_tokens"] for s in stats),
        "cost_usd": round(sum(s["cost_usd"] for s in stats), 6),
    }


def print_summary(s: dict) -> None:
    def f(v):
        return "  n/a" if v is None else f"{v:.3f}"

    print(f"\nanswerable={s['n_answerable']}  unanswerable={s['n_unanswerable']}")
    print("retrieval   : " + "  ".join(f"{m}={f(s[m])}" for m in RETRIEVAL))
    print("generation  : " + "  ".join(f"{m}={f(s[m])}" for m in METRICS))
    print(f"abstention  : {f(s['abstention_rate'])} (unanswerable questions correctly declined)")
    if s.get("ops"):
        o = s["ops"]
        print(
            f"latency     : p50={o['total_ms_p50']}ms  p95={o['total_ms_p95']}ms  "
            f"(retrieve~{o['retrieve_ms_mean']}ms, generate~{o['generate_ms_mean']}ms)"
        )
        print(
            f"usage       : {o['input_tokens']} in / {o['output_tokens']} out tokens  "
            f"cost=${o['cost_usd']:.4f}"
        )
    print("\nby kind:")
    for kind, v in s["by_kind"].items():
        cols = "  ".join(f"{m}={f(v[m])}" for m in (*RETRIEVAL, *METRICS))
        print(f"  {kind:<10} n={v['n']:<3} {cols}")
    print("\ntargets:")
    for m, t in s["targets"].items():
        verdict = "PASS" if t["met"] else "FAIL"
        print(f"  {m:<17} target > {t['target']:.2f}  got {f(t['value'])}  {verdict}")


def _query_with_retry(pipe: Pipeline, item: EvalItem, top_k: int, attempts: int = 5):
    for attempt in range(1, attempts + 1):
        try:
            return pipe.query(item.question, doc_id=item.doc_id, top_k=top_k)
        except Exception as exc:  # dropped connections, 429s, 5xx
            if attempt == attempts:
                raise
            print(f"  {item.id}: {type(exc).__name__}; retry {attempt}/{attempts - 1} in 20s")
            time.sleep(20)


async def evaluate(
    items: list[EvalItem],
    pipe: Pipeline,
    top_k: int,
    judge: RagasJudge | None,
    retrieval_only: bool = False,
) -> list[dict]:
    rows: list[dict] = []
    for n, item in enumerate(items, start=1):
        t0 = time.perf_counter()
        if retrieval_only:
            sources, answer, stats = pipe.retrieve(item.question, item.doc_id, top_k), "", {}
        else:
            ans = _query_with_retry(pipe, item, top_k)
            sources, answer, stats = ans.sources, ans.answer, ans.stats
        latency = round(time.perf_counter() - t0, 2)
        print(f"[{n}/{len(items)}] {item.id} ({latency}s)")
        rows.append(
            {
                "id": item.id,
                "kind": item.kind,
                "question": item.question,
                "reference": item.reference,
                "answer": answer,
                "latency_s": latency,
                "stats": stats,
                "retrieved": [
                    {"doc_id": h.chunk.doc_id, "page": h.chunk.page, "kind": h.chunk.kind}
                    for h in sources
                ],
                "contexts": [h.chunk.text for h in sources],
                "retrieval": retrieval_scores(sources, item.gold)
                if item.answerable
                else {m: None for m in RETRIEVAL},
                "abstained": None if retrieval_only else is_abstention(answer),
                "ragas": {m: None for m in METRICS},
            }
        )

    if judge is not None:
        todo = [r for r in rows if r["kind"] != "unanswerable"]
        print(f"\nscoring {len(todo)} answers with RAGAS ...")
        scores = await asyncio.gather(
            *(judge.score(r["question"], r["answer"], r["contexts"], r["reference"]) for r in todo)
        )
        for r, sc in zip(todo, scores, strict=True):
            r["ragas"] = sc
    return rows


async def rescore(report: dict, judge: RagasJudge) -> int:
    """Fill judge scores that are missing (failed calls); keeps existing answers and scores."""
    todo = [
        r
        for r in report["items"]
        if r["kind"] != "unanswerable" and any(v is None for v in r["ragas"].values())
    ]
    print(f"rescoring {len(todo)} items with missing scores ...")
    for r in todo:
        sc = await judge.score(r["question"], r["answer"], r["contexts"], r["reference"])
        r["ragas"] = {m: r["ragas"][m] if r["ragas"][m] is not None else sc[m] for m in METRICS}
    report["summary"] = aggregate(report["items"])
    return len(todo)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--golden", default="eval/golden.jsonl")
    p.add_argument("--docs", default="eval/docs")
    p.add_argument("--out", default="eval/results")
    p.add_argument("--label", default="baseline")
    p.add_argument("--limit", type=int, default=0, help="evaluate only the first N items")
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--skip-ingest", action="store_true")
    p.add_argument("--no-ragas", action="store_true", help="retrieval metrics only")
    p.add_argument(
        "--retrieval-only", action="store_true", help="skip generation and judging (no LLM calls)"
    )
    p.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting"
    )
    p.add_argument("--gen-model", default="", help="override the answer-generation model")
    p.add_argument("--judge-model", default="", help="model used as RAGAS judge")
    p.add_argument("--rescore", default="", help="report JSON whose missing scores to fill in")
    args = p.parse_args()

    logging.basicConfig(level=logging.WARNING)
    base = Settings.model_validate(
        get_settings().model_dump() | dict(kv.split("=", 1) for kv in args.set)
    )
    if args.rescore:
        path = Path(args.rescore)
        report = json.loads(path.read_text(encoding="utf-8"))
        judge_model = args.judge_model or report["config"]["judge_model"]
        judge = RagasJudge(base.model_copy(update={"gemini_model": judge_model}))
        asyncio.run(rescore(report, judge))
        print_summary(report["summary"])
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nupdated {path}")
        return
    settings = base.model_copy(update={"gemini_model": args.gen_model or base.gemini_model})
    judge_settings = base.model_copy(
        update={"gemini_model": args.judge_model or settings.gemini_model}
    )
    pipe = Pipeline(settings)

    if not args.skip_ingest:
        for pdf in sorted(Path(args.docs).glob("*.pdf")):
            n_chunks = pipe.ingest_pdf(pdf, pdf.stem)
            print(f"ingesting {pdf.name} as doc_id={pdf.stem!r}: {n_chunks} chunks")

    items = load_golden(args.golden)
    if args.limit:
        items = items[: args.limit]

    judge = None if args.no_ragas or args.retrieval_only else RagasJudge(judge_settings)
    rows = asyncio.run(evaluate(items, pipe, args.top_k, judge, args.retrieval_only))
    summary = aggregate(rows)
    print_summary(summary)

    report = {
        "label": args.label,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {
            "generation_model": settings.gemini_model,
            "judge_model": judge_settings.gemini_model,
            "embed_model": settings.gemini_embed_model,
            "top_k": args.top_k,
            "reranker_active": pipe.reranker.active,
            "overrides": args.set,
        },
        "summary": summary,
        "items": rows,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.label}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nreranker_active={pipe.reranker.active}\nwrote {path}")
    if pipe.tracing:
        flush()


if __name__ == "__main__":
    main()
