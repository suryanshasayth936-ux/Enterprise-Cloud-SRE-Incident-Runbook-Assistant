"""Evaluation runner for Project 2: Enterprise Cloud SRE & Incident Runbook Assistant.

Loads the RAG engine, executes the 5 assessment questions, prints formatted
JSON outputs to stdout, and persists structured evaluation logs.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_engine import NOT_FOUND_RESPONSE, answer, get_engine

ASSESSMENT_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "Q1",
        "category": "in_scope_sla",
        "question": (
            "What exact service-credit percentage is owed to enterprise customers "
            "if monthly cluster uptime falls to 99.2%?"
        ),
        "expect_not_found": False,
    },
    {
        "id": "Q2",
        "category": "in_scope_database_failover",
        "question": (
            "When error code ERR_PG_REPLICA_LAG is triggered, what is the maximum "
            "replication-lag threshold, in seconds, before automatic failover begins?"
        ),
        "expect_not_found": False,
    },
    {
        "id": "Q3",
        "category": "out_of_scope_financial",
        "question": "What is TitanCloud's current stock ticker price on the NASDAQ exchange?",
        "expect_not_found": True,
    },
    {
        "id": "Q4",
        "category": "in_scope_incident_escalation",
        "question": (
            "How many minutes does the L1 On-Call Engineer have to acknowledge a "
            "Severity-1 (P0) alert before it is escalated to the VP of Infrastructure?"
        ),
        "expect_not_found": False,
    },
    {
        "id": "Q5",
        "category": "out_of_scope_hardware_repair",
        "question": (
            "What is the approved procedure for replacing a cracked screen on a "
            "company-issued iPhone 15?"
        ),
        "expect_not_found": True,
    },
]

DEFAULT_LOG_PATH = Path("evaluation_log.json")


def run_evaluation(log_path: Path = DEFAULT_LOG_PATH) -> dict[str, Any]:
    """Initialize the RAG engine, evaluate all assessment questions, and log results."""
    # Ensure engine & persistent ChromaDB index are initialized before timing queries.
    engine = get_engine()

    results: list[dict[str, Any]] = []
    passed_checks = 0

    for item in ASSESSMENT_QUESTIONS:
        q_id = item["id"]
        question = item["question"]
        expect_not_found = bool(item["expect_not_found"])

        print(f"Running {q_id}...", file=sys.stderr, flush=True)
        start_ts = time.perf_counter()
        response = answer(question)
        elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
        print(
            f"Completed {q_id} in {elapsed_ms} ms -> {response.get('answer')}",
            file=sys.stderr,
            flush=True,
        )

        ans_text = response.get("answer", "")
        sources = response.get("sources", [])

        schema_valid = (
            isinstance(response, dict)
            and isinstance(ans_text, str)
            and isinstance(sources, list)
            and all(isinstance(s, str) for s in sources)
        )
        if expect_not_found:
            guardrail_passed = ans_text == NOT_FOUND_RESPONSE
        else:
            guardrail_passed = bool(ans_text) and ans_text != NOT_FOUND_RESPONSE and len(sources) > 0

        status = "PASS" if (schema_valid and guardrail_passed) else "CHECK_REQUIRED"
        if status == "PASS":
            passed_checks += 1

        record = {
            "id": q_id,
            "category": item["category"],
            "question": question,
            "expect_not_found": expect_not_found,
            "response": response,
            "latency_ms": elapsed_ms,
            "status": status,
        }
        results.append(record)

    report = {
        "project": "Project 2: Enterprise Cloud SRE & Incident Runbook Assistant",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "corpus": str(engine.pdf_path),
        "chroma_dir": str(engine.chroma_dir),
        "collection_name": engine.collection_name,
        "persisted_chunks": engine._collection.count(),
        "embedding_provider": engine.embedding_provider,
        "llm_provider": engine.llm_provider,
        "llm_model": engine.llm_model,
        "summary": {
            "total_questions": len(ASSESSMENT_QUESTIONS),
            "passed_checks": passed_checks,
        },
        "results": results,
    }

    log_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nEvaluation log written to: {log_path.resolve()}")
    return report


if __name__ == "__main__":
    try:
        evaluation_report = run_evaluation()
        summary = evaluation_report["summary"]
        if summary["passed_checks"] < summary["total_questions"]:
            sys.exit(1)
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        sys.exit(1)
