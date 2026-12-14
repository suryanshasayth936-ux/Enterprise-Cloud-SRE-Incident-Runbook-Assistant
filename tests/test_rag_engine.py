"""Offline unit and integration tests for rag_engine.py and evaluate.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

import evaluate
import rag_engine
from rag_engine import (
    NOT_FOUND_RESPONSE,
    PageDocument,
    TitanCloudRAGEngine,
    chunk_pages,
    extract_pages_from_pdf,
)


class DeterministicTestEmbeddingFunction(EmbeddingFunction[Documents]):
    """Offline deterministic embedding function for ChromaDB unit tests."""

    def __init__(self, dim: int = 32) -> None:
        self._dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        vectors: list[list[float]] = []
        for text in input:
            vec = [0.0] * self._dim
            for token in text.lower().split():
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % self._dim
                vec[idx] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    @staticmethod
    def name() -> str:
        return "deterministic_test_ef"

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "DeterministicTestEmbeddingFunction":
        return DeterministicTestEmbeddingFunction(dim=int(config.get("dim", 32)))

    def get_config(self) -> dict[str, Any]:
        return {"dim": self._dim}


class FakeChatClient:
    """Deterministic fake LLM client simulating strict grounded JSON responses."""

    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def generate_grounded_json(
        self, system_prompt: str, user_prompt: str
    ) -> dict[str, Any]:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        context_part, _, question_part = user_prompt.lower().partition("[question]")

        if "99.2%" in question_part and "99.2%" in context_part:
            return {
                "found": True,
                "answer": "Enterprise customers receive a 15% service credit when monthly cluster uptime is 99.2%.",
                "supporting_pages": [1, 999],  # 999 should be filtered out by validation
            }
        if "err_pg_replica_lag" in question_part and "30 seconds" in context_part:
            return {
                "found": True,
                "answer": "Automatic failover begins when replication lag exceeds 30 seconds.",
                "supporting_pages": [2],
            }
        if "severity-1" in question_part and "5 minutes" in context_part:
            return {
                "found": True,
                "answer": "The L1 On-Call Engineer has 5 minutes to acknowledge a Severity-1 (P0) alert.",
                "supporting_pages": [3],
            }
        return {
            "found": False,
            "answer": NOT_FOUND_RESPONSE,
            "supporting_pages": [],
        }


def _build_minimal_pdf(page_texts: list[str], dest: Path) -> Path:
    """Construct a valid multi-page PDF 1.4 file with Helvetica text streams."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages
    num_pages = len(page_texts)
    page_obj_ids = [3 + i * 2 for i in range(num_pages)]
    font_obj_id = 3 + num_pages * 2

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {num_pages} >>\nendobj\n".encode("ascii")
    )

    for i, text in enumerate(page_texts):
        page_id = 3 + i * 2
        content_id = page_id + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n".encode("latin-1")
        page_dict = (
            f"{page_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_obj_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>\nendobj\n"
        ).encode("ascii")
        content_obj = (
            f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream\nendobj\n"
        )
        objects.append(page_dict)
        objects.append(content_obj)

    objects.append(
        f"{font_obj_id} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode(
            "ascii"
        )
    )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    pdf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    dest.write_bytes(bytes(pdf))
    return dest


def test_extract_pages_missing_pdf(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_pages_from_pdf(tmp_path / "does_not_exist.pdf")


def test_extract_and_chunk_preserves_1_indexed_pages(tmp_path: Path) -> None:
    pdf_path = _build_minimal_pdf(
        [
            "Monthly cluster uptime 99.2% entitles enterprise customers to a 15% service credit.",
            "Error code ERR_PG_REPLICA_LAG triggers automatic failover after 30 seconds.",
        ],
        tmp_path / "sample.pdf",
    )

    pages = extract_pages_from_pdf(pdf_path)
    assert [p.page_number for p in pages] == [1, 2]
    assert "99.2%" in pages[0].text
    assert "ERR_PG_REPLICA_LAG" in pages[1].text

    long_pages = [
        PageDocument(page_number=7, text=("Section 7 procedure. " * 120).strip(), source="sample.pdf")
    ]
    chunks = chunk_pages(long_pages, chunk_size=1000, chunk_overlap=200)
    assert len(chunks) >= 2
    assert all(c.page_number == 7 for c in chunks)
    assert all(c.page_label == "Page 7" for c in chunks)
    assert [c.chunk_id for c in chunks[:2]] == ["p7_c0", "p7_c1"]


def test_persistence_skips_reingest_and_enforces_grounding(tmp_path: Path) -> None:
    pdf_path = _build_minimal_pdf(
        [
            "Enterprise SLA: Monthly cluster uptime of 99.2% grants a 15% service credit.",
            "PostgreSQL Runbook: ERR_PG_REPLICA_LAG threshold is 30 seconds before automatic failover.",
        ],
        tmp_path / "titancloud_sre_incident_runbook_50p.pdf",
    )
    chroma_dir = tmp_path / "chroma_db"
    fake_llm = FakeChatClient()
    ef = DeterministicTestEmbeddingFunction()

    engine_first = TitanCloudRAGEngine(
        pdf_path=pdf_path,
        chroma_dir=chroma_dir,
        collection_name="test_runbook",
        embedding_function=ef,
        chat_client=fake_llm,
    )
    assert engine_first.is_persisted() is True
    initial_count = engine_first._collection.count()
    assert initial_count == 2

    # Second initialization should reuse persisted ChromaDB and skip PDF ingestion.
    with patch("rag_engine.extract_pages_from_pdf") as mock_extract:
        engine_second = TitanCloudRAGEngine(
            pdf_path=pdf_path,
            chroma_dir=chroma_dir,
            collection_name="test_runbook",
            embedding_function=ef,
            chat_client=fake_llm,
        )
        mock_extract.assert_not_called()
        assert engine_second._collection.count() == initial_count

    res_q1 = engine_second.answer(
        "What exact service-credit percentage is owed if monthly cluster uptime falls to 99.2%?"
    )
    assert "15%" in res_q1["answer"]
    # Invalid page 999 from fake_llm must be stripped; only retrieved Page 1 remains.
    assert res_q1["sources"] == ["Page 1"]

    res_q3 = engine_second.answer("What is TitanCloud's current stock ticker price on NASDAQ?")
    assert res_q3 == {"answer": "[not found]", "sources": []}


def test_evaluate_runner_writes_log(tmp_path: Path) -> None:
    pdf_path = _build_minimal_pdf(
        [
            "Enterprise SLA: Monthly cluster uptime of 99.2% grants a 15% service credit.",
            "PostgreSQL Runbook: ERR_PG_REPLICA_LAG threshold is 30 seconds before automatic failover.",
            "Escalation Policy: L1 On-Call Engineer has 5 minutes to acknowledge Severity-1 (P0).",
        ],
        tmp_path / "titancloud_sre_incident_runbook_50p.pdf",
    )
    fake_engine = TitanCloudRAGEngine(
        pdf_path=pdf_path,
        chroma_dir=tmp_path / "chroma_db",
        collection_name="eval_test",
        embedding_function=DeterministicTestEmbeddingFunction(),
        chat_client=FakeChatClient(),
    )

    log_file = tmp_path / "evaluation_log.json"
    with patch.object(evaluate, "get_engine", return_value=fake_engine), patch.object(
        evaluate, "answer", side_effect=fake_engine.answer
    ):
        report = evaluate.run_evaluation(log_path=log_file)

    assert log_file.is_file()
    saved = json.loads(log_file.read_text(encoding="utf-8"))
    assert saved["summary"]["total_questions"] == 5
    assert saved["summary"]["passed_checks"] == 5
    # Verify out-of-scope Q3 and Q5 return exact [not found]
    by_id = {r["id"]: r for r in report["results"]}
    assert by_id["Q3"]["response"] == {"answer": "[not found]", "sources": []}
    assert by_id["Q5"]["response"] == {"answer": "[not found]", "sources": []}


def test_provider_autodetection_prefers_gemini_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    assert rag_engine._resolve_default_llm_provider() == "gemini"
    assert rag_engine._resolve_default_embedding_provider() == "gemini"


def test_gemini_chat_client_structured_output() -> None:
    class DummyInteraction:
        output_text = json.dumps(
            {
                "found": True,
                "answer": "Failover begins after 30 seconds.",
                "supporting_pages": [12],
            }
        )

    class DummyInteractions:
        def __init__(self) -> None:
            self.last_kwargs: dict[str, Any] = {}

        def create(self, **kwargs: Any) -> DummyInteraction:
            self.last_kwargs = kwargs
            return DummyInteraction()

    class DummyGenAIClient:
        last_instance: "DummyGenAIClient | None" = None

        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.interactions = DummyInteractions()
            DummyGenAIClient.last_instance = self

    with patch("google.genai.Client", DummyGenAIClient):
        client = rag_engine.GeminiChatClient(api_key="test-key", model="gemini-4-hydrogen")
        result = client.generate_grounded_json("sys", "usr")

    assert DummyGenAIClient.last_instance is not None
    assert DummyGenAIClient.last_instance.interactions.last_kwargs["generation_config"][
        "thinking_level"
    ] == "low"
    assert result == {
        "found": True,
        "answer": "Failover begins after 30 seconds.",
        "supporting_pages": [12],
    }


def test_transient_503_retries_and_succeeds() -> None:
    attempts = {"count": 0}

    def flaky_call() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("503 Service Unavailable")
        return "ok"

    with patch("rag_engine.time.sleep") as mock_sleep:
        out = rag_engine._call_with_transient_retries(
            flaky_call, max_attempts=4, base_delay_seconds=1.0
        )

    assert out == "ok"
    assert attempts["count"] == 3
    assert mock_sleep.call_count == 2
