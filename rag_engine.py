"""Core Retrieval-Augmented Generation (RAG) engine for TitanCloud SRE Runbook.

This module implements:
1. 1-indexed PDF text extraction using ``pypdf``.
2. Recursive character text chunking with page-level metadata binding.
3. Persistent ChromaDB vector storage with idempotent ingestion checks.
4. Strict grounded question answering via Google Gemini (default) or OpenAI,
   enforcing the ``[not found]`` guardrail.
5. The required module-level ``answer(question: str) -> dict`` entrypoint.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field, ValidationError
from pypdf import PdfReader

# Load environment variables from .env if present (never hardcode API keys).
load_dotenv()

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

# ---------------------------------------------------------------------------
# Default Configuration Constants
# ---------------------------------------------------------------------------
DEFAULT_PDF_PATH = os.getenv("PDF_PATH", "titancloud_sre_incident_runbook_50p.pdf")
DEFAULT_CHROMA_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
DEFAULT_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME", "titancloud_sre_runbook"
)
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
DEFAULT_TOP_K = int(os.getenv("TOP_K", "6"))
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
DEFAULT_GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low")
DEFAULT_GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
)
DEFAULT_OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
DEFAULT_OPENAI_EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
)
NOT_FOUND_RESPONSE = "[not found]"

# Strict system prompt enforcing closed-book grounding and exact [not found] fallback.
STRICT_SYSTEM_PROMPT = """You are the TitanCloud Enterprise Cloud SRE & Incident Runbook Assistant.
Your sole responsibility is to answer user questions strictly and exclusively using the provided runbook excerpts.

MANDATORY RULES:
1. GROUNDING ONLY: Use ONLY facts, numbers, thresholds, procedures, and policies explicitly stated in the [CONTEXT] excerpts below. NEVER use prior training knowledge, external facts, assumptions, or extrapolation.
2. EXACT VERIFICATION: Verify that the specific subject, metric, error code, severity level, or procedure asked about in the question is explicitly present in the [CONTEXT]. Do not guess or infer missing values.
3. NOT FOUND RULE: If the answer is missing, ambiguous, incomplete, or refers to topics outside the provided excerpts (such as stock prices, external company financials, or consumer hardware repair), you MUST set "found" to false and "answer" to "[not found]" with an empty "supporting_pages" list.
4. CONCISE ACCURACY: When found, provide a direct, accurate factual answer quoting exact figures, units, and rules from the excerpts.
5. OUTPUT FORMAT: Respond ONLY with a valid JSON object matching this exact schema:
{
  "found": true or false,
  "answer": "Concise factual answer grounded in context, or exact string [not found]",
  "supporting_pages": [integer page numbers from the context that directly support the answer]
}"""


class GroundedAnswer(BaseModel):
    """Structured JSON schema enforced on LLM outputs."""

    found: bool = Field(
        description="True only if the answer is explicitly verified in the provided context."
    )
    answer: str = Field(
        description="Concise factual answer grounded in context, or exact string '[not found]'."
    )
    supporting_pages: list[int] = Field(
        default_factory=list,
        description="1-indexed page numbers from the context that directly support the answer.",
    )


@dataclass(frozen=True)
class PageDocument:
    """Represents extracted text from a single 1-indexed PDF page."""

    page_number: int
    text: str
    source: str


@dataclass(frozen=True)
class TextChunk:
    """Represents a chunked segment of text bound to its origin PDF page."""

    chunk_id: str
    text: str
    page_number: int
    page_label: str
    chunk_index: int
    source: str


class ChatClientProtocol(Protocol):
    """Minimal protocol for dependency-injectable LLM clients (production & tests)."""

    def generate_grounded_json(
        self, system_prompt: str, user_prompt: str
    ) -> dict[str, Any]:
        """Execute a grounded completion returning parsed JSON."""
        ...


def _resolve_gemini_api_key(explicit_key: str | None = None) -> str | None:
    """Resolve Google AI Studio / Gemini API key from argument or environment."""
    return explicit_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def _resolve_default_llm_provider() -> str:
    """Pick configured LLM_PROVIDER or auto-detect from available API keys."""
    configured = os.getenv("LLM_PROVIDER", "").strip().lower()
    if configured:
        return configured
    if _resolve_gemini_api_key():
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "gemini"


def _resolve_default_embedding_provider() -> str:
    """Pick configured EMBEDDING_PROVIDER or auto-detect from available API keys."""
    configured = os.getenv("EMBEDDING_PROVIDER", "").strip().lower()
    if configured:
        return configured
    if _resolve_gemini_api_key():
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "local"


def _call_with_transient_retries(
    fn: Any,
    max_attempts: int = 4,
    base_delay_seconds: float = 2.0,
) -> Any:
    """Retry transient rate-limit / 5xx API errors (e.g. 503 Service Unavailable)."""
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            msg = str(exc).lower()
            is_transient = status_code in {429, 500, 502, 503, 504} or any(
                token in msg
                for token in (
                    "503",
                    "429",
                    "unavailable",
                    "resource exhausted",
                    "rate limit",
                    "timed out",
                    "timeout",
                )
            )
            if not is_transient or attempt == max_attempts:
                raise
            delay = base_delay_seconds * (2 ** (attempt - 1))
            logger.warning(
                "Transient API error (%s). Retrying in %.1fs (attempt %d/%d)...",
                exc,
                delay,
                attempt,
                max_attempts,
            )
            time.sleep(delay)


class GeminiChatClient:
    """Google GenAI Interactions API wrapper enforcing deterministic structured JSON."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_MODEL,
        thinking_level: str = DEFAULT_GEMINI_THINKING_LEVEL,
    ) -> None:
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "The 'google-genai' package is required for GeminiChatClient. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        resolved_key = _resolve_gemini_api_key(api_key)
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is missing. "
                "Set it in your .env file or environment."
            )

        self._client = genai.Client(api_key=resolved_key)
        self._model = model
        self._thinking_level = thinking_level

    def generate_grounded_json(
        self, system_prompt: str, user_prompt: str
    ) -> dict[str, Any]:
        """Call Gemini Interactions API with low-latency thinking and JSON schema enforcement."""
        generation_config: dict[str, Any] = {"temperature": 0.0}
        if self._thinking_level:
            generation_config["thinking_level"] = self._thinking_level

        interaction = _call_with_transient_retries(
            lambda: self._client.interactions.create(
                model=self._model,
                system_instruction=system_prompt,
                input=user_prompt,
                generation_config=generation_config,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": GroundedAnswer.model_json_schema(),
                },
                store=False,
            )
        )
        raw_content = interaction.output_text or ""
        try:
            validated = GroundedAnswer.model_validate_json(raw_content)
            return validated.model_dump()
        except ValidationError:
            return _parse_llm_json(raw_content)


class OpenAIChatClient:
    """OpenAI Chat Completions wrapper enforcing deterministic JSON output."""

    def __init__(self, api_key: str, model: str = DEFAULT_OPENAI_MODEL) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for OpenAIChatClient. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Set it in your .env file or environment."
            )

        self._client = OpenAI(api_key=api_key)
        self._model = model

    def generate_grounded_json(
        self, system_prompt: str, user_prompt: str
    ) -> dict[str, Any]:
        """Call OpenAI Chat Completions with temperature=0 and JSON object mode."""
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw_content = response.choices[0].message.content or ""
        return _parse_llm_json(raw_content)


def _parse_llm_json(raw_content: str) -> dict[str, Any]:
    """Parse JSON from LLM output safely, falling back to [not found] on failure."""
    cleaned = raw_content.strip()
    if not cleaned:
        return {"found": False, "answer": NOT_FOUND_RESPONSE, "supporting_pages": []}

    # Strip accidental markdown code fences if present.
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)

    try:
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("LLM JSON response is not an object.")
        return parsed
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning("Failed to parse LLM JSON output (%s); checking raw text.", exc)
        return {"found": False, "answer": NOT_FOUND_RESPONSE, "supporting_pages": []}


def _normalize_page_text(raw_text: str) -> str:
    """Clean extracted PDF text while preserving paragraph boundaries and numbers."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages_from_pdf(pdf_path: str | Path) -> list[PageDocument]:
    """Extract text and exact 1-indexed page numbers from a PDF file.

    Args:
        pdf_path: Path to the target PDF document.

    Returns:
        A list of ``PageDocument`` instances with 1-indexed page numbers.

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
        ValueError: If the PDF contains zero extractable text pages.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Runbook PDF not found at '{path.resolve()}'. "
            "Place 'titancloud_sre_incident_runbook_50p.pdf' in the project root "
            "or set PDF_PATH in your .env file."
        )

    reader = PdfReader(str(path))
    pages: list[PageDocument] = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned_text = _normalize_page_text(raw_text)
        if not cleaned_text:
            logger.warning(
                "Page %d of '%s' yielded no extractable text; skipping.",
                page_num,
                path.name,
            )
            continue
        pages.append(
            PageDocument(
                page_number=page_num,
                text=cleaned_text,
                source=path.name,
            )
        )

    if not pages:
        raise ValueError(
            f"PDF '{path}' yielded no extractable text across {len(reader.pages)} pages."
        )

    logger.info(
        "Extracted text from %d/%d pages in '%s'.",
        len(pages),
        len(reader.pages),
        path.name,
    )
    return pages


def chunk_pages(
    pages: list[PageDocument],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Split extracted PDF pages into overlapping chunks bound to page metadata.

    Args:
        pages: List of ``PageDocument`` objects from ``extract_pages_from_pdf``.
        chunk_size: Target maximum character length per chunk.
        chunk_overlap: Character overlap between adjacent chunks on the same page.

    Returns:
        List of ``TextChunk`` instances with deterministic IDs and page metadata.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: list[TextChunk] = []
    for page_doc in pages:
        splits = splitter.split_text(page_doc.text)
        page_label = f"Page {page_doc.page_number}"
        for idx, segment in enumerate(splits):
            segment_clean = segment.strip()
            if not segment_clean:
                continue
            chunk_id = f"p{page_doc.page_number}_c{idx}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=segment_clean,
                    page_number=page_doc.page_number,
                    page_label=page_label,
                    chunk_index=idx,
                    source=page_doc.source,
                )
            )

    logger.info(
        "Created %d chunks (size=%d, overlap=%d) across %d pages.",
        len(chunks),
        chunk_size,
        chunk_overlap,
        len(pages),
    )
    return chunks


def _build_embedding_function(
    provider: str,
    gemini_api_key: str | None,
    gemini_embedding_model: str,
    openai_api_key: str | None,
    openai_embedding_model: str,
) -> Any:
    """Create the configured ChromaDB embedding function."""
    normalized = provider.strip().lower()

    if normalized == "gemini":
        resolved_key = _resolve_gemini_api_key(gemini_api_key)
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is required when EMBEDDING_PROVIDER='gemini'. "
                "Set it in .env, or set EMBEDDING_PROVIDER=local for local all-MiniLM-L6-v2 embeddings."
            )
        try:
            from google import genai  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "The 'google-genai' package is required for Gemini embeddings. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        # ChromaDB's GoogleGeminiEmbeddingFunction reads GEMINI_API_KEY from env.
        os.environ.setdefault("GEMINI_API_KEY", resolved_key)
        return embedding_functions.GoogleGeminiEmbeddingFunction(
            model_name=gemini_embedding_model,
            api_key_env_var="GEMINI_API_KEY",
        )

    if normalized == "openai":
        if not openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when EMBEDDING_PROVIDER='openai'. "
                "Set OPENAI_API_KEY in .env, or set EMBEDDING_PROVIDER=local "
                "to use ChromaDB's local all-MiniLM-L6-v2 embeddings."
            )
        try:
            import openai  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for OpenAI embeddings. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=openai_api_key,
            api_key_env_var="OPENAI_API_KEY",
            model_name=openai_embedding_model,
        )

    if normalized in {"local", "sentence_transformers", "default"}:
        # ChromaDB's DefaultEmbeddingFunction runs all-MiniLM-L6-v2 via ONNXRuntime.
        return embedding_functions.DefaultEmbeddingFunction()

    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER '{provider}'. Use 'gemini', 'openai', or 'local'."
    )


def _build_chat_client(
    provider: str,
    gemini_api_key: str | None,
    gemini_model: str,
    openai_api_key: str | None,
    openai_model: str,
) -> ChatClientProtocol:
    """Create the configured grounded LLM client."""
    normalized = provider.strip().lower()
    if normalized == "gemini":
        return GeminiChatClient(
            api_key=_resolve_gemini_api_key(gemini_api_key),
            model=gemini_model,
        )
    if normalized == "openai":
        return OpenAIChatClient(
            api_key=openai_api_key or "",
            model=openai_model,
        )
    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. Use 'gemini' or 'openai'."
    )


class TitanCloudRAGEngine:
    """Persistent ChromaDB-backed RAG pipeline for the TitanCloud SRE Runbook."""

    def __init__(
        self,
        pdf_path: str | Path = DEFAULT_PDF_PATH,
        chroma_dir: str | Path = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        top_k: int = DEFAULT_TOP_K,
        llm_provider: str | None = None,
        embedding_provider: str | None = None,
        gemini_model: str = DEFAULT_GEMINI_MODEL,
        gemini_embedding_model: str = DEFAULT_GEMINI_EMBEDDING_MODEL,
        openai_model: str = DEFAULT_OPENAI_MODEL,
        openai_embedding_model: str = DEFAULT_OPENAI_EMBEDDING_MODEL,
        gemini_api_key: str | None = None,
        openai_api_key: str | None = None,
        embedding_function: Any | None = None,
        chat_client: ChatClientProtocol | None = None,
        auto_ingest: bool = True,
    ) -> None:
        self.pdf_path = Path(pdf_path)
        self.chroma_dir = Path(chroma_dir)
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k

        self.llm_provider = (llm_provider or _resolve_default_llm_provider()).strip().lower()
        self.embedding_provider = (
            embedding_provider or _resolve_default_embedding_provider()
        ).strip().lower()
        self.gemini_model = gemini_model
        self.gemini_embedding_model = gemini_embedding_model
        self.openai_model = openai_model
        self.openai_embedding_model = openai_embedding_model
        self.llm_model = (
            gemini_model if self.llm_provider == "gemini" else openai_model
        )

        resolved_gemini_key = _resolve_gemini_api_key(gemini_api_key)
        resolved_openai_key = openai_api_key or os.getenv("OPENAI_API_KEY")

        self._embedding_function = embedding_function or _build_embedding_function(
            provider=self.embedding_provider,
            gemini_api_key=resolved_gemini_key,
            gemini_embedding_model=gemini_embedding_model,
            openai_api_key=resolved_openai_key,
            openai_embedding_model=openai_embedding_model,
        )
        self._chat_client: ChatClientProtocol = chat_client or _build_chat_client(
            provider=self.llm_provider,
            gemini_api_key=resolved_gemini_key,
            gemini_model=gemini_model,
            openai_api_key=resolved_openai_key,
            openai_model=openai_model,
        )

        # Ensure the persistence directory exists before initializing PersistentClient.
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._get_or_create_collection()

        if auto_ingest:
            self.ensure_ingested()

    def _get_or_create_collection(self) -> chromadb.Collection:
        """Retrieve or create the persistent ChromaDB collection with cosine distance."""
        return self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    def is_persisted(self) -> bool:
        """Return True if the ChromaDB collection exists and already stores chunks."""
        existing_names = {
            col.name if hasattr(col, "name") else str(col)
            for col in self._client.list_collections()
        }
        if self.collection_name not in existing_names:
            return False
        return self._collection.count() > 0

    def ensure_ingested(self, force_reingest: bool = False) -> int:
        """Ingest the PDF into ChromaDB unless already persisted.

        Args:
            force_reingest: If True, rebuilds the collection from scratch.

        Returns:
            Total number of chunks stored in the persisted collection.
        """
        if not force_reingest and self.is_persisted():
            count = self._collection.count()
            logger.info(
                "ChromaDB collection '%s' already persisted at '%s' (%d chunks). "
                "Skipping PDF chunking and embedding.",
                self.collection_name,
                self.chroma_dir,
                count,
            )
            return count

        if force_reingest:
            logger.info(
                "Re-ingesting requested; resetting collection '%s'.",
                self.collection_name,
            )
            try:
                self._client.delete_collection(name=self.collection_name)
            except Exception:
                pass
            self._collection = self._get_or_create_collection()

        pages = extract_pages_from_pdf(self.pdf_path)
        chunks = chunk_pages(
            pages=pages,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        if not chunks:
            raise ValueError("No text chunks were produced from the PDF.")

        # Batch size 50 stays safely under Gemini and OpenAI embedding batch limits.
        batch_size = 50
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[
                    {
                        "page": c.page_number,
                        "page_label": c.page_label,
                        "chunk_index": c.chunk_index,
                        "source": c.source,
                    }
                    for c in batch
                ],
            )

        total_count = self._collection.count()
        logger.info(
            "Successfully persisted %d chunks to ChromaDB at '%s'.",
            total_count,
            self.chroma_dir,
        )
        return total_count

    def retrieve(self, question: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Retrieve the top-k most semantically relevant chunks with page metadata."""
        k = top_k or self.top_k
        total_docs = self._collection.count()
        if total_docs == 0:
            return []

        results = self._collection.query(
            query_texts=[question],
            n_results=min(k, total_docs),
            include=["documents", "metadatas", "distances"],
        )

        docs = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]
        ids = (results.get("ids") or [[]])[0]

        retrieved: list[dict[str, Any]] = []
        for idx, doc_text in enumerate(docs):
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            distance = distances[idx] if idx < len(distances) else None
            chunk_id = ids[idx] if idx < len(ids) else f"chunk_{idx}"
            page_num = int(meta.get("page", 0))
            page_label = str(meta.get("page_label") or f"Page {page_num}")
            retrieved.append(
                {
                    "chunk_id": chunk_id,
                    "page": page_num,
                    "page_label": page_label,
                    "distance": distance,
                    "text": doc_text,
                }
            )
        return retrieved

    def answer(self, question: str) -> dict[str, Any]:
        """Answer a question strictly from the ingested runbook.

        Returns:
            A dict with exact keys ``"answer"`` (str) and ``"sources"`` (list[str]).
        """
        if not isinstance(question, str):
            raise TypeError("question must be a string.")
        cleaned_question = question.strip()
        if not cleaned_question:
            return {"answer": NOT_FOUND_RESPONSE, "sources": []}

        retrieved_chunks = self.retrieve(cleaned_question)
        if not retrieved_chunks:
            return {"answer": NOT_FOUND_RESPONSE, "sources": []}

        context_blocks = [
            f"[{item['page_label']} | Chunk {item['chunk_id']}]\n{item['text']}"
            for item in retrieved_chunks
        ]
        user_prompt = (
            "[CONTEXT]\n"
            + "\n\n---\n\n".join(context_blocks)
            + f"\n\n[QUESTION]\n{cleaned_question}"
        )

        llm_result = self._chat_client.generate_grounded_json(
            system_prompt=STRICT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        found = bool(llm_result.get("found", False))
        raw_answer = str(llm_result.get("answer", "")).strip()

        # Enforce exact [not found] contract whenever unverified or flagged not found.
        if not found or not raw_answer or raw_answer.lower() == NOT_FOUND_RESPONSE:
            return {"answer": NOT_FOUND_RESPONSE, "sources": []}

        # Validate cited page numbers against actually retrieved candidate pages.
        retrieved_pages_ordered: list[int] = []
        for item in retrieved_chunks:
            if item["page"] > 0 and item["page"] not in retrieved_pages_ordered:
                retrieved_pages_ordered.append(item["page"])
        valid_page_set = set(retrieved_pages_ordered)

        raw_supporting = llm_result.get("supporting_pages") or []
        cited_pages: list[int] = []
        for p in raw_supporting:
            try:
                page_int = int(p)
            except (TypeError, ValueError):
                continue
            if page_int in valid_page_set and page_int not in cited_pages:
                cited_pages.append(page_int)

        # Fallback to the top retrieved page if the LLM answered affirmatively without listing pages.
        if not cited_pages and retrieved_pages_ordered:
            cited_pages = [retrieved_pages_ordered[0]]

        sources = [f"Page {page_num}" for page_num in cited_pages]
        return {"answer": raw_answer, "sources": sources}


# Module-level lazily initialized engine instance for `answer(question)`.
_ENGINE_INSTANCE: TitanCloudRAGEngine | None = None


def get_engine(force_reinit: bool = False) -> TitanCloudRAGEngine:
    """Return a cached singleton ``TitanCloudRAGEngine`` instance."""
    global _ENGINE_INSTANCE
    if _ENGINE_INSTANCE is None or force_reinit:
        _ENGINE_INSTANCE = TitanCloudRAGEngine()
    return _ENGINE_INSTANCE


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    engine = get_engine()
    return engine.answer(question)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="TitanCloud Enterprise Cloud SRE & Incident Runbook RAG CLI"
    )
    parser.add_argument(
        "--reingest",
        action="store_true",
        help="Force PDF re-ingestion and rebuild the ChromaDB collection.",
    )
    parser.add_argument(
        "-q",
        "--question",
        type=str,
        default=None,
        help="Optional question to query against the runbook.",
    )
    args = parser.parse_args()

    rag = TitanCloudRAGEngine(auto_ingest=not args.reingest)
    if args.reingest:
        rag.ensure_ingested(force_reingest=True)

    if args.question:
        result = rag.answer(args.question)
        print(json.dumps(result, indent=2))
    else:
        print(
            json.dumps(
                {
                    "status": "ready",
                    "llm_provider": rag.llm_provider,
                    "llm_model": rag.llm_model,
                    "embedding_provider": rag.embedding_provider,
                    "collection": rag.collection_name,
                    "chroma_dir": str(rag.chroma_dir),
                    "persisted_chunks": rag._collection.count(),
                },
                indent=2,
            )
        )
