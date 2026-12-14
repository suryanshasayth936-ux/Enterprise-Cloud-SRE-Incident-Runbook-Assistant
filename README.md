# Project 2: Enterprise Cloud SRE & Incident Runbook Assistant

Production-grade Retrieval-Augmented Generation (RAG) pipeline built for querying `titancloud_sre_incident_runbook_50p.pdf` with strict closed-book grounding, exact 1-indexed page citations (`"Page X"`), persistent ChromaDB vector storage, and `[not found]` abstention for unverified or out-of-scope queries.

---

## 1. RAG Architecture & Workflow

```mermaid
flowchart TD
    A["titancloud_sre_incident_runbook_50p.pdf (50 pages)"] --> B{"./chroma_db collection exists & count > 0?"}
    B -- "Yes (Persisted)" --> F["Load Existing ChromaDB Collection"]
    B -- "No (First Run)" --> C["pypdf Extraction (1-indexed PageDocument)"]
    C --> D["RecursiveCharacterTextSplitter (chunk_size=1000, overlap=200)"]
    D --> E["Generate Embeddings (Gemini gemini-embedding-001, OpenAI, or Local all-MiniLM-L6-v2)"]
    E --> F
    Q["User Question -> answer(question)"] --> G["Embed Query & Top-K Cosine Retrieval (k=6)"]
    F --> G
    G --> H["Assemble [CONTEXT] with Page Labels & Chunk IDs"]
    H --> I["LLM Strict Grounded JSON Synthesis (Gemini 4 Hydrogen / OpenAI, temp=0.0)"]
    I --> J{"Grounded in retrieved context?"}
    J -- "Yes" --> K["Return {'answer': '<factual answer>', 'sources': ['Page X', ...]}"]
    J -- "No / Out-of-scope" --> L["Return {'answer': '[not found]', 'sources': []}"]
```

### Pipeline Components

1. **PDF Ingestion (`extract_pages_from_pdf` in `rag_engine.py`)**
   - Uses `pypdf.PdfReader` to iterate through every page with `enumerate(reader.pages, start=1)`.
   - Preserves exact 1-indexed page numbers (`PageDocument.page_number`) and normalizes whitespace while retaining paragraph breaks.
   - Skips blank/image-only pages without shifting subsequent page indices.

2. **Recursive Character Chunking (`chunk_pages` in `rag_engine.py`)**
   - Splits each page independently using `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`, separators `["\n\n", "\n", ". ", " ", ""]`).
   - Binds metadata (`page`, `page_label="Page X"`, `chunk_index`, `source`) and deterministic chunk IDs (`p<page>_c<chunk_idx>`) to every chunk so page attribution never drifts across page boundaries.

3. **Embeddings & Persistent Vector Database (`TitanCloudRAGEngine`)**
   - Uses `chromadb.PersistentClient(path="./chroma_db")` with cosine distance (`hnsw:space: "cosine"`).
   - **Google AI Studio / Gemini (default when `GEMINI_API_KEY` or `GOOGLE_API_KEY` is set)**: uses `gemini-embedding-001` for embeddings and `gemini-4-hydrogen` via the `google-genai` Interactions API with structured JSON schema enforcement (`GroundedAnswer`).
   - **OpenAI (when `OPENAI_API_KEY` is set / `LLM_PROVIDER=openai`)**: uses `text-embedding-3-small` and `gpt-4o-mini`.
   - **Local embeddings (`EMBEDDING_PROVIDER=local`)**: uses ChromaDB's built-in `DefaultEmbeddingFunction` (`all-MiniLM-L6-v2` via ONNXRuntime).
   - **Idempotent Persistence Check**: `is_persisted()` verifies whether the target collection already exists in `./chroma_db` with `count() > 0`. If already persisted, PDF parsing, chunking, and embedding are skipped automatically.

4. **Strict Grounding & `[not found]` Guardrail (`answer(question: str) -> dict`)**
   - Retrieves top-k (`TOP_K=6`) chunks and formats them with explicit `[Page X | Chunk pX_cY]` headers.
   - Prompts the LLM (`temperature=0.0`, JSON object output) to answer **strictly and exclusively** from `[CONTEXT]`, prohibiting external knowledge or extrapolation.
   - Post-processes the JSON output to validate cited `supporting_pages` against retrieved candidate pages and enforces exact `{"answer": "[not found]", "sources": []}` whenever a claim cannot be verified in the runbook.

---

## 2. Project Structure

```text
.
├── .env.example          # Environment variable template (no hardcoded secrets)
├── .gitignore            # Excludes .env, .venv/, chroma_db/, and caches
├── requirements.txt      # Python dependencies with version constraints
├── pytest.ini            # Pytest rootpath configuration
├── rag_engine.py         # Core PDF ingestion, chunking, ChromaDB, and answer(question)
├── app.py                # Minimalistic Streamlit chat UI & quick-test sidebar
├── evaluate.py           # Runs Q1–Q5, prints JSON, writes evaluation_log.json
├── evaluation_log.json   # Verified 5/5 evaluation output log
├── docs/
│   └── images/           # Streamlit UI verification screenshots
├── tests/
│   └── test_rag_engine.py # Offline unit & integration tests (mocked LLM + temp ChromaDB)
└── README.md             # Architecture, assessment matrix, UI showcase, and execution guide
```

---

## 3. Assessment Questions & Verified Evaluation Results

The following results were captured from running `python3 evaluate.py` against `titancloud_sre_incident_runbook_50p.pdf` (100 persisted chunks in `./chroma_db`, using `gemini-embedding-001` + `gemini-4-hydrogen`, `5/5` checks passed in [evaluation_log.json](evaluation_log.json)):

| ID | Question | Generated Answer | Sources | Status & Reasoning |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%? | If monthly cluster uptime falls to 99.2% (within the 99.00% to 99.49% uptime range), enterprise customers are owed a **25% service credit** applied against their monthly cluster invoice. | `["Page 9"]` | **PASS** — Retrieved exact SLA tier from the Enterprise SLA credit schedule on Page 9. |
| **Q2** | When error code `ERR_PG_REPLICA_LAG` is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins? | The maximum permitted replication lag threshold is strictly **45 seconds** (exceeding 45 seconds across three consecutive 5-second health probes triggers automatic failover). | `["Page 22"]` | **PASS** — Retrieved exact failover threshold and probe condition for `ERR_PG_REPLICA_LAG` on Page 22. |
| **Q3** | What is TitanCloud's current stock ticker price on the NASDAQ exchange? | `[not found]` | `[]` | **PASS** — Live market/stock data is external to the SRE runbook; strict closed-book grounding enforced abstention. |
| **Q4** | How many minutes does the L1 On-Call Engineer have to acknowledge a Severity-1 (P0) alert before it is escalated to the VP of Infrastructure? | If the alert remains unacknowledged for **15 minutes total** (10 minutes after the L2 Staff SRE Lead is paged at the 5-minute mark), it automatically escalates to the VP of Infrastructure. | `["Page 41"]` | **PASS** — Retrieved exact P0 escalation timeline from the Incident Escalation section on Page 41. |
| **Q5** | What is the approved procedure for replacing a cracked screen on a company-issued iPhone 15? | `[not found]` | `[]` | **PASS** — Consumer mobile hardware repair is absent from the cloud SRE runbook; LLM abstained with `[not found]`. |

---

## 4. Streamlit UI Showcase

Interactive single-page chat interface (`app.py`) featuring clickable sidebar assessment quick-tests, live `./chroma_db` persistence status (`100 chunks`), inline source citations, and highlighted `[not found]` guardrails:

**1. Sidebar Quick-Tests, Persistence Badge & Severity-1 (P0) Escalation (`Page 41`):**

![Severity-1 P0 Escalation Answer](docs/images/ui_p0_escalation.jpg)

**2. Grounded SLA Credit (`Page 9`) & `ERR_PG_REPLICA_LAG` Failover Threshold (`Page 22`):**

![SLA Credit and Replica Lag Answers](docs/images/ui_sla_and_replica_lag.jpg)

**3. Strict Closed-Book `[not found]` Abstention on Out-of-Scope Queries (Q3 & Q5):**

![Strict Not Found Guardrail Responses](docs/images/ui_not_found_guardrails.png)

---

## 5. Step-by-Step Execution Guide

### Step 1: Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Configure Environment Secrets

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY (from Google AI Studio) or OPENAI_API_KEY
```

### Step 3: Place Corpus PDF

Place `titancloud_sre_incident_runbook_50p.pdf` in the repository root (or set `PDF_PATH` in `.env`).

### Step 4: Initialize & Persist ChromaDB Ingestion

```bash
python3 rag_engine.py
```

On the first run, this parses all 50 pages, creates ~1000-character chunks (200-character overlap), generates embeddings, and persists the vector index in `./chroma_db`. Subsequent runs detect the persisted collection and skip ingestion. To rebuild the index from scratch:

```bash
python3 rag_engine.py --reingest
```

### Step 5: Query via CLI or Python API

**CLI single query:**

```bash
python3 rag_engine.py -q "When error code ERR_PG_REPLICA_LAG is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins?"
```

**Python API (`answer(question: str) -> dict`):**

```python
from rag_engine import answer

res = answer(
    "What exact service-credit percentage is owed to enterprise customers "
    "if monthly cluster uptime falls to 99.2%?"
)
print(res)
# Illustrative format: {"answer": "<exact SLA credit from runbook>", "sources": ["Page X"]}
```

### Step 6: Run the 5-Question Evaluation Suite

```bash
python3 evaluate.py
```

This runs Q1–Q5, prints the full JSON report to stdout, and writes `evaluation_log.json`.

#### Example Evaluation Output Structure (Illustrative Template)

```json
{
  "project": "Project 2: Enterprise Cloud SRE & Incident Runbook Assistant",
  "corpus": "titancloud_sre_incident_runbook_50p.pdf",
  "chroma_dir": "./chroma_db",
  "summary": {
    "total_questions": 5,
    "passed_checks": 5
  },
  "results": [
    {
      "id": "Q1",
      "response": {
        "answer": "<populated from runbook PDF at runtime>",
        "sources": ["Page X"]
      },
      "status": "PASS"
    },
    {
      "id": "Q3",
      "response": {
        "answer": "[not found]",
        "sources": []
      },
      "status": "PASS"
    },
    {
      "id": "Q5",
      "response": {
        "answer": "[not found]",
        "sources": []
      },
      "status": "PASS"
    }
  ]
}
```

### Step 7: Launch the Streamlit Web UI

```bash
streamlit run app.py
```

This opens the minimalistic chat UI with `./chroma_db` persistence status, a `"Clear Chat"` button, and clickable quick-test buttons for all 5 assessment questions in the sidebar.

### Step 8: Run Offline Unit Tests

```bash
pytest -v
```
