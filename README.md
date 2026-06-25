# databricks-rag-pipeline

End-to-end Retrieval-Augmented Generation (RAG) pipeline built on Databricks.
Fetches a public corpus of arXiv abstracts, chunks and embeds the text into Delta
tables, and exposes a semantic search interface — all orchestrated as a multi-task
Databricks Job deployed via Databricks Asset Bundles (DAB).

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                        Databricks Workspace                        │
│                                                                    │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐    │
│   │ 01_ingest.py │    │ 02_embed.py  │    │  03_query.py     │    │
│   │              │    │              │    │                  │    │
│   │ arXiv API ──►│───►│ Delta chunks │───►│ Delta embeddings │    │
│   │ chunk text   │    │ + ST model   │    │ cosine sim       │    │
│   │              │    │   (384-dim)  │    │ → top-k chunks   │    │
│   └──────────────┘    └──────────────┘    └──────────────────┘    │
│          │                   │                      │              │
│          ▼                   ▼                      ▼              │
│   ┌────────────────────────────────────────────────────────┐      │
│   │                    Delta Lake                          │      │
│   │  rag.chunks  │  rag.embeddings  │  rag.query_audit     │      │
│   └────────────────────────────────────────────────────────┘      │
│                                                                    │
│   ┌──────────────────────────────────────────────────────┐        │
│   │             Databricks Jobs (multi-task)             │        │
│   │   ingest ──► embed ──► query   (job_config.json)     │        │
│   └──────────────────────────────────────────────────────┘        │
│                                                                    │
│   ┌──────────────────────────────────────────────────────┐        │
│   │          Databricks Asset Bundle (DAB)               │        │
│   │   databricks.yml — dev + prod targets                │        │
│   └──────────────────────────────────────────────────────┘        │
└────────────────────────────────────────────────────────────────────┘

                           ┌───────────────┐
Optional LLM answer  ──────│ OpenAI GPT-4o │  (use_llm=true)
                           └───────────────┘
```

### Data flow

| Step | Notebook | Input | Output Delta table |
|------|----------|-------|-------------------|
| 1 | `01_ingest.py` | arXiv Atom API | `rag.chunks` |
| 2 | `02_embed.py` | `rag.chunks` | `rag.embeddings` |
| 3 | `03_query.py` | query string + `rag.embeddings` | stdout / `rag.query_audit` |

---

## Repo structure

```
databricks-rag-pipeline/
├── notebooks/
│   ├── 01_ingest.py      # Fetch → chunk → Delta
│   ├── 02_embed.py       # Embed (sentence-transformers or OpenAI) → Delta
│   └── 03_query.py       # Embed query → cosine sim → top-k → optional LLM
├── databricks.yml        # Databricks Asset Bundle — dev + prod targets
├── job_config.json       # Jobs API 2.1 multi-task job definition
├── requirements.txt      # Python dependencies
└── README.md
```

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Databricks workspace | Community Edition works for all three notebooks |
| Databricks CLI v0.200+ | Required for DAB deploy (`databricks bundle`) |
| Python 3.10+ | Local dev / linting |
| OpenAI API key | **Optional** — only needed if `embedding_backend=openai` or `use_llm=true` |

---

## Quick start (interactive notebooks)

### 1. Clone into Databricks Repos

```
Workspace → Repos → Add Repo
URL: https://github.com/<YOUR_USERNAME>/databricks-rag-pipeline
```

### 2. Create a cluster

On Community Edition use the default single-node cluster.
Recommended runtime: **15.4 LTS ML** (includes sentence-transformers, PyTorch).

### 3. Run notebooks in order

Open each notebook, attach your cluster, and click **Run All**.

```
notebooks/01_ingest.py   →  creates hive_metastore.rag.chunks
notebooks/02_embed.py    →  creates hive_metastore.rag.embeddings
notebooks/03_query.py    →  prints top-k results for the widget query
```

Widget defaults work out of the box — no API key needed for the
`sentence-transformers` embedding backend.

---

## Running as a Databricks Job (UI)

1. In your workspace go to **Workflows → Create Job**.
2. Import `job_config.json`:
   ```bash
   databricks jobs create --json @job_config.json
   ```
3. Replace the `<YOUR_USERNAME>` placeholder in `notebook_path` with your
   Databricks username (or adjust paths to match your Repo location).
4. Click **Run now**.

The job wires the three tasks as a DAG: `ingest → embed → query`.
Shared job cluster spins up once and is reused across all tasks.

---

## Deploy with Databricks Asset Bundles (DAB)

DAB lets you promote the same pipeline from `dev` to `prod` without manually
editing job configs.

### Install the Databricks CLI

```bash
pip install databricks-cli          # legacy
# OR (recommended)
curl -fsSL https://raw.githubusercontent.com/databricks/setup-cli/main/install.sh | sh
databricks --version                # should print 0.200+
```

### Configure authentication

```bash
databricks configure --token
# Enter your workspace URL and personal access token
```

### Deploy to dev

```bash
databricks bundle deploy --target dev
```

This creates a job named `[dev <username>] rag-pipeline` in your workspace using
the `dev` target overrides (20 abstracts, `rag_dev` schema, smaller cluster).

### Deploy to prod

```bash
databricks bundle deploy --target prod
```

Creates `rag-pipeline` in the prod workspace with a daily schedule, 500 abstracts,
and email alerts on failure.

### Run via DAB

```bash
# Trigger the full pipeline
databricks bundle run rag_pipeline --target dev

# Pass a custom query to the smoke-test task
databricks bundle run rag_pipeline --target dev \
  --python-named-params "query=How does RLHF improve LLMs?"
```

---

## Configuration reference

All parameters are exposed as Databricks widgets (interactive) and job
`base_parameters` (Jobs / DAB), so nothing is hard-coded in notebook cells.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `catalog` | `hive_metastore` | Unity Catalog or hive_metastore |
| `schema` | `rag` | Schema for all RAG tables |
| `chunk_size` | `120` | Words per chunk |
| `chunk_overlap` | `20` | Overlap between adjacent chunks |
| `arxiv_query` | `retrieval augmented generation LLM` | Search query sent to arXiv |
| `max_results` | `80` | Max papers to fetch |
| `embedding_backend` | `sentence-transformers` | `sentence-transformers` or `openai` |
| `st_model` | `all-MiniLM-L6-v2` | HuggingFace sentence-transformers model |
| `openai_model` | `text-embedding-3-small` | OpenAI embedding model |
| `batch_size` | `64` | Embedding batch size |
| `query` | *(see notebook)* | Query string for retrieval |
| `top_k` | `5` | Number of chunks to return |
| `use_llm` | `false` | Generate LLM answer using retrieved context |
| `llm_model` | `gpt-4o-mini` | OpenAI chat model for answer generation |

---

## OpenAI API key setup (optional)

Only required when `embedding_backend=openai` or `use_llm=true`.

### Using Databricks Secrets (recommended)

```bash
# Create a secret scope
databricks secrets create-scope rag-pipeline

# Store the key
databricks secrets put-secret rag-pipeline openai-api-key
# (paste your key when prompted)
```

The notebooks read it via `dbutils.secrets.get(scope="rag-pipeline", key="openai-api-key")`.

### Using an environment variable (local testing only)

```bash
export OPENAI_API_KEY="sk-..."
```

---

## Delta table schemas

### `rag.chunks`

```sql
CREATE TABLE rag.chunks (
    chunk_id     STRING    NOT NULL,   -- SHA-256(source_id::chunk_index)[:16]
    source_id    STRING    NOT NULL,   -- arXiv paper ID
    title        STRING,
    authors      STRING,
    published    STRING,               -- YYYY-MM-DD
    text         STRING    NOT NULL,   -- chunk content
    chunk_index  INT       NOT NULL,
    total_chunks INT       NOT NULL,
    word_count   INT       NOT NULL,
    ingested_at  TIMESTAMP NOT NULL
) USING delta;
```

### `rag.embeddings`

```sql
CREATE TABLE rag.embeddings (
    chunk_id     STRING         NOT NULL,  -- FK → rag.chunks.chunk_id
    source_id    STRING         NOT NULL,
    embedding    ARRAY<FLOAT>   NOT NULL,  -- 384-dim (ST) or 1536-dim (OpenAI)
    model_name   STRING         NOT NULL,
    embed_dim    INT            NOT NULL,
    embedded_at  TIMESTAMP      NOT NULL
) USING delta;
```

### `rag.query_audit` *(optional — written by 03_query when use_llm=true)*

```sql
CREATE TABLE rag.query_audit (
    query        STRING,
    answer       STRING,
    model        STRING,
    top_sources  STRING,
    top_score    FLOAT,
    queried_at   TIMESTAMP
) USING delta;
```

---

## Extending the pipeline

**Swap the corpus** — replace the arXiv fetch in `01_ingest.py` with any text
source (S3/DBFS files, Confluence API, SharePoint, web scrape). The downstream
notebooks are source-agnostic.

**Scale embeddings** — for corpora >500 k chunks, replace the driver-side
`numpy` similarity in `03_query.py` with a Databricks Vector Search index
(`databricks.vector_search.client`) or a Spark UDF with `pandas_udf`.

**Add a UI** — serve `03_query.py` as a Databricks Lakehouse App or wrap it in
a FastAPI endpoint deployed to Model Serving.

---

## Related work

This pipeline mirrors the production RAG architecture described in
[link to your production system]. Databricks provides the orchestration and
Delta Lake data layer; the embedding and retrieval logic is identical.

---

## License

MIT
