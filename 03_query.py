# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # 03 — Query & Retrieve
# MAGIC
# MAGIC Embeds an incoming query, runs cosine similarity against `{catalog}.{schema}.embeddings`,
# MAGIC and returns the top-k most relevant chunks from `{catalog}.{schema}.chunks`.
# MAGIC
# MAGIC Optionally passes the retrieved context to an OpenAI LLM to produce a grounded answer.
# MAGIC
# MAGIC **Usage (interactive):** fill in the `query` widget and run all cells.
# MAGIC
# MAGIC **Usage (job):** set `query` via job parameter → `{{tasks.query.base_parameters.query}}`.

# COMMAND ----------

# MAGIC %pip install sentence-transformers openai

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# ── Widgets / parameters ────────────────────────────────────────────────────
dbutils.widgets.text(
    "query",
    "How does retrieval augmented generation improve LLM accuracy?",
    "Query",
)
dbutils.widgets.text("top_k",              "5",                      "Top-k results")
dbutils.widgets.text("catalog",            "hive_metastore",         "Catalog")
dbutils.widgets.text("schema",             "rag",                    "Schema")
dbutils.widgets.dropdown(
    "embedding_backend",
    "sentence-transformers",
    ["sentence-transformers", "openai"],
    "Embedding backend",
)
dbutils.widgets.text("st_model",           "all-MiniLM-L6-v2",       "SentenceTransformers model")
dbutils.widgets.text("openai_embed_model", "text-embedding-3-small", "OpenAI embed model")
dbutils.widgets.dropdown(
    "use_llm",
    "false",
    ["true", "false"],
    "Generate LLM answer?",
)
dbutils.widgets.text("llm_model",         "gpt-4o-mini",             "OpenAI LLM model")

QUERY       = dbutils.widgets.get("query")
TOP_K       = int(dbutils.widgets.get("top_k"))
CATALOG     = dbutils.widgets.get("catalog")
SCHEMA      = dbutils.widgets.get("schema")
BACKEND     = dbutils.widgets.get("embedding_backend")
ST_MODEL    = dbutils.widgets.get("st_model")
OAI_EMBED   = dbutils.widgets.get("openai_embed_model")
USE_LLM     = dbutils.widgets.get("use_llm").lower() == "true"
LLM_MODEL   = dbutils.widgets.get("llm_model")

EMBED_TABLE = f"{CATALOG}.{SCHEMA}.embeddings"
CHUNK_TABLE = f"{CATALOG}.{SCHEMA}.chunks"

print(f"""
─── Query config ─────────────────────────────────
  query        : {QUERY!r}
  top_k        : {TOP_K}
  embed table  : {EMBED_TABLE}
  chunk table  : {CHUNK_TABLE}
  backend      : {BACKEND}
  use LLM      : {USE_LLM}
──────────────────────────────────────────────────
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 — Embed the query

# COMMAND ----------

import numpy as np


def get_query_embedding(
    query: str,
    backend: str,
    st_model: str,
    oai_model: str,
) -> np.ndarray:
    """Return a 1-D float32 unit vector for *query*."""

    if backend == "sentence-transformers":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(st_model)
        vec   = model.encode([query], normalize_embeddings=True)[0]
        return vec.astype("float32")

    else:  # openai
        import os, openai

        try:
            api_key = dbutils.secrets.get(scope="rag-pipeline", key="openai-api-key")
        except Exception:
            api_key = os.getenv("OPENAI_API_KEY", "")

        client   = openai.OpenAI(api_key=api_key)
        response = client.embeddings.create(model=oai_model, input=[query])
        vec      = np.array(response.data[0].embedding, dtype="float32")
        return vec / np.linalg.norm(vec)


query_vec = get_query_embedding(QUERY, BACKEND, ST_MODEL, OAI_EMBED)
print(f"Query embedding  shape={query_vec.shape}  norm={np.linalg.norm(query_vec):.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 — Load stored embeddings

# COMMAND ----------

from pyspark.sql import functions as F

embeddings_df = spark.table(EMBED_TABLE).select("chunk_id", "source_id", "embedding")
total_docs = embeddings_df.count()
print(f"Loaded {total_docs:,} stored embeddings from {EMBED_TABLE}")

# Collect to driver — acceptable for corpora up to ~500 k rows on a standard driver.
# For larger corpora, swap this section for a Spark UDF or use a vector index
# (Databricks Vector Search / pgvector / FAISS on DBFS).
emb_rows   = embeddings_df.collect()
chunk_ids  = [r.chunk_id  for r in emb_rows]
source_ids = [r.source_id for r in emb_rows]
doc_matrix = np.array([r.embedding for r in emb_rows], dtype="float32")

print(f"Vector matrix shape: {doc_matrix.shape}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 — Cosine similarity search

# COMMAND ----------

def cosine_top_k(
    query_vec:  np.ndarray,
    doc_matrix: np.ndarray,
    k:          int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute cosine similarities between *query_vec* and every row of *doc_matrix*.
    Assumes both are L2-normalised (dot product == cosine similarity).
    Returns (top_k_indices, top_k_scores) sorted descending.
    """
    # Normalise query just in case
    q = query_vec / (np.linalg.norm(query_vec) + 1e-10)

    # Normalise document vectors row-wise
    norms = np.linalg.norm(doc_matrix, axis=1, keepdims=True) + 1e-10
    normed = doc_matrix / norms

    scores     = normed @ q               # shape (N,)
    top_idx    = np.argpartition(scores, -k)[-k:]   # faster than full sort
    top_idx    = top_idx[np.argsort(scores[top_idx])[::-1]]
    return top_idx, scores[top_idx]


top_idx, top_scores = cosine_top_k(query_vec, doc_matrix, TOP_K)

top_chunk_ids  = [chunk_ids[i]  for i in top_idx]
top_source_ids = [source_ids[i] for i in top_idx]

print(f"Top-{TOP_K} chunk IDs : {top_chunk_ids}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 — Retrieve full chunk text

# COMMAND ----------

# Pull matching rows from the chunks Delta table
from pyspark.sql.functions import col

id_list       = top_chunk_ids
chunks_df     = spark.table(CHUNK_TABLE).filter(col("chunk_id").isin(id_list))
chunks_lookup = {row.chunk_id: row for row in chunks_df.collect()}

# Build ranked results list preserving similarity order
results = []
for rank, (c_id, score) in enumerate(zip(top_chunk_ids, top_scores), start=1):
    row = chunks_lookup.get(c_id)
    if row:
        results.append({
            "rank":         rank,
            "score":        float(score),
            "chunk_id":     c_id,
            "source_id":    row.source_id,
            "title":        row.title,
            "published":    row.published,
            "chunk_index":  row.chunk_index,
            "total_chunks": row.total_chunks,
            "text":         row.text,
        })

# COMMAND ----------

# MAGIC %md
# MAGIC ## Results

# COMMAND ----------

# Pretty-print retrieved context
print(f'\n{"─"*70}')
print(f'Query: "{QUERY}"')
print(f'{"─"*70}\n')

for r in results:
    print(f'#{r["rank"]}  score={r["score"]:.4f}  [{r["source_id"]}]  chunk {r["chunk_index"]}/{r["total_chunks"]-1}')
    print(f'   Title : {r["title"]}')
    print(f'   Date  : {r["published"]}')
    print(f'   Text  : {r["text"][:300]}{"…" if len(r["text"]) > 300 else ""}')
    print()

# COMMAND ----------

# Display as a Spark DataFrame for notebooks UI
results_df = spark.createDataFrame([
    {k: v for k, v in r.items() if k != "text"}   # keep table compact
    for r in results
])
results_df.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 — Optional: LLM-generated answer

# COMMAND ----------

if not USE_LLM:
    print("LLM generation disabled (set use_llm=true to enable).")
    dbutils.notebook.exit("SUCCESS: retrieval complete (no LLM call)")

# COMMAND ----------

import os
import openai

try:
    api_key = dbutils.secrets.get(scope="rag-pipeline", key="openai-api-key")
except Exception:
    api_key = os.getenv("OPENAI_API_KEY", "")

if not api_key:
    raise ValueError(
        "OpenAI API key required for LLM generation.\n"
        "Set it via Databricks Secrets: scope='rag-pipeline', key='openai-api-key'"
    )

# Build context string from top-k retrieved chunks
context_blocks = "\n\n".join(
    f"[Source {r['rank']}: {r['source_id']} — {r['title']}]\n{r['text']}"
    for r in results
)

SYSTEM_PROMPT = """\
You are a research assistant. Answer the user's question using ONLY the provided
context passages. If the answer cannot be found in the context, say so explicitly.
Cite the source IDs you used (e.g. [2401.12345])."""

USER_PROMPT = f"""\
Context:
{context_blocks}

Question: {QUERY}

Answer:"""

client = openai.OpenAI(api_key=api_key)

response = client.chat.completions.create(
    model=LLM_MODEL,
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": USER_PROMPT},
    ],
    temperature=0.2,
    max_tokens=600,
)

answer = response.choices[0].message.content.strip()

print(f'\n{"═"*70}')
print(f'Query : {QUERY}')
print(f'{"─"*70}')
print(f'Answer:\n{answer}')
print(f'{"─"*70}')
print(f'Model : {LLM_MODEL}  |  '
      f'tokens in={response.usage.prompt_tokens}  out={response.usage.completion_tokens}')
print(f'{"═"*70}\n')

# COMMAND ----------

# Persist query + answer to an audit table (useful for evals / prompt tuning)
from datetime import datetime, timezone
from pyspark.sql.types import (
    StructType, StructField, StringType, FloatType, TimestampType
)

audit_schema = StructType([
    StructField("query",       StringType(),    False),
    StructField("answer",      StringType(),    True),
    StructField("model",       StringType(),    True),
    StructField("top_sources", StringType(),    True),
    StructField("top_score",   FloatType(),     True),
    StructField("queried_at",  TimestampType(), False),
])

audit_row = [{
    "query":       QUERY,
    "answer":      answer,
    "model":       LLM_MODEL,
    "top_sources": ", ".join(r["source_id"] for r in results[:3]),
    "top_score":   float(top_scores[0]) if len(top_scores) else 0.0,
    "queried_at":  datetime.now(timezone.utc),
}]

(
    spark.createDataFrame(audit_row, schema=audit_schema)
         .write
         .format("delta")
         .mode("append")
         .option("mergeSchema", "true")
         .saveAsTable(f"{CATALOG}.{SCHEMA}.query_audit")
)

dbutils.notebook.exit(f"SUCCESS: answer generated ({response.usage.completion_tokens} tokens)")
