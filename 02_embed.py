# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # 02 — Embed & Index
# MAGIC
# MAGIC Reads chunks from `{catalog}.{schema}.chunks`, generates dense vector embeddings,
# MAGIC and writes them to `{catalog}.{schema}.embeddings`.
# MAGIC
# MAGIC **Embedding backends (controlled by `embedding_backend` widget):**
# MAGIC - `sentence-transformers` *(default)* — runs locally on the cluster, no API key needed.
# MAGIC   Model: `all-MiniLM-L6-v2` (384-dim, ~90 MB). Works on Community Edition.
# MAGIC - `openai` — calls `text-embedding-3-small` (1536-dim). Requires `OPENAI_API_KEY`
# MAGIC   in a Databricks secret scope named `rag-pipeline` → key `openai-api-key`.
# MAGIC
# MAGIC **Outputs:** `{catalog}.{schema}.embeddings`
# MAGIC
# MAGIC | Column | Type | Description |
# MAGIC |--------|------|-------------|
# MAGIC | chunk_id | STRING | FK → chunks.chunk_id |
# MAGIC | source_id | STRING | Copied from chunks for easy joins |
# MAGIC | embedding | ARRAY&lt;FLOAT&gt; | Dense vector |
# MAGIC | model_name | STRING | Name of embedding model used |
# MAGIC | embed_dim | INT | Vector dimensionality |
# MAGIC | embedded_at | TIMESTAMP | Pipeline run timestamp |

# COMMAND ----------

# MAGIC %pip install sentence-transformers openai

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# ── Widgets / parameters ────────────────────────────────────────────────────
dbutils.widgets.text("catalog",           "hive_metastore",         "Catalog")
dbutils.widgets.text("schema",            "rag",                    "Schema")
dbutils.widgets.dropdown(
    "embedding_backend",
    "sentence-transformers",
    ["sentence-transformers", "openai"],
    "Embedding backend",
)
dbutils.widgets.text("st_model",          "all-MiniLM-L6-v2",       "SentenceTransformers model")
dbutils.widgets.text("openai_model",      "text-embedding-3-small", "OpenAI model")
dbutils.widgets.text("batch_size",        "64",                     "Embedding batch size")
dbutils.widgets.dropdown("write_mode",    "overwrite", ["overwrite", "append"], "Write mode")

CATALOG    = dbutils.widgets.get("catalog")
SCHEMA     = dbutils.widgets.get("schema")
BACKEND    = dbutils.widgets.get("embedding_backend")
ST_MODEL   = dbutils.widgets.get("st_model")
OAI_MODEL  = dbutils.widgets.get("openai_model")
BATCH_SIZE = int(dbutils.widgets.get("batch_size"))
WRITE_MODE = dbutils.widgets.get("write_mode")

SRC_TABLE  = f"{CATALOG}.{SCHEMA}.chunks"
DST_TABLE  = f"{CATALOG}.{SCHEMA}.embeddings"

print(f"""
─── Embed config ─────────────────────────────────
  source table : {SRC_TABLE}
  dest table   : {DST_TABLE}
  backend      : {BACKEND}
  model        : {ST_MODEL if BACKEND == "sentence-transformers" else OAI_MODEL}
  batch size   : {BATCH_SIZE}
  write mode   : {WRITE_MODE}
──────────────────────────────────────────────────
""")

# COMMAND ----------

# ── Load chunks ─────────────────────────────────────────────────────────────
chunks_df = spark.table(SRC_TABLE).select("chunk_id", "source_id", "text")
total     = chunks_df.count()
print(f"Loaded {total:,} chunks from {SRC_TABLE}")

texts      = [row.text      for row in chunks_df.collect()]
chunk_ids  = [row.chunk_id  for row in chunks_df.collect()]
source_ids = [row.source_id for row in chunks_df.collect()]

# COMMAND ----------

# ── Embedding helpers ───────────────────────────────────────────────────────
import numpy as np
from typing import List


def embed_with_sentence_transformers(
    texts: List[str],
    model_name: str,
    batch_size: int,
) -> np.ndarray:
    """
    Encode a list of strings using a SentenceTransformers model.
    Returns a float32 ndarray of shape (N, D).
    """
    from sentence_transformers import SentenceTransformer

    print(f"  Loading model: {model_name} …")
    model = SentenceTransformer(model_name)

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # unit-length vectors → dot == cosine
    )
    return embeddings.astype("float32")


def embed_with_openai(
    texts: List[str],
    model_name: str,
    batch_size: int,
) -> np.ndarray:
    """
    Generate embeddings via the OpenAI API in batches.
    Reads OPENAI_API_KEY from Databricks Secrets:
        scope = 'rag-pipeline', key = 'openai-api-key'
    Falls back to the OPENAI_API_KEY env var for local testing.
    """
    import os
    import openai
    import time

    try:
        api_key = dbutils.secrets.get(scope="rag-pipeline", key="openai-api-key")
    except Exception:
        api_key = os.getenv("OPENAI_API_KEY", "")

    if not api_key:
        raise ValueError(
            "OpenAI API key not found. Set it via:\n"
            "  Databricks Secrets: scope='rag-pipeline', key='openai-api-key'\n"
            "  OR env var: OPENAI_API_KEY"
        )

    client = openai.OpenAI(api_key=api_key)

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        print(f"  Embedding batch {i//batch_size + 1}/{-(-len(texts)//batch_size)} …")

        response = client.embeddings.create(model=model_name, input=batch)
        batch_vecs = [item.embedding for item in response.data]
        all_embeddings.extend(batch_vecs)

        time.sleep(0.1)  # avoid rate-limit spikes

    return np.array(all_embeddings, dtype="float32")


# COMMAND ----------

# ── Generate embeddings ──────────────────────────────────────────────────────
from datetime import datetime, timezone

print(f"Generating embeddings with backend={BACKEND!r} …")
embedded_at = datetime.now(timezone.utc)

if BACKEND == "sentence-transformers":
    vectors    = embed_with_sentence_transformers(texts, ST_MODEL,  BATCH_SIZE)
    model_name = ST_MODEL
else:
    vectors    = embed_with_openai(texts, OAI_MODEL, BATCH_SIZE)
    model_name = OAI_MODEL

embed_dim = vectors.shape[1]
print(f"\n✓ Generated {vectors.shape[0]:,} embeddings  (dim={embed_dim})")

# COMMAND ----------

# ── Build DataFrame and write to Delta ──────────────────────────────────────
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType,
    TimestampType, ArrayType, FloatType,
)

schema = StructType([
    StructField("chunk_id",    StringType(),                    False),
    StructField("source_id",   StringType(),                    False),
    StructField("embedding",   ArrayType(FloatType(), False),   False),
    StructField("model_name",  StringType(),                    False),
    StructField("embed_dim",   IntegerType(),                   False),
    StructField("embedded_at", TimestampType(),                 False),
])

rows = [
    {
        "chunk_id":    chunk_ids[i],
        "source_id":   source_ids[i],
        "embedding":   vectors[i].tolist(),
        "model_name":  model_name,
        "embed_dim":   int(embed_dim),
        "embedded_at": embedded_at,
    }
    for i in range(len(chunk_ids))
]

df = spark.createDataFrame(rows, schema=schema)

(
    df.write
      .format("delta")
      .mode(WRITE_MODE)
      .option("overwriteSchema", "true")
      .saveAsTable(DST_TABLE)
)

print(f"✓ Wrote {df.count():,} embedding rows → {DST_TABLE}")

# COMMAND ----------

# ── Sanity check: verify vector norms (should be ~1.0 for ST, variable for OAI) ──
from pyspark.sql import functions as F

spark.sql(f"""
    SELECT
        model_name,
        embed_dim,
        COUNT(*)                                           AS row_count,
        ROUND(AVG(AGGREGATE(embedding, 0D,
            (acc, x) -> acc + CAST(x AS DOUBLE) * CAST(x AS DOUBLE),
            acc -> SQRT(acc))), 4)                         AS avg_l2_norm
    FROM {DST_TABLE}
    GROUP BY model_name, embed_dim
""").display()

# COMMAND ----------

row_count = spark.table(DST_TABLE).count()
dbutils.notebook.exit(
    f"SUCCESS: {row_count} embeddings written to {DST_TABLE} "
    f"(model={model_name}, dim={embed_dim})"
)
