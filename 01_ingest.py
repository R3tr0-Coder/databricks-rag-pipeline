# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # 01 — Ingest & Chunk
# MAGIC
# MAGIC Fetches a corpus of arXiv abstracts (RAG / LLM topic), chunks the text with
# MAGIC configurable size and overlap, and writes each chunk as a row to a Delta table.
# MAGIC
# MAGIC **Outputs:** `{catalog}.{schema}.chunks`
# MAGIC
# MAGIC | Column | Type | Description |
# MAGIC |--------|------|-------------|
# MAGIC | chunk_id | STRING | SHA-256 hash of source_id + chunk_index |
# MAGIC | source_id | STRING | arXiv paper ID |
# MAGIC | title | STRING | Paper title |
# MAGIC | authors | STRING | Comma-separated author list |
# MAGIC | published | STRING | ISO 8601 publication date |
# MAGIC | text | STRING | Chunk text |
# MAGIC | chunk_index | INT | Position of this chunk within the document |
# MAGIC | total_chunks | INT | Total chunks for this document |
# MAGIC | word_count | INT | Word count of this chunk |
# MAGIC | ingested_at | TIMESTAMP | Pipeline run timestamp |

# COMMAND ----------

# MAGIC %pip install requests

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# ── Widgets / parameters ────────────────────────────────────────────────────
dbutils.widgets.text("catalog",        "hive_metastore",                   "Catalog")
dbutils.widgets.text("schema",         "rag",                              "Schema")
dbutils.widgets.text("chunk_size",     "120",                              "Chunk size (words)")
dbutils.widgets.text("chunk_overlap",  "20",                               "Chunk overlap (words)")
dbutils.widgets.text("arxiv_query",    "retrieval augmented generation LLM", "arXiv query")
dbutils.widgets.text("max_results",    "80",                               "Max arXiv results")
dbutils.widgets.dropdown("write_mode", "overwrite", ["overwrite", "append"], "Write mode")

CATALOG       = dbutils.widgets.get("catalog")
SCHEMA        = dbutils.widgets.get("schema")
CHUNK_SIZE    = int(dbutils.widgets.get("chunk_size"))
OVERLAP       = int(dbutils.widgets.get("chunk_overlap"))
ARXIV_QUERY   = dbutils.widgets.get("arxiv_query")
MAX_RESULTS   = int(dbutils.widgets.get("max_results"))
WRITE_MODE    = dbutils.widgets.get("write_mode")

TABLE_PATH    = f"{CATALOG}.{SCHEMA}.chunks"

print(f"""
─── Ingest config ────────────────────────────────
  target table : {TABLE_PATH}
  chunk size   : {CHUNK_SIZE} words  (overlap: {OVERLAP})
  arXiv query  : {ARXIV_QUERY!r}
  max results  : {MAX_RESULTS}
  write mode   : {WRITE_MODE}
──────────────────────────────────────────────────
""")

# COMMAND ----------

# ── Fetch arXiv abstracts ───────────────────────────────────────────────────
import requests
import xml.etree.ElementTree as ET
import urllib.parse
import time

ATOM_NS = "http://www.w3.org/2005/Atom"
ARXIV_NS = "http://arxiv.org/schemas/atom"


def fetch_arxiv(query: str, max_results: int = 80) -> list[dict]:
    """
    Pull abstracts from the arXiv public API.
    Handles pagination (250-result pages) and retries on 503.
    Returns a list of dicts with keys: id, title, authors, published, abstract.
    """
    base_url = "https://export.arxiv.org/api/query"
    page_size = min(max_results, 100)
    records, start = [], 0

    while len(records) < max_results:
        params = {
            "search_query": f"all:{urllib.parse.quote(query)}",
            "start": start,
            "max_results": page_size,
        }
        resp = requests.get(base_url, params=params, timeout=30)

        if resp.status_code == 503:
            print("  arXiv rate-limited — waiting 10 s …")
            time.sleep(10)
            continue

        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        entries = root.findall(f"{{{ATOM_NS}}}entry")

        if not entries:
            break

        for entry in entries:
            arxiv_id = entry.find(f"{{{ATOM_NS}}}id").text.split("/abs/")[-1].strip()
            title    = " ".join(entry.find(f"{{{ATOM_NS}}}title").text.split())
            abstract = " ".join(entry.find(f"{{{ATOM_NS}}}summary").text.split())
            published = entry.find(f"{{{ATOM_NS}}}published").text[:10]
            authors  = ", ".join(
                a.find(f"{{{ATOM_NS}}}name").text
                for a in entry.findall(f"{{{ATOM_NS}}}author")
            )
            records.append({
                "id": arxiv_id,
                "title": title,
                "authors": authors,
                "published": published,
                "abstract": abstract,
            })

        start += len(entries)
        if len(entries) < page_size:
            break

        time.sleep(1)   # polite delay between pages

    return records[:max_results]


print(f"Fetching up to {MAX_RESULTS} abstracts …")
papers = fetch_arxiv(ARXIV_QUERY, MAX_RESULTS)
print(f"  ✓ fetched {len(papers)} papers")

# COMMAND ----------

# ── Text chunker ────────────────────────────────────────────────────────────
import hashlib


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split *text* into overlapping word-level windows.
    Returns a list of chunk strings.
    """
    words = text.split()
    if not words:
        return []

    chunks, start = [], 0
    while start < len(words):
        end   = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap

    return chunks


def make_chunk_id(source_id: str, chunk_index: int) -> str:
    return hashlib.sha256(f"{source_id}::{chunk_index}".encode()).hexdigest()[:16]


# COMMAND ----------

# ── Build chunk records ─────────────────────────────────────────────────────
from datetime import datetime, timezone

ingested_at = datetime.now(timezone.utc)

rows = []
for paper in papers:
    # Combine title + abstract so title terms are searchable in every chunk
    full_text = f"{paper['title']}. {paper['abstract']}"
    chunks    = chunk_text(full_text, CHUNK_SIZE, OVERLAP)

    for idx, chunk in enumerate(chunks):
        rows.append({
            "chunk_id":     make_chunk_id(paper["id"], idx),
            "source_id":    paper["id"],
            "title":        paper["title"],
            "authors":      paper["authors"],
            "published":    paper["published"],
            "text":         chunk,
            "chunk_index":  idx,
            "total_chunks": len(chunks),
            "word_count":   len(chunk.split()),
            "ingested_at":  ingested_at,
        })

print(f"Built {len(rows):,} chunks from {len(papers)} documents")
print(f"  avg chunks/doc : {len(rows)/max(len(papers),1):.1f}")
print(f"  avg words/chunk: {sum(r['word_count'] for r in rows)/max(len(rows),1):.0f}")

# COMMAND ----------

# ── Write to Delta ──────────────────────────────────────────────────────────
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, TimestampType
)

schema = StructType([
    StructField("chunk_id",     StringType(),    False),
    StructField("source_id",    StringType(),    False),
    StructField("title",        StringType(),    True),
    StructField("authors",      StringType(),    True),
    StructField("published",    StringType(),    True),
    StructField("text",         StringType(),    False),
    StructField("chunk_index",  IntegerType(),   False),
    StructField("total_chunks", IntegerType(),   False),
    StructField("word_count",   IntegerType(),   False),
    StructField("ingested_at",  TimestampType(), False),
])

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

df = spark.createDataFrame(rows, schema=schema)

(
    df.write
      .format("delta")
      .mode(WRITE_MODE)
      .option("overwriteSchema", "true")
      .saveAsTable(TABLE_PATH)
)

print(f"\n✓ Wrote {df.count():,} rows → {TABLE_PATH}")

# COMMAND ----------

# ── Sanity check ────────────────────────────────────────────────────────────
spark.sql(f"""
    SELECT
        source_id,
        title,
        total_chunks,
        MIN(chunk_index) AS first_chunk,
        MAX(chunk_index) AS last_chunk,
        ROUND(AVG(word_count), 1) AS avg_words
    FROM {TABLE_PATH}
    GROUP BY source_id, title, total_chunks
    ORDER BY total_chunks DESC
    LIMIT 10
""").display()

# COMMAND ----------

row_count = spark.table(TABLE_PATH).count()
dbutils.notebook.exit(f"SUCCESS: {row_count} chunks written to {TABLE_PATH}")
