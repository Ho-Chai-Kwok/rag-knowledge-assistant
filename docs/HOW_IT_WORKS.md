# How it works

A walkthrough of the main design decisions, in the order a request flows through the code. Part 1 covers ingestion and retrieval; generation, streaming, the UI, auth and evaluation follow.

## 1. Ingestion: from a file to searchable chunks

Entry point: `KnowledgeBase.ingest` in `src/rag_assistant/service.py`.

1. **Load** (`ingestion/loaders.py`). The loader is picked by file extension, falling back to the upload's media type. PDF, Markdown and plain text are supported. PDF pages are joined with a form feed (`\f`) so later steps still know where each page starts. A file with no extractable text (for example a scanned PDF) is rejected with a clear error instead of being stored empty.
2. **Deduplicate.** `Document.content_hash` is a SHA-256 of the extracted text. If the store already holds a document with that hash, the existing one is returned with `created=False`, so uploading the same file twice costs nothing.
3. **Chunk** (`ingestion/chunking.py`). `RecursiveChunker` splits on the coarsest boundary first (page, paragraph, line, sentence, word) and greedily packs the pieces into chunks of at most 800 characters (`RAG_CHUNK_SIZE`). Three rules matter:
   - A chunk never crosses a page break, so every chunk has one page number and a citation can name it.
   - Neighbouring chunks overlap by about 120 characters (`RAG_CHUNK_OVERLAP`), snapped to a word boundary, so a sentence that straddles a boundary can still be found.
   - Character offsets into the original text are kept on every chunk.
4. **Embed** (`embeddings/`). Chunks are embedded in batches of 64. The `Embedder` protocol has three implementations: OpenAI, sentence-transformers, and an offline hashing embedder (hashed words and character trigrams) that needs no model download, which is what tests and CI use.
5. **Store** (`store/`). The `VectorStore` protocol has an in-memory store and a Postgres + pgvector store. In Postgres, chunks sit in a `vector` column with an HNSW index using cosine distance (`<=>`); deleting a document cascades to its chunks. Both stores run the same contract tests.
6. **Index for keywords.** The same chunks are added to an in-process BM25 index. Because it lives in memory, it is rebuilt from the store at startup.

## 2. Retrieval: dense, lexical and hybrid

Entry point: `KnowledgeBase.search`. Three modes:

- **dense**: embed the question and take the nearest chunks by cosine similarity. Good at paraphrases ("vacation rollover deadline" finds the leave policy without sharing its words).
- **lexical**: BM25 (`retrieval/bm25.py`, k1 = 1.5, b = 0.75). Good at exact terms and identifiers such as `NWR-5102`, where embeddings are weak.
- **hybrid** (default): fetch a larger pool from both (4 x k, at least 20) and merge them with Reciprocal Rank Fusion.

**Why RRF** (`retrieval/fusion.py`). Cosine scores sit roughly between 0.2 and 0.9, while BM25 scores are unbounded and depend on the corpus, so adding them would let one retriever drown out the other. RRF uses only ranks: each list adds `1 / (60 + rank)` to a chunk's score. A chunk ranked well by both lists beats one ranked first by only one. Each hit keeps its per-retriever ranks (`ranks.dense`, `ranks.lexical`), which helps when debugging a bad result.

**Optional reranking** (`retrieval/rerank.py`). When a reranker is configured, search first retrieves 20 candidates and lets the reranker pick the final k. A cross-encoder reads the question and chunk together, which is more accurate than comparing two separate embeddings but too slow to run over the whole corpus, hence the two stages. An offline term-overlap reranker exists for tests.

The evaluation set shows why hybrid is the default: at k = 3, lexical misses the paraphrased questions (recall 0.857), while dense and hybrid both reach 1.0. On this small corpus dense alone also scores 1.0, but fusion keeps BM25 in the loop as a safety net for exact identifiers on larger corpora, where embeddings often miss them.
