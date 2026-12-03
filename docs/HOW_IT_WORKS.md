# How it works

A walkthrough of the main design decisions, in the order a request flows through the code. It covers ingestion, retrieval, answer generation, streaming, the chat UI, auth and rate limiting, and evaluation.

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

## 3. Generation: grounded answers with citations

Entry points: `KnowledgeBase.stream_answer` and `KnowledgeBase.ask`; the prompt lives in `generation/prompt.py`.

1. **Retrieve first.** The question goes through the same `search` as above, so every retrieval setting (mode, k, reranking, document filter) also applies to answers.
2. **Number the sources.** `build_messages` renders each hit as a block such as `[1] Leave policy (p. 2)` followed by the chunk text. The system prompt tells the model to use only these sources, cite every claim as `[n]`, and say it does not know when the sources lack the answer. Short numbers are easier for a model to copy correctly than chunk IDs, and they map straight back to the hit list.
3. **Skip the model when there is nothing to ground on.** If retrieval returns no hits, the fixed reply "I don't know based on the provided documents." is returned without calling the LLM, which saves a call and removes the chance of an invented answer.
4. **Check the citations.** `extract_citations` reads `[1]`, grouped `[1, 3]` and ranges `[2-4]` from the answer, keeps first-seen order, removes duplicates and drops any number outside `1..len(sources)`. A model citing `[7]` when it saw five sources has made that citation up, so it is never shown as a link.

**Why an `LLM` protocol** (`generation/llm.py`). The service only needs `name` and `stream(messages)`, which yields text pieces. `OpenAIChatLLM` implements it with temperature 0 by default for repeatable answers. `FakeLLM` answers with the first sentence of the first two sources, each cited, streamed word by word. It obeys the same contract as a real model, so every test and the CI pipeline exercise the full ask flow without an API key or network.

## 4. Streaming over Server-Sent Events

Entry point: `POST /ask/stream` in `api/app.py`.

- **Why SSE and not WebSockets.** The data flows one way (server to browser) for a single request, so plain HTTP with `text/event-stream` is enough: no connection upgrade, and it passes through the same auth and rate-limit dependencies as every other route.
- **Event order.** One `sources` event first (so the UI can list sources before any text arrives), then one `token` event per text piece, then `done` with the citation numbers worked out from the full answer.
- **Errors before and during the stream.** Retrieval runs eagerly before the response starts, so a bad request still gets a normal 4xx. Generation is lazy; if the model fails halfway, the status code has already been sent as 200, so the server sends an in-band `error` event instead and the UI keeps the partial answer visible.
- **Same logic, two endpoints.** `POST /ask` consumes the same `AnswerStream` and joins the pieces, so the blocking and streaming answers cannot drift apart.

## 5. The chat UI

Code: `frontend/` (Next.js 15, React 19, strict TypeScript).

- **One typed client.** `lib/api.ts` holds every call to the backend, with request and response types mirrored from the Pydantic schemas. Non-2xx responses become an `ApiError` carrying FastAPI's `detail`, so the UI shows the server's own message (for example why an upload was rejected) rather than a bare status code.
- **Streaming in three small pieces.** `parseSseChunk` (`lib/sse.ts`) turns raw text into typed events and returns any half-received event as `rest` for the next network chunk; `askStream` is an async generator over the response body; `applyStreamEvent` (`lib/streamAnswer.ts`) is a pure reducer that folds each event into the answer on screen. Pure functions are easy to unit test without a browser or a server.
- **Injected dependencies.** `ChatPanel`, `DocumentsPanel` and `UploadForm` take the client (or an `upload` function) as a prop with a default, so Vitest passes in a fake instead of mocking modules.
- **Clickable citations.** `splitCitations` turns `[n]` in the answer into a link to `#source-n` only when source n exists, matching the backend rule that out-of-range citations are dropped.

## 6. Auth and rate limiting

Code: `api/auth.py`, `api/ratelimit.py`, wired up in `create_app`.

- **API key.** When `RAG_API_KEY` is set, every route except `/health` needs a matching `X-API-Key` header, otherwise 401. Keys are compared with `secrets.compare_digest`, which takes the same time wherever the strings differ, so response timing does not leak how close a guess was. `/health` stays open so load balancers and Docker health checks work without a key.
- **Rate limit.** `RAG_RATE_LIMIT_PER_MINUTE` turns on a sliding-window limiter: each client (by API key, else by IP) keeps a queue of its recent request times, old ones are dropped, and once the queue is full the server answers 429 with a `Retry-After` header. The clock is injectable, so tests check the window without sleeping.
- **Order matters.** The key check runs before the limiter, so requests with a wrong key never use up a real client's bucket.
- **Known limit.** The limiter lives in one process. Several replicas would each count separately, so a multi-instance deployment would move the counts to Redis (listed under future work).
- Both features are off by default, so local development and tests need no setup. The frontend sends `NEXT_PUBLIC_API_KEY` when set, but anything with that prefix ships in the browser bundle, so it only suits demos.

## 7. Evaluation

Code: `evaluation/` and `rag-cli eval`.

- **Metrics** (`metrics.py`). recall@k is the share of relevant documents found in the top k; MRR averages 1 / (rank of the first relevant hit), so it rewards putting the right document first.
- **Labelled set** (`data/eval/sample-queries.json`). 14 questions, each with the titles of the documents that answer it. It mixes plain questions, word-free paraphrases and a bare identifier so the modes behave differently.
- **Runner** (`runner.py`). Each question goes through the real `KnowledgeBase.search` with reranking off, chunk hits are reduced to documents (several chunks from one document count once), and the means are reported per mode.
- **Why it matters.** The table is what justifies hybrid as the default instead of a guess, and a test pins the result so a change that hurts retrieval fails CI.
