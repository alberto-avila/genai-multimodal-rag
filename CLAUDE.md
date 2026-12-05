# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Final project for UChicago *Gen AI Principles* (Course Project II): a multimodal e-commerce chatbot that answers product questions from text or images. Requirements are in the (git-ignored) `Class Project-II Final Project Vision.pdf`: CLIP embeddings, a vector DB, an open-source LLM (brief suggests Mixtral; we use Mistral Small 3), Recall@1/5/10 evaluation, zero-/few-shot prompting, a Streamlit UI, and a written report.

## Commands

```bash
pip install -r requirements.txt
cp .env.example .env        # MISTRAL_API_KEY, LANGCHAIN_API_KEY, KAGGLE_USERNAME/KAGGLE_KEY
jupyter nbconvert --to notebook --execute multimodal_rag.ipynb   # headless full run
streamlit run app.py        # chat UI; needs the Qdrant index from notebook Sections 1–3
```

Embedded Qdrant allows one process at a time: stop the notebook kernel before starting the app, and vice versa.

There are no tests or linters. The code lives in `src/`; `multimodal_rag.ipynb` imports it and runs each section (with `%autoreload 2`). Run from the project root: data paths are relative to it.

## Architecture

**Pipeline:** Kaggle CSV (all ~10k rows) → clean → product text + images → CLIP + MiniLM + BM25 → Qdrant → LLM filter extraction → hybrid search (dense + BM25, RRF) + cross-encoder rerank for text, or CLIP search for images → LangChain RAG chain → Mistral Small 3 (Mistral API).

- **The LLM is text-only.** Image queries are handled entirely by CLIP retrieval (`search_by_image`); the LLM answers from the retrieved products' `product_text`. Don't pass images to the LLM.
- **Each product has three text fields:** `product_text` (stored in the Qdrant payload as LLM context), `embedding_text` (title + category path + descriptions, for the MiniLM text vector), and `clip_text` (short, because CLIP truncates at 77 tokens).
- **Qdrant runs in embedded/local mode** (`QdrantClient(path=data/qdrant)`). Each product is one point with three dense *named vectors*, `text` and `image` (CLIP, 512-dim) and `text_dense` (`all-MiniLM-L6-v2`, 384-dim), plus a sparse `bm25` vector (fastembed `Qdrant/bm25`, `Modifier.IDF`). BM25 vectors are computed in `ensure_collection`, not cached.
- **`Retriever` (`src/vectordb.py`) is the one search entry point**, shared by the chain and the evaluation (and planned for the agent tools). `text(query, k, mode, rerank, **filters)` with modes `clip | clip_text | dense | bm25 | hybrid`; hybrid is a Qdrant `prefetch` + `FusionQuery(RRF)`. With rerank, `cfg.candidates` (30) hits go to the `ms-marco-MiniLM-L-6-v2` cross-encoder. `image(image, k, text_hint)` adds a weighted CLIP text vector to the image vector. Filters: `category` (= `main_category`), `min_price`, `max_price`.
- **The chain** (`src/rag.py`): explicit filters win; otherwise `build_filter_extractor` (Mistral structured output, `SearchFilters`) extracts them from text questions. A filtered search that returns nothing is retried without filters. For image queries the context starts with a note that [1] is the closest visual match.
- **The agent** (`src/agent.py`, Section 8) is a LangGraph `StateGraph`: `START → agent ⇄ tools → END`. The `agent` node calls Mistral Small with tools bound; the `tools` node runs them through `CatalogTools` (`src/tools.py`), which wraps `Retriever` and returns plain dicts (so the planned MCP server can reuse it). State (`AgentState`): messages, the uploaded image path, the last product list (numbered for follow-ups like "the second one"), and per-turn tool count, trace and context. A `MemorySaver` checkpointer keeps conversations by `thread_id`. At `max_tool_calls` (4) the agent must answer without tools. The agent picks filters itself as tool arguments; `build_filter_extractor` is only used by the fixed chain. Uploaded PIL images are saved to a temp file, because the state must be serializable. Use `ShoppingAgent.chat(message, image=None, thread_id=...)`. Point IDs are DataFrame row indices; `Uniq Id` (in the payload) is the product key used in evaluation.
- **transformers 5:** `get_text_features`/`get_image_features` return a ModelOutput rather than a tensor. `_to_tensor()` extracts `pooler_output` (the projected embedding).
- **All embeddings are L2-normalized**, and every vector uses cosine distance.
- **Data quirks:** `Brand Name` is 100% empty, so there is no brand field. Prices are parsed by `clean_price` (ranges → midpoint) and missing ones are imputed from category means; `price_imputed` flags them, and `product_text` shows them as "unknown". Missing categories are `Uncategorized`. `image_urls` keeps every image URL; only the first is downloaded and embedded.
- **Caching:** every expensive stage checks disk first (`ensure_dataset`, `prepare_products`, `get_embeddings`, the Qdrant count check in Section 3, and per-file image downloads). Setting `Config.force_rebuild = True` bypasses all caches. Cached files and the Qdrant collection name carry `cfg.cache_key`, a hash of `DATA_VERSION`, `sample_size`, `seed` and the two embedding model names. **Bump `DATA_VERSION` when you change cleaning or text-building logic**, and **`INDEX_VERSION` when you change the Qdrant schema** (only the collection is rebuilt); otherwise the old cache is reused. Evaluation artifacts live in `data/eval/` (LLM shopper queries, cached by product ids) and `data/images/alt/` (second images).
- **Config:** all tunables live in the `Config` dataclass (Section 0). The LLM is `mistral-small-latest` (open-weight). Mixtral is no longer served by the Mistral API.
- **LangSmith tracing** is enabled via environment variables. Chain steps are named with `.with_config(run_name=...)` (`filter_extractor`, `qdrant_retriever`, `mixtral_generate`, `multimodal_rag_{mode}`, `llm_judge`, `shopper_query_generator`, `shopping_agent`, and `tool:{name}` for each agent tool call); keep that naming when adding steps.

## Conventions

- **Modules:** `config` (Config, cache key) → `data` (Section 1) → `embeddings` (Section 2, `load_models` returns CLIP, MiniLM and the reranker) → `vectordb` (Section 3: `ensure_collection`, filters, search, rerank) → `rag` (Section 5: prompts, chain) → `tools` (catalog tools) → `agent` (Section 8) → `evaluate` (Sections 4, 6, 7, 8). Each module imports only modules to its left (`evaluate` takes the agent as an argument rather than importing it), and `data` doesn't import torch.
- New logic goes in `src/`, not in notebook cells. Each notebook section is an import cell, then a single `# --- Run Section N ---` cell that only calls functions and shows results. The Streamlit `app.py` imports the same modules (the agent and `CatalogTools`), and so will the planned MCP server. `app.py` holds only UI code: it caches the models, Qdrant and `Retriever` with `@st.cache_resource` (it doesn't load the DataFrame; product cards use the Qdrant payloads via `CatalogTools.payloads`), runs the agent by default through `ShoppingAgent.stream` (events: `tool_start`, `tool_end`, `token`, `done`), and offers the fixed chain (streamed via `chain.stream`) with sidebar filter overrides. All agent variants share one `MemorySaver`, so changing a sidebar setting keeps the conversation.
- `data/`, `.env`, and `*.pdf` are git-ignored.
- **Evaluation** (`src/evaluate.py`): one relevant product per query; `rank_metrics` gives R@1/5/10, MRR@10, nDCG@10. Query sets: titles (easy, lexical), LLM-written shopper queries, and second images (only the first image is indexed). Same-image image→image recall is trivially ~1.0, so it isn't used. `TEST_SET` (36 labeled questions, with expected filters and types including `not_in_catalog`) drives filter-extraction accuracy and the judge (`cfg.judge_model` = `mistral-large-latest`, different from the answerer). `ROUTING_SET` (32 labeled turns, some multi-turn) checks the agent's route, filters and follow-up uids. LLM results vary between runs (temperature 0.2): routing has scored 30–32/32.
