# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Final project for UChicago *Gen AI Principles* (Course Project II): a multimodal e-commerce chatbot that answers product questions from text or images. Requirements are in the (git-ignored) `Class Project-II Final Project Vision.pdf`: CLIP embeddings, a vector DB, an open-source LLM (brief suggests Mixtral; we use Mistral Small 3), Recall@1/5/10 evaluation, zero-/few-shot prompting, a Streamlit UI, and a written report.

## Commands

```bash
pip install -r requirements.txt
cp .env.example .env        # MISTRAL_API_KEY, LANGCHAIN_API_KEY, KAGGLE_USERNAME/KAGGLE_KEY
jupyter nbconvert --to notebook --execute multimodal_rag.ipynb   # headless full run
```

There are no tests or linters. The code lives in `src/`; `multimodal_rag.ipynb` imports it and runs each section (with `%autoreload 2`). Run from the project root: data paths are relative to it.

## Architecture

**Pipeline:** Kaggle CSV (all ~10k rows) → clean → product text + images → CLIP + MiniLM embeddings → Qdrant → dense search + cross-encoder rerank (text) or CLIP search (image) → LangChain RAG chain → Mistral Small 3 (Mistral API).

- **The LLM is text-only.** Image queries are handled entirely by CLIP retrieval (`search_by_image`); the LLM answers from the retrieved products' `product_text`. Don't pass images to the LLM.
- **Each product has three text fields:** `product_text` (stored in the Qdrant payload as LLM context), `embedding_text` (title + category path + descriptions, for the MiniLM text vector), and `clip_text` (short, because CLIP truncates at 77 tokens).
- **Qdrant runs in embedded/local mode** (`QdrantClient(path=data/qdrant)`). Each product is one point with three *named vectors*: `text` and `image` (CLIP, 512-dim) and `text_dense` (`all-MiniLM-L6-v2`, 384-dim); searches choose one with `using=`. Text questions go through `search_products` (dense top 20, then `ms-marco-MiniLM-L-6-v2` cross-encoder rerank to `top_k`); `build_filter` adds `main_category` and `price` filters. Point IDs are DataFrame row indices; `Uniq Id` (in the payload) is the product key used in evaluation.
- **transformers 5:** `get_text_features`/`get_image_features` return a ModelOutput rather than a tensor. `_to_tensor()` extracts `pooler_output` (the projected embedding).
- **All embeddings are L2-normalized**, and every vector uses cosine distance.
- **Data quirks:** `Brand Name` is 100% empty, so there is no brand field. Prices are parsed by `clean_price` (ranges → midpoint) and missing ones are imputed from category means; `price_imputed` flags them, and `product_text` shows them as "unknown". Missing categories are `Uncategorized`. `image_urls` keeps every image URL; only the first is downloaded and embedded.
- **Caching:** every expensive stage checks disk first (`ensure_dataset`, `prepare_products`, `get_embeddings`, the Qdrant count check in Section 3, and per-file image downloads). Setting `Config.force_rebuild = True` bypasses all caches. Cached files and the Qdrant collection name carry `cfg.cache_key`, a hash of `DATA_VERSION`, `sample_size`, `seed` and the two embedding model names. **Bump `DATA_VERSION` when you change cleaning or text-building logic**; otherwise the old cache is reused.
- **Config:** all tunables live in the `Config` dataclass (Section 0). The LLM is `mistral-small-latest` (open-weight). Mixtral is no longer served by the Mistral API.
- **LangSmith tracing** is enabled via environment variables. Chain steps are named with `.with_config(run_name=...)` (`qdrant_retriever`, `mixtral_generate`, `multimodal_rag_{mode}`); keep that naming when adding steps.

## Conventions

- **Modules:** `config` (Config, cache key) → `data` (Section 1) → `embeddings` (Section 2, `load_models` returns CLIP, MiniLM and the reranker) → `vectordb` (Section 3: `ensure_collection`, filters, search, rerank) → `rag` (Section 5: prompts, chain) → `evaluate` (Sections 4, 6, 7). Each module imports only modules to its left, and `data` doesn't import torch.
- New logic goes in `src/`, not in notebook cells. Each notebook section is an import cell, then a single `# --- Run Section N ---` cell that only calls functions and shows results. The Streamlit `app.py` and the agent/MCP tools (`src/tools.py`) are planned to import the same modules.
- `data/`, `.env`, and `*.pdf` are git-ignored.
- Recall@K uses self-supervised ground truth (a product's own title or image as the query). Same-image image→image recall is trivially ~1.0, so it isn't a meaningful metric.
