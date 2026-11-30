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

There are no tests or linters. Everything lives in `multimodal_rag.ipynb`.

## Architecture

**Pipeline:** Kaggle CSV → clean/sample → product text + images → CLIP embeddings → Qdrant → LangChain RAG chain → Mistral Small 3 (Mistral API).

- **The LLM is text-only.** Image queries are handled entirely by CLIP retrieval (`search_by_image`); the LLM answers from the retrieved products' `product_text`. Don't pass images to the LLM.
- **Each product has two text fields:** `product_text` (long, stored in the Qdrant payload as LLM context) and `clip_text` (short, because CLIP truncates at 77 tokens).
- **Qdrant runs in embedded/local mode** (`QdrantClient(path=data/qdrant)`). Each product is one point with two *named vectors*, `text` and `image`; searches choose one with `using=`. Point IDs are DataFrame row indices; `Uniq Id` (in the payload) is the product key used in evaluation.
- **transformers 5:** `get_text_features`/`get_image_features` return a ModelOutput rather than a tensor. `_to_tensor()` extracts `pooler_output` (the projected embedding).
- **CLIP embeddings are L2-normalized**, and the collection uses cosine distance.
- **Caching:** every expensive stage checks disk first (`ensure_dataset`, `prepare_products`, `get_embeddings`, the Qdrant count check in Section 3, and per-file image downloads). Setting `Config.force_rebuild = True` bypasses all caches. Changing `sample_size` or the cleaning logic does **not** invalidate `data/products_clean.parquet` automatically, so delete that file or force a rebuild.
- **Config:** all tunables live in the `Config` dataclass (Section 0). The LLM is `mistral-small-latest` (open-weight). Mixtral is no longer served by the Mistral API.
- **LangSmith tracing** is enabled via environment variables. Chain steps are named with `.with_config(run_name=...)` (`clip_qdrant_retriever`, `mixtral_generate`, `multimodal_rag_{mode}`); keep that naming when adding steps.

## Conventions

- Notebook sections are organized as a block of functions, then a single `# --- Run Section N ---` cell. Keep logic in functions so the sections can later be moved into `src/{config,data,embeddings,vectordb,rag,evaluate}.py` plus a Streamlit `app.py` (planned; see the README roadmap).
- `data/`, `.env`, and `*.pdf` are git-ignored.
- Recall@K uses self-supervised ground truth (a product's own title or image as the query). Same-image image→image recall is trivially ~1.0, so it isn't a meaningful metric.
