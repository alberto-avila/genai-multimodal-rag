# Multimodal Conversational AI for E-commerce

A chatbot that answers product questions from **text or images**. It uses Retrieval-Augmented Generation (RAG): a text model or CLIP finds the matching products, and Mistral Small writes the answer from their descriptions.

Final project for *Generative AI Principles* (University of Chicago), Course Project II.

## How it works

```
                    ┌──────────────────────────┐
 Text question ───► │ MiniLM text encoder      │──┐   ┌──────────────┐  top 20  ┌───────────────┐  top 5  ┌─────────────────┐
 (+ category /      └──────────────────────────┘  ├──►│  Qdrant      │────────► │ Cross-encoder │───────► │ Mistral Small 3 │──► Answer
  price filters)                                  │   │  text_dense, │          │ reranker      │         │ via LangChain   │
                    ┌──────────────────────────┐  │   │  text, image │───────────────────────────────────► │                 │
 Uploaded image ──► │ CLIP image encoder       │──┘   │  vectors     │  top 5 (image queries)              └─────────────────┘
                    └──────────────────────────┘      └──────────────┘
```

- **MiniLM** (`sentence-transformers/all-MiniLM-L6-v2`) embeds each product's title, category and description for text questions. A **cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) then reranks the top 20 matches.
- **CLIP** (`openai/clip-vit-base-patch32`) turns product text and images into vectors in a shared space, so an uploaded photo can find the product, and text can find images.
- **Qdrant** (local mode, no Docker needed) stores one record per product with three vectors (`text_dense`, CLIP `text`, CLIP `image`) plus its metadata, and filters by category and price.
- **Mistral Small 3** (`mistral-small-latest`, open weights under Apache 2.0) reads only text. For image questions, CLIP identifies the product, and the LLM answers from the description of the retrieved product. The brief suggests Mixtral, but Mistral no longer serves Mixtral through its API, so Mistral Small 3 replaces it.
- **LangChain + LangSmith** run the pipeline and record every step (the search, the prompt, the model output) so each run can be inspected.

## Dataset

[Amazon Product Dataset 2020](https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020) from Kaggle. The notebook downloads it automatically on the first run. It uses the whole file: 9,975 products with a valid image, in 24 top-level categories. About two-thirds of them are toys and games.

Cleaning parses prices (a price range becomes its midpoint) and fills the 1.7% of missing prices with the category average; the chatbot shows those as "unknown". It also splits categories into a top level and a full path, and turns bullet lists into sentences. The `Brand Name` column is empty in this dataset, so there is no brand field.

## Setup

```bash
git clone https://github.com/alberto-avila/genai-multimodal-rag.git
cd genai-multimodal-rag
pip install -r requirements.txt
cp .env.example .env      # then fill in your keys
```

| Key | Where to get it |
|---|---|
| `MISTRAL_API_KEY` | [console.mistral.ai](https://console.mistral.ai) → API Keys |
| `LANGCHAIN_API_KEY` | [smith.langchain.com](https://smith.langchain.com) → Settings → API Keys |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | kaggle.com → Settings → API → Create New Token (or place `kaggle.json` in `~/.kaggle/`) |

## Usage

Open `multimodal_rag.ipynb` from the project root and run all cells. The code lives in `src/`; the notebook imports it and runs each section.

```python
from src.config import load_config
cfg = load_config(sample_size=500)   # any Config field can be overridden
```

The pipeline caches its work. On later runs it skips any step whose output already exists: the dataset download, data cleaning, image downloads, embeddings and loading Qdrant. Cached files and the Qdrant collection are named with a hash of the settings, so changing the sample size or a model rebuilds them automatically. After changing the cleaning code, bump `DATA_VERSION` in `src/config.py`. To redo everything, set `force_rebuild=True`.

All settings (sample size, models, `top_k`, file paths) are in the `Config` class in `src/config.py`.

## Code structure

| Notebook section | Module | Contents |
|---|---|---|
| 0. Setup | `src/config.py` | `Config`, environment variables, seeds, cache key |
| 1. Data | `src/data.py` | Kaggle download, cleaning, product texts, image download and validation, EDA plots |
| 2. Embeddings | `src/embeddings.py` | CLIP text and image embeddings, MiniLM text embeddings, reranker |
| 3. Vector DB | `src/vectordb.py` | Qdrant collection, filters, text/image search, reranking |
| 4. Retrieval evaluation | `src/evaluate.py` | Recall@1, @5 and @10 |
| 5. RAG chain | `src/rag.py` | Prompts, LangChain + Mistral Small chain |
| 6. Prompt experiments | `src/evaluate.py` | Zero-shot vs. few-shot comparison |
| 7. Response evaluation | `src/evaluate.py` | LLM-as-judge scores for relevance and faithfulness |

## Evaluation

- **Retrieval:** Recall@K. Each product's own title or image is the query, and its own ID is the correct answer. On 500 products, title → MiniLM gets Recall@1 0.942 and Recall@10 0.996. CLIP text → image gets 0.348 and 0.672. (CLIP text → text and image → image are close to 1.0 by construction, because the query is the indexed item itself.)
- **Responses:** an LLM-as-judge scores answers from 1 to 5 on relevance and faithfulness to the retrieved context, alongside a manual review.

## Roadmap

- [x] Run the full pipeline and record the evaluation results
- [x] Split the notebook sections into `src/` modules
- [ ] Hybrid retrieval (BM25 + dense), LLM-extracted filters, a fuller evaluation
- [ ] Agentic routing with tools shared with an MCP server
- [ ] Build the Streamlit interface (text input and image upload)
- [ ] Optional: add a vision model (e.g. Pixtral or LLaVA) to caption uploaded images
- [ ] Write the research report

## Tech stack

Python · PyTorch · Hugging Face Transformers (CLIP) · Sentence Transformers (MiniLM, cross-encoder) · Qdrant · LangChain · LangSmith · Mistral API (Mistral Small 3) · Streamlit · kagglehub
