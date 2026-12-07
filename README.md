# Multimodal Conversational AI for E-commerce

A chatbot that answers product questions from **text or images**. It uses Retrieval-Augmented Generation (RAG): a text model or CLIP finds the matching products, and Mistral Small writes the answer from their descriptions.

Final project for *Generative AI Principles* (University of Chicago), Course Project II.

## How it works

```
                    ┌──────────────────────────┐
 Text question ───► │ MiniLM + BM25 (hybrid)   │──┐   ┌──────────────┐  top 20  ┌───────────────┐  top 5  ┌─────────────────┐
 (+ category /      └──────────────────────────┘  ├──►│  Qdrant      │────────► │ Cross-encoder │───────► │ Mistral Small 3 │──► Answer
  price filters)                                  │   │  text_dense, │          │ reranker      │         │ via LangChain   │
                    ┌──────────────────────────┐  │   │  text, image │───────────────────────────────────► │                 │
 Uploaded image ──► │ CLIP image encoder       │──┘   │  vectors     │  top 5 (image queries)              └─────────────────┘
                    └──────────────────────────┘      └──────────────┘
```

- **Hybrid text search:** **MiniLM** (`sentence-transformers/all-MiniLM-L6-v2`) embeds each product's title, category and description, and **BM25** catches exact words (brands, characters, model numbers). Qdrant merges the two result lists with Reciprocal Rank Fusion, and a **cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reranks the top 30.
- **Filters from the question:** Mistral pulls price and category constraints out of the question ("LEGO sets under $50") and turns them into Qdrant filters.
- **CLIP** (`openai/clip-vit-base-patch32`) turns product text and images into vectors in a shared space, so an uploaded photo can find the product, and text can find images.
- **Qdrant** (local mode, no Docker needed) stores one record per product with three dense vectors (`text_dense`, CLIP `text`, CLIP `image`), one sparse BM25 vector, and its metadata.
- **Mistral Small 3** (`mistral-small-latest`, open weights under Apache 2.0) reads only text. For image questions, CLIP identifies the product, and the LLM answers from the description of the retrieved product. The brief suggests Mixtral, but Mistral no longer serves Mixtral through its API, so Mistral Small 3 replaces it.
- **An agent (LangGraph)** decides what to do each turn: answer directly, ask a clarifying question, or call catalog tools (search with filters, search by image, look up, compare, or find similar products). It remembers the conversation, so "tell me more about the second one" works.
- **LangChain + LangSmith** run the pipeline and record every step (the search, the prompt, the model output, each tool call) so each run can be inspected.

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

### Chat app

```bash
streamlit run app.py
```

The app needs the Qdrant index, so run notebook Sections 1–3 once first. It reaches the catalog through the MCP server (below) and starts it if it isn't running; the first start takes about a minute while the models load. Embedded Qdrant allows only one process at a time, so stop the notebook kernel before starting the app, and stop the server (`logs/mcp_server.out` has its output) before running the notebook again. You can type a question, record one with the microphone, or attach a photo. Spoken questions get a short spoken reply (a local Piper voice); the sidebar can turn that off or on for every answer. By default the agent answers: you see each tool call it makes, the answer as it streams, and product cards with the image, price and a link. The sidebar switches to the fixed chain and sets the search mode, reranking, `top_k`, zero- or few-shot prompting, and category and price filters that override the ones the LLM extracts.

### MCP server

```bash
python mcp_server.py          # http://127.0.0.1:8000/mcp
python test_mcp_client.py     # smoke test + parity check (stop the server first; the script starts its own)
```

`mcp_server.py` exposes the catalog over the Model Context Protocol (official Python SDK, streamable HTTP). It is a thin layer over the same `CatalogTools` the agent uses:

| Tool / resource | What it does |
|---|---|
| `search_products(query, category?, min_price?, max_price?, k)` | Hybrid search with filters |
| `search_by_image(image_base64 \| image_path \| image_url, text_hint?, k)` | CLIP image search; says whether the top hit is an exact match |
| `get_product(uid)`, `compare_products(uids)`, `similar_products(uid, k)` | Details, side by side, visual neighbours |
| `recommend_products(uids, k, category?, min_price?, max_price?)` | "You might also like": text-embedding neighbours of the products shown, minus those and their near-duplicate variants |
| `list_categories()` | Department names for the `category` filter |
| `retrieve(...)`, `retrieve_by_image(...)` | Raw hits with full product text, for RAG chains |
| `product://{uid}`, `catalog://categories` | Resources: the full stored product, the departments |

Claude Code connects automatically through `.mcp.json` while the server is running, so you can ask Claude to shop the catalog with the same tools as the app's agent.

## Code structure

| Notebook section | Module | Contents |
|---|---|---|
| 0. Setup | `src/config.py` | `Config`, environment variables, seeds, cache key |
| 1. Data | `src/data.py` | Kaggle download, cleaning, product texts, image download and validation, EDA plots |
| 2. Embeddings | `src/embeddings.py` | CLIP, MiniLM and BM25 encoders, reranker |
| 3. Vector DB | `src/vectordb.py` | Qdrant collection, filters, `Retriever` (five text search modes, hybrid RRF, rerank, image + text hint) |
| 4. Retrieval evaluation | `src/evaluate.py` | Ablation with Recall@K, MRR, nDCG@10 and latency on titles, LLM-written shopper queries and second images |
| 5. RAG chain | `src/rag.py` | Filter extraction, prompts, LangChain + Mistral Small chain |
| 6. Prompt experiments | `src/evaluate.py` | Zero-shot vs. few-shot comparison |
| 7. Response evaluation | `src/evaluate.py` | Filter-extraction accuracy, LLM-as-judge on a 36-question labeled test set, image questions |
| 8. Agent | `src/agent.py`, `src/tools.py` | LangGraph shopping agent with five catalog tools, routing evaluation, agent vs chain |
| 9. Voice | `src/speech.py` | Whisper speech-to-text, spoken summaries, Piper text-to-speech, WER |
| Chat app | `app.py` | Streamlit chat UI over the agent (or the fixed chain), through the MCP server |
| MCP | `mcp_server.py`, `src/mcp_client.py` | Catalog MCP server, and a client with the same interface as `CatalogTools` |

## Evaluation

- **Retrieval:** one correct product per query; Recall@1/5/10, MRR@10 and nDCG@10. The main test uses 200 shopper queries written by Mistral without brand names (for example "soft plush sloth stuffed animal for cuddling"):

  | Method | R@1 | R@10 | MRR@10 | ms/query |
  |---|---|---|---|---|
  | CLIP text → image | 0.365 | 0.635 | 0.448 | 33 |
  | Dense (MiniLM) | 0.650 | 0.880 | 0.738 | 28 |
  | BM25 | 0.845 | 0.980 | 0.898 | 375 |
  | Hybrid (RRF) | 0.780 | 0.970 | 0.861 | 454 |
  | **Hybrid + rerank** | **0.855** | **0.980** | **0.904** | 555 |

  The queries are written from the product text, so they share some words with it, which favours BM25. Searching with a product's *second* photo (only the first is indexed) finds it first 40% of the time and in the top 10 56% of the time.
- **Responses:** Mistral Large (a different model from the answerer) judges each answer from 1 to 5 for relevance and faithfulness, and records whether it declined. On 36 labeled questions, including 8 the catalog can't answer, zero-shot scores 4.92–4.97 / 4.86–4.92 across runs and declines correctly 97% of the time. Filter extraction matches the labels on 35 of 36 questions.
- **Agent:** 31 of 32 labeled turns are routed correctly (direct answer, clarifying question, search with the right filters, image search, or a follow-up on the right earlier product). On the same judge it scores 4.86–4.97 relevance / 4.75–4.86 faithfulness across runs, about the same as the fixed chain, and declines correctly on 35–36 of 36 questions.
- **Voice:** spoken by Piper and transcribed by Whisper, the 36 test questions come back with a 2.6% word error rate. Spoken replies average 18 words and 6.7 seconds (all under 15 s) and add about 0.9 s per answer.
- **MCP:** through the MCP server, text searches return exactly the same products as in-process, with about 50 ms of overhead per call.

## Roadmap

- [x] Run the full pipeline and record the evaluation results
- [x] Split the notebook sections into `src/` modules
- [x] Hybrid retrieval (BM25 + dense), LLM-extracted filters, a fuller evaluation
- [x] Agentic routing (LangGraph) with tools in `src/tools.py`
- [x] MCP server reusing the same tools (the app runs through it; Claude Code can connect)
- [x] Voice input and output (Whisper, Piper)
- [x] Streamlit chat app (text and image input, streamed answers, product cards)
- [ ] Optional: add a vision model (e.g. Pixtral or LLaVA) to caption uploaded images
- [ ] Write the research report

## Tech stack

Python · PyTorch · Hugging Face Transformers (CLIP) · Sentence Transformers (MiniLM, cross-encoder) · fastembed (BM25) · Qdrant · LangChain · LangGraph · LangSmith · MCP (FastMCP) · Whisper · Piper · Mistral API (Mistral Small 3) · Streamlit · kagglehub
