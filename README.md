# Multimodal Conversational AI for E-commerce

A chatbot that answers product questions from **text or images**. It uses Retrieval-Augmented Generation (RAG): a text model or CLIP finds the matching products, and Mistral Small writes the answer from their descriptions.

Final project for *Generative AI Principles* (University of Chicago), Course Project II.

## How it works

```
                    ┌──────────────────────────┐
 Text question ───► │ MiniLM + BM25 (hybrid)   │──┐   ┌──────────────┐  top 30  ┌───────────────┐  top 5  ┌─────────────────┐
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
- **Answer prompts** (`src/rag.py`) come in four modes: `baseline` (the first three-sentence prompt, kept for comparison), `zero` (rules for honest matching and a fixed format: one bullet per product, `**[n] exact name** (price): facts copied from the context`, and a `Verdict:` line for comparisons), `few` (zero plus four worked examples from real catalog products, placed in the system prompt), and `cot` (zero plus a hidden check of each product against the request, removed before display). The agent's prompt follows the same answer rules.
- **"You might also like"**: under each answer, the nearest neighbours of the products shown (MiniLM text vectors, one query per product, interleaved), minus near-duplicate variants and within the same price and category limits.
- **Voice:** Whisper (`small.en`, local) transcribes spoken questions, and Piper (local, open-source) reads a short spoken summary of the answer. The LLM only ever sees text.
- **MCP server:** the catalog tools are also served over the Model Context Protocol. The app reaches the catalog through it, and Claude Code can use it too.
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

The app needs the Qdrant index, so run notebook Sections 1–3 once first. It reaches the catalog through the MCP server (below) and starts it if it isn't running; the first start takes about a minute while the models load. Embedded Qdrant allows only one process at a time, so stop the notebook kernel before starting the app, and stop the server (`logs/mcp_server.out` has its output) before running the notebook again. You can type a question, record one with the microphone, or attach a photo. Spoken questions get a short spoken reply (a local Piper voice); the sidebar can turn that off or on for every answer. By default the agent answers: you see each tool call it makes, the answer as it streams, and product cards with the image, price and a link. Under each answer, a "You might also like" row suggests related products (the sidebar can hide it). The sidebar switches to the fixed chain and sets the search mode, reranking, `top_k`, the prompt (zero-shot, few-shot by default, or "Think first", the chain-of-thought mode), and category and price filters that override the ones the LLM extracts.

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

### Docker

One image runs the chat app and the MCP server on CPU, with every package pinned in `requirements.lock`. Build the index first (notebook Sections 1–3), and stop the local app, MCP server and notebook, because only one process can open the index. Then, from PowerShell or bash:

```bash
docker build -t shopping-assistant .
docker run --rm -p 127.0.0.1:8501:8501 -v "${PWD}/.env:/app/.env:ro" -v "${PWD}/data:/app/data" -v assistant-models:/models shopping-assistant
```

Open http://localhost:8501. The first visit downloads the models into the `assistant-models` volume, which later runs reuse. API keys and data are mounted at run time and are never part of the image.

### Docker Compose

`compose.yaml` runs the same image as separate services: the app, the MCP server and a Qdrant server. A one-time `index` job loads the embeddings saved by notebook Sections 1–2 into Qdrant, in under a minute.

```bash
docker compose up --build      # then open http://localhost:8501
docker compose down            # stop; the index and models are kept in volumes
```

If port 8501 is taken, set `APP_PORT` first (PowerShell: `$env:APP_PORT = 8502`). The Qdrant dashboard is at http://localhost:6333/dashboard. A Qdrant server accepts many clients at once and searches faster than the embedded one: hybrid search without reranking took 30 ms instead of 440 ms (median of 25 queries).

## Code structure

| Notebook section | Module | Contents |
|---|---|---|
| 0. Setup | `src/config.py` | `Config`, environment variables, seeds, cache key |
| 1. Data | `src/data.py` | Kaggle download, cleaning, product texts, image download and validation, EDA plots |
| 2. Embeddings | `src/embeddings.py` | CLIP, MiniLM and BM25 encoders, reranker |
| 3. Vector DB | `src/vectordb.py` | Qdrant collection, filters, `Retriever` (five text search modes, hybrid RRF, rerank, image + text hint) |
| 4. Retrieval evaluation | `src/evaluate.py` | Ablation with Recall@K, MRR, nDCG@10 and latency on titles, LLM-written shopper queries and second images |
| 5. RAG chain | `src/rag.py` | Filter extraction, prompts, LangChain + Mistral Small chain |
| 6. Prompt experiments | `src/rag.py`, `src/evaluate.py` | Baseline vs. zero-shot vs. few-shot vs. chain-of-thought, side by side |
| 7. Response evaluation | `src/evaluate.py` | Filter-extraction accuracy; original and strict LLM judges, a price check and a planted-error test on a 36-question labeled test set; prompt-mode comparison; image questions |
| 8. Agent | `src/agent.py`, `src/tools.py` | LangGraph shopping agent with five catalog tools, routing evaluation, agent vs chain |
| 9. Voice | `src/speech.py` | Whisper speech-to-text, spoken summaries, Piper text-to-speech, WER |
| 10. Recommendations | `src/vectordb.py`, `src/evaluate.py` | "You might also like" neighbours, and which vectors keep them in the right category |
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
- **Responses:** 36 labeled questions (product details, comparisons, recommendations, filtered requests, and 8 the catalog can't answer), graded by Mistral Large, a different model from the answerer. Two judges:
  - The *original judge* scores relevance and faithfulness from 1 to 5 and records whether the answer declined. It gives 4.7–4.97 to every variant, so it can't tell them apart.
  - The *strict judge* lists every factual claim and checks each against the retrieved context. `all_supported` is the share of answers with no unsupported claim. It also runs a yes/no checklist per question type, and `checks_ok` is the share of checks passed (e.g. a comparison covers both products on the same attributes and gives a verdict).
  - A price check without an LLM flags dollar amounts that aren't in the context.
  - A planted-error test measures what the judges catch. Wrong prices: 100%. False declines: 88%. Invented features and wrong product names: 86% (the original judge catches 71%). Off-request recommendations: only 38%.

  Filter extraction matches the labels on 33–35 of 36 questions across runs.
- **Prompt modes** (fixed chain, latest run):

  | Mode | all_supported | checks_ok | Wrong declines | Words |
  |---|---|---|---|---|
  | Baseline | 0.86 | 0.92 | 1 | 41 |
  | Zero-shot | 0.78 | 0.97 | 1 | 109 |
  | **Few-shot** | **0.86** | **0.95** | **1** | **103** |
  | Chain-of-thought | 0.83 | 0.95 | 0 | 103 |

  All three new modes pass more checklist items than the baseline (specific facts, why a product fits, verdicts), and few-shot keeps the baseline's faithfulness with 2.5× longer answers. One answer moves a share by 0.03, so the new modes are close.
- **Agent:** 30–32 of 32 labeled turns are routed correctly across runs (direct answer, clarifying question, search with the right filters, image search, or a follow-up on the right earlier product). With the shared answer rules, it scores 0.75 `all_supported` and 0.96 `checks_ok` (0.56 and about 0.93 before), and declines correctly on 35–36 of 36 questions.
- **Caveat:** the prompts and agent rules were tuned on these same 36 questions and 32 turns, and each LLM result comes from a single run at temperature 0.2. Treat the response numbers as optimistic until they are checked on a held-out set.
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
- [x] "You might also like" recommendations
- [x] Strict LLM judge, price check and planted-error test
- [x] Prompt engineering: baseline vs. zero-shot vs. few-shot vs. chain-of-thought
- [ ] Hand-grade agent answers to measure judge agreement; a held-out test set; repeated runs
- [ ] Fine-tune CLIP on the catalog's image–title pairs (the weakest retrieval numbers)
- [ ] Optional: add a vision model (e.g. Pixtral or LLaVA) to caption uploaded images
- [ ] Write the research report

## Tech stack

Python · PyTorch · Hugging Face Transformers (CLIP) · Sentence Transformers (MiniLM, cross-encoder) · fastembed (BM25) · Qdrant · LangChain · LangGraph · LangSmith · MCP (FastMCP) · Whisper · Piper · Mistral API (Mistral Small 3) · Streamlit · kagglehub
