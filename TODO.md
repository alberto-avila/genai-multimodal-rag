# Project TODO

## Current state (as of 2026-12-04)

- **Two-thirds of the catalog is toys.** The whole 2020 file is now used: 9,975 products with valid images. 6,642 (67%) are "Toys & Games", 827 are "Uncategorized", and the next largest are Home & Kitchen (708), Clothing (626) and Sports (540). We decided to keep this one source.
- **Hybrid retrieval is in place.** Text questions use dense (MiniLM) + BM25 fused with RRF, then a cross-encoder reranker, with LLM-extracted category/price filters. The catalog still has almost no headphones, so "wireless bluetooth headphones" returns kids' Bluetooth speakers.
- **Retrieval results (Section 4).** On 200 LLM-written shopper queries, R@1 / R@10 / MRR@10 are: CLIP text→image 0.365 / 0.635 / 0.448, dense 0.650 / 0.880 / 0.738, BM25 0.845 / 0.980 / 0.898, hybrid 0.780 / 0.970 / 0.861, hybrid + rerank **0.855 / 0.980 / 0.904**. Caveat: the queries are written from the product text, so they share words with it and favour BM25. Hybrid without rerank is worse than BM25 alone; the reranker is what makes hybrid pay off. Title queries are near 1.0 for every text method.
- **Image retrieval with the *second* image** is the real test: R@1 0.399, R@10 0.563 (n=213). With the same image, the top hit is always right, and the answer now names the product in 7 of 8 image questions.
- **Latency:** BM25 and hybrid take ~400–550 ms per query in embedded Qdrant (sparse search there is brute force), vs ~30 ms for dense. Server mode would be much faster.
- **Response eval:** filter extraction is 97% exact (35/36; it added `Toys & Games` to "Jigsaw puzzles over $15"). The judge (`mistral-large`) gives zero-shot 4.97 relevance / 4.92 faithfulness and few-shot 4.81 / 4.89, which is close to the ceiling, so it barely separates the variants. It declined correctly on all 8 unanswerable questions but wrongly declined one answerable one ("keep a toddler busy on a long car ride").
- **Agentic routing (Section 8):** a LangGraph agent with 5 catalog tools routes 31/32 labeled turns correctly (30–32 across four runs). It answers chit-chat directly, asks one clarifying question for vague requests, searches with its own filters, and handles follow-ups ("the second one", "compare the first two", "similar to it") from conversation state. The one miss in the saved run: it didn't set the category for "Office products for a classroom…". On the judged test set the agent scores 4.97 relevance / 4.86 faithfulness and declines correctly 36/36, vs the chain's 4.94 / 4.94 and 35/36. Two prompt rules were added after seeing test failures (always search before answering product questions; "compare two X" means search and compare), so these numbers are slightly optimistic.

## P0: Fix retrieval and data (done, a few follow-ups left)

### 1. Expand the dataset for more product variety
Decision (2026-12-04): stay with the Amazon Product Dataset 2020 only (same as the Applied Gen AI project) and use the whole file instead of a 5k sample. Category balance stays the same: still about two-thirds toys.
- [x] Use the whole file (`sample_size=None`, ~10k products).
- [x] Reuse the cleaning from the Applied Gen AI project: price parsing (ranges → midpoint) with category-mean imputation, `main_category` / `category_path` split, `|` bullets → sentences. Also strip the "Make sure this fits…" boilerplate.
- [x] Keep all image URLs (`image_urls`), not just the first, for evaluation (see item 5) and a gallery view in the UI.
- [x] Add a dataset version / hash to the cache key (`cfg.cache_key`, bump `DATA_VERSION`).
- [ ] Fix the "Uncategorized" category (827 products): take it from the title, or classify it with CLIP zero-shot. This matters for category filters: those products can never match one.
- [ ] ~~Add a second source (ABO / Amazon Reviews 2023), stratified sampling, unified schema~~: dropped for now.

### 2. Implement hybrid RAG
- [x] Add a **dedicated text embedding model** as a third named vector, `text_dense` (`all-MiniLM-L6-v2`, as in the Applied Gen AI project). Keep CLIP for any search that crosses between text and images. A stronger model (`bge-small-en-v1.5`) is an easy swap via `Config.text_model`.
- [x] Add a **sparse/BM25 vector** in Qdrant (fastembed `Qdrant/bm25`, `Modifier.IDF`) to catch exact matches on brands, model numbers and sizes.
- [x] Combine results with Qdrant's Query API (`prefetch` plus `FusionQuery(fusion=RRF)`). This works in local mode.
- [x] **Metadata filters:** the LLM pulls price and category out of the question ("headphones under $50") and turns them into Qdrant `Filter`s (97% exact on the test set). The dataset has no brand.
- [x] **Reranker:** fetch the top 30 (`cfg.candidates`) and rerank with a cross-encoder (`ms-marco-MiniLM-L-6-v2`) before sending the top 5 to the LLM.
- [x] **Image + text queries:** `Retriever.image(image, text_hint=...)` adds a weighted CLIP text vector. (Untested: tune `hint_weight` on a few real examples.)
- [x] Ablation table (useful for the report): CLIP vs dense vs BM25 vs hybrid vs hybrid+rerank, with Recall@K, MRR, nDCG@10 and latency.
- [ ] Try a stronger dense model (`bge-small-en-v1.5`) and reranker (`bge-reranker-base`) in the ablation; dense is the weak branch of the hybrid (hybrid without rerank loses to BM25 alone).
- [ ] Try weighting the fusion instead of plain RRF, or a larger prefetch, and compare in the ablation.
- [ ] Tune `hint_weight` for image + text queries on a few real examples ("this but in pink").

## P1: Required deliverables

### 3. Refactor into `src/`
Needed before the app and the MCP server.
- [x] Split into `src/{config,data,embeddings,vectordb,rag,evaluate}.py`.
- [x] The notebook should then just import and call these.

### 4. Streamlit app (`app.py`)
- [x] Chat interface (`st.chat_message`) with text input and image upload (`st.chat_input(accept_file=True)`).
- [x] Product cards showing the image, title, price, score (fixed chain; the agent's cards are numbered for follow-ups) and a link.
- [x] **Conversation memory:** handled by the agent's state (it resolves "the second one" to a uid). The fixed chain stays single-turn.
- [x] Sidebar controls: agent or fixed chain, retrieval mode and rerank (both), and for the chain zero-/few-shot, `top_k`, and category and price filters (overriding the LLM-extracted ones).
- [x] Cache `load_models(cfg)`, the Qdrant client and the `Retriever` with `@st.cache_resource`. Stream the LLM's output (`ShoppingAgent.stream`, `chain.stream`).
- [x] Show the filters: the chain's extracted filters as a caption; the agent's appear in each tool-call step.
- [x] Show the retrieved context in an expander, and the agent's tool calls as a step timeline.
- [x] Photos of products the catalog doesn't carry (found testing the app with a character plush): the bot called the nearest look-alike "the product in the photo". `is_exact_match` (`src/vectordb.py`) now flags a match only when the top CLIP score is ≥ 0.85 and beats the runner-up by ≥ 0.03 (calibrated on the 214 second-image queries: 90% precision, about half of real matches caught). Otherwise the agent and the chain say they couldn't find that exact product and present the results as similar ones.
- [ ] Evaluate that wording on a small set of out-of-catalog photos, and add them to the image questions in item 5. Pixtral captions (item 9) would let the bot also say *what* the photo shows.
- [ ] Show the LangSmith trace link per answer (`langchain_core.tracers.context.collect_runs`).
- [ ] Thumbs up/down feedback per answer (`st.feedback`), logged to LangSmith.
- [ ] Optional: deploy on Streamlit Community Cloud or Hugging Face Spaces. Embedded Qdrant only works there if the data ships with the app; otherwise use Qdrant Cloud's free tier.

### 5. A fuller evaluation
- [x] Run Section 4 and record the results.
- [x] **Fair image→image test:** query with a product's *second* image.
- [ ] Add augmented images (crops, color shifts).
- [x] **Realistic text queries:** the LLM writes natural shopper queries for 200 products, cached in `data/eval/`.
- [ ] Make them less lexical (forbid reusing words from the title) so BM25 isn't favoured.
- [x] Add MRR and nDCG@10 next to Recall@K.
- [x] Grow the test set to 30–50 questions (`TEST_SET`, 36 labeled): product details, comparisons, recommendations, filters, and questions the catalog can't answer. Image identification is checked separately on 8 products.
- [x] Use a **different judge model** (`mistral-large-latest`).
- [ ] The judge scores are near the ceiling (4.8–5.0): check it against 20 answers graded by hand, or use a stricter rubric. Do this **before** item 6, or the prompt comparison won't show differences. There's a `.deepeval/` folder already; DeepEval or RAGAS would add faithfulness, answer relevancy and context precision metrics.
- [ ] Add image questions to the judged test set (now only checked for top-1 and name), and image + text-hint questions.
- [ ] Upload the test set as a LangSmith dataset and run experiments there, so prompt and retrieval variants are compared side by side.

### 6. Prompt engineering
- [x] Image queries: the context now says [1] is the closest visual match, so the LLM describes the uploaded product (7 of 8 answers name it).
- [ ] Replace the one few-shot example (an Echo Dot, which isn't in the catalog and uses a `Brand:` field the data doesn't have) with catalog-style examples: comparison, image identification, not-in-context, and a partial match.
- [ ] Stop false declines: "something to keep a toddler busy on a long car ride" was declined although suitable toys were retrieved. The prompt should allow recommending close matches and saying how they fit.
- [ ] Ask for answers in a fixed format that cites products by name or ID, so faithfulness can be checked.
- [ ] Compare zero-shot vs few-shot vs chain-of-thought, with judge scores, for the report. So far zero-shot (4.97 / 4.92) edges out few-shot (4.81 / 4.89), but the judge is near the ceiling (see item 5).

### 7. Agentic routing (must-have)
Replace the fixed retrieve-then-generate chain with an agent that decides what to do on each turn.
- [x] Build it with LangGraph (`src/agent.py`: `ShoppingAgent`, `START → agent ⇄ tools → END`, Mistral Small function calling).
- [x] Tools (shared with the MCP server in item 8, so defined once in `src/tools.py` as `CatalogTools`):
  - `search_products(query, category?, min_price?, max_price?, k)`: wraps `Retriever.text` (hybrid + rerank). No brand: the dataset has none.
  - `search_by_image(image, text_hint?)`: wraps `Retriever.image`
  - `get_product(uid)`: full details for one product
  - `compare_products(uids[])`: side-by-side attributes
  - `similar_products(uid)`: nearest neighbors
- [x] Router behavior to support:
  - Off-topic or chit-chat → answer directly, no retrieval
  - Vague request ("a gift for my dad") → ask a clarifying question
  - Request with constraints ("headphones under $50") → search with filters
  - Comparison or follow-up ("is the second one waterproof?") → use conversation state and earlier results
  - Nothing relevant found → retry with a reworded query once, then say so honestly
- [x] Keep state across turns: chat history, last retrieved products, the uploaded image (LangGraph `MemorySaver`, by `thread_id`).
- [x] Cap tool calls per turn (4); at the cap the agent must answer with what it has.
- [x] Trace each node and tool call in LangSmith (`shopping_agent`, `tool:{name}`).
- [x] Evaluate: routing accuracy on 32 labeled turns (`ROUTING_SET`, incl. multi-turn follow-ups with expected uids), and agent vs fixed chain on the judge scores from item 5.
- [ ] Routing varies between runs (30–32/32): run it 3–5 times and report the mean and range, or set temperature 0 for the agent.
- [ ] The agent misses `category` when the shopper names a department ("Office products…", "Baby products…"): add a worked example to the prompt or a dedicated department-detection step.
- [ ] Write a held-out routing/judge set (questions not used while writing the prompt) to get unbiased numbers for the report.
- [x] Stream the agent's answer (`ShoppingAgent.stream`, LangGraph `stream_mode=["messages", "updates"]`).
- [x] The Streamlit app (item 4) runs the agent, not the fixed chain.
- [x] Follow-up numbering bug, found while building the app: the LLM re-sorted search results in its answer (e.g. by price), so "compare the first two" referred to different products than the ones the shopper saw. A prompt rule now keeps the tool's order. Routing is unchanged at 31/32.

## P2: Extensions

### 8. MCP server for the Amazon products (`mcp_server.py`, Python `mcp` SDK / FastMCP)
- [ ] Tools: `search_products(query, category?, min_price?, max_price?, k)`, `search_by_image(image_path|url)`, `get_product(uid)`, `compare_products(uids[])`, `list_categories()` (exists in `src/vectordb.py`).
- [ ] Resources: `product://{uid}` returning the full product text and image URL.
- [ ] Expose the same tools as the agent (item 7) from `src/tools.py` rather than copying them.
- [ ] Demo: connect it to Claude Desktop or Claude Code and show an agent shopping the catalog. Optionally, the Streamlit app could call it too.
- [ ] Note: embedded Qdrant allows only one process at a time. If the app and the MCP server run together, switch to Qdrant server mode (Docker) or route everything through one process.

### 9. Vision-language model for image queries
- [ ] Use Pixtral (available on the Mistral API) to caption the uploaded image, then run hybrid search on the caption plus the CLIP image vector. This helps when the exact product isn't in the catalog ("find me something similar to this").

### 10. Recommendations
- [ ] "Similar products" (nearest neighbors on the image vector).
- [ ] "Frequently paired with" from category or co-occurrence data.

### 11. Voice input and output (speech-to-text and text-to-speech)
- [ ] **Speech-to-text:** record a question in the Streamlit app with `st.audio_input` and transcribe it with an open-weight model: Voxtral (Mistral API, same key as the LLM) or Whisper (`faster-whisper`, runs locally).
- [ ] Send the transcript to the agent (item 7) like a typed question, and show it in the chat so the user can see what was heard.
- [ ] **Text-to-speech:** read answers aloud with an open-source voice model (Kokoro-82M or Piper, both run locally on CPU) and play them with `st.audio`. Add a sidebar toggle to turn voice replies on and off.
- [ ] Speak a short summary rather than the whole answer (skip product IDs, price tables, markdown).
- [ ] Trace the transcription and speech steps in LangSmith (`speech_to_text`, `text_to_speech`).
- [ ] Evaluate: word error rate on 10–20 recorded shopping questions (brand names and model numbers are the hard part), and the extra delay voice adds per turn.

## P3: Engineering and the report

- [ ] **12. Reproducibility:** pin versions in `requirements.txt` (transformers 5 has already broken things once), add a `Makefile` or `scripts/build_index.py`, and add a small smoke test (index 50 products, run one query).
- [ ] **13. Guardrails:** prompt-injection handling (product descriptions are untrusted text placed in the prompt) and a fallback message when the API fails. The bot already declines off-topic and not-in-catalog questions (8/8 in the test set). The judged run hit one Mistral read timeout, which the client retried.
- [ ] **14. Speed and cost tracking:** retrieval latency per mode is in the ablation table (dense ~30 ms, hybrid + rerank ~550 ms in embedded Qdrant). Still to do: LLM time and token cost per query from LangSmith, embedding throughput on CPU vs GPU, and hybrid latency in Qdrant server mode.
- [ ] **15. Error analysis:** collect 10–20 failure cases and sort them into retrieval misses, CLIP truncation, wrong category, catalog gaps, false declines, or hallucination. Candidates so far: CLIP text→image returning a hoverboard for "wireless bluetooth headphones", the headphones catalog gap, the false decline on the car-ride question, the extra `Toys & Games` filter on "Jigsaw puzzles over $15", and the shopper queries that miss in the ablation. This makes strong report material.
- [ ] **16. Report and README:** architecture diagram (the README has one for hybrid retrieval; update it for the agent and MCP), dataset statistics before and after expansion (5k sample → 9,975 products), ablation tables, prompt comparison, screenshots and a short demo video, limitations, and future work. Update the README roadmap to match.

## Suggested order

1. ~~Expand the dataset (1) and refactor into `src/` (3)~~ (done)
2. ~~Hybrid retrieval (2) and the fuller evaluation (5) together, so every change is measured~~ (done; follow-ups remain)
3. **Next:** make the judge stricter (item 5), then prompts (6), so prompt changes are measurable
4. ~~Agentic routing (7), with its tools in `src/tools.py`~~ (done)
5. ~~Streamlit (4), running the agent~~ (done)
6. MCP server (8), reusing the same tools
7. Extensions (9–11) as time allows
8. Report (16) throughout
