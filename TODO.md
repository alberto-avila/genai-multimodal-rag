# Project TODO

## Current state (as of 2026-12-07)

- **Two-thirds of the catalog is toys.** The whole 2020 file is now used: 9,975 products with valid images. 6,642 (67%) are "Toys & Games", 827 are "Uncategorized", and the next largest are Home & Kitchen (708), Clothing (626) and Sports (540). We decided to keep this one source.
- **Hybrid retrieval is in place.** Text questions use dense (MiniLM) + BM25 fused with RRF, then a cross-encoder reranker, with LLM-extracted category/price filters. The catalog still has almost no headphones, so "wireless bluetooth headphones" returns kids' Bluetooth speakers.
- **Retrieval results (Section 4).** On 200 LLM-written shopper queries, R@1 / R@10 / MRR@10 are: CLIP text→image 0.365 / 0.635 / 0.448, dense 0.650 / 0.880 / 0.738, BM25 0.845 / 0.980 / 0.898, hybrid 0.780 / 0.970 / 0.861, hybrid + rerank **0.855 / 0.980 / 0.904**. Caveat: the queries are written from the product text, so they share words with it and favour BM25. Hybrid without rerank is worse than BM25 alone; the reranker is what makes hybrid pay off. Title queries are near 1.0 for every text method.
- **Image retrieval with the *second* image** is the real test: R@1 0.399, R@10 0.563 (n=213). With the same image, the top hit is always right, and the answer names the product in 8 of 8 image questions (latest run).
- **Latency:** BM25 and hybrid take ~400–550 ms per query in embedded Qdrant (sparse search there is brute force), vs ~30 ms for dense. Server mode would be much faster.
- **Response eval:** filter extraction is 97% exact (35/36; it added `Toys & Games` to "Jigsaw puzzles over $15"). The judge (`mistral-large`) gives zero-shot 4.92–4.97 relevance / 4.86–4.92 faithfulness across runs and few-shot about 4.8 / 4.9, which is close to the ceiling, so it barely separates the variants. It declined correctly on all 8 unanswerable questions but wrongly declined one answerable one ("keep a toddler busy on a long car ride").
- **Strict judge (latest run):** the original judge still gives 4.75–4.92, but the share of answers with no unsupported claim (`all_supported`) separates the variants: zero-shot chain 0.89, few-shot 0.78, agent 0.56. Its checklist (`checks_ok` 0.92–0.95) shows the chain's recommendations are bare name lists (no prices, no reason they fit: 0.70) and comparisons often skip a verdict. Planted errors: wrong prices 100% caught (also by the code check), false declines 88%, invented features and wrong product names 86% (original judge 71%), off-request recommendations only 38% for both. Re-grading unchanged answers lowered a score 25% of the time, so the catch rates include noise. Filter extraction was 33/36 this run (it added `Toys & Games` three times); routing 32/32.
- **Prompt engineering (item 6, 2026-12-07):** three rounds of new prompts against the baseline, on the 36 test questions with both judges. Final (v3) chain modes, all_supported / checks_ok / wrong declines / words: baseline 0.86 / 0.92 / 1 / 41; zero 0.78 / 0.97 / 1 / 109; **few 0.86 / 0.95 / 1 / 103**; cot 0.83 / 0.95 / 0 / 103. The agent with the same answer rules: 0.75 / 0.96 (was 0.56 / ~0.93), routing 31/32. The original judge stays at 4.7–4.9 for all of them. One answer moves a share by 0.03, so the three new modes are close; all beat the baseline on the checklist (specific, explains fit, verdicts), and few-shot matches its faithfulness with 2.5× longer answers. What failed on the way: v1 ("why it fits", "offer alternatives") dropped all_supported to 0.61 (inferred ages and uses, a chessboard offered for an iPhone case); v2 ("decline in one sentence and stop") made 3 false declines, incl. Rollerblade skates that were in the context; few-shot examples sent as chat turns leaked (a yo-yo in a dinosaur-gift answer). Results: `data/eval/prompt_run{,_v1,_v2}.pkl`.
- **Agentic routing (Section 8):** a LangGraph agent with 5 catalog tools routes 31/32 labeled turns correctly (30–32 across four runs). It answers chit-chat directly, asks one clarifying question for vague requests, searches with its own filters, and handles follow-ups ("the second one", "compare the first two", "similar to it") from conversation state. The one miss in the saved run: it didn't set the category for "Office products for a classroom…". On the judged test set the agent scored 4.97 / 4.86 and 36/36 correct declines in one run, and 4.86 / 4.75 and 35/36 in the latest (the chain: 4.94 / 4.94 and 4.92 / 4.86). The latest drop is in recommendations (4.33 on 6), and its one "missed decline" is a judge error (the agent did refuse to book a flight). Two prompt rules were added after seeing test failures (always search before answering product questions; "compare two X" means search and compare), so these numbers are slightly optimistic.
- **Voice (Section 9):** Whisper `small.en` (local) + Piper (local, open-source). Round-trip WER on the 36 test questions (spoken by Piper, transcribed by Whisper): 2.6%, 83% exact; errors are "supports and outdoors", "16 GB", "kid's". Spoken summaries of the agent's answers: 18 words and 6.7 s on average (max 10.2 s), all under 15 s, adding 0.9 s per answer. Piper misread "$40.", so prices are spelled out before synthesis; Whisper `base.en` misheard prices, so `small.en` is the default.
- **MCP server:** 8 tools + 2 resources over streamable HTTP; same results as in-process on 5/5 text searches, median overhead +51 ms per call (searches take 400–900 ms); image search over MCP has the same top match (4/5 overlap) because the photo is sent as a downscaled JPEG. The app runs entirely through it.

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
- [x] Stricter judge: claim-level faithfulness + a yes/no checklist per question type (`strict_judge`), a price check without LLM, and a planted-error test (`eval_planted_errors`). The original judge is kept for comparison.
- [ ] Hand-grade the 19 agent answers in `data/eval/hand_grades.csv` (`human_faithful`, `human_ok`: y/n), then re-run Section 8 for agreement and kappa. Some strict flags look pedantic ("We have several LEGO Star Wars sets" unsupported); the hand grades will show whether it is too strict. Note `data/` is git-ignored: copy the graded file somewhere tracked if it should be in the repo.
- [ ] Planted-error test: 25% false alarms on unchanged answers. Count a catch only when the score drops below both the original grade and a re-grade of the unchanged answer, or check that the planted error appears in `unsupported` / `failed_checks`. Off-request recommendations (38%) need a sharper `fits_request` check.
- [ ] DeepEval or RAGAS (there's a `.deepeval/` folder) for context precision, if retrieval quality per question is needed.
- [ ] Add image questions to the judged test set (now only checked for top-1 and name), and image + text-hint questions.
- [ ] Upload the test set as a LangSmith dataset and run experiments there, so prompt and retrieval variants are compared side by side.

### 6. Prompt engineering
- [x] Image queries: the context now says [1] is the closest visual match, so the LLM describes the uploaded product (7 of 8 answers name it).
- [x] Replace the Echo Dot example with four catalog-style examples from real products no test question uses (comparison, partial match, not-in-catalog, image identification). They go in the system prompt, labeled as made-up sessions; as chat turns they leaked into answers.
- [x] Stop false declines: close matches are recommended with how they fall short, and every product is checked before declining. CoT has no wrong declines; the other modes still decline the car-ride question (retrieval returns ride-on toys, so the strict judge accepts the decline). The flip side, seen in the app: CoT then recommends "small ride-ons that could sit in a car seat" (one for ages 6+). That question is a retrieval problem ("car ride" matches ride-on toys), not a prompt one.
- [x] Fixed answer format: a lead-in with no group claims, one bullet per product `**[n] exact name** (price): facts`, a reason it fits only when the context backs it, `Verdict:` for comparisons only. Same rules in the agent prompt.
- [x] Compare baseline vs zero-shot vs few-shot vs chain-of-thought (`build_prompt(mode)`, `PROMPT_MODES`; `prompt_comparison` in Section 7). Results in "Current state". The app's chain defaults to few-shot and offers "Think first" (CoT, the thinking is stripped while streaming).
- [ ] Remaining unsupported claims are mostly comparative ones in verdicts ("[1] has a larger deck than [5]") and copied text applied to the wrong product. Try asking verdicts to cite the attribute values they compare.
- [ ] Run each mode 2–3 times (or at temperature 0) before reporting: the gaps between the new modes are 1–3 answers out of 36.
- [ ] The prompts were tuned on the test set: report the held-out numbers (`HELDOUT_SET`, item 7) once they've run.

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
- [x] Write a held-out routing/judge set: `HELDOUT_SET` (23 questions, same types as `TEST_SET`, written after the prompt work; two not-in-catalog traps where only a toy version exists) and `HELDOUT_ROUTING` (20 turns, incl. 5 department questions and two multi-turn follow-ups). Notebook cell at the end of Section 8. Not run yet: report these numbers.
- [x] Stream the agent's answer (`ShoppingAgent.stream`, LangGraph `stream_mode=["messages", "updates"]`).
- [x] The Streamlit app (item 4) runs the agent, not the fixed chain.
- [x] Follow-up numbering bug, found while building the app: the LLM re-sorted search results in its answer (e.g. by price), so "compare the first two" referred to different products than the ones the shopper saw. A prompt rule now keeps the tool's order. Routing is unchanged at 31/32.

## P2: Extensions

### 8. MCP server for the Amazon products (`mcp_server.py`, Python `mcp` SDK / FastMCP)
- [x] Tools: `search_products`, `search_by_image` (base64, path or URL), `get_product`, `compare_products`, `similar_products`, `recommend_products`, `list_categories`, plus `retrieve` / `retrieve_by_image` (raw hits for RAG chains). Official SDK `FastMCP`, streamable HTTP.
- [x] Resources: `product://{uid}` (the full stored product) and `catalog://categories`; `GET /health`; a log per call in `logs/`.
- [x] Expose the same tools as the agent (item 7) from `src/tools.py` rather than copying them. `src/mcp_client.py` (`MCPCatalog`, `MCPRetriever`) has the same interface, so the agent and the chain run unchanged over MCP.
- [x] The Streamlit app calls it (and starts it if it isn't running). `test_mcp_client.py`: discovery, every tool and resource, and a parity / latency check against in-process.
- [ ] Demo: Claude Code picks it up from `.mcp.json`; record a session of Claude shopping the catalog for the report, and add a Claude Desktop config (Desktop needs `--stdio` or a remote-MCP bridge).
- [x] Embedded Qdrant allows one process at a time: the server is that process for the app and Claude Code. The notebook still opens Qdrant itself, so stop the server first.
- [ ] Optional: Qdrant in Docker (`Config.qdrant_url` is already plumbed through) so the notebook and the server can run together; also faster sparse search.
- [ ] Optional: an `ask_assistant(message, thread_id)` tool that exposes the whole LangGraph agent, not just its tools.

### 9. Vision-language model for image queries
- [ ] Use Pixtral (available on the Mistral API) to caption the uploaded image, then run hybrid search on the caption plus the CLIP image vector. This helps when the exact product isn't in the catalog ("find me something similar to this").

### 10. Recommendations
- [x] "You might also like" under each answer in the app: nearest neighbours of the products shown (`vectordb.recommend`, MCP tool `recommend_products`), per product and interleaved, skipping near-duplicate variants, within the search's price and category limits. MiniLM text neighbours stay in the product's category most often (37% same specific category on 200 random products, vs 27% fused with CLIP image and 17% image alone; Section 10), so text is the default.
- [ ] Section 10 hasn't run in the notebook yet (the numbers above come from the same function run as a script); it will on the next full run.
- [ ] Dropped for now: "frequently paired with" (the dataset has no co-purchase data).

### 11. Voice input and output (speech-to-text and text-to-speech)
- [x] **Speech-to-text:** the chat box records (`st.chat_input(accept_audio=True)`), Whisper `small.en` transcribes locally (transformers, no ffmpeg). Adapted from *agentic_voice_to_voice* (`asr.py`).
- [x] Send the transcript to the agent (item 7) like a typed question, and show it in the chat ("Heard: …").
- [x] **Text-to-speech:** Piper (`en_US-lessac-medium`, local, open-source; Kokoro needs espeak-ng) or gTTS (online), played with `st.audio`. Sidebar: read answers aloud off / for spoken questions / always.
- [x] Speak a short summary rather than the whole answer (`spoken_summary`: ≤ 40 words, top pick + price, "the rest are on screen"; prices spelled out for Piper).
- [x] Trace the transcription and speech steps in LangSmith (`speech_to_text`, `spoken_summary`, `text_to_speech`).
- [x] Evaluate (Section 9): round-trip WER on the 36 test questions (2.6%) and the delay voice adds (0.9 s per spoken answer).
- [ ] Record 10–20 real questions with a microphone (different speakers, background noise) and pass them as `clips` to `eval_transcription`: the round trip is optimistic.
- [ ] Try the app's microphone in the browser (not covered by the headless tests).

### 12. Fine-tuning (after the prompt work in item 6)
Decision (2026-12-06): prompts first. Fine-tune only what prompts can't fix, and measure each change against the current numbers.
- [ ] **CLIP first** (the weakest numbers: second-photo image search R@1 0.40, CLIP text→image R@1 0.365, vs 0.855 for hybrid text search). Contrastive fine-tune of ViT-B/32 on the catalog's image–title pairs, which fits the 8 GB RTX 5060. Split by product, so the evaluation products (second images, shopper queries) are never trained on. Then re-embed, rebuild the collection (bump `INDEX_VERSION` / the model name in the cache key), and re-run Section 4 for a before/after table. This also helps photo questions and `is_exact_match`, whose thresholds would need recalibrating.
- [ ] Optional: fine-tune the cross-encoder or MiniLM on the LLM-written shopper queries (cheap with sentence-transformers). The gain will look inflated, because those queries share words with the product text.
- [ ] Optional, LLM: Mistral Small 3 (24B) can't be fine-tuned on an 8 GB GPU (QLoRA needs about 16 GB or more), and a local 7–8B model would likely call tools worse than the API model. If an LLM fine-tune is wanted for the report, use Mistral's hosted fine-tuning API on a small model, trained on answers from Mistral Large rather than on `TEST_SET` (36 questions, and they're the evaluation). Compare it with the base model using the strict judge (`all_supported`, `checks_ok`), as an experiment rather than for the app.

## P3: Engineering and the report

- [ ] **13. Reproducibility:** pin versions in `requirements.txt` (transformers 5 has already broken things once), add a `Makefile` or `scripts/build_index.py`, and add a small smoke test (index 50 products, run one query).
- [ ] **14. Guardrails:** prompt-injection handling (product descriptions are untrusted text placed in the prompt) and a fallback message when the API fails. The bot already declines off-topic and not-in-catalog questions (8/8 in the test set). The judged run hit one Mistral read timeout, which the client retried.
- [ ] **15. Speed and cost tracking:** retrieval latency per mode is in the ablation table (dense ~30 ms, hybrid + rerank ~550 ms in embedded Qdrant). Still to do: LLM time and token cost per query from LangSmith, embedding throughput on CPU vs GPU, and hybrid latency in Qdrant server mode.
- [ ] **16. Error analysis:** collect 10–20 failure cases and sort them into retrieval misses, CLIP truncation, wrong category, catalog gaps, false declines, or hallucination. Candidates so far: CLIP text→image returning a hoverboard for "wireless bluetooth headphones", the headphones catalog gap, the false decline on the car-ride question, the extra `Toys & Games` filter on "Jigsaw puzzles over $15", and the shopper queries that miss in the ablation. This makes strong report material.
- [ ] **17. Report and README:** architecture diagram (the README has one for hybrid retrieval; update it for the agent and MCP), dataset statistics before and after expansion (5k sample → 9,975 products), ablation tables, prompt comparison, screenshots and a short demo video, limitations, and future work. Update the README roadmap to match.

## Suggested order

1. ~~Expand the dataset (1) and refactor into `src/` (3)~~ (done)
2. ~~Hybrid retrieval (2) and the fuller evaluation (5) together, so every change is measured~~ (done; follow-ups remain)
3. ~~Make the judge stricter (item 5)~~ (done; hand grades pending). ~~Prompts (6)~~ (done; repeat runs and a held-out set remain)
4. ~~Agentic routing (7), with its tools in `src/tools.py`~~ (done)
5. ~~Streamlit (4), running the agent~~ (done)
6. ~~MCP server (8), reusing the same tools~~ (done; the app runs through it)
7. Extensions (9–10) as time allows; voice (11) and recommendations (10) are done
8. Fine-tuning (12), CLIP first, once the prompts (6) are settled
9. Report (17) throughout
