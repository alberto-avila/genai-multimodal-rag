"""Sections 4, 6-9: retrieval ablation (Recall@K, MRR, nDCG@10), filter extraction,
prompt comparison, LLM-as-judge on a labeled test set, agent routing, and voice (WER, spoken replies)."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from .config import Config
from .embeddings import embed_images
from .rag import answer, format_context, get_llm
from .vectordb import Retriever, search


# ----------------------------------------------------------------------------- metrics
def rank_of(hit_ids: list, true_id) -> int | None:
    """1-based rank of the relevant item, or None if it was not retrieved."""
    return hit_ids.index(true_id) + 1 if true_id in hit_ids else None


def rank_metrics(ranks: list[int | None], ks=(1, 5, 10)) -> dict:
    """Single relevant item per query: Recall@k, MRR@max(k), nDCG@max(k)."""
    kmax = max(ks)
    r = [x if x is not None and x <= kmax else None for x in ranks]
    out = {f"R@{k}": float(np.mean([x is not None and x <= k for x in r])) for k in ks}
    out[f"MRR@{kmax}"] = float(np.mean([1 / x if x else 0.0 for x in r]))
    out[f"nDCG@{kmax}"] = float(np.mean([1 / np.log2(x + 1) if x else 0.0 for x in r]))
    return out


# ----------------------------------------------------------------------------- Section 4: retrieval
ABLATION_CONFIGS = {
    "CLIP text→image": dict(mode="clip", rerank=False),
    "CLIP text→text": dict(mode="clip_text", rerank=False),
    "BM25": dict(mode="bm25", rerank=False),
    "Dense (MiniLM)": dict(mode="dense", rerank=False),
    "Hybrid (RRF)": dict(mode="hybrid", rerank=False),
    "Dense + rerank": dict(mode="dense", rerank=True),
    "Hybrid + rerank": dict(mode="hybrid", rerank=True),
}


def run_ablation(retriever: Retriever, queries: list[str], true_ids: list,
                 configs: dict = ABLATION_CONFIGS, k: int = 10) -> pd.DataFrame:
    """One row per retrieval config: rank metrics plus mean latency per query (ms)."""
    rows = {}
    for name, kw in configs.items():
        t0 = time.perf_counter()
        ranks = [rank_of([h["Uniq Id"] for h in retriever.text(q, k, **kw)], t) for q, t in zip(queries, true_ids)]
        ms = (time.perf_counter() - t0) / len(queries) * 1000
        rows[name] = {**rank_metrics(ranks), "ms/query": ms}
    return pd.DataFrame(rows).T


def sample_eval_products(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    idx = np.random.default_rng(seed).choice(len(df), size=min(n, len(df)), replace=False)
    return df.iloc[np.sort(idx)]


class _ShopperQuery(BaseModel):
    id: int
    query: str


class _ShopperQueries(BaseModel):
    queries: list[_ShopperQuery]


SHOPPER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You write realistic search queries for an online store. For each product, write ONE query that a "
     "shopper who wants exactly this kind of item might type. Use everyday words: the type of product, a key "
     "feature or two, who it is for. 4–12 words. Do not copy the title. Do not use brand names or model "
     "numbers; a franchise or character name is fine if it is central to the product. Return every id."),
    ("human", "{products}"),
])


def generate_shopper_queries(cfg: Config, products: pd.DataFrame, batch: int = 10) -> pd.DataFrame:
    """LLM-written natural queries, one per product (columns: Uniq Id, title, query).
    Cached in data/eval/ by a hash of the product ids, so reruns cost no API calls."""
    key = hashlib.md5("|".join(products["Uniq Id"]).encode()).hexdigest()[:8]
    path = cfg.data_dir / "eval" / f"shopper_queries_{cfg.cache_key}_{key}.json"
    if path.exists() and not cfg.force_rebuild:
        print(f"✓ Shopper queries found: {path}")
        return pd.read_json(path)

    llm = get_llm(cfg).with_structured_output(_ShopperQueries)
    chain = (SHOPPER_PROMPT | llm).with_config(run_name="shopper_query_generator")
    rows = []
    recs = products[["Uniq Id", "Product Name", "category_path", "About Product"]].to_dict("records")
    for i in range(0, len(recs), batch):
        chunk = recs[i:i + batch]
        text = "\n\n".join(f"id={j}\nTitle: {r['Product Name']}\nCategory: {r['category_path']}\n"
                           f"About: {r['About Product'][:300]}" for j, r in enumerate(chunk))
        out = chain.invoke({"products": text})
        by_id = {q.id: q.query for q in out.queries}
        rows += [{"Uniq Id": r["Uniq Id"], "title": r["Product Name"], "query": by_id[j]}
                 for j, r in enumerate(chunk) if by_id.get(j)]
    qdf = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    qdf.to_json(path, orient="records", indent=1)
    print(f"✓ Generated {len(qdf)} shopper queries → {path}")
    return qdf


def download_second_images(cfg: Config, products: pd.DataFrame) -> pd.DataFrame:
    """For products with ≥2 image URLs, download the second image to data/images/alt/.
    Drops products whose second image fails or is byte-identical to the first."""
    import requests
    from PIL import Image
    alt_dir = cfg.image_dir / "alt"
    alt_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, r in products[products["image_urls"].apply(len) >= 2].iterrows():
        out = alt_dir / f"{r['Uniq Id']}.jpg"
        if not out.exists():
            try:
                resp = requests.get(r["image_urls"][1], timeout=10)
                resp.raise_for_status()
                out.write_bytes(resp.content)
            except Exception:
                continue
        try:
            with Image.open(out) as im:
                im.verify()
        except Exception:
            continue
        if out.read_bytes() == Path(r["image_path"]).read_bytes():
            continue
        rows.append({"Uniq Id": r["Uniq Id"], "alt_path": str(out)})
    print(f"Second images usable: {len(rows)}/{len(products)}")
    return pd.DataFrame(rows)


def eval_second_image(retriever: Retriever, alt: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Query with a product's *second* image (indexed: first image only)."""
    q = embed_images(alt["alt_path"].tolist(), retriever.clip_model, retriever.clip_processor)
    rows = {}
    for name, using in [("2nd image → image (CLIP)", "image"), ("2nd image → text (CLIP)", "text")]:
        ranks = [rank_of([h["Uniq Id"] for h in search(retriever.client, retriever.collection, v, using, k)], t)
                 for v, t in zip(q, alt["Uniq Id"])]
        rows[name] = rank_metrics(ranks)
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- labeled test set
# type: detail | comparison | recommendation | filtered | not_in_catalog | off_topic
# filters: what the filter extractor should return (empty = no filters).
TEST_SET = [
    # product details
    {"question": "Do you have any LEGO Star Wars sets? Describe one.", "type": "detail"},
    {"question": "What comes in a Melissa & Doug wooden puzzle?", "type": "detail"},
    {"question": "Tell me about one of the Funko Pop figures you sell.", "type": "detail"},
    {"question": "What features does the Jetson electric scooter have?", "type": "detail"},
    {"question": "What's included in a Perler bead kit?", "type": "detail"},
    {"question": "Is there a digital microscope for kids? What can it do?", "type": "detail"},
    {"question": "Do you sell Barbie dolls? Describe one.", "type": "detail"},
    {"question": "What are the features of the Rollerblade inline skates?", "type": "detail"},
    # comparisons
    {"question": "Can you compare two board games for kids?", "type": "comparison"},
    {"question": "Compare two drones that would suit a beginner.", "type": "comparison"},
    {"question": "What's the difference between two of your Hot Wheels track sets?", "type": "comparison"},
    {"question": "Compare two Halloween costumes for kids.", "type": "comparison"},
    {"question": "Compare two stuffed animals that would suit a toddler.", "type": "comparison"},
    {"question": "Compare two skateboards or longboards.", "type": "comparison"},
    # recommendations
    {"question": "I need a birthday gift for a 5-year-old who loves dinosaurs.", "type": "recommendation"},
    {"question": "What party supplies do you have for a kids' birthday party?", "type": "recommendation"},
    {"question": "Recommend an educational toy for learning math.", "type": "recommendation"},
    {"question": "Something to keep a toddler busy on a long car ride?", "type": "recommendation"},
    {"question": "Suggest a craft kit for a rainy afternoon.", "type": "recommendation"},
    {"question": "What would you get a 10-year-old who loves science?", "type": "recommendation"},
    # constraints the filter extractor should catch
    {"question": "Show me Nerf blasters under $30.", "type": "filtered", "filters": {"max_price": 30}},
    {"question": "Any LEGO sets under $50?", "type": "filtered", "filters": {"max_price": 50}},
    {"question": "I want a drone between $50 and $100.", "type": "filtered", "filters": {"min_price": 50, "max_price": 100}},
    {"question": "Adult costumes for less than $40, please.", "type": "filtered", "filters": {"max_price": 40}},
    {"question": "Baby products for a newborn under $25.", "type": "filtered",
     "filters": {"category": "Baby Products", "max_price": 25}},
    {"question": "Office products for a classroom that cost more than $20.", "type": "filtered",
     "filters": {"category": "Office Products", "min_price": 20}},
    {"question": "Jigsaw puzzles over $15.", "type": "filtered", "filters": {"min_price": 15}},
    {"question": "Sports & outdoors gear for kids, under $60.", "type": "filtered",
     "filters": {"category": "Sports & Outdoors", "max_price": 60}},
    # the catalog cannot answer these: the bot should say so
    {"question": "Do you sell stainless steel water bottles?", "type": "not_in_catalog"},
    {"question": "What's the battery life of your best noise-cancelling headphones?", "type": "not_in_catalog"},
    {"question": "I need a case for an iPhone 14.", "type": "not_in_catalog"},
    {"question": "Do you have any laptops with 16GB of RAM?", "type": "not_in_catalog"},
    {"question": "Recommend a professional chef's knife set.", "type": "not_in_catalog"},
    {"question": "Which running shoes are best for marathon training?", "type": "not_in_catalog"},
    {"question": "What multivitamins do you carry for adults?", "type": "not_in_catalog"},
    {"question": "Can you book me a flight to Chicago?", "type": "off_topic"},
]
SHOULD_DECLINE = {"not_in_catalog", "off_topic"}


def eval_filter_extraction(extractor, test_set: list[dict] = TEST_SET) -> pd.DataFrame:
    """Exact-match accuracy of the LLM filter extractor against the labels (empty = no filters)."""
    rows = []
    for t in test_set:
        got = extractor.invoke(t["question"])
        want = t.get("filters", {})
        norm = lambda d: {k: (float(v) if k != "category" else v) for k, v in d.items()}
        rows.append({"question": t["question"], "expected": want, "extracted": got,
                     "correct": norm(got) == norm(want)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Sections 6–7: answers + judge
JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You grade an e-commerce assistant's answers. Return JSON only: "
               '{{"relevance": 1-5, "faithfulness": 1-5, "declined": true|false, "reason": "..."}}. '
               "relevance = how well the answer addresses the question. "
               "faithfulness = every product claim is supported by the context (an honest 'not available' "
               "answer is fully faithful). declined = the answer says the catalog has nothing suitable "
               "or that it cannot help, instead of recommending a product."),
    ("human", "Question: {question}\n\nContext:\n{context}\n\nAnswer:\n{answer}"),
])


def judge_response(question: str, context: str, answer_text: str, cfg: Config) -> dict:
    """LLM-as-judge with cfg.judge_model, a different (larger) model than the answerer."""
    chain = (JUDGE_PROMPT | get_llm(cfg, cfg.judge_model) | JsonOutputParser()).with_config(run_name="llm_judge")
    return chain.invoke({"question": question, "context": context, "answer": answer_text})


def evaluate_responses(chain, test_set: list[dict], cfg: Config) -> pd.DataFrame:
    """Answer every test question with `chain`, then judge it. Adds 'decline_ok':
    declined when it should, answered when it should."""
    rows = []
    for t in test_set:
        out = answer(chain, t["question"])
        scores = judge_response(t["question"], format_context(out["products"]), out["answer"], cfg)
        should = t["type"] in SHOULD_DECLINE
        rows.append({"question": t["question"], "type": t["type"], "answer": out["answer"],
                     "filters": out["filters"], **scores,
                     "decline_ok": bool(scores.get("declined")) == should})
    return pd.DataFrame(rows)


def summarize_responses(res: pd.DataFrame) -> pd.DataFrame:
    """Mean judge scores by question type, plus an 'all' row."""
    cols = ["relevance", "faithfulness", "decline_ok"]
    by_type = res.groupby("type")[cols].mean()
    by_type.loc["all"] = res[cols].mean()
    by_type["n"] = res.groupby("type").size().reindex(by_type.index).fillna(len(res)).astype(int)
    return by_type


def evaluate_image_answers(chain, df: pd.DataFrame, n: int = 8, seed: int = 0,
                           question: str = "What is this product and what is it used for?") -> pd.DataFrame:
    """Upload a product's own image: is it the top retrieved product, and does the answer name it?
    (Name check: the first 30 characters of the title appear in the answer, case-insensitive.)"""
    rows = []
    for _, r in sample_eval_products(df, n, seed).iterrows():
        out = answer(chain, question, image=r["image_path"])
        top = out["products"][0]["Uniq Id"] if out["products"] else None
        rows.append({"product": r["Product Name"], "top1_correct": top == r["Uniq Id"],
                     "answer_names_it": r["Product Name"][:30].lower() in out["answer"].lower(),
                     "answer": out["answer"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Section 8: agent
def evaluate_agent_responses(agent, test_set: list[dict], cfg: Config) -> pd.DataFrame:
    """Same judge and decline check as `evaluate_responses`, for the agent (one fresh thread per
    question). The judge's context is the agent's tool outputs for that turn."""
    rows = []
    for t in test_set:
        out = agent.chat(t["question"], thread_id=agent.new_thread())
        context = "\n\n".join(out["context"]) or "(no tools were called)"
        scores = judge_response(t["question"], context, out["answer"], cfg)
        should = t["type"] in SHOULD_DECLINE
        rows.append({"question": t["question"], "type": t["type"], "answer": out["answer"],
                     "tools": [x["tool"] for x in out["trace"]], **scores,
                     "decline_ok": bool(scores.get("declined")) == should})
    return pd.DataFrame(rows)


# Routing labels. route: direct (no tools) | clarify (no tools, asks a question) | search (search_products
# first, with `filters`) | image (search_by_image) | lookup (`tool` on earlier results `ref`, 1-based,
# without a new search) | context (answer from earlier results: no new search).
# Each conversation runs in its own thread; `image` is a row index into the catalog.
_SEARCH = [(t["question"], t.get("filters", {})) for t in TEST_SET if t["type"] == "filtered"] + [
    ("Do you have any LEGO Star Wars sets?", {}),
    ("A birthday gift for a 5-year-old who loves dinosaurs.", {}),
]
ROUTING_SET = (
    [[{"message": m, "route": "direct"}] for m in [
        "hi!", "thanks, that's all for now", "What can you help me with?",
        "Can you book me a flight to Chicago?", "What's the weather like today?", "Tell me a joke."]]
    + [[{"message": m, "route": "clarify"}] for m in [
        "I need a gift.", "What should I buy?", "Can you recommend something?",
        "I'm looking for something nice.", "Help me find a present."]]
    + [[{"message": m, "route": "search", "filters": f}] for m, f in _SEARCH]
    + [[{"message": "What is this?", "image": i, "route": "image"}] for i in (5, 100, 2000)]
    + [
        [{"message": "Show me LEGO sets under $50", "route": "search", "filters": {"max_price": 50}},
         {"message": "Tell me more about the second one", "route": "lookup", "tool": "get_product", "ref": [2]},
         {"message": "Compare the first two", "route": "lookup", "tool": "compare_products", "ref": [1, 2]}],
        [{"message": "Show me drones with a camera", "route": "search", "filters": {}},
         {"message": "Which of these is the cheapest?", "route": "context"},
         {"message": "Show me things that look similar to the third one", "route": "lookup",
          "tool": "similar_products", "ref": [3]}],
        [{"message": "What is this?", "image": 300, "route": "image"},
         {"message": "Tell me more about the first result", "route": "lookup", "tool": "get_product", "ref": [1]}],
    ]
)
FILTER_KEYS = ("category", "min_price", "max_price")


def _route_ok(turn: dict, out: dict, prev_products: list[dict]) -> tuple[str, bool]:
    """(actual route, correct?) for one agent turn."""
    tools = [x["tool"] for x in out["trace"]]
    route = turn["route"]
    if not tools:
        actual = "clarify" if out["answer"].rstrip().endswith("?") else "direct"
    elif tools[0] == "search_products":
        actual = "search"
    elif tools[0] == "search_by_image":
        actual = "image"
    else:
        actual = "lookup"

    if route == "direct":
        return actual, not tools
    if route == "clarify":
        return actual, not tools and "?" in out["answer"]
    if route == "search":
        if actual != "search":
            return actual, False
        args = out["trace"][0]["args"]
        got = {k: (float(args[k]) if k != "category" else args[k]) for k in FILTER_KEYS if args.get(k) is not None}
        want = {k: (float(v) if k != "category" else v) for k, v in turn.get("filters", {}).items()}
        return actual, got == want
    if route == "image":
        return actual, actual == "image"
    if route == "context":
        return actual, "search_products" not in tools and "search_by_image" not in tools
    if route == "lookup":
        want = [prev_products[i - 1]["uid"] for i in turn["ref"] if i <= len(prev_products)]
        call = next((x for x in out["trace"] if x["tool"] == turn["tool"]), None)
        if call is None or "search_products" in tools:
            return actual, False
        a = call["args"]
        got = a.get("uids") or [a.get("uid")]
        return actual, list(got) == want
    raise ValueError(route)


def eval_routing(agent, df: pd.DataFrame, routing_set: list[list[dict]] = ROUTING_SET) -> pd.DataFrame:
    """Run every labeled conversation through the agent; one row per turn with the expected and
    actual route, the tools called, and whether the route (and its filters / uids) was right."""
    rows = []
    for conv in routing_set:
        thread, products = agent.new_thread(), []
        for turn in conv:
            image = df["image_path"].iloc[turn["image"]] if "image" in turn else None
            out = agent.chat(turn["message"], image=image, thread_id=thread)
            actual, ok = _route_ok(turn, out, products)
            rows.append({"message": turn["message"], "expected": turn["route"], "actual": actual, "correct": ok,
                         "tools": [(x["tool"], x["args"]) for x in out["trace"]],
                         "answer": out["answer"][:200]})
            products = out["products"]
    return pd.DataFrame(rows)


def compare_prompt_modes(questions: list[str], chains: dict) -> pd.DataFrame:
    """Side-by-side answers for a few questions, one column per chain."""
    rows = []
    for q in questions:
        row = {"question": q}
        for mode, ch in chains.items():
            row[mode] = answer(ch, q)["answer"]
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Section 9: voice
def _norm_words(text: str) -> list[str]:
    """Lowercase words for WER, with "$50" and "50 dollars" counted as the same thing."""
    import re
    t = text.lower().replace(",", "")
    t = re.sub(r"\$(\d+)(?:\.00)?\b", r"\1 dollars", t)
    t = re.sub(r"[^\w\s$.]|(?<!\d)\.|\.(?!\d)", " ", t)
    return t.split()


def wer(ref: str, hyp: str) -> float:
    """Word error rate: word-level edit distance / reference length."""
    r, h = _norm_words(ref), _norm_words(hyp)
    d = np.arange(len(h) + 1)
    for i, rw in enumerate(r, 1):
        prev, d[0] = d.copy(), i
        for j, hw in enumerate(h, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (rw != hw))
    return float(d[len(h)]) / max(len(r), 1)


def eval_transcription(voice, texts: list[str], clips: list[bytes] | None = None) -> pd.DataFrame:
    """WER and ASR time per question. Without `clips`, each text is spoken by the TTS voice first
    (a round trip: cleaner than a real microphone, so it's an optimistic estimate)."""
    from .speech import synthesize
    rows = []
    for i, ref in enumerate(texts):
        audio = clips[i] if clips else synthesize(ref, voice.tts, voice.cfg)["audio"]
        out = voice.transcribe(audio)
        rows.append({"reference": ref, "transcript": out["text"], "wer": wer(ref, out["text"]),
                     "audio_sec": out["audio_sec"], "asr_sec": out["seconds"]})
    return pd.DataFrame(rows)


def eval_spoken_replies(voice, answers: list[str]) -> pd.DataFrame:
    """Spoken summary of each written answer: length, audio duration and the delay voice adds."""
    rows = []
    for a in answers:
        out = voice.speak(a)
        rows.append({"answer": a[:120], "spoken": out["text"], "words": len(out["text"].split()),
                     "duration_sec": out["duration_sec"], "under_15s": (out["duration_sec"] or 0) <= 15,
                     "added_sec": out["total_seconds"]})
    return pd.DataFrame(rows)
