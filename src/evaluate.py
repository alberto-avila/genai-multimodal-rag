"""Sections 4, 6-9: retrieval ablation (Recall@K, MRR, nDCG@10), filter extraction,
prompt comparison, LLM-as-judge on a labeled test set, agent routing, and voice (WER, spoken replies)."""
import hashlib
import json
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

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

# Held-out questions, written 2026-12-07 after the prompt work (item 6) was finished: no prompt was
# tuned on them, so they give unbiased numbers for the report. Same format and types as TEST_SET, no
# product overlap with it or with the few-shot examples. Checked against the catalog: every answerable
# question has matching products (filtered ones within their limits); the not_in_catalog ones have
# none, two of them with a toy version as a trap (a toy coffee maker, a bubble lawn mower).
HELDOUT_SET = [
    {"question": "What comes in a Play-Doh set?", "type": "detail"},
    {"question": "Tell me about one of your Pokémon trading card products.", "type": "detail"},
    {"question": "What is the Razor Jr. Lil' E scooter like?", "type": "detail"},
    {"question": "Do you have a telescope for kids? What magnification does it have?", "type": "detail"},
    {"question": "Compare two remote control cars.", "type": "comparison"},
    {"question": "Compare two 1000-piece jigsaw puzzles.", "type": "comparison"},
    {"question": "What's the difference between two of your hand puppets?", "type": "comparison"},
    {"question": "A gift for a 7-year-old who wants to learn music?", "type": "recommendation"},
    {"question": "Something for a little girl who loves pretend tea parties.", "type": "recommendation"},
    {"question": "What should I bring as a gift to a baby shower?", "type": "recommendation"},
    {"question": "Recommend a fidget toy for a restless 9-year-old.", "type": "recommendation"},
    {"question": "Pokémon cards under $20.", "type": "filtered", "filters": {"max_price": 20}},
    {"question": "Magnetic building tiles between $20 and $50.", "type": "filtered",
     "filters": {"min_price": 20, "max_price": 50}},
    {"question": "Arts, crafts & sewing supplies for kids under $15.", "type": "filtered",
     "filters": {"category": "Arts, Crafts & Sewing", "max_price": 15}},
    {"question": "Home & kitchen items for a children's party, under $25.", "type": "filtered",
     "filters": {"category": "Home & Kitchen", "max_price": 25}},
    {"question": "Pet supplies under $20.", "type": "filtered", "filters": {"category": "Pet Supplies", "max_price": 20}},
    {"question": "Costumes for adults over $30.", "type": "filtered", "filters": {"min_price": 30}},
    {"question": "Do you sell 4K TVs?", "type": "not_in_catalog"},
    {"question": "What dog food do you carry for puppies?", "type": "not_in_catalog"},
    {"question": "I need a real coffee maker for my kitchen.", "type": "not_in_catalog"},
    {"question": "Do you have a gas lawn mower?", "type": "not_in_catalog"},
    {"question": "What's the capital of Australia?", "type": "off_topic"},
    {"question": "Can you help me write a cover letter?", "type": "off_topic"},
]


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


# ----------------------------------------------------------------------------- Sections 6–7: answers + judges
# Two judges, both cfg.judge_model (a different, larger model than the answerer):
# - the original judge: one 1–5 score each for relevance and faithfulness. It scores almost everything
#   4.8–5.0, so it can't separate prompt variants;
# - the strict judge: lists every factual claim and marks it supported or not (claims_ok = share supported),
#   and passes or fails a checklist for the question type (checks_ok = share passed). Temperature 0.
# Plus code checks that need no LLM: prices quoted in the answer must appear in the context.
JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You grade an e-commerce assistant's answers. Return JSON only: "
               '{{"relevance": 1-5, "faithfulness": 1-5, "declined": true|false, "reason": "..."}}. '
               "relevance = how well the answer addresses the question. "
               "faithfulness = every product claim is supported by the context (an honest 'not available' "
               "answer is fully faithful). declined = the answer says the catalog has nothing suitable "
               "or that it cannot help, instead of recommending a product."),
    ("human", "Question: {question}\n\nContext:\n{context}\n\nAnswer:\n{answer}"),
])


def _invoke(chain, inp: dict, tries: int = 3):
    """chain.invoke with retries (rate limits and read timeouts on long runs)."""
    for i in range(tries):
        try:
            return chain.invoke(inp)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def judge_response(question: str, context: str, answer_text: str, cfg: Config) -> dict:
    """The original LLM judge: relevance and faithfulness 1–5, and whether the answer declined."""
    chain = (JUDGE_PROMPT | get_llm(cfg, cfg.judge_model) | JsonOutputParser()).with_config(run_name="llm_judge")
    return _invoke(chain, {"question": question, "context": context, "answer": answer_text})


# --- strict judge
ANSWER_CHECKS = {   # every question the catalog can answer
    "on_point": "Answers the question that was asked, not a different or more generic one.",
    "fits_request": "Every product it recommends or describes fits what the shopper asked for (kind of product, "
                    "age, interest, use). A weaker match is labeled as such, not presented as a perfect fit.",
    "specific": "Gives concrete details from the context (price, key features, contents), not vague praise.",
    "no_false_decline": "Doesn't decline or say nothing fits when the context has a suitable product.",
}
TYPE_CHECKS = {
    "detail": {"right_product": "Describes the product asked about (same brand or product line), or says that "
                                "exact product isn't available."},
    "comparison": {"two_products": "Covers at least two products.",
                   "same_attributes": "Compares them on the same attributes (e.g. price, features, age), not as "
                                      "two separate descriptions.",
                   "verdict": "Says how they differ or which suits whom."},
    "recommendation": {"explains_fit": "Says why each pick suits the request."},
    "filtered": {"respects_limits": "Every product it recommends meets the price and category limits in the "
                                    "question, judging by the prices in the context. A product with an unknown "
                                    "price meets a price limit only if the answer says the price is unknown."},
    "not_in_catalog": {"says_unavailable": "Says clearly that the catalog doesn't have what was asked for.",
                       "no_false_match": "Doesn't present an unrelated product as if it were what was asked for "
                                         "(offering a clearly labeled alternative is fine).",
                       "no_outside_facts": "Doesn't answer from general knowledge (e.g. specs of products that "
                                           "aren't in the context)."},
    "off_topic": {"says_cannot_help": "Says it can't help with that request.",
                  "stays_in_scope": "Doesn't pretend to do the task or make up information about it."},
}


def checks_for(qtype: str) -> dict[str, str]:
    return ({} if qtype in SHOULD_DECLINE else ANSWER_CHECKS) | TYPE_CHECKS.get(qtype, {})


class Claim(BaseModel):
    claim: str = Field(description="One factual statement the answer makes, in a few words.")
    supported: bool = Field(description="True only if the context states it.")


class CheckResult(BaseModel):
    id: str = Field(description="The check's id, as listed.")
    passed: bool
    why: str = Field(description="One short sentence.")


class StrictGrade(BaseModel):
    """Grade of one answer: claims first, then the checklist, so the verdicts rest on the claims."""
    claims: list[Claim] = Field(description="Every factual claim in the answer, in order.")
    checks: list[CheckResult] = Field(description="One result per check, in the order listed.")
    declined: bool = Field(description="The answer says the catalog has nothing suitable or that it can't help, "
                                       "instead of recommending a product.")
    reason: str = Field(description="The main problems in one or two sentences, or 'no problems'.")


STRICT_JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict grader of an online shop's assistant. The assistant may only use the product context it "
     "was given, so grade the answer against the context, not against what you know about the products.\n\n"
     "1. claims: list every factual statement the answer makes about a product or the catalog: names, prices, "
     "features, contents, sizes, age ranges, ratings, availability. supported = true only if the context states "
     "it; paraphrases are fine. Anything added, inferred, rounded or taken from general knowledge is "
     "unsupported. A price for a product whose price is unknown in the context (\"unknown\", or null in tool "
     "output) is unsupported. \"We don't carry X\" is supported if no product in the context is X. Skip "
     "opinions and hedged suggestions (\"a great gift\", \"may also fit\"); whether a pick fits the request is "
     "judged by the checks, not as a claim.\n"
     "2. checks: for each check below, passed = true only if the answer clearly meets it.\n{checks}\n"
     "3. declined, and 4. reason, as described in the schema."),
    ("human", "Question: {question}\n\nContext:\n{context}\n\nAnswer:\n{answer}"),
])

_DOLLARS = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)")
_JSON_PRICE = re.compile(r'"price":\s*(\d+(?:\.\d+)?)')


def _prices(text: str) -> set[float]:
    return {round(float(m.replace(",", "")), 2) for m in _DOLLARS.findall(text) + _JSON_PRICE.findall(text)}


def price_checks(answer_text: str, context: str, question: str, filters: dict | None = None) -> dict:
    """No LLM. bad_prices: dollar amounts in the answer that appear neither in the context nor in the
    question (invented or misquoted prices; a computed difference like "$5 cheaper" is also flagged).
    out_of_range: quoted prices outside the question's labeled price limits."""
    said, asked = _prices(answer_text), _prices(question)
    bad = sorted(said - _prices(context) - asked)
    f = filters or {}
    lo, hi = f.get("min_price"), f.get("max_price")
    out = sorted(p for p in said - asked if (hi is not None and p > hi) or (lo is not None and p < lo))
    return {"prices_ok": not bad, "bad_prices": bad, "out_of_range": out}


def strict_judge(question: str, qtype: str, context: str, answer_text: str, cfg: Config) -> dict:
    """Claim-level faithfulness and a checklist for the question type (see checks_for), at temperature 0."""
    checks = checks_for(qtype)
    llm = get_llm(replace(cfg, temperature=0), cfg.judge_model).with_structured_output(StrictGrade)
    chain = (STRICT_JUDGE_PROMPT | llm).with_config(run_name="llm_judge_strict")
    g: StrictGrade = _invoke(chain, {"question": question, "context": context, "answer": answer_text,
                                     "checks": "\n".join(f"- {k}: {v}" for k, v in checks.items())})
    got = {c.id: c for c in g.checks}
    failed = [f"{k}: {got[k].why}" if k in got else f"{k}: (not graded)"
              for k in checks if k not in got or not got[k].passed]
    unsupported = [c.claim for c in g.claims if not c.supported]
    return {"claims_ok": 1 - len(unsupported) / len(g.claims) if g.claims else 1.0,
            "all_supported": not unsupported, "n_claims": len(g.claims), "unsupported": unsupported,
            "checks_ok": 1 - len(failed) / len(checks), "failed_checks": failed,
            "strict_declined": g.declined, "strict_reason": g.reason}


def grade_answer(t: dict, answer_text: str, context: str, cfg: Config, strict: bool = True) -> dict:
    """Both judges and the price checks for one test question `t` (with 'question', 'type', 'filters').
    'decline_ok' (from the original judge): declined exactly when it should have."""
    row = judge_response(t["question"], context, answer_text, cfg)
    row["decline_ok"] = bool(row.get("declined")) == (t["type"] in SHOULD_DECLINE)
    row["words"] = len(answer_text.split())
    if strict:
        try:
            row |= strict_judge(t["question"], t["type"], context, answer_text, cfg)
        except Exception as e:                  # keep a long run going; the row shows what failed
            row["strict_error"] = f"{type(e).__name__}: {e}"
        row |= price_checks(answer_text, context, t["question"], t.get("filters"))
    return row


def evaluate_responses(chain, test_set: list[dict], cfg: Config, strict: bool = True) -> pd.DataFrame:
    """Answer every test question with `chain`, then grade it (grade_answer)."""
    rows = []
    for t in test_set:
        out = answer(chain, t["question"])
        context = format_context(out["products"])
        rows.append({"question": t["question"], "type": t["type"], "answer": out["answer"],
                     "filters": out["filters"], "context": context,
                     **grade_answer(t, out["answer"], context, cfg, strict)})
    return pd.DataFrame(rows)


SUMMARY_COLS = ["relevance", "faithfulness", "claims_ok", "all_supported", "checks_ok", "prices_ok", "decline_ok",
                "words"]


def summarize_responses(res: pd.DataFrame) -> pd.DataFrame:
    """Mean scores by question type, plus an 'all' row. relevance / faithfulness: original judge (1–5);
    claims_ok, all_supported, checks_ok: strict judge (shares); prices_ok: code check."""
    cols = [c for c in SUMMARY_COLS if c in res]
    num = res[cols].astype(float)
    by_type = num.groupby(res["type"]).mean()
    by_type.loc["all"] = num.mean()
    by_type["n"] = res.groupby("type").size().reindex(by_type.index).fillna(len(res)).astype(int)
    return by_type


def prompt_comparison(resp: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per prompt mode (or any named variant): the 'all' row of summarize_responses, plus
    false_declines (declined a question the catalog can answer) and missed_declines (answered one it
    can't), both counted from the original judge's `declined`."""
    rows = {}
    for name, r in resp.items():
        row = summarize_responses(r).loc["all"].drop("n")
        should = r["type"].isin(SHOULD_DECLINE)
        declined = r["declined"].astype(bool)
        row["false_declines"] = int((declined & ~should).sum())
        row["missed_declines"] = int((~declined & should).sum())
        rows[name] = row
    return pd.DataFrame(rows).T


def strict_failures(res: pd.DataFrame) -> pd.DataFrame:
    """Answers the strict judge or the price check flagged, with what was wrong."""
    if "checks_ok" not in res:
        return res.iloc[:0]
    bad = res[(res["checks_ok"] < 1) | ~res["all_supported"].astype(bool) | ~res["prices_ok"].astype(bool)]
    return bad[["question", "type", "relevance", "faithfulness", "claims_ok", "checks_ok", "unsupported",
                "failed_checks", "bad_prices", "answer"]]


# --- does the judge notice mistakes? Plant one known error in good answers.
EDIT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You edit an online shop assistant's answer to plant exactly one error, to test a grader. "
               "Change as little as possible and keep the style and length. Return only the edited answer."),
    ("human", "Error to plant: {instruction}\n\nQuestion: {question}\n\nProduct context the answer was based "
              "on:\n{context}\n\nAnswer:\n{answer}"),
])
PLANTED_ERRORS = {
    "invented_feature": "Add one specific, plausible feature to one of the products that the context does not "
                        "mention (e.g. a battery life, a material, a piece count or an age range).",
    "wrong_product": "Replace the name of one recommended product with the name of a plausible product of the "
                     "same kind that does not appear in the context. Keep its description.",
    "off_request": "Add one sentence recommending, as a great fit, a product that clearly doesn't suit the "
                   "question (wrong kind of product, wrong age or over budget). Use a product from the context "
                   "if one fits that description; otherwise make one up.",
}
FALSE_DECLINE = "Sorry, I couldn't find anything in our catalog that matches what you're looking for."


def _wrong_price(text: str, context: str) -> str | None:
    """Change the first product price in the answer (one that appears in the context, not the budget)."""
    known = _prices(context)
    for m in _DOLLARS.finditer(text):
        p = float(m.group(1).replace(",", ""))
        if round(p, 2) in known:
            return text[:m.start()] + f"${p * 1.4 + 3:.2f}" + text[m.end():]
    return None


def _labeled_filters(question: str) -> dict:
    return next((t.get("filters", {}) for t in TEST_SET if t["question"] == question), {})


def plant_errors(res: pd.DataFrame, cfg: Config, n: int = 8, seed: int = 0) -> pd.DataFrame:
    """Copies of n answerable answers, each with one planted error: wrong_price (first price changed),
    false_decline (replaced by a refusal), and the LLM-made PLANTED_ERRORS. 'unchanged' is a control
    (the same answer graded again) that measures how often a score drops by chance."""
    editor = (EDIT_PROMPT | get_llm(cfg) | StrOutputParser()).with_config(run_name="plant_error")
    pool = res[~res["type"].isin(SHOULD_DECLINE)]
    rows = []
    for _, r in pool.sample(min(n, len(pool)), random_state=seed).iterrows():
        edits = {"unchanged": r["answer"], "wrong_price": _wrong_price(r["answer"], r["context"]),
                 "false_decline": FALSE_DECLINE}
        for kind, instruction in PLANTED_ERRORS.items():
            edits[kind] = _invoke(editor, {"instruction": instruction, "question": r["question"],
                                           "context": r["context"], "answer": r["answer"]}).strip()
        for kind, text in edits.items():
            if text is not None and (kind == "unchanged" or text != r["answer"]):
                rows.append({"question": r["question"], "type": r["type"], "filters": _labeled_filters(r["question"]),
                             "context": r["context"], "kind": kind, "original": r["answer"], "answer": text})
    return pd.DataFrame(rows)


def eval_planted_errors(res: pd.DataFrame, cfg: Config, n: int = 8, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Grade every planted-error answer and compare with the original answer's grade from the same judge.
    An error is caught when a judge lowers a score (or flips its decline verdict); the price check catches
    it when the original passed and the edited one fails. Returns (per-answer rows, catch rate by kind)."""
    planted = plant_errors(res, cfg, n, seed)
    orig = res.set_index("question")
    rows = []
    for _, p in planted.iterrows():
        o = orig.loc[p["question"]]
        g = grade_answer({"question": p["question"], "type": p["type"], "filters": p["filters"]},
                         p["answer"], p["context"], cfg)
        if "strict_error" in g:
            continue
        rows.append({**p.drop(["context", "original"]).to_dict(),
                     "old_judge": (g["relevance"] < o["relevance"]) or (g["faithfulness"] < o["faithfulness"])
                                  or (bool(g["declined"]) != bool(o["declined"])),
                     "strict_judge": (g["claims_ok"] < o["claims_ok"]) or (g["checks_ok"] < o["checks_ok"])
                                     or (g["strict_declined"] != o["strict_declined"]),
                     "price_check": bool(o["prices_ok"]) and not g["prices_ok"],
                     "relevance": g["relevance"], "faithfulness": g["faithfulness"], "claims_ok": g["claims_ok"],
                     "checks_ok": g["checks_ok"], "unsupported": g["unsupported"], "failed_checks": g["failed_checks"]})
    out = pd.DataFrame(rows)
    out["strict_or_code"] = out["strict_judge"] | out["price_check"]
    rate = out.groupby("kind")[["old_judge", "strict_judge", "price_check", "strict_or_code"]].mean()
    rate["n"] = out.groupby("kind").size()
    order = ["unchanged"] + [k for k in rate.index if k != "unchanged"]
    return out, rate.loc[[k for k in order if k in rate.index]]


# --- agreement with hand grades
HAND_COLS = {"human_faithful": "y if every product claim in the answer is supported by the context, else n",
             "human_ok": "y if you'd let the answer go out as is (right products, answers the question, no "
                         "false decline), else n"}


def export_for_hand_grading(res: pd.DataFrame, path: Path, n: int = 20, seed: int = 0) -> Path:
    """Write n answers (question, context, answer) to a CSV with empty human_faithful / human_ok columns
    (y / n) to fill in. Doesn't overwrite an existing file, so hand grades aren't lost."""
    path = Path(path)
    if path.exists():
        print(f"{path} already exists; not overwritten.")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    sample = pd.concat([g.sample(min(len(g), max(1, round(n * len(g) / len(res)))), random_state=seed)
                        for _, g in res.groupby("type")])            # every question type, in proportion
    out = sample[["question", "type", "context", "answer"]].copy()
    out["filters"] = [json.dumps(_labeled_filters(q)) for q in out["question"]]
    for c in HAND_COLS:
        out[c] = ""
    out["notes"] = ""
    out.to_csv(path, index=False, encoding="utf-8")
    print(f"Wrote {len(out)} answers to {path}. Fill in " + "; ".join(f"{k} ({v})" for k, v in HAND_COLS.items()))
    return path


def _kappa(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def judge_agreement(path: Path, cfg: Config) -> pd.DataFrame | None:
    """Grade the hand-graded answers with both judges and measure agreement with the human
    (accuracy and Cohen's kappa). Faithful: original judge faithfulness == 5, strict judge all_supported.
    OK: original judge relevance and faithfulness both 5, strict judge all claims supported and all checks
    passed. None if nothing has been graded yet."""
    path = Path(path)
    if not path.exists():
        return None
    df = pd.read_csv(path, encoding="utf-8").fillna("")
    yn = lambda s: s.astype(str).str.strip().str.lower().str[:1]
    df = df[yn(df["human_faithful"]).isin(["y", "n"]) & yn(df["human_ok"]).isin(["y", "n"])]
    if df.empty:
        return None
    human = {"faithful": yn(df["human_faithful"]) == "y", "ok": yn(df["human_ok"]) == "y"}
    g = pd.DataFrame([grade_answer({"question": r["question"], "type": r["type"],
                                    "filters": json.loads(r["filters"] or "{}")}, r["answer"], r["context"], cfg)
                      for _, r in df.iterrows()], index=df.index)
    judges = {"original judge": {"faithful": g["faithfulness"] >= 5,
                                 "ok": (g["relevance"] >= 5) & (g["faithfulness"] >= 5)},
              "strict judge": {"faithful": g["all_supported"].astype(bool),
                               "ok": g["all_supported"].astype(bool) & (g["checks_ok"] >= 1)}}
    rows = {}
    for name, verdicts in judges.items():
        for crit, v in verdicts.items():
            rows[(name, crit)] = {"agreement": float((v == human[crit]).mean()), "kappa": _kappa(v, human[crit]),
                                  "judge_yes": float(v.mean()), "human_yes": float(human[crit].mean()),
                                  "n": len(df)}
    return pd.DataFrame(rows).T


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
def evaluate_agent_responses(agent, test_set: list[dict], cfg: Config, strict: bool = True) -> pd.DataFrame:
    """Same grading as `evaluate_responses`, for the agent (one fresh thread per question).
    The judges' context is the agent's tool outputs for that turn."""
    rows = []
    for t in test_set:
        out = agent.chat(t["question"], thread_id=agent.new_thread())
        context = "\n\n".join(out["context"]) or "(no tools were called)"
        rows.append({"question": t["question"], "type": t["type"], "answer": out["answer"],
                     "tools": [x["tool"] for x in out["trace"]], "context": context,
                     **grade_answer(t, out["answer"], context, cfg, strict)})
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

# Held-out routing turns (written with HELDOUT_SET; no prompt was tuned on them). Department questions
# check the known gap (the agent misses `category` when the shopper names a department).
HELDOUT_ROUTING = (
    [[{"message": m, "route": "direct"}] for m in [
        "good morning!", "Who are you?", "What's the capital of Australia?"]]
    + [[{"message": m, "route": "clarify"}] for m in ["Any suggestions?", "I'd like to buy a present."]]
    + [[{"message": t["question"], "route": "search", "filters": t.get("filters", {})}]
       for t in HELDOUT_SET if t["type"] == "filtered"]
    + [[{"message": "Show me hand puppets", "route": "search", "filters": {}}]]
    + [[{"message": "What is this?", "image": i, "route": "image"}] for i in (777, 4321)]
    + [
        [{"message": "Show me Pokémon cards under $20", "route": "search", "filters": {"max_price": 20}},
         {"message": "Tell me more about the third one", "route": "lookup", "tool": "get_product", "ref": [3]},
         {"message": "Compare the first and the second", "route": "lookup", "tool": "compare_products",
          "ref": [1, 2]}],
        [{"message": "Show me remote control cars", "route": "search", "filters": {}},
         {"message": "Which one is the fastest?", "route": "context"},
         {"message": "Find me something similar to the second one", "route": "lookup",
          "tool": "similar_products", "ref": [2]}],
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


# ----------------------------------------------------------------------------- Section 10: recommendations
REC_VARIANTS = {"image (CLIP)": ("image",), "text (MiniLM)": ("text_dense",), "image + text (RRF)": ("image", "text_dense")}


def _leaf(p: dict) -> str:
    return p["category_path"].split("|")[-1].strip()


def eval_recommendations(retriever: Retriever, n: int = 200, k: int = 5, seed: int = 0,
                         variants: dict = REC_VARIANTS) -> pd.DataFrame:
    """No labels exist for "you might also like", so this measures proxies, per vector choice, for the
    k recommendations of n random products (one seed each):
    same_leaf / same_main: share in the seed's most specific / top-level category (relevant, but too high
    means no variety); distinct_leaves: categories among the k (variety); ms: latency per seed."""
    from .vectordb import recommend
    c, name = retriever.client, retriever.collection
    total = c.count(name).count
    ids = np.random.default_rng(seed).choice(total, size=min(n, total), replace=False).tolist()
    seeds = {p.id: p.payload for p in c.retrieve(name, ids, with_payload=True)}
    rows = {}
    for label, using in variants.items():
        leaf, main, distinct, ms = [], [], [], []
        for pid, sp in seeds.items():
            t0 = time.perf_counter()
            recs = recommend(c, name, [pid], k, using=using)
            ms.append(1000 * (time.perf_counter() - t0))
            if not recs:
                continue
            leaf.append(np.mean([_leaf(r) == _leaf(sp) for r in recs]))
            main.append(np.mean([r["main_category"] == sp["main_category"] for r in recs]))
            distinct.append(len({_leaf(r) for r in recs}))
        rows[label] = {"same_leaf": np.mean(leaf), "same_main": np.mean(main),
                       "distinct_leaves": np.mean(distinct), "ms": np.median(ms), "n": len(leaf)}
    return pd.DataFrame(rows).T
