"""Sections 4, 6, 7: retrieval Recall@K, zero- vs few-shot comparison, LLM-as-judge."""
import numpy as np
import pandas as pd
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .config import Config
from .embeddings import embed_dense
from .rag import answer, format_context, get_llm
from .vectordb import search


# ----------------------------------------------------------------------------- Section 4: retrieval
def recall_at_k(retrieved_ids: list[list], true_ids: list, k: int) -> float:
    return float(np.mean([t in r[:k] for r, t in zip(retrieved_ids, true_ids)]))


def evaluate_retrieval(client, name, query_emb: np.ndarray, true_ids: list,
                       using: str, ks=(1, 5, 10)) -> dict:
    retrieved = [[h["Uniq Id"] for h in search(client, name, q, using, max(ks))] for q in query_emb]
    return {f"Recall@{k}": recall_at_k(retrieved, true_ids, k) for k in ks}


def run_eval_suite(client, name, df, embs: dict[str, np.ndarray], text_encoder,
                   n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Self-supervised Recall@K: each product's own title/image is the query."""
    idx = np.random.default_rng(seed).choice(len(df), size=min(n, len(df)), replace=False)
    ids = df["Uniq Id"].iloc[idx].tolist()
    titles = df["Product Name"].iloc[idx].tolist()
    setups = {
        "text → text (CLIP)":        (embs["text"][idx], "text"),
        "text → image (CLIP)":       (embs["text"][idx], "image"),
        "image → image (CLIP)":      (embs["image"][idx], "image"),
        "image → text (CLIP)":       (embs["image"][idx], "text"),
        "title → text_dense (MiniLM)": (embed_dense(titles, text_encoder), "text_dense"),
    }
    return pd.DataFrame({k: evaluate_retrieval(client, name, q, ids, u) for k, (q, u) in setups.items()}).T


# ----------------------------------------------------------------------------- Section 6: prompts
TEST_QUESTIONS = [
    "What are the features of a stainless steel water bottle?",
    "Can you compare two board games for kids?",
    "Do you have any LEGO sets? Describe one.",
    # TODO: add more, including questions NOT answerable from the catalog
]


def compare_prompt_modes(questions: list[str], chains: dict) -> pd.DataFrame:
    rows = []
    for q in questions:
        row = {"question": q}
        for mode, ch in chains.items():
            row[mode] = answer(ch, q)["answer"]
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Section 7: LLM judge
JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You grade e-commerce assistant answers. Return JSON: "
               '{{"relevance": 1-5, "faithfulness": 1-5, "reason": "..."}}. '
               "Faithfulness = answer is supported by the context only."),
    ("human", "Question: {question}\n\nContext:\n{context}\n\nAnswer:\n{answer}"),
])


def judge_response(question: str, context: str, answer_text: str, cfg: Config) -> dict:
    chain = JUDGE_PROMPT | get_llm(cfg) | JsonOutputParser()
    return chain.invoke({"question": question, "context": context, "answer": answer_text})


def evaluate_responses(chain, questions: list[str], cfg: Config) -> pd.DataFrame:
    rows = []
    for q in questions:
        out = answer(chain, q)
        scores = judge_response(q, format_context(out["products"]), out["answer"], cfg)
        rows.append({"question": q, **scores})
    return pd.DataFrame(rows)
