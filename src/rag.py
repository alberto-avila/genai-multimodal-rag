"""Section 5: prompts, LLM filter extraction, and the LangChain RAG chain with Mistral Small.

The LLM is text-only: images are handled by CLIP retrieval, and the LLM reasons over the
retrieved products' `product_text`.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel, Field

from .config import Config
from .vectordb import Retriever, is_exact_match


def get_llm(cfg: Config, model: str | None = None) -> ChatMistralAI:
    return ChatMistralAI(model=model or cfg.llm_model, temperature=cfg.temperature)


# ----------------------------------------------------------------------------- filter extraction
class SearchFilters(BaseModel):
    """Structured filters pulled out of a shopper's question."""
    category: str | None = Field(None, description="Top-level catalog category, copied exactly from the list. "
                                                   "Only when the shopper explicitly asks for that kind of department.")
    min_price: float | None = Field(None, description="Lower price bound in USD, only if stated.")
    max_price: float | None = Field(None, description="Upper price bound in USD, only if stated.")


FILTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Extract search filters from a shopper's question for a product catalog.\n"
     "Catalog categories: {categories}\n"
     "Rules: set a price bound only if the shopper states a price or budget ('under $50' → max_price=50, "
     "'over $20' → min_price=20, 'between $10 and $30' → both). Set category only if the shopper explicitly "
     "names a department that matches one in the list (e.g. 'baby products', 'office supplies'); "
     "never guess a category from the product type alone, because many items sit in unexpected categories. "
     "Leave everything else empty."),
    ("human", "{question}"),
])


def build_filter_extractor(cfg: Config, categories: list[str]):
    """Runnable: question str → dict of non-empty filters (category / min_price / max_price)."""
    llm = get_llm(cfg).with_structured_output(SearchFilters)
    allowed = set(categories)

    def _clean(f: SearchFilters) -> dict:
        out = {k: v for k, v in f.model_dump().items() if v is not None}
        if out.get("category") not in allowed:
            out.pop("category", None)       # drop hallucinated categories
        return out

    chain = (lambda q: {"question": q, "categories": ", ".join(categories)}) | FILTER_PROMPT | llm | _clean
    return RunnableLambda(lambda q: chain.invoke(q)).with_config(run_name="filter_extractor")


# ----------------------------------------------------------------------------- prompts
SYSTEM_PROMPT = (
    "You are a helpful e-commerce shopping assistant. Answer ONLY using the product "
    "context provided. If the context does not contain the answer, say so. "
    "Be concise and mention product names exactly as given."
)

FEW_SHOT_EXAMPLES = [
    {"context": "Product: Echo Dot (3rd Gen)\nBrand: Amazon\nAbout: Smart speaker with Alexa...",
     "question": "What is this device used for?",
     "answer": "The Amazon Echo Dot (3rd Gen) is a smart speaker with Alexa for voice control, music, and smart-home tasks."},
    # TODO: add 2-3 more examples (comparison, image identification, not-in-context)
]


def build_prompt(mode: str = "zero") -> ChatPromptTemplate:
    """mode: 'zero' or 'few'."""
    human = "Context:\n{context}\n\nQuestion: {question}"
    messages = [("system", SYSTEM_PROMPT)]
    if mode == "few":
        example_prompt = ChatPromptTemplate.from_messages([("human", human), ("ai", "{answer}")])
        messages.append(FewShotChatMessagePromptTemplate(examples=FEW_SHOT_EXAMPLES, example_prompt=example_prompt))
    messages.append(("human", human))
    return ChatPromptTemplate.from_messages(messages)


IMAGE_NOTE = ("The shopper uploaded a photo. The products below are ranked by visual similarity to it; "
              "[1] is very likely the product in the photo.\n\n")
IMAGE_NOTE_SIMILAR = ("The shopper uploaded a photo. None of the products below is clearly the product in it "
                      "(it may not be in the catalog). They are the most visually similar products. "
                      "Say you couldn't find that exact product and present them as similar products; don't claim any of them is the "
                      "one in the photo.\n\n")


def format_context(hits: list[dict], image_query: bool = False) -> str:
    body = "\n\n---\n\n".join(f"[{i+1}] {h['product_text']}" for i, h in enumerate(hits))
    if not image_query:
        return body
    return (IMAGE_NOTE if is_exact_match(hits) else IMAGE_NOTE_SIMILAR) + body


# ----------------------------------------------------------------------------- chain
def build_rag_chain(cfg: Config, retriever: Retriever, mode: str = "zero",
                    categories: list[str] | None = None, auto_filters: bool = True):
    """Input: {'question': str, 'image': PIL.Image | path | None, 'text_hint': str | None,
               'filters': dict | None}.
    Explicit `filters` (category / min_price / max_price) win; otherwise, for text questions and when
    `auto_filters` is on, the LLM extracts them from the question. If a filtered search returns nothing,
    it is retried without filters.
    Output: {'answer', 'products', 'filters'}."""
    extractor = build_filter_extractor(cfg, categories) if (auto_filters and categories) else None

    def get_filters(inp: dict) -> dict:
        if inp.get("filters"):
            return inp["filters"]
        if extractor is None or inp.get("image") is not None:
            return {}
        return extractor.invoke(inp["question"])

    def retrieve(inp: dict) -> list[dict]:
        def run(filters):
            if inp.get("image") is not None:
                return retriever.image(inp["image"], cfg.top_k, text_hint=inp.get("text_hint"), **filters)
            return retriever.text(inp["question"], cfg.top_k, **filters)
        hits = run(inp["filters"])
        return hits if hits or not inp["filters"] else run({})

    retrieve_step = RunnableLambda(retrieve).with_config(run_name="qdrant_retriever")
    generate = (
        RunnablePassthrough.assign(context=lambda x: format_context(x["products"], x.get("image") is not None))
        | build_prompt(mode) | get_llm(cfg) | StrOutputParser()
    ).with_config(run_name="mixtral_generate")

    return (
        RunnablePassthrough.assign(filters=RunnableLambda(get_filters))
        | RunnablePassthrough.assign(products=retrieve_step)
        | RunnablePassthrough.assign(answer=generate)
    ).with_config(run_name=f"multimodal_rag_{mode}")


def answer(chain, question: str, image=None, text_hint: str | None = None, **filters) -> dict:
    out = chain.invoke({"question": question, "image": image, "text_hint": text_hint, "filters": filters})
    return {"answer": out["answer"], "products": out["products"], "filters": out["filters"]}
