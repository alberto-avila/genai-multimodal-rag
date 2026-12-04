"""Section 5: prompts and the LangChain RAG chain with Mistral Small (Mistral API).

The LLM is text-only: images are handled by CLIP retrieval, and the LLM reasons over the
retrieved products' `product_text`.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_mistralai import ChatMistralAI

from .config import Config
from .vectordb import search_by_image, search_products


def get_llm(cfg: Config) -> ChatMistralAI:
    return ChatMistralAI(model=cfg.llm_model, temperature=cfg.temperature)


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


def format_context(hits: list[dict]) -> str:
    return "\n\n---\n\n".join(f"[{i+1}] {h['product_text']}" for i, h in enumerate(hits))


def build_rag_chain(cfg: Config, client, clip_model, clip_processor, text_encoder,
                    reranker=None, mode: str = "zero"):
    """Input: {'question': str, 'image': PIL.Image | path | None, 'filters': dict | None}.
    filters = any of category / min_price / max_price.
    Output: {'answer': str, 'products': list[dict]}."""
    def retrieve(inp: dict) -> list[dict]:
        filters = inp.get("filters") or {}
        if inp.get("image") is not None:
            return search_by_image(client, cfg.collection, inp["image"], clip_model, clip_processor,
                                   cfg.top_k, **filters)
        return search_products(client, cfg.collection, inp["question"], text_encoder, reranker,
                               cfg.top_k, cfg.rerank_candidates, **filters)

    retriever = RunnableLambda(retrieve).with_config(run_name="qdrant_retriever")
    generate = (
        RunnablePassthrough.assign(context=lambda x: format_context(x["products"]))
        | build_prompt(mode) | get_llm(cfg) | StrOutputParser()
    ).with_config(run_name="mixtral_generate")

    return (
        RunnablePassthrough.assign(products=retriever)
        | RunnablePassthrough.assign(answer=generate)
    ).with_config(run_name=f"multimodal_rag_{mode}")


def answer(chain, question: str, image=None, **filters) -> dict:
    out = chain.invoke({"question": question, "image": image, "filters": filters})
    return {"answer": out["answer"], "products": out["products"]}
