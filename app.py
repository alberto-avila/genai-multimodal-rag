"""Streamlit chat app for the multimodal shopping assistant.

    streamlit run app.py

Runs the LangGraph agent (src/agent.py) by default, or the fixed RAG chain (src/rag.py) for
comparison. Questions can be typed, spoken (Whisper) or come with a photo, and answers can be read
aloud (a short spoken summary, Piper TTS).

The catalog is reached through the MCP server (mcp_server.py): the app starts it if it isn't
running, and the agent and the chain use it through MCPCatalog / MCPRetriever. The server is the
only process that opens Qdrant, so the app and Claude Code (.mcp.json) can share it. It needs the
Qdrant collection built by the notebook (Sections 1–3); stop the server before running the notebook.
"""
import io
import json
import os
import time
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                      # data paths in Config and in the payloads are relative to the project root

from src.agent import ShoppingAgent                                 # noqa: E402
from src.config import load_config                                  # noqa: E402
from src.mcp_client import MCPCatalog, MCPRetriever, ensure_server  # noqa: E402
from src.rag import build_rag_chain                                 # noqa: E402
from src.speech import ASR_RATE, Voice                              # noqa: E402
from src.vectordb import TEXT_MODES                                 # noqa: E402
from langgraph.checkpoint.memory import MemorySaver                 # noqa: E402

st.set_page_config(page_title="Shopping assistant", page_icon=":material/shopping_bag:", layout="wide")

SUGGESTIONS = {
    ":material/toys: LEGO sets under $50": "Show me LEGO sets under $50",
    ":material/cake: Gift for a 5-year-old": "I need a birthday gift for a 5-year-old who loves dinosaurs",
    ":material/compare_arrows: Compare two drones": "Compare two drones with a camera",
    ":material/help: What can you do?": "Hi! What can you help me with?",
}
FILTER_KEYS = ("category", "min_price", "max_price")
MODE_LABELS = {"hybrid": "Hybrid (MiniLM + BM25)", "dense": "Dense (MiniLM)", "bm25": "BM25 (keywords)",
               "clip": "CLIP text → image", "clip_text": "CLIP text → text"}


# ----------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Connecting to the catalog server (the first start loads the models)…")
def load_backend():
    cfg = load_config()
    ensure_server(cfg)
    return cfg, MCPCatalog(cfg.mcp_url).list_categories()


@st.cache_resource(show_spinner="Loading the speech models…")
def get_voice() -> Voice:
    cfg, _ = load_backend()
    return Voice(cfg)


@st.cache_resource
def checkpointer():
    """One conversation store for every agent variant, so changing a setting keeps the chat's memory."""
    return MemorySaver()


@st.cache_resource(max_entries=10)
def get_tools(mode: str, rerank: bool) -> MCPCatalog:
    cfg, _ = load_backend()
    return MCPCatalog(cfg.mcp_url, mode=mode, rerank=rerank)


@st.cache_resource(max_entries=10)
def get_agent(mode: str, rerank: bool) -> ShoppingAgent:
    cfg, _ = load_backend()
    return ShoppingAgent(cfg, get_tools(mode, rerank), max_tool_calls=4, checkpointer=checkpointer())


@st.cache_resource(max_entries=20)
def get_chain(prompt_mode: str, mode: str, rerank: bool, top_k: int):
    import dataclasses
    cfg, categories = load_backend()
    return build_rag_chain(dataclasses.replace(cfg, top_k=top_k), MCPRetriever(get_tools(mode, rerank)),
                           mode=prompt_mode, categories=categories)


# ----------------------------------------------------------------------------- rendering helpers
def describe_call(tool: str, args: dict) -> str:
    if tool == "search_products":
        bits = [f"“{args.get('query', '')}”"]
        if args.get("category"):
            bits.append(args["category"])
        lo, hi = args.get("min_price"), args.get("max_price")
        if lo is not None or hi is not None:
            bits.append(f"${lo or 0:g}–{'$' + format(hi, 'g') if hi is not None else 'any'}")
        return "Searched the catalog: " + " · ".join(bits)
    if tool == "search_by_image":
        return "Searched by image" + (f" (hint: {args['text_hint']})" if args.get("text_hint") else "")
    if tool == "get_product":
        return "Looked up a product"
    if tool == "compare_products":
        return f"Compared {len(args.get('uids', []))} products"
    if tool == "similar_products":
        return "Found visually similar products"
    return f"Called {tool}"


def write_tool_output(output: str) -> None:
    """Short summary of a tool's JSON output inside its step."""
    try:
        res = json.loads(output)
    except json.JSONDecodeError:
        st.text(output[:500])
        return
    if "error" in res:
        st.error(res["error"])
    items = res.get("results") or res.get("products") or ([res] if "uid" in res else [])
    for p in items:
        if "name" in p:
            price = f"${p['price']:.2f}" if p.get("price") is not None else "price unknown"
            st.markdown(f"- {p['name'][:90]} · {price}")
    if res.get("note"):
        st.caption(res["note"])


def price_label(p: dict) -> str:
    return "Price unknown" if p.get("price_imputed") or p.get("price") is None else f"${p['price']:.2f}"


def render_cards(products: list[dict], scores: list[float] | None = None, numbered: bool = True) -> None:
    """Product cards: image, number, name, price, score and link. Up to 5 per row. Recommendations
    aren't numbered, so "the second one" keeps meaning the answer's second product."""
    for start in range(0, len(products), 5):
        row = products[start:start + 5]
        cols = st.columns(5)
        for i, (col, p) in enumerate(zip(cols, row), start + 1):
            with col, st.container(border=True, height="stretch"):
                img = (p.get("image_path") or "").replace("\\", "/")   # an index built on Windows, read on Linux
                src = img if img and Path(img).exists() else p.get("image_url")
                if src:
                    st.image(src, width="stretch", alt=p["Product Name"][:80])
                number = f"**{i}.** " if numbered else ""
                st.markdown(f"{number}{p['Product Name'][:80]}{'…' if len(p['Product Name']) > 80 else ''}")
                meta = price_label(p)
                if scores:
                    meta += f" · score {scores[i - 1]:.3f}"
                st.caption(f"{meta}  \n{p.get('main_category', '')}")
                if p.get("Product Url"):
                    st.link_button("View", p["Product Url"], icon=":material/open_in_new:", width="stretch")


def render_history_message(msg: dict) -> None:
    if msg.get("heard") is not None:
        st.caption(f":material/mic: Heard: “{msg['heard']}”")
    if msg.get("image"):
        st.image(msg["image"], width=220, alt="Uploaded photo")
    if msg.get("steps"):
        with st.expander(msg.get("steps_label", "Steps"), type="compact"):
            for step in msg["steps"]:
                with st.expander(step["label"], type="step", icon=":material/check:"):
                    write_tool_output(step["output"])
    if msg.get("filters"):
        st.caption(f"Filters: {msg['filters']}")
    if msg["content"]:
        st.markdown(msg["content"])
    if msg.get("products"):
        render_cards(msg["products"], msg.get("scores"))
    if msg.get("recommended"):
        render_recommendations(msg["recommended"])
    if msg.get("speech"):
        render_speech(msg["speech"], autoplay=False)
    if msg.get("context"):
        with st.expander("Retrieved context", icon=":material/description:"):
            st.text(msg["context"])


def render_recommendations(products: list[dict]) -> None:
    st.markdown("**You might also like**")
    render_cards(products, numbered=False)


def recommendations(uids: list[str], filters: dict) -> list[dict]:
    """Nearest neighbours (MiniLM text vectors) of the products shown, within the same price / category
    limits. Shown under the answer, not told to the LLM. A failure only skips the row."""
    if not uids or not st.session_state.recommend:
        return []
    try:
        cat = get_tools(st.session_state.mode, st.session_state.rerank)
        res = cat.recommend_products(uids, k=5, **{k: v for k, v in filters.items() if k in FILTER_KEYS})
        products = cat.payloads([p["uid"] for p in res.get("results", [])])
    except Exception as e:
        st.caption(f"Couldn't load recommendations ({type(e).__name__}).")
        return []
    if products:
        render_recommendations(products)
    return products


def search_filters(trace: list[dict]) -> dict:
    """The category / price limits of the turn's last text search (so recommendations respect them)."""
    calls = [c["args"] for c in trace if c["tool"] == "search_products"]
    return {k: v for k, v in (calls[-1] if calls else {}).items() if k in FILTER_KEYS and v is not None}


def render_speech(speech: dict, autoplay: bool) -> None:
    st.audio(speech["audio"], format=speech["format"], autoplay=autoplay)
    st.caption(f":material/volume_up: “{speech['text']}”")


# ----------------------------------------------------------------------------- turn handlers
def run_agent_turn(agent: ShoppingAgent, text: str, image) -> dict:
    t0 = time.time()
    thinking = st.status(":shimmer[Thinking]", type="compact")
    answer_slot = st.empty()
    buffer, steps, running, final = "", [], [], None
    for ev in agent.stream(text, image=image, thread_id=st.session_state.thread_id):
        if ev["type"] == "token":
            buffer += ev["text"]
            answer_slot.markdown(buffer + "▌")
        elif ev["type"] == "tool_start":
            buffer = ""                                   # text from a tool-calling step isn't the answer
            answer_slot.empty()
            with thinking:
                running = [st.status(describe_call(c["tool"], c["args"]), type="step") for c in ev["calls"]]
        elif ev["type"] == "tool_end":
            label = describe_call(ev["tool"], ev["args"])
            box = running.pop(0) if running else thinking
            with box:
                write_tool_output(ev["output"])
            if box is not thinking:
                box.update(state="error" if ev["output"].startswith('{"error"') else "complete")
            steps.append({"label": label, "output": ev["output"]})
        elif ev["type"] == "done":
            final = ev
    secs = time.time() - t0
    n = len(steps)
    label = f"Used {n} tool{'s' * (n != 1)} · {secs:.1f} s" if n else f"Answered directly · {secs:.1f} s"
    thinking.update(label=label, state="complete")
    answer = final["answer"] if final else buffer
    answer_slot.markdown(answer)
    products = get_tools(st.session_state.mode, st.session_state.rerank).payloads(final["shown"]) if final else []
    render_cards(products)
    recommended = recommendations(final["shown"], search_filters(final["trace"])) if final else []
    context = "\n\n".join(final["context"]) if final else ""
    return {"role": "assistant", "content": answer, "steps": steps, "steps_label": label,
            "products": products, "recommended": recommended, "context": context}


def run_chain_turn(chain, text: str, image, filters: dict) -> dict:
    t0 = time.time()
    out = {}
    answer_slot = st.empty()
    with st.spinner("Searching the catalog…"):
        stream = chain.stream({"question": text or "What is this product?", "image": image,
                               "text_hint": None, "filters": filters})
        for chunk in stream:                                        # filters and products arrive first
            if "products" in chunk:
                out["products"] = chunk["products"]
                break
            out.update(chunk)
    used = out.get("filters") or {}
    if used:
        st.caption(f"Filters: {used}")
    buffer = ""
    for chunk in stream:
        if "answer" in chunk:
            buffer += chunk["answer"]
            answer_slot.markdown(buffer + "▌")
    answer_slot.markdown(buffer)
    hits = out.get("products", [])
    scores = [h.get("rerank_score", h["score"]) for h in hits]      # the score that set the order
    render_cards(hits, scores)
    recommended = recommendations([h["Uniq Id"] for h in hits], used)
    st.caption(f"{time.time() - t0:.1f} s")
    context = "\n\n".join(h["product_text"] for h in hits)
    return {"role": "assistant", "content": buffer, "filters": used, "products": hits,
            "scores": scores, "recommended": recommended, "context": context}


# ----------------------------------------------------------------------------- page
try:
    cfg, categories = load_backend()
except Exception as e:                      # server failed to start: missing index, or Qdrant locked by the notebook
    st.error(f"{type(e).__name__}: {e}", title="Couldn't start the catalog server")
    st.info("The app reaches the catalog through mcp_server.py (log: logs/mcp_server.out). Build the index "
            "with notebook Sections 1–3, stop the notebook kernel (embedded Qdrant allows one process at a "
            "time), then rerun the app.")
    st.stop()

ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("thread_id", get_agent("hybrid", True).new_thread())

with st.sidebar:
    st.header("Settings")
    engine = st.segmented_control("Assistant", ["Agent", "Fixed chain"], default="Agent", required=True,
                                  help="Agent: decides each turn whether to search, ask, or answer, and "
                                       "remembers the conversation. Fixed chain: always retrieves then "
                                       "answers, one question at a time.")
    st.subheader("Retrieval")
    ss.mode = st.selectbox("Search mode", TEXT_MODES[::-1], format_func=MODE_LABELS.get)
    ss.rerank = st.toggle("Cross-encoder rerank", value=True)
    ss.recommend = st.toggle("You might also like", value=True,
                             help="Under each answer, products close in embedding space (MiniLM text) to "
                                  "the ones shown, within the same price and category limits.")
    if engine == "Fixed chain":
        top_k = st.slider("Products per answer (top k)", 1, 10, cfg.top_k)
        prompt_mode = st.segmented_control("Prompt", ["zero", "few", "cot"], default="few", required=True,
                                           format_func={"zero": "Zero-shot", "few": "Few-shot",
                                                        "cot": "Think first"}.get,
                                           help="Think first: the model checks each product against the request "
                                                "before answering (hidden; slower).")
        st.subheader("Filters")
        st.caption("Leave empty to let the LLM extract them from the question.")
        category = st.selectbox("Category", [None] + categories, format_func=lambda c: c or "Any")
        limit_price = st.toggle("Limit price")
        lo, hi = st.slider("Price range ($)", 0, 500, (0, 100), disabled=not limit_price)
        filters = {k: v for k, v in {"category": category,
                                     "min_price": lo if limit_price and lo > 0 else None,
                                     "max_price": hi if limit_price else None}.items() if v is not None}
    else:
        st.caption("The agent picks category and price filters itself, as tool arguments.")
    st.subheader("Voice")
    speak_mode = st.segmented_control("Read answers aloud", ["Off", "Spoken questions", "Always"],
                                      default="Spoken questions", required=True,
                                      help="Speaks a short summary (≤ 40 words) of each answer with a local "
                                           "Piper voice. Record a question with the microphone in the chat box.")
    st.divider()
    if st.button("New conversation", icon=":material/add_comment:", width="stretch"):
        ss.messages = []
        ss.thread_id = get_agent(ss.mode, ss.rerank).new_thread()
        st.rerun()

st.title("Shopping assistant")
st.caption("Ask about products in a catalog of ~10,000 Amazon products: type, use the microphone, or attach "
           "a photo to find one. Answers come only from the catalog.")

for msg in ss.messages:
    with st.chat_message(msg["role"]):
        render_history_message(msg)

prompt = st.chat_input("Ask about a product, record a question, or attach a photo", accept_file=True,
                       file_type=["jpg", "jpeg", "png", "webp"], accept_audio=True,
                       audio_sample_rate=ASR_RATE, submit_mode="disable")
text, typed, upload, heard = None, None, None, None
if prompt:
    text = typed = prompt.text or ""
    upload = prompt.files[0] if prompt.files else None
    if prompt.audio:
        try:
            with st.spinner("Transcribing…"):
                heard = get_voice().transcribe(prompt.audio.getvalue())["text"]
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}", title="Couldn't transcribe the recording")
            heard = ""
        text = f"{text} {heard}".strip()
elif not ss.messages:
    chips = st.empty()
    picked = chips.pills("Try asking", list(SUGGESTIONS), label_visibility="collapsed")
    if picked:
        text = SUGGESTIONS[picked]
        chips.empty()

if text is not None and (text or upload):
    image_bytes = upload.getvalue() if upload else None
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB") if image_bytes else None
    user_msg = {"role": "user", "content": text if typed is None else typed, "image": image_bytes, "heard": heard}
    ss.messages.append(user_msg)
    with st.chat_message("user"):
        render_history_message(user_msg)
    with st.chat_message("assistant"):
        try:
            if engine == "Agent":
                reply = run_agent_turn(get_agent(ss.mode, ss.rerank), text or "What is this product?", image)
            else:
                reply = run_chain_turn(get_chain(prompt_mode, ss.mode, ss.rerank, top_k), text, image, filters)
        except Exception as e:              # API errors, timeouts: keep the app usable
            st.error(f"{type(e).__name__}: {e}", title="Something went wrong")
            reply = {"role": "assistant", "content": f"Sorry, something went wrong ({type(e).__name__}). Please try again."}
        if reply["content"] and (speak_mode == "Always" or (speak_mode == "Spoken questions" and heard)):
            try:
                with st.spinner("Speaking…"):
                    reply["speech"] = get_voice().speak(reply["content"])
                render_speech(reply["speech"], autoplay=True)
            except Exception as e:          # TTS failure shouldn't lose the written answer
                st.warning(f"{type(e).__name__}: {e}", title="Couldn't read the answer aloud")
    ss.messages.append(reply)
