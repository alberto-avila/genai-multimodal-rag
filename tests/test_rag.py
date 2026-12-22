"""Prompt building and answer post-processing (src/rag.py). No LLM calls."""
import pytest
from langchain_core.messages import SystemMessage

from src.rag import FEW_SHOT_EXAMPLES, PROMPT_MODES, build_prompt, format_context, strip_thinking


def _stream(*chunks):
    return "".join(strip_thinking(iter(chunks)))


def test_strip_thinking_removes_leading_block():
    assert _stream("<thinking>check [1]</thinking>\n\nThe answer.") == "The answer."


def test_strip_thinking_works_when_tags_are_split_across_chunks():
    assert _stream("<thi", "nking>check</thi", "nking> The ", "answer.") == "The answer."


def test_strip_thinking_passes_plain_text_through():
    assert _stream("No ", "thinking ", "here.") == "No thinking here."
    assert _stream("Hi") == "Hi"                                  # shorter than "<thinking>"


def test_strip_thinking_unclosed_block():
    assert _stream("<thinking>never closed") == "never closed"


@pytest.mark.parametrize("mode", PROMPT_MODES)
def test_build_prompt_modes(mode):
    prompt = build_prompt(mode)
    assert isinstance(prompt.messages[0], SystemMessage)
    # The only template variables are the human turn's: braces in the system prompt must not be parsed.
    assert set(prompt.input_variables) == {"context", "question"}
    msgs = prompt.format_messages(context="CTX", question="Q?")
    assert "CTX" in msgs[1].content and "Q?" in msgs[1].content


def test_few_shot_mode_includes_examples():
    system = build_prompt("few").messages[0].content
    assert all(ex["question"] in system for ex in FEW_SHOT_EXAMPLES)
    assert FEW_SHOT_EXAMPLES[0]["question"] not in build_prompt("zero").messages[0].content


def test_build_prompt_rejects_unknown_mode():
    with pytest.raises(ValueError):
        build_prompt("nope")


def test_format_context_numbers_products():
    hits = [{"product_text": "Product: A", "score": 0.5}, {"product_text": "Product: B", "score": 0.4}]
    assert format_context(hits) == "[1] Product: A\n\n---\n\n[2] Product: B"
    # image queries get a note in front, depending on whether [1] is an exact match
    assert format_context(hits, image_query=True).endswith("[1] Product: A\n\n---\n\n[2] Product: B")
    assert format_context(hits, image_query=True) != format_context(hits)
