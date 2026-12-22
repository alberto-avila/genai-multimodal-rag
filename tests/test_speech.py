"""Text helpers for the voice output (src/speech.py). No Whisper or Piper models are loaded."""
from src.speech import limit_words, plain_text, speakable


def test_speakable_spells_out_prices():
    assert speakable("It costs $40.") == "It costs 40 dollars."
    assert speakable("$1.05 or $1,200.50") == "1 dollar and 5 cents or 1200 dollars and 50 cents"
    assert speakable("no prices here") == "no prices here"


def test_plain_text_strips_markdown():
    md = "**[1] Kite** ($19.99): fun.\n- [link](http://x.com) item\n| a | b |"
    assert plain_text(md) == "[1] Kite ($19.99): fun. link item"


def test_limit_words():
    assert limit_words("Short answer.", 10) == "Short answer."
    # cut at the last sentence end inside the limit
    assert limit_words("First sentence here. Second one is much longer than the limit", 6) == "First sentence here."
    # no sentence end: hard cut, trailing punctuation replaced by a period
    assert limit_words("one two three four, five six", 4) == "one two three four."
