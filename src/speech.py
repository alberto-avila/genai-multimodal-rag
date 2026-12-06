"""Section 9: voice input and output.

Speech-to-text with Whisper (transformers, local) and text-to-speech with Piper (local, open-source)
or gTTS (Google, online). Adapted from the agentic_voice_to_voice project (asr.py / tts.py): the same
contracts (transcribe → text + language, synthesize → audio + duration) and the same limit on spoken
replies (≤ 40 words, about 15 seconds). One difference: our answers are long markdown with tables
and full product names, so `spoken_summary` asks the LLM for a short plain-speech version first,
instead of having the answerer write the spoken text itself.

The LLM stays text-only: audio is turned into text before the agent sees it.
"""
import io
import re
import time
import wave

import numpy as np
import torch
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable

from .config import Config
from .rag import get_llm

ASR_RATE = 16_000                      # Whisper's sample rate; the app records at this rate
MAX_SPOKEN_SEC = 15.0


# ----------------------------------------------------------------------------- audio helpers
def read_wav(audio) -> tuple[np.ndarray, int]:
    """WAV bytes, file-like or path → (mono float32 in [-1, 1], sample rate)."""
    src = io.BytesIO(audio) if isinstance(audio, (bytes, bytearray)) else audio
    with wave.open(src if hasattr(src, "read") else str(src), "rb") as w:
        rate, width, channels = w.getframerate(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(w.getnframes())
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    x = (x - 128) / 128 if width == 1 else x / np.iinfo(dtype).max
    if channels > 1:
        x = x.reshape(-1, channels).mean(1)
    return x, rate


def _resample(x: np.ndarray, rate: int, target: int = ASR_RATE) -> np.ndarray:
    if rate == target:
        return x
    import torchaudio.functional as AF
    return AF.resample(torch.from_numpy(x), rate, target).numpy()


def wav_duration(audio: bytes) -> float:
    with wave.open(io.BytesIO(audio), "rb") as w:
        return w.getnframes() / w.getframerate()


# ----------------------------------------------------------------------------- speech-to-text
def load_asr(cfg: Config):
    """Whisper as a transformers pipeline (GPU if available)."""
    from transformers import pipeline
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("automatic-speech-recognition", model=cfg.asr_model, device=device)


@traceable(name="speech_to_text", run_type="tool")
def transcribe(audio, asr) -> dict:
    """WAV (bytes / path) → {'text', 'language', 'audio_sec', 'seconds'}."""
    t0 = time.time()
    x, rate = read_wav(audio)
    if len(x) == 0:
        raise ValueError("The recording is empty.")
    x = _resample(x, rate)
    out = asr({"raw": x, "sampling_rate": ASR_RATE})
    return {"text": out["text"].strip(), "language": "en" if asr.model.name_or_path.endswith(".en") else "",
            "audio_sec": round(len(x) / ASR_RATE, 2), "seconds": round(time.time() - t0, 2)}


# ----------------------------------------------------------------------------- spoken summary
SPOKEN_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You turn a shopping assistant's written answer into what it should say out loud. Rules:\n"
     "- At most {max_words} words, one or two short sentences, plain speech: no markdown, lists, tables, "
     "IDs, URLs or emoji.\n"
     "- If the answer recommends or lists products, name only the top pick, shortened to a few words "
     "(\"the LEGO Classic World Fun set\"), with its price if given, then say the rest are on screen.\n"
     "- If it compares products, give the one-line verdict. If it asks a question, ask it. "
     "If it says nothing suitable was found, say that.\n"
     "- Use only facts from the answer. Keep prices in digits as written, e.g. \"$14.59\"."),
    ("human", "{answer}"),
])


def build_spoken_summary(cfg: Config):
    return (SPOKEN_PROMPT | get_llm(cfg) | StrOutputParser()).with_config(run_name="spoken_summary")


def plain_text(md: str) -> str:
    """Markdown → plain sentences (fallback when the summary LLM fails)."""
    md = re.sub(r"^\s*\|.*\|\s*$", " ", md, flags=re.M)          # tables
    md = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", md)              # links
    md = re.sub(r"[*_`#>]+", "", md)
    md = re.sub(r"^\s*(\d+\.|[-•])\s+", "", md, flags=re.M)
    return " ".join(md.split())


def limit_words(text: str, max_words: int) -> str:
    """Cut to max_words, at the last sentence end if there is one."""
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    cut = " ".join(words[:max_words])
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    return cut[:end + 1] if end > len(cut) // 3 else cut.rstrip(",;:") + "."


def spoken_summary(answer: str, summarizer, cfg: Config) -> str:
    try:
        text = summarizer.invoke({"answer": answer, "max_words": cfg.spoken_max_words})
    except Exception:                    # API error: speak the start of the answer instead
        text = plain_text(answer)
    return limit_words(plain_text(text), cfg.spoken_max_words)


# ----------------------------------------------------------------------------- text-to-speech
_PRICE = re.compile(r"\$\s?(\d[\d,]*)(?:\.(\d{2}))?")


def speakable(text: str) -> str:
    """Spell out prices: Piper reads "$40." as something like "one forty"."""
    def say(m):
        dollars, cents = int(m.group(1).replace(",", "")), int(m.group(2) or 0)
        words = f"{dollars} dollar{'s' * (dollars != 1)}"
        return words + (f" and {cents} cent{'s' * (cents != 1)}" if cents else "")
    return _PRICE.sub(say, text)


def load_tts(cfg: Config):
    """Piper voice (downloaded on first use), or None for gTTS (nothing to load)."""
    if cfg.tts_engine == "gtts":
        return None
    if cfg.tts_engine != "piper":
        raise ValueError(f"tts_engine must be 'piper' or 'gtts', got {cfg.tts_engine!r}")
    from piper_tts import PiperVoice
    model = cfg.voice_dir / f"{cfg.tts_voice}.onnx"
    if not model.exists():
        from piper_tts.download_voices import download_voice
        cfg.voice_dir.mkdir(parents=True, exist_ok=True)
        download_voice(cfg.tts_voice, cfg.voice_dir)
    return PiperVoice.load(model)


@traceable(name="text_to_speech", run_type="tool")
def synthesize(text: str, tts, cfg: Config) -> dict:
    """Text (≤ spoken_max_words) → {'audio': bytes, 'format': mime type, 'duration_sec', 'seconds'}."""
    t0 = time.time()
    text = limit_words(" ".join(text.split()), cfg.spoken_max_words)
    if not text:
        raise ValueError("Nothing to say.")
    if cfg.tts_engine == "gtts":
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=text, lang="en").write_to_fp(buf)
        audio, fmt, dur = buf.getvalue(), "audio/mpeg", None          # MP3 length needs ffprobe; skip it
    else:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            tts.synthesize_wav(speakable(text), w)
        audio, fmt = buf.getvalue(), "audio/wav"
        dur = round(wav_duration(audio), 2)
    return {"audio": audio, "format": fmt, "duration_sec": dur, "text": text,
            "seconds": round(time.time() - t0, 2)}


class Voice:
    """Speech-to-text, spoken summary and text-to-speech, loaded once (the app caches one)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.asr = load_asr(cfg)
        self.tts = load_tts(cfg)
        self.summarizer = build_spoken_summary(cfg)

    def transcribe(self, audio) -> dict:
        return transcribe(audio, self.asr)

    def speak(self, answer: str) -> dict:
        """Written answer → spoken summary → audio."""
        t0 = time.time()
        out = synthesize(spoken_summary(answer, self.summarizer, self.cfg), self.tts, self.cfg)
        out["total_seconds"] = round(time.time() - t0, 2)
        return out
