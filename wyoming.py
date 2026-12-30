"""Wyoming listener: Home Assistant's voice protocol in front of the hub's STT/TTS.

Translation only. The hub computes nothing here: speech goes to whichever backend serves
the configured models (the callables come from main.py).

A frame is one JSON header line, then `data_length` bytes of JSON and `payload_length`
bytes of binary. The protocol has NO authentication, so the port is LAN-only by design
and every size is bounded."""
import asyncio
import io
import json
import logging
import re
import wave
from contextlib import aclosing
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable, Optional

logger = logging.getLogger("wyoming")

MAX_AUDIO = 10 * 1024 * 1024        # about five minutes of 16 kHz mono
MAX_PART = 1024 * 1024              # one data or payload block
CHUNK_SAMPLES = 1024
_ATTRIBUTION = {"name": "AI-Hub", "url": "https://github.com/KaletoAI/ai-hub"}


class ProtocolError(Exception):
    pass


@dataclass
class Service:
    transcribe: Callable[[bytes, str], Awaitable[str]]     # (wav, language) -> text
    synthesize: Callable[[str], Awaitable[bytes]]          # text -> wav
    stt_model: str
    tts_model: str
    languages: list
    # text -> (format, pcm) pieces while they are made. With it Home Assistant is told it
    # may stream, and plays the first sentence while the rest is still being written.
    stream: Optional[Callable[[str], AsyncIterator[tuple]]] = None


# ── Text for the voice ────────────────────────────────────────────────────────

# The speech models read numbers, but turn a bare unit into noise ("21,5 °C").
_UNITS_DE = [("°C", "Grad"), ("°", "Grad"), ("km/h", "Kilometer pro Stunde"),
             ("m/s", "Meter pro Sekunde"), ("kWh", "Kilowattstunden"), ("Wh", "Wattstunden"),
             ("kW", "Kilowatt"), ("W", "Watt"), ("µg/m³", "Mikrogramm pro Kubikmeter"),
             ("l/m²", "Liter pro Quadratmeter"), ("m²", "Quadratmeter"), ("m³", "Kubikmeter"),
             ("hPa", "Hektopascal"), ("ppm", "ppm"), ("km", "Kilometer"), ("cm", "Zentimeter"),
             ("mm", "Millimeter"), ("Min.", "Minuten"), ("Std.", "Stunden")]
_UNIT_RE = re.compile(r"(?<=\d)\s*(" + "|".join(
    re.escape(u) for u, _ in sorted(_UNITS_DE, key=lambda x: -len(x[0]))) + r")(?![\w/²³])")
_WORDS_DE = [(re.compile(p), w) for p, w in (
    (r"\bz\.\s?B\.", "zum Beispiel"), (r"\bd\.\s?h\.", "das heißt"), (r"\bca\.", "circa"),
    (r"\bbzw\.", "beziehungsweise"), (r"\busw\.", "und so weiter"), (r"\bNr\.", "Nummer"),
    (r"\bggf\.", "gegebenenfalls"), (r"\bevtl\.", "eventuell"), (r"\binkl\.", "inklusive"))]
_MARKUP_RE = re.compile(r"[*_`#]+|[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")
_SENTENCE_RE = re.compile(r"[.!?…]+[\"“”»)]*\s+|\n+")
_ABBREVIATION_RE = re.compile(
    r"(?:\b(?:\d+|[A-Za-zÄÖÜäöü]|ca|bzw|usw|etc|Nr|Dr|Prof|St|Str|inkl|max|min|evtl|ggf|vgl|Mio|Mrd|Std))\.\s+$",
    re.IGNORECASE)


def speakable(text: str, language: str = "de") -> str:
    text = _MARKUP_RE.sub("", text)
    if language.startswith("de"):
        names = dict(_UNITS_DE)
        text = _UNIT_RE.sub(lambda m: " " + names[m.group(1)], text)
        for pattern, word in _WORDS_DE:
            text = pattern.sub(word, text)
    return " ".join(text.split())


def split_sentences(text: str) -> tuple:
    """(complete sentences, rest). A sentence counts as complete once whitespace follows
    its end; "3. Januar" and "z. B." do not end one."""
    done, start = [], 0
    for m in _SENTENCE_RE.finditer(text):
        if "\n" not in m.group() and _ABBREVIATION_RE.search(text[start:m.end()]):
            continue
        done.append(text[start:m.end()].strip())
        start = m.end()
    return [s for s in done if s], text[start:]


async def read_event(reader: asyncio.StreamReader):
    """(type, data, payload), or None when the peer closed."""
    line = await reader.readline()
    if not line:
        return None
    try:
        head = json.loads(line)
        sizes = [int(head.get(k) or 0) for k in ("data_length", "payload_length")]
        if any(n < 0 or n > MAX_PART for n in sizes):
            raise ProtocolError(f"frame too large: {sizes}")
        data = dict(head.get("data") or {})
        if sizes[0]:
            data.update(json.loads(await reader.readexactly(sizes[0])))
        payload = await reader.readexactly(sizes[1]) if sizes[1] else b""
        return str(head["type"]), data, payload
    except (ValueError, KeyError, TypeError, AttributeError) as ex:
        raise ProtocolError(f"bad frame: {ex}") from ex


async def write_event(writer: asyncio.StreamWriter, type_: str, data=None, payload: bytes = b""):
    body = json.dumps(data).encode() if data else b""
    head = {"type": type_}
    if body:
        head["data_length"] = len(body)
    if payload:
        head["payload_length"] = len(payload)
    writer.write(json.dumps(head).encode() + b"\n" + body + payload)
    await writer.drain()


def _info(svc: Service) -> dict:
    def entry(name, **extra):
        return {"name": name, "description": name, "attribution": _ATTRIBUTION,
                "installed": True, "version": None, **extra}

    model = lambda name: entry(name, languages=svc.languages)
    return {"asr": [entry("ai-hub", models=[model(svc.stt_model)])],
            "tts": [entry("ai-hub", voices=[model(svc.tts_model)],
                          supports_synthesize_streaming=svc.stream is not None)]}


def _to_wav(pcm: bytes, fmt: dict) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(fmt["channels"])
        w.setsampwidth(fmt["width"])
        w.setframerate(fmt["rate"])
        w.writeframes(pcm)
    return buf.getvalue()


async def _speak(svc: Service, writer, text: str):
    with wave.open(io.BytesIO(await svc.synthesize(text))) as w:
        fmt = {"rate": w.getframerate(), "width": w.getsampwidth(), "channels": w.getnchannels()}
        await write_event(writer, "audio-start", fmt)
        while chunk := w.readframes(CHUNK_SAMPLES):
            await write_event(writer, "audio-chunk", fmt, chunk)
    await write_event(writer, "audio-stop")


class _Speech:
    """One streamed answer: text arrives in pieces, sentences are spoken in order while
    the next text is still coming in."""

    def __init__(self, svc: Service, writer):
        self.svc, self.writer, self.rest = svc, writer, ""
        self.queue: asyncio.Queue = asyncio.Queue()
        self.task = asyncio.create_task(self._run())

    def feed(self, text: str):
        sentences, self.rest = split_sentences(self.rest + text)
        for s in sentences:
            self.queue.put_nowait(s)

    def finish(self):
        self.queue.put_nowait(self.rest)
        self.queue.put_nowait(None)

    async def _run(self):
        fmt = None
        try:
            while (sentence := await self.queue.get()) is not None:
                sentence = speakable(sentence, self.svc.languages[0])
                if not re.search(r"\w", sentence):
                    continue
                async with aclosing(self.svc.stream(sentence)) as pieces:
                    async for piece_fmt, pcm in pieces:
                        if fmt is None:
                            fmt = piece_fmt
                            await write_event(self.writer, "audio-start", fmt)
                        elif piece_fmt != fmt:
                            raise RuntimeError(f"audio format changed: {fmt} -> {piece_fmt}")
                        for i in range(0, len(pcm), MAX_PART):
                            await write_event(self.writer, "audio-chunk", fmt, pcm[i:i + MAX_PART])
            if fmt is not None:
                await write_event(self.writer, "audio-stop")
        except ConnectionError:
            return
        except Exception as ex:
            logger.warning(f"streamed speech failed: {type(ex).__name__}: {ex}")
            await write_event(self.writer, "error", {"text": str(ex), "code": type(ex).__name__})
        await write_event(self.writer, "synthesize-stopped")


async def _serve(svc: Service, reader, writer):
    language = svc.languages[0]
    fmt, pcm = None, bytearray()
    speech = None
    try:
        while event := await read_event(reader):
            type_, data, payload = event
            try:
                if type_ == "describe":
                    await write_event(writer, "info", _info(svc))
                elif type_ == "ping":
                    await write_event(writer, "pong", data)
                elif type_ == "transcribe":
                    language = data.get("language") or svc.languages[0]
                elif type_ == "audio-start":
                    fmt, pcm = {k: int(data[k]) for k in ("rate", "width", "channels")}, bytearray()
                elif type_ == "audio-chunk" and fmt:
                    pcm += payload
                    if len(pcm) > MAX_AUDIO:
                        raise ProtocolError("recording too long")
                elif type_ == "audio-stop" and fmt:
                    text = await svc.transcribe(_to_wav(bytes(pcm), fmt), language)
                    fmt, pcm = None, bytearray()
                    await write_event(writer, "transcript", {"text": text, "language": language})
                elif type_ == "synthesize-start" and svc.stream:
                    if speech:
                        speech.task.cancel()
                    speech = _Speech(svc, writer)
                elif type_ == "synthesize-chunk" and speech:
                    speech.feed(str(data.get("text") or ""))
                elif type_ == "synthesize-stop" and speech:
                    speech.finish()
                elif type_ == "synthesize":
                    if speech:
                        continue                        # the full text again, for old servers
                    await _speak(svc, writer, speakable(str(data.get("text") or ""), language))
            except Exception as ex:
                logger.warning(f"{type_} failed: {type(ex).__name__}: {ex}")
                await write_event(writer, "error", {"text": str(ex), "code": type(ex).__name__})
                if isinstance(ex, ProtocolError):
                    break
    except ProtocolError as ex:
        logger.warning(str(ex))
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        if speech:
            speech.task.cancel()                        # the peer is gone: stop generating
        writer.close()


async def start(host: str, port: int, svc: Service) -> asyncio.AbstractServer:
    return await asyncio.start_server(lambda r, w: _serve(svc, r, w), host, port)
